// RAM homes of the resident expert copy (--vram-elastic): taking, releasing, reclaiming and compacting them after an
// adaptive swap has happened, the refusals while an exchange is in flight, and the RAM reserve.  A synthetic expert
// file and a small GPU expert cache; needs a CUDA device (exits 77 without one).
#include "halo/core/expert_cache.hpp"
#include "halo/core/expert_source.hpp"
#include "halo/ggml/ggml.h"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/native_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace halo::core;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("halo-homes-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void test_mixed_size_home_reuse() {
    using Pair = std::pair<int32_t, int32_t>;
    const std::vector<uint64_t> sizes{3, 5};
    TempDirectory dir;
    const auto file = dir.path / "mixed-experts.bin";
    {
        std::ofstream out(file, std::ios::binary);
        for (int i = 0; i < 32; ++i) out.put((char) (i + 1));
        require((bool) out, "could not write the mixed-size experts");
    }
    FileExpertSource src;
    std::string err;
    require(src.open_layers(FileRange(file.string()), 2, 4, sizes, err), err);
    const Pair a{0, 0}, b{0, 1}, c{1, 0}, d{1, 1}, e{0, 2}, f{1, 2};
    require(src.pin_cache_complement_pairs({a, b, c, d, e, f}, {}, err, false, {}, -1, 0), err);
    std::vector<uint8_t*> dst;
    auto take = [&](const std::vector<Pair>& pairs) {
        require(src.homes_take(pairs, err, dst), err);
        require(dst.size() == pairs.size(), "wrong destination count");
        for (size_t k = 0; k < pairs.size(); ++k) {
            const auto [l, x] = pairs[k];
            require(!src.resident_blob(l, x) && dst[k], "invalid destination or premature publication");
            std::copy_n(src.blob(l, x), sizes[l], dst[k]);
        }
    };
    auto resident = [&](Pair p) {
        const uint8_t* ptr = src.resident_blob(p.first, p.second);
        require(ptr && src.equals_file(p.first, p.second, ptr), "missing or overwritten RAM copy");
        return ptr;
    };
    take({a, b, c, d});
    src.homes_commit();
    const auto* small = resident(a);
    const auto* large = resident(c);
    const auto* left = resident(b);
    const auto* right = resident(d);
    const auto held = src.homes_bytes();
    require(held == 16 && !src.spares_free(), "unexpected initial allocation");
    for (int i = 0; i < 3; ++i) {
        require(src.home_release(0, 0) && src.spare_release(1, 0) && src.spares_free() == 2, "release both sizes");
        require(src.free_home_places(3) == 1 && src.free_home_places(5) == 1 && !src.free_home_places(4),
                "home capacity must match the exact blob size");
        take(i % 2 ? std::vector<Pair>{c, a} : std::vector<Pair>{a, c});
        require(src.homes_bytes() == held, "a same-size re-take grew homes_bytes");
        require(dst[i % 2] == small && dst[1 - i % 2] == large, "size or destination order changed");
        src.homes_commit();
        require(!src.spares_free() && resident(a) == small && resident(c) == large, "wrong committed places");
        require(resident(b) == left && resident(d) == right, "a survivor moved");
    }
    require(src.home_release(0, 0) && src.spare_release(1, 0), "release before mixed request");
    src.set_homes_reserve(~0ull >> 1);
    require(!src.homes_take({a, c, e}, err, dst) && !err.empty() && dst.empty() && src.spares_free() == 2 &&
                src.homes_bytes() == held, "reserve refusal consumed a place");
    // The large spare is at index one, equal to the number of requested places.
    take({f});
    require(dst.front() == large && src.homes_bytes() == held, "pure reuse required free RAM");
    require(!src.free_home_places(5) && src.free_home_places(3) == 1, "reserved places still count as free");
    src.homes_commit();
    require(resident(f) == large && src.spare_release(1, 2), "release reused large place");
    src.set_homes_reserve(0);
    take({a, c, e});
    require(src.homes_bytes() == held + 3 && !src.spares_free() && dst[1] == large &&
                (dst[0] == small || dst[2] == small) && dst[0] != dst[2], "mixed take did not reuse both holes");
    src.homes_abort();
    require(src.homes_bytes() == held && src.spares_free() == 2 && resident(b) == left && resident(d) == right,
            "abort lost a place or moved a survivor");
    for (Pair p : {a, c, e, f}) require(!src.has_resident(p.first, p.second), "aborted ownership");
    uint64_t so = 0, lo = 0;
    require(src.spare_take(0, so) == small && src.spare_take(1, lo) == large, "abort restored incorrect spares");
    src.spare_return(0, so);
    src.spare_return(1, lo);
    require(src.spares_free() == 2, "returning the restored spares changed their count");
    require(src.home_release(0, 1) && src.home_release(1, 1), "release remaining homes");
    take({e, f});
    src.homes_abort();
    require(src.homes_bytes() == held && src.spares_free() == 4, "abort discarded an existing spare region");
    require(src.homes_reclaim() == held && !src.spares_free(), "empty region retained stale spares");
}

int run() {
    test_mixed_size_home_reuse();
    constexpr int64_t layers = 2, experts = 128, held = 50;   // the GPU cache holds experts [0, held) of each layer
    TempDirectory dir;
    halo::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(halo::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes, layer_bytes = blob * experts;
    std::ostringstream text;
    for (int64_t l = 0; l < layers; ++l)
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << (uint64_t) l * layer_bytes << ' '
             << blob << '\n';
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        std::vector<char> b((size_t) blob);
        for (int64_t i = 0; i < layers * experts; ++i) {
            for (size_t k = 0; k < b.size(); ++k) b[k] = (char) (i * 31 + (int64_t) k * 7 + 1);
            out.write(b.data(), (std::streamsize) b.size());
        }
        require((bool) out, "could not write the synthetic experts");
    }
    require(halo::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);

    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (layers * held), (int64_t) blob), layers, experts, err), err);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) blob), "cache fill " + err);
        }
    require(src.pin_cache_complement(cache, err, false, {}, -1, 0), err);
    require(src.reserve_exchanges(4, err), err);

    // One expert is already in RAM. Only the GPU-only expert needs a new home.
    {
        size_t moved = 0;
        const std::vector<ExpertHomePlace> places = {{0, 60, cache.slot_of(0, 60)}, {0, 0, cache.slot_of(0, 0)}};
        const auto bytes = [&](int32_t) { return blob; };
        require(home_experts(src, cache, places, bytes, &moved, err), "home_experts: " + err);
        require(moved == 1 && src.has_resident(0, 0), "home_experts moved the wrong experts");
        require(src.equals_file(0, 0, src.blob(0, 0)), "home_experts copied the wrong bytes");
        require(src.home_release(0, 0), "release helper home");
        require(src.homes_reclaim() > 0, "reclaim helper home");
        require(!src.has_resident(0, 0), "helper home survived reclaim");
    }

    // an adaptive swap lands: from here the exchange table stays allocated (the case a plain emptiness guard misses)
    require(src.has_resident(0, 60) && !src.has_resident(0, 0), "start state");
    std::vector<uint8_t> out_blob(src.blob(0, 0), src.blob(0, 0) + blob);
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(0));
    require(src.stage_exchange(0, 60, 0, 0), "stage_exchange");
    require(src.exchanges_staged() && src.commit_exchanges() == 1, "commit_exchanges");
    require(src.has_resident(0, 0) && !src.has_resident(0, 60), "the swap moved the place");

    // homes for the cache's experts the copy does not hold (a shrink giving them back)
    std::vector<std::pair<int32_t, int32_t>> give;
    for (int32_t l = 0; l < layers; ++l)
        for (int32_t e = 0; e < held; ++e)
            if (!src.has_resident(l, e)) give.emplace_back(l, e);
    require(give.size() == (size_t) (layers * held - 1), "give list");
    // Keep the first survivor in a separate full region through the compaction of the sparse regions.
    std::vector<uint8_t*> dst;
    require(src.homes_take({give.front()}, err, dst), err);
    const auto [first_l, first_e] = give.front();
    std::copy_n(src.blob(first_l, first_e), blob, dst.front());
    src.homes_commit();
    const auto* full = src.resident_blob(first_l, first_e);
    require(full != nullptr && src.homes_take({give.begin() + 1, give.end()}, err, dst), "homes_take: " + err);
    for (size_t k = 1; k < give.size(); ++k)
        std::copy_n(src.blob(give[k].first, give[k].second), blob, dst[k - 1]);
    src.homes_commit();
    require(src.has_resident(1, 3) && src.equals_file(1, 3, src.blob(1, 3)), "a homed expert reads its file bytes");
    uint64_t homed = src.homes_bytes();
    require(homed >= (uint64_t) give.size() * blob && homed > (192ull << 20), "several regions were taken");

    // every expert but each 20th goes back into a slot: the regions with a survivor stay, an empty one is returned
    std::vector<std::pair<int32_t, int32_t>> keep;
    for (size_t k = 0; k < give.size(); ++k) {
        if (k % 20 == 0) keep.push_back(give[k]);
        else require(src.home_release(give[k].first, give[k].second), "home_release");
    }
    const uint64_t returned = src.homes_reclaim();
    require(returned > 0 && src.homes_bytes() + returned == homed, "a region with no expert was not returned");
    homed -= returned;
    require(src.homes_bytes() > (96ull << 20), "regions with a survivor were freed");

    // an exchange in flight: no new take, no compaction
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(1));
    require(src.stage_exchange(0, 61, 60, 1), "second stage_exchange");
    std::vector<uint8_t*> none;
    require(!src.homes_take({{0, 62}}, err, none) && err.find("in flight") != std::string::npos, "take with a swap staged");
    require(src.homes_compact() == 0 && src.homes_bytes() == homed, "compaction with a swap staged");
    require(src.commit_exchanges() == 1, "second commit_exchanges");

    // the exchange table is allocated and stays so: compaction still runs and frees the sparse regions
    const uint64_t freed = src.homes_compact();
    require(freed > 0 && freed + src.homes_bytes() == homed, "compaction did not report the net bytes freed");
    require(src.resident_blob(first_l, first_e) == full, "compaction moved a full region");
    require(src.homes_bytes() == keep.size() * blob, "compaction after an adaptive swap kept more than the survivors");
    for (const auto& [l, e] : keep)
        require(src.has_resident(l, e) && src.equals_file(l, e, src.blob(l, e)), "a survivor lost its bytes");
    for (size_t k = 0; k < give.size(); ++k)
        if (k % 20 != 0) require(!src.has_resident(give[k].first, give[k].second), "a released expert still has a place");
    std::vector<const uint8_t*> dense_addresses;
    for (const auto& [l, e] : keep) dense_addresses.push_back(src.resident_blob(l, e));
    require(src.homes_compact() == 0, "dense homes reported a second saving");
    for (size_t k = 0; k < keep.size(); ++k)
        require(src.resident_blob(keep[k].first, keep[k].second) == dense_addresses[k] &&
                    src.equals_file(keep[k].first, keep[k].second, dense_addresses[k]), "dense home changed");

    // the RAM reserve counts against the budget
    src.set_homes_reserve(~0ull >> 1);
    const uint64_t kept_bytes = src.homes_bytes();
    require(!src.homes_take({{0, 2}}, err, none) && !err.empty() && src.homes_bytes() == kept_bytes,
            "a take that leaves less than the reserve free was accepted");
    src.set_homes_reserve(0);
    const uint64_t before = src.homes_bytes();
    require(src.homes_take({{0, 2}}, err, none), "take after the reserve is lifted: " + err);
    src.homes_abort();
    require(src.homes_bytes() == before && !src.has_resident(0, 2), "an aborted take left a region or a place");
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    try {
        const int rc = run();
        if (rc == 0) std::puts("file_expert_homes_test: PASS");
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "file_expert_homes_test: %s\n", e.what());
        return 1;
    }
}
