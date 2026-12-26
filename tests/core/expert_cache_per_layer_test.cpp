// Per-layer admission on a sized cache (open_sized, every native layout) - each layer admits into its own slot
// range, as on the uniform cache, so no two layers write the same slot.  Also exercises open_layered_sized's
// per-layer capacities, physical interleaving, fill bounds, placement bounds and occupancy accounting.
// Needs a CUDA device (exits 77 without one).
#include "halo/core/expert_cache.hpp"
#include "halo/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

std::vector<uint8_t> pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t) (seed + (uint8_t) (i * 13));
    return b;
}

bool expect_resident(const halo::core::ExpertCache& c, int layers, int experts, int64_t want, const char* what) {
    int64_t counted = 0;
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < experts; ++e)
            if (c.slot_of(l, e) != halo::core::kNotResident) ++counted;
    if (c.resident() != counted || counted != want) {
        std::fprintf(stderr, "FAIL %s: resident=%lld entries=%lld want=%lld\n", what,
                     (long long) c.resident(), (long long) counted, (long long) want);
        return false;
    }
    return true;
}

int64_t aligned256(int64_t b) { return (b + 255) / 256 * 256; }
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    std::string err;
    for (int sized = 0; sized < 2; ++sized) {
        halo::core::ExpertCache cache;
        const bool ok = sized ? cache.open_sized(std::vector<int64_t>(6, 1024), 3, 4, err)
                              : cache.open(6, 3, 4, 1024, err);
        if (!ok) {
            std::fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        cache.set_per_layer_admission(true);
        for (int64_t layer = 0; layer < 3; ++layer) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(layer, lo, hi);
            for (int64_t e = 0; e < 3; ++e) {
                const int32_t slot = cache.admit(layer, e);
                const bool want_room = lo + e < hi;
                if (want_room ? slot != (int32_t) (lo + e) : slot != halo::core::kNotResident) {
                    std::fprintf(stderr, "%s cache: layer %lld expert %lld got slot %d (range %lld..%lld)\n",
                                 sized ? "sized" : "uniform", (long long) layer, (long long) e, slot, (long long) lo,
                                 (long long) hi - 1);
                    return 1;
                }
            }
        }
        if (!expect_resident(cache, 3, 4, 6, "per-layer admit occupancy")) return 1;
    }

    // open_layered_sized: non-uniform slot counts and blob sizes.
    const std::vector<int32_t> layer_slots = {2, 1, 2};
    const std::vector<int64_t> layer_bytes = {1024, 2048, 512};
    const int64_t want_cap[5] = {1024, 1024, 2048, 512, 512};
    {
        halo::core::ExpertCache c;
        if (!c.open_layered_sized(layer_slots, layer_bytes, 4, err)) return fail("open_layered_sized", err);
        if (!c.per_layer_admission()) return fail("layered sized enables per-layer admission");
        if (c.slots() != 5 || c.full_slots() != 5) return fail("layered sized slot count");
        if (c.full_bytes() != 5120 || c.bytes() != 5120) return fail("layered sized byte span");
        const int64_t want_lo[3] = {0, 2, 3}, want_hi[3] = {2, 3, 5};
        for (int64_t l = 0; l < 3; ++l) {
            int64_t lo = 0, hi = 0;
            c.layer_slot_range(l, lo, hi);
            if (lo != want_lo[l] || hi != want_hi[l])
                return fail("layered sized layer range");
        }
        for (int32_t s = 0; s < 5; ++s)
            if (c.slot_capacity(s) != want_cap[s]) return fail("layered sized slot capacity");
        if (c.slot_capacity(-1) != 0 || c.slot_capacity(5) != 0) return fail("slot capacity bounds");
        if (c.slots_within(1023) != 0 || c.slots_within(1024) != 1 || c.slots_within(3072) != 2 ||
            c.slots_within(3584) != 3 || c.slots_within(5120) != 5)
            return fail("layered sized slots_within");
        if (c.bytes_of(1) != 1024 || c.bytes_of(2) != 3072 || c.bytes_of(5) != 5120)
            return fail("layered sized bytes_of");

        // Physical order interleaves by ordinal: logical slots 0,2,3,1,4.
        uint8_t* addr[5];
        for (int32_t s = 0; s < 5; ++s) {
            addr[s] = c.device_slot(s);
            if (addr[s] == nullptr) return fail("layered sized device_slot null");
        }
        const uintptr_t base = (uintptr_t) addr[0];
        const uintptr_t want_off[5] = {0, 3584, 1024, 3072, 4608};
        for (int32_t s = 0; s < 5; ++s) {
            const uintptr_t off = (uintptr_t) addr[s] - base;
            if (off != want_off[s]) return fail("layered sized physical offset/interleaving");
            if (off % 256 != 0) return fail("layered sized slot offset alignment");
        }
        std::vector<std::pair<uintptr_t, int32_t>> by_addr;
        for (int32_t s = 0; s < 5; ++s) by_addr.emplace_back((uintptr_t) addr[s], s);
        std::sort(by_addr.begin(), by_addr.end());
        for (size_t i = 0; i < by_addr.size(); ++i) {
            if (by_addr[i].first + (uintptr_t) want_cap[by_addr[i].second] >
                (i + 1 < by_addr.size() ? by_addr[i + 1].first : base + (uintptr_t) c.full_bytes()))
                return fail("layered sized device slots overlap");
        }

        // Every slot holds its own capacity; fills accept <= capacity and reject > capacity per layer.
        std::vector<std::vector<uint8_t>> data(5);
        for (int32_t s = 0; s < 5; ++s) {
            data[(size_t) s] = pattern((size_t) want_cap[s], (uint8_t) (0x20 + s * 17));
            if (!c.fill_slot_blocking(s, data[(size_t) s].data(), err))
                return fail("fill_slot_blocking capacity", err);
        }
        for (int32_t s = 0; s < 5; ++s)
            if (!c.verify_slot(s, data[(size_t) s].data(), err)) return fail("verify_slot full capacity", err);

        std::vector<uint8_t> replaced = pattern((size_t) want_cap[0], 0x77);
        if (!c.fill_slot(0, replaced.data(), nullptr, err, want_cap[0]))
            return fail("fill_slot explicit capacity", err);
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("fill_slot stream sync");
        if (!c.verify_slot(0, replaced.data(), err, want_cap[0])) return fail("verify_slot explicit capacity", err);
        data[0] = replaced;

        std::vector<uint8_t> prefix = pattern(128, 0x55);
        if (!c.fill_slot_queued(3, prefix.data(), err, 128)) return fail("fill_slot_queued prefix", err);
        if (!c.sync_queued(err)) return fail("sync_queued", err);
        if (!c.verify_slot(3, prefix.data(), err, 128)) return fail("verify_slot prefix", err);
        if (!c.fill_slot_blocking(3, data[3].data(), err)) return fail("refill slot 3", err);

        const std::vector<int32_t> reps = {0, 2, 3};
        for (const int32_t s : reps) {
            const int64_t cap = c.slot_capacity(s);
            std::vector<uint8_t> big = pattern((size_t) (cap + 256), 0x99);
            err.clear();
            if (c.fill_slot_blocking(s, big.data(), err, cap + 256))
                return fail("fill_slot_blocking accepted oversized bytes");
            if (err.empty()) return fail("fill_slot_blocking oversized error");
            err.clear();
            if (c.fill_slot(s, big.data(), nullptr, err, cap + 1))
                return fail("fill_slot accepted oversized bytes");
            if (err.empty()) return fail("fill_slot oversized error");
            err.clear();
            if (c.fill_slot_queued(s, big.data(), err, cap + 1))
                return fail("fill_slot_queued accepted oversized bytes");
            if (err.empty()) return fail("fill_slot_queued oversized error");
            err.clear();
            if (c.verify_slot(s, big.data(), err, cap + 1))
                return fail("verify_slot accepted oversized bytes");
            if (err.empty()) return fail("verify_slot oversized error");
        }
        for (int32_t s = 0; s < 5; ++s)
            if (!c.verify_slot(s, data[(size_t) s].data(), err))
                return fail("slot changed after rejected oversized fill", err);

        // place/place_global: a larger layer's expert cannot enter a smaller slot.
        if (c.place_global(1, 3, 0)) return fail("place_global accepted 2048 B layer in 512 B slot");
        if (c.slot_of(1, 0) != halo::core::kNotResident) return fail("rejected place_global changed residency");
        if (c.place(1, 3, 0)) return fail("place accepted cross-layer slot");
        if (c.slot_of(1, 0) != halo::core::kNotResident) return fail("rejected place changed residency");
        if (!expect_resident(c, 3, 4, 0, "layered sized placement rejection")) return 1;
        if (!c.place_global(1, 2, 0)) return fail("place_global equal capacity rejected");
        if (!expect_resident(c, 3, 4, 1, "place_global equal capacity occupancy")) return 1;
        if (!c.place_global(2, 0, 1)) return fail("place_global smaller layer in larger slot rejected");
        if (!expect_resident(c, 3, 4, 2, "place_global smaller layer occupancy")) return 1;

        // Occupancy across every mutator.
        halo::core::ExpertCache occ;
        if (!occ.open_layered_sized(layer_slots, layer_bytes, 4, err)) return fail("open occupancy cache", err);
        if (!expect_resident(occ, 3, 4, 0, "initial occupancy")) return 1;
        if (occ.admit(0, 0) != 0) return fail("admit layer0 expert0 slot");
        if (!expect_resident(occ, 3, 4, 1, "admit one")) return 1;
        if (occ.admit(0, 0) != 0) return fail("admit existing expert slot");
        if (!expect_resident(occ, 3, 4, 1, "admit existing expert no double count")) return 1;
        if (occ.admit(0, 1) != 1) return fail("admit layer0 expert1 slot");
        if (occ.admit(1, 0) != 2) return fail("admit layer1 expert0 slot");
        if (occ.admit(1, 1) != halo::core::kNotResident) return fail("layer1 over quota admitted");
        if (occ.admit(2, 0) != 3) return fail("admit layer2 expert0 slot");
        if (occ.admit(2, 1) != 4) return fail("admit layer2 expert1 slot");
        if (occ.admit(2, 2) != halo::core::kNotResident) return fail("layer2 over quota admitted");
        if (!expect_resident(occ, 3, 4, 5, "five admits")) return 1;
        occ.evict(0, 0);
        if (occ.slot_of(0, 0) != halo::core::kNotResident) return fail("evict did not clear residency");
        if (!expect_resident(occ, 3, 4, 4, "evict")) return 1;
        occ.evict(0, 0);
        if (!expect_resident(occ, 3, 4, 4, "evict non-resident")) return 1;
        if (!occ.place(0, 0, 2)) return fail("place layer0 expert2");
        if (!expect_resident(occ, 3, 4, 5, "place adds entry")) return 1;
        if (!occ.place(0, 0, 2)) return fail("place existing entry");
        if (!expect_resident(occ, 3, 4, 5, "place existing no double count")) return 1;
        if (!occ.place_global(2, 4, 3)) return fail("place_global adds entry");
        if (!expect_resident(occ, 3, 4, 6, "place_global adds entry")) return 1;
        if (!occ.place_global(2, 3, 3)) return fail("place_global moves resident entry");
        if (!expect_resident(occ, 3, 4, 6, "place_global overwrite no double count")) return 1;
        if (occ.place_global(1, 3, 1)) return fail("place_global oversized slot accepted");
        if (!expect_resident(occ, 3, 4, 6, "rejected place_global occupancy")) return 1;
        occ.replace(0, 2, 3);
        if (occ.slot_of(0, 2) != halo::core::kNotResident || occ.slot_of(0, 3) != 0)
            return fail("replace moved residency");
        if (!expect_resident(occ, 3, 4, 6, "replace new expert")) return 1;
        occ.replace(0, 1, 3);
        if (occ.slot_of(0, 1) != halo::core::kNotResident || occ.slot_of(0, 3) != 1)
            return fail("replace onto resident expert");
        if (!expect_resident(occ, 3, 4, 5, "replace onto resident expert occupancy")) return 1;
        occ.close();
        if (occ.resident() != 0) return fail("close clears occupancy");
        if (!occ.open(2, 1, 4, 1024, err)) return fail("reopen uniform after layered sized", err);
        if (occ.resident() != 0) return fail("reopen clears occupancy");
        if (occ.slots() != 2 || occ.full_bytes() != 2048 || occ.slot_capacity(0) != 1024)
            return fail("reopen uniform geometry");
        if ((uintptr_t) (occ.device_slot(1) - occ.device_slot(0)) != 1024)
            return fail("reopen uniform offsets");
        if (occ.admit(0, 0) != 0 || occ.admit(0, 1) != 1) return fail("reopen uniform admit");
        if (!expect_resident(occ, 1, 4, 2, "uniform admit occupancy")) return 1;
        occ.evict(0, 0);
        if (!expect_resident(occ, 1, 4, 1, "uniform evict occupancy")) return 1;
        if (!occ.place_global(0, 0, 2)) return fail("uniform place_global");
        if (!expect_resident(occ, 1, 4, 2, "uniform place_global occupancy")) return 1;
        occ.close();

        // Invalid geometry is rejected.
        halo::core::ExpertCache bad;
        if (bad.open_layered_sized({2, 1}, {1024}, 4, err)) return fail("mismatched layered sizes accepted");
        if (bad.open_layered_sized({0, 0}, {1024, 1024}, 4, err)) return fail("zero-slot layered accepted");
        if (bad.open_layered_sized({1}, {0}, 4, err)) return fail("zero-byte layered accepted");
        if (bad.open_layered_sized({}, {}, 4, err)) return fail("empty layered accepted");
        if (bad.valid()) return fail("failed layered open left a valid cache");
    }

    // Optional VMM shrink/grow check on the interleaved physical layout with per-layer sizes.
    if (!halo::core::vmm::supported()) {
        std::puts("virtual memory management unavailable: layered sized shrink/grow skipped");
    } else {
        const int64_t g = (int64_t) halo::core::vmm::granularity();
        if (g <= 0) {
            std::puts("granularity unavailable: layered sized shrink/grow skipped");
        } else {
            const std::vector<int64_t> sizes = {g / 2, 2 * g, g / 2};
            const int64_t s0 = aligned256(sizes[0]), s1 = aligned256(sizes[1]), s2 = aligned256(sizes[2]);
            const int64_t off[6] = {0, s0, s0 + s1, s0 + s1 + s2, 2 * s0 + s1 + s2, 2 * s0 + s1 + 2 * s2};
            if (off[3] % g != 0 || off[3] >= off[5]) {
                std::puts("granularity not suitable: layered sized shrink/grow skipped");
            } else {
                halo::core::ExpertCache c;
                c.set_segment_bytes(g);
                if (!c.open_layered_sized(layer_slots, sizes, 4, err)) {
                    if (err.find("virtual memory management") != std::string::npos)
                        std::puts("virtual memory management unavailable: layered sized shrink/grow skipped");
                    else
                        return fail("layered sized segmented open", err);
                } else {
                    if (c.full_bytes() != off[5] || c.bytes() != off[5]) return fail("segmented missing full bytes");
                    if (c.segmented() == false) return fail("segmented open not segmented");
                    uint8_t* orig[5];
                    for (int32_t s = 0; s < 5; ++s) orig[s] = c.device_slot(s);
                    std::vector<std::vector<uint8_t>> data(5);
                    for (int32_t s = 0; s < 5; ++s) {
                        data[(size_t) s] = pattern((size_t) c.slot_capacity(s), (uint8_t) (0x31 + s * 11));
                        if (!c.fill_slot_blocking(s, data[(size_t) s].data(), err))
                            return fail("segmented layered sized fill", err);
                    }
                    if (!c.shrink(off[3], err)) return fail("segmented layered sized shrink", err);
                    if (c.slots() != 3) return fail("segmented layered sized live slot count");
                    if (c.bytes() != off[3] || c.full_bytes() != off[5])
                        return fail("segmented layered sized byte spans");
                    if (!c.slot_backed(0) || c.slot_backed(1) || !c.slot_backed(2) || !c.slot_backed(3) ||
                        c.slot_backed(4))
                        return fail("segmented layered sized backed slots");
                    for (int64_t l = 0; l < 3; ++l) {
                        int64_t lo = 0, hi = 0;
                        c.layer_slot_range(l, lo, hi);
                        const int64_t want_lo[3] = {0, 2, 3}, want_hi[3] = {1, 3, 4};
                        if (lo != want_lo[l] || hi != want_hi[l])
                            return fail("segmented layered sized live layer range");
                    }
                    for (int32_t s = 0; s < 5; ++s) {
                        if (!c.slot_backed(s)) continue;
                        if (c.device_slot(s) != orig[s]) return fail("segmented layered sized address moved");
                        if (!c.verify_slot(s, data[(size_t) s].data(), err))
                            return fail("segmented layered sized kept bytes", err);
                    }
                    if (!c.place(0, 0, 1)) return fail("segmented layered sized place on backed slot");
                    if (c.place(0, 1, 2)) return fail("segmented layered sized place on unbacked slot");
                    if (c.place(2, 4, 2)) return fail("segmented layered sized place on unbacked layer tail");
                    const int64_t arena = (off[5] + g - 1) / g * g;
                    if (!c.grow(arena, err)) return fail("segmented layered sized grow", err);
                    if (c.slots() != 5 || c.full_slots() != 5) return fail("segmented layered sized grown slots");
                    if (c.bytes() != off[5] || c.full_bytes() != off[5])
                        return fail("segmented layered sized grown bytes");
                    for (int32_t s = 0; s < 5; ++s) {
                        if (!c.slot_backed(s)) return fail("segmented layered sized slot unbacked after grow");
                        if (c.device_slot(s) != orig[s]) return fail("segmented layered sized address moved on grow");
                    }
                    for (const int32_t s : {0, 2, 3})
                        if (!c.verify_slot(s, data[(size_t) s].data(), err))
                            return fail("segmented layered sized kept bytes after grow", err);
                    for (const int32_t s : {1, 4}) {
                        if (!c.fill_slot_blocking(s, data[(size_t) s].data(), err))
                            return fail("segmented layered sized refill grown slot", err);
                        if (!c.verify_slot(s, data[(size_t) s].data(), err))
                            return fail("segmented layered sized bytes after refill", err);
                    }
                    for (int64_t l = 0; l < 3; ++l) {
                        int64_t lo = 0, hi = 0;
                        c.layer_slot_range(l, lo, hi);
                        const int64_t want_lo[3] = {0, 2, 3}, want_hi[3] = {2, 3, 5};
                        if (lo != want_lo[l] || hi != want_hi[l])
                            return fail("segmented layered sized grown layer range");
                    }
                    c.close();
                }
            }
        }
    }

    std::puts("expert cache per-layer admission: uniform, sized and layered sized caches passed");
    return 0;
}
