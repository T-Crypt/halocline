// Host replay. A pageable complement has no preceding device work to synchronize.
#include "halo/core/expert_source.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }

namespace {
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

bool replay(int spares) {
    using namespace halo::core;
    const std::vector<uint64_t> sizes{8256, 7488, 10080, 8832, 11232, 9216, 9984, 13056};
    std::vector<std::pair<int32_t, int32_t>> gpu;
    std::vector<uint64_t> slots;
    std::ofstream file("experts.bin", std::ios::binary);
    for (int l = 0; l < (int) sizes.size(); ++l) {
        for (int e = 0; e < 18; ++e) {
            if (e < 16) {
                gpu.emplace_back(l, e);
                slots.push_back(sizes[l]);
            }
            const std::vector<char> data(sizes[l], (char) (l * 18 + e + 1));
            file.write(data.data(), (std::streamsize) data.size());
        }
    }
    file.close();
    require((bool) file, "synthetic input write failed");
    FileExpertSource src;
    std::string err;
    require(src.open_layers(FileRange("experts.bin"), sizes.size(), 18, sizes, err), err);
    src.set_spares(spares);
    require(src.pin_cache_complement_pairs(gpu, slots, err, false, {}, -1, 0), err);
    const auto reserved = src.spares_free();
    require(spares ? reserved >= spares : !reserved, "unexpected swap reserve");
    uint64_t initial = 0;
    for (int cycle = 0; cycle < 64; ++cycle) {
        std::vector<std::pair<int32_t, int32_t>> request;
        for (int l = 0; l < (int) sizes.size(); ++l) {
            if (!cycle) request.emplace_back(l, 0);
            if (cycle != 1 || l != 0) request.emplace_back(l, 1 + cycle % 15);
        }
        if (cycle % 2) std::reverse(request.begin(), request.end());
        std::vector<uint8_t*> dst;
        require(src.homes_take(request, err, dst), err);
        require(dst.size() == request.size(), "destination count");
        for (size_t i = 0; i < request.size(); ++i) {
            const auto [l, e] = request[i];
            require(!src.resident_blob(l, e), "uncommitted storage visible");
            std::memset(dst[i], l * 18 + e + 1, sizes[l]);
        }
        src.homes_commit();
        for (const auto& [l, e] : request) {
            const auto* data = src.resident_blob(l, e);
            require(data && src.equals_file(l, e, data), "lost or aliased expert");
            if (e) require(cycle % 2 ? src.spare_release(l, e) : src.home_release(l, e), "missing home");
        }
        for (int l = 0; l < (int) sizes.size(); ++l) {
            const auto* data = src.resident_blob(l, 0);
            require(data && src.equals_file(l, 0, data), "lost survivor");
        }
        require(src.spares_free() >= reserved, "adaptive reserve consumed");
        if (!cycle) initial = src.homes_bytes();
    }
    std::cout << "cycles=64 reserved=" << reserved << " first_bytes=" << initial
              << " final_bytes=" << src.homes_bytes() << '\n';
    return src.homes_bytes() == initial;
}
}  // namespace

int main() {
    try {
        const bool plain = replay(0);
        const bool reserved = replay(32);
        require(plain && reserved, "repeated equal-size loans grew allocated homes");
        std::cout << "PASS: retained bytes, placement and swap reserve\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
