// ElasticArena backs equal arrays in whole driver granules, preserves addresses, zeroes new bytes on request,
// and releases tail extents without touching the floor below them.
#include "halo/core/elastic_arena.hpp"
#include "halo/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}
uint64_t up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    if (!halo::core::vmm::supported()) {
        std::puts("virtual memory management unavailable: skipped");
        return 77;
    }
    const uint64_t gran = halo::core::vmm::granularity();
    halo::core::ElasticArena a;
    std::string err;
    const uint64_t max_bytes = 8ull << 20;
    if (!a.open(2, max_bytes, err)) {
        if (err.find("virtual memory management") != std::string::npos) {
            std::puts("skipped");
            return 77;
        }
        return fail("open", err);
    }
    uint8_t* const a0 = a.array(0);
    uint8_t* const a1 = a.array(1);
    if (a0 == nullptr || a1 == nullptr || a0 == a1) return fail("array addresses");
    const uint64_t first = 3ull << 20;
    if (a.grow_bytes_for(first) != 2 * up(first, gran)) return fail("first grow projection");
    if (!a.map(first, true, err)) return fail("first map", err);
    if (a.mapped_bytes() != up(first, gran) ||
        a.total_mapped_bytes() != 2 * up(first, gran))
        return fail("first mapped size");
    std::vector<uint8_t> pattern(first, 0x5a);
    if (cudaMemcpy(a0, pattern.data(), pattern.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(a1, pattern.data(), pattern.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("write pattern");
    const uint64_t second = 6ull << 20;
    if (!a.map(second, true, err)) return fail("second map", err);
    if (a.mapped_bytes() != up(second, gran)) return fail("second mapped size");
    std::vector<uint8_t> got((size_t) up(second, gran));
    if (cudaMemcpy(got.data(), a0, got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read back");
    for (uint64_t i = 0; i < first; ++i)
        if (got[(size_t) i] != 0x5a) return fail("old bytes changed by grow");
    for (uint64_t i = first; i < second; ++i)
        if (got[(size_t) i] != 0) return fail("new bytes not zeroed");
    if (!a.unmap(first, err)) return fail("unmap", err);
    if (a.mapped_bytes() != up(first, gran)) return fail("unmapped size");
    std::vector<uint8_t> kept((size_t) first);
    if (cudaMemcpy(kept.data(), a0, kept.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read kept");
    for (uint8_t x : kept)
        if (x != 0x5a) return fail("floor bytes changed by unmap");
    if (!a.unmap(0, err) || a.mapped_bytes() != 0) return fail("unmap all");
    if (a.array(0) != a0 || a.array(1) != a1) return fail("addresses moved");
    if (!a.map(1ull << 20, true, err)) return fail("remap", err);
    if (cudaMemcpy(got.data(), a1, 1ull << 20, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read remap");
    for (uint64_t i = 0; i < (1ull << 20); ++i)
        if (got[(size_t) i] != 0) return fail("remap not zeroed");
    a.close();
    std::puts("elastic arena: map, zero, grow, unmap floor and remap preserve addresses");
    return 0;
}
