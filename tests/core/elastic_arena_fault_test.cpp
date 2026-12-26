// tests/core/elastic_arena_fault_test.cpp - ElasticArena failure paths with a fake VMM backend.
// Host-only: the test supplies vmm::map/unmap and wraps cudaMemset/cudaDeviceSynchronize, so it never touches a GPU.
#include "halo/core/elastic_arena.hpp"
#include "halo/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace {

struct Backing {
    uint8_t* va = nullptr;
    uint64_t bytes = 0;
};

struct State {
    uint64_t gran = 4096;
    int map_calls = 0;
    int unmap_calls = 0;
    int memset_calls = 0;
    int sync_calls = 0;
    int fail_map_call = 0;
    int fail_unmap_call = 0;
    int fail_memset_call = 0;
    int fail_sync_call = 0;
    int fail_unmap_mode = 0;   // 1: unmap fails; 2: unmap succeeds, handle release fails
    unsigned long long next_handle = 1;
    std::map<unsigned long long, Backing> backing;
};

State g;
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

void reset() {
    check(g.backing.empty(), "all fake mappings released before reset");
    g.map_calls = g.unmap_calls = g.memset_calls = g.sync_calls = 0;
    g.fail_map_call = g.fail_unmap_call = g.fail_memset_call = g.fail_sync_call = 0;
    g.fail_unmap_mode = 0;
    g.next_handle = 1;
}

void fill(uint8_t* p, size_t n, uint8_t value) {
    std::memset(p, value, n);
}

}  // namespace

extern "C" cudaError_t __wrap_cudaMemset(void* ptr, int value, size_t count) {
    ++g.memset_calls;
    if (g.fail_memset_call != 0 && g.memset_calls == g.fail_memset_call) return cudaErrorInvalidValue;
    std::memset(ptr, value, count);
    return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize(void) {
    ++g.sync_calls;
    return g.fail_sync_call != 0 && g.sync_calls == g.fail_sync_call ? cudaErrorUnknown : cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGetLastError(void) { return cudaSuccess; }

namespace halo::core::vmm {

bool supported() { return true; }
uint64_t granularity() { return g.gran; }

uint8_t* reserve(uint64_t bytes) {
    return static_cast<uint8_t*>(std::calloc(1, (size_t) bytes));
}

void release_range(uint8_t* va, uint64_t) { std::free(va); }

unsigned long long map(uint8_t* va, uint64_t bytes) {
    const int call = ++g.map_calls;
    if (g.fail_map_call != 0 && call == g.fail_map_call) return 0;
    const unsigned long long handle = g.next_handle++;
    g.backing[handle] = {va, bytes};
    return handle;
}

UnmapResult unmap(uint8_t* va, uint64_t, unsigned long long handle) {
    const int call = ++g.unmap_calls;
    UnmapResult out;
    const auto it = g.backing.find(handle);
    if (it == g.backing.end()) return out;
    if (g.fail_unmap_call != 0 && call == g.fail_unmap_call) {
        if (g.fail_unmap_mode == 1) return out;
        if (g.fail_unmap_mode == 2) {
            (void) va;
            g.backing.erase(it);
            out.unmapped = true;
            return out;
        }
    }
    g.backing.erase(it);
    out.unmapped = true;
    out.released = true;
    return out;
}

}  // namespace halo::core::vmm

int main() {
    using namespace halo::core;
    constexpr uint64_t kFirst = 8192;
    constexpr uint64_t kSecond = 16384;
    constexpr uint64_t kMax = 2ull << 20;
    std::string err;
    uint8_t* base0 = nullptr;
    uint8_t* base1 = nullptr;
    {
        reset();
        ElasticArena arena;
        check(arena.open(2, kMax, err), "open");
        base0 = arena.array(0);
        base1 = arena.array(1);
        check(arena.map(kFirst, true, err), "initial map");
        fill(base0, kFirst, 0x5a);
        fill(base1, kFirst, 0x5a);

        // A failed unmap leaves array 1 mapped past the common prefix. A later zeroing map must preserve
        // array 1's existing bytes and zero only its own new range.
        g.fail_unmap_call = g.unmap_calls + 2;
        g.fail_unmap_mode = 1;
        check(!arena.unmap(0, err), "partial unmap reports failure");
        check(arena.mapped_bytes() == 0 && arena.total_mapped_bytes() == kFirst, "partial unmap leaves unequal arrays");
        g.fail_unmap_call = g.fail_unmap_mode = 0;
        check(arena.map(kFirst, true, err), "remap unequal arrays");
        bool preserved = true, zeroed = true;
        for (uint64_t i = 0; i < kFirst; ++i) {
            preserved = preserved && base1[i] == 0x5a;
            zeroed = zeroed && base0[i] == 0;
        }
        check(preserved && zeroed, "zeroing an unequal map preserves old bytes in the mapped array");
        arena.close();
        check(g.backing.empty(), "first arena released all mappings");
    }

    {
        reset();
        ElasticArena arena;
        check(arena.open(2, kMax, err), "open rollback case");
        base0 = arena.array(0);
        base1 = arena.array(1);
        check(arena.map(kFirst, true, err), "initial map rollback case");
        fill(base0, kFirst, 0x3c);
        fill(base1, kFirst, 0x3c);
        g.fail_map_call = g.map_calls + 2;   // array 0 maps the new extent, array 1 fails
        check(!arena.map(kSecond, true, err), "map failure is reported");
        check(arena.mapped_bytes() == kFirst && arena.total_mapped_bytes() == 2 * kFirst,
              "map rollback restores the previous extent");
        bool old_preserved = true;
        for (uint64_t i = 0; i < kFirst; ++i)
            old_preserved = old_preserved && base0[i] == 0x3c && base1[i] == 0x3c;
        check(old_preserved, "map rollback preserves old bytes");

        arena.close();
        check(g.backing.empty(), "rollback arena released all mappings");
        (void) base1;
    }

    {
        reset();
        ElasticArena arena;
        check(arena.open(2, kMax, err), "open rollback sync failure");
        check(arena.map(kFirst, true, err), "initial map sync failure");
        g.fail_map_call = g.map_calls + 2;
        g.fail_sync_call = g.sync_calls + 1; // the rollback sync fails
        check(!arena.map(kSecond, true, err), "map failure with failed rollback sync");
        check(err.find("rollback incomplete") != std::string::npos, "rollback sync failure is reported");
        check(arena.mapped_bytes() == kFirst && arena.total_mapped_bytes() == 2 * kFirst + kFirst,
              "failed rollback reports only the common backed prefix");
        fill(arena.array(0), kFirst, 0x6b);
        fill(arena.array(1), kFirst, 0x6b);
        fill(arena.array(0) + kFirst, kSecond - kFirst, 0x7f);   // left over from the failed map
        g.fail_map_call = g.fail_sync_call = 0;
        check(arena.map(kSecond, true, err), "retry after incomplete rollback");
        bool preserved = true, zeroed = true;
        for (uint64_t i = 0; i < kFirst; ++i)
            preserved = preserved && arena.array(0)[i] == 0x6b && arena.array(1)[i] == 0x6b;
        for (uint64_t i = kFirst; i < kSecond; ++i)
            zeroed = zeroed && arena.array(0)[i] == 0 && arena.array(1)[i] == 0;
        check(preserved && zeroed, "a retry zeroes the incomplete rollback extent and preserves old bytes");
        check(arena.mapped_bytes() == kSecond && arena.total_mapped_bytes() == 2 * kSecond,
              "retry restores both arrays");
        arena.close();
    }

    {
        reset();
        ElasticArena arena;
        check(arena.open(2, kMax, err), "open zero failure");
        check(arena.map(kFirst, true, err), "initial map zero failure");
        fill(arena.array(0), kFirst, 0x6b);
        fill(arena.array(1), kFirst, 0x6b);
        g.fail_memset_call = g.memset_calls + 1;
        check(!arena.map(kSecond, true, err), "zeroing failure is reported");
        check(err.find("zeroing new bytes failed") != std::string::npos, "zeroing failure names its cause");
        check(arena.mapped_bytes() == kFirst && arena.total_mapped_bytes() == 2 * kFirst,
              "zero failure rollback restores the previous extent");
        bool old_preserved = true;
        for (uint64_t i = 0; i < kFirst; ++i)
            old_preserved = old_preserved && arena.array(0)[i] == 0x6b && arena.array(1)[i] == 0x6b;
        check(old_preserved, "zero failure rollback preserves old bytes");
        arena.close();
    }

    {
        reset();
        ElasticArena arena;
        check(arena.open(2, kMax, err), "open unmap release failure");
        check(arena.map(kFirst, true, err), "initial map unmap release failure");
        g.fail_unmap_call = g.unmap_calls + 1;
        g.fail_unmap_mode = 2; // unmap succeeds, handle release fails
        check(!arena.unmap(0, err), "handle release failure is reported");
        check(err.find("handle release failed") != std::string::npos, "release failure names its cause");
        check(arena.mapped_bytes() == 0 && arena.total_mapped_bytes() == 0,
              "an unmapped extent is dropped even when its handle release fails");
        arena.close();
        check(g.backing.empty(), "release-failure arena released all mappings");
    }

    if (failures != 0) return 1;
    std::puts("elastic arena fault injection: map rollback, unequal zeroing and unmap release states passed");
    return 0;
}
