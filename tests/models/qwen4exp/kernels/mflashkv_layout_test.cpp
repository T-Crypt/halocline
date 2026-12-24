#include "halo/models/qwen4exp/kernels/kv_stream.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace k = halo::kernels;

namespace {
bool inside(const void* p, uintptr_t base, uint64_t bytes) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(p);
    return at >= base && at < base + bytes;
}
}

int main() {
    const k::QsaShapes s = k::qsa_real_shapes();
    for (const int fmt : {k::kKvF16, k::kKvInt8, k::kKvQ4}) {
        std::vector<uint8_t> storage(2 * k::kKvNVMePageBytes, 0);
        k::KvHostPools p;
        const uint64_t bytes = k::kv_host_pools_single_block(storage.data(), fmt, s, p);
        if (bytes != k::kv_block_bytes(s, fmt) || !p.present()) {
            std::fprintf(stderr, "single-block layout mismatch for format %d: %llu vs %llu\n", fmt,
                         (unsigned long long) bytes, (unsigned long long) k::kv_block_bytes(s, fmt));
            return 1;
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(storage.data());
        bool ok = true;
        if (fmt == k::kKvQ4) ok = inside(p.k_q4, base, bytes) && inside(p.v_q4, base, bytes);
        else if (fmt == k::kKvInt8)
            ok = inside(p.k_q, base, bytes) && inside(p.v_q, base, bytes) && inside(p.k_scale, base, bytes) &&
                 inside(p.v_scale, base, bytes);
        else ok = inside(p.k_pool, base, bytes) && inside(p.v_pool, base, bytes);
        if (!ok) {
            std::fprintf(stderr, "single-block pointer outside its allocation for format %d\n", fmt);
            return 1;
        }
    }
    std::puts("mflashkv_layout_test: pass");
    return 0;
}
