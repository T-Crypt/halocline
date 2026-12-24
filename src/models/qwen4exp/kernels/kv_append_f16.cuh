#pragma once
#include "halo/kernels/f16_bits.hpp"
#include "halo/kernels/q8_1_finite.hpp"
#include "halo/models/qwen4exp/kernels/kv_stream.hpp"

namespace halo::kernels {

// A streamed cell always has a host copy. Only resident pages have a device row.
__device__ __forceinline__ void append_f16_cell(uint16_t* k_pool, uint16_t* v_pool, const KvHostPools& host,
                                                const int32_t* table, long long pos, int h, int d, int kv_heads,
                                                int head_dim, int page_size, float key, float value,
                                                bool single_block = false) {
    const long long block = pos / page_size;
    const long long page = table[block];
    const long long stride = (long long) kv_heads * page_size * head_dim;
    const long long offset = (h * page_size + pos % page_size) * head_dim + d;
    // held to the finite half range, as the INT8 appends hold their values: past fp16's max it would store inf
    const uint16_t k = f16_from_f32(q8_1_finite(key)), v = f16_from_f32(q8_1_finite(value));
    if (page >= 0) {
        k_pool[page * stride + offset] = k;
        v_pool[page * stride + offset] = v;
    }
    if (host.k_pool != nullptr) {
        const long long host_block = single_block ? 0 : block;
        host.k_pool[host_block * stride + offset] = k;
        host.v_pool[host_block * stride + offset] = v;
    }
}

}  // namespace halo::kernels
