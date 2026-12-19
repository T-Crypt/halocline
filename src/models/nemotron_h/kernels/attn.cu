// src/models/nemotron_h/kernels/attn.cu - NemotronH-MoE attention: the 6 NoPE GQA layers (32 query heads, 2 KV heads,
// head width 128) over an fp16 cache, causal.
#include "halo/models/nemotron_h/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace halo::models::nemotron_h::k {
namespace {

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, uint16_t* __restrict__ kc,
                                uint16_t* __restrict__ vc, int T, int64_t pos0, const int64_t* pos_dev) {
    const int64_t n = (int64_t) T * kAttnKv * kAttnDim;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = (int) (i / (kAttnKv * kAttnDim));
    const int rem = (int) (i % (kAttnKv * kAttnDim));
    const int64_t cell = (pos_dev ? *pos_dev : pos0) + t;
    const int64_t dst = cell * (kAttnKv * kAttnDim) + rem;
    kc[dst] = __half_as_ushort(__float2half_rn(k[i]));
    vc[dst] = __half_as_ushort(__float2half_rn(v[i]));
}

__global__ void nope_attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                 const uint16_t* __restrict__ vc, float* __restrict__ out, int T, int64_t pos0, const int64_t* pos_dev) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp >= T * kAttnHead) return;
    const int t = warp / kAttnHead;
    const int head = warp % kAttnHead;
    const int kv_head = head / (kAttnHead / kAttnKv);
    const float* qp = q + ((size_t) t * kAttnHead + head) * kAttnDim;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qp[lane + 32 * j];

    float m = -INFINITY, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t keys = (pos_dev ? *pos_dev : pos0) + t + 1;
    for (int64_t c = 0; c < keys; ++c) {
        const uint16_t* krow = kc + ((size_t) c * kAttnKv + kv_head) * kAttnDim;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qv[j], __half2float(__ushort_as_half(krow[lane + 32 * j])), dot);
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float s = dot * kAttnScale;
        float alpha, p;
        if (s > m) {
            alpha = expf(m - s);
            p = 1.0f;
            m = s;
        } else {
            alpha = 1.0f;
            p = expf(s - m);
        }
        l = l * alpha + p;
        const uint16_t* vrow = vc + ((size_t) c * kAttnKv + kv_head) * kAttnDim;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = fmaf(p, __half2float(__ushort_as_half(vrow[lane + 32 * j])), acc[j] * alpha);
        }
    }
    const float inv = 1.0f / l;
    float* op = out + ((size_t) t * kAttnHead + head) * kAttnDim;
#pragma unroll
    for (int j = 0; j < 4; ++j) op[lane + 32 * j] = acc[j] * inv;
}

}  // namespace

void kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int T, int64_t pos0, void* stream,
              const int64_t* pos_dev) {
    const int64_t n = (int64_t) T * kAttnKv * kAttnDim;
    if (n <= 0) return;
    kv_store_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(k, v, kc, vc, T, pos0, pos_dev);
}

void nope_attn(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int T, int64_t pos0, void* stream,
                const int64_t* pos_dev) {
    if (T <= 0) return;
    const int warps = T * kAttnHead;
    const int blocks = (warps + 3) / 4;   // 4 warps per block
    nope_attn_kernel<<<(unsigned) blocks, 128, 0, (cudaStream_t) stream>>>(q, kc, vc, out, T, pos0, pos_dev);
}

}  // namespace halo::models::nemotron_h::k
