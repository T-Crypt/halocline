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


__global__ void nope_attn_decode_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, float* __restrict__ out, int T, int64_t pos0,
                                        const int64_t* pos_dev) {
    const int head = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kv_head = head / (kAttnHead / kAttnKv);
    const float* qp = q + ((size_t) t * kAttnHead + head) * kAttnDim;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qp[lane + 32 * j];
    const int64_t keys = (pos_dev ? *pos_dev : pos0) + t + 1;
    float m = -INFINITY, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t c = warp; c < keys; c += 8) {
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
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(p, __half2float(__ushort_as_half(vrow[lane + 32 * j])), acc[j] * alpha);
    }
    __shared__ float sm[8], sl[8], sac[8 * 128];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int j = 0; j < 4; ++j) sac[warp * 128 + lane + 32 * j] = acc[j];
    __syncthreads();
    if (threadIdx.x < kAttnDim) {
        const int d = threadIdx.x;
        float gm = -INFINITY;
        for (int w = 0; w < 8; ++w) if (sl[w] > 0.0f && sm[w] > gm) gm = sm[w];
        float gl = 0.0f, ga = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (sl[w] > 0.0f) {
                const float e = expf(sm[w] - gm);
                gl += sl[w] * e;
                ga += sac[w * 128 + d] * e;
            }
        out[((size_t) t * kAttnHead + head) * kAttnDim + d] = ga / gl;
    }
}


// T=1 decode: the 16 query heads of a KV head in one 512-thread block (one warp a head); the keys are split over
// kAttnDecodeSplits blocks (grid.y), so one block reads each K/V row once for all 16 heads. Partial softmaxes go to
// `part` [head][split][m, l, 128 acc] and `nope_attn_merge_kernel` combines them.
__global__ void __launch_bounds__(512) nope_attn_split_kernel(const float* __restrict__ q,
                                                              const uint16_t* __restrict__ kc,
                                                              const uint16_t* __restrict__ vc,
                                                              float* __restrict__ part, int64_t pos0,
                                                              const int64_t* pos_dev) {
    const int kv = blockIdx.x, split = blockIdx.y;
    const int S = gridDim.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kv * (kAttnHead / kAttnKv) + warp;
    const float* qp = q + (size_t) head * kAttnDim;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qp[lane + 32 * j];
    __shared__ uint16_t sk[kAttnDim], sv[kAttnDim];
    const int64_t keys = (pos_dev ? *pos_dev : pos0) + 1;
    float m = -INFINITY, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t c = split; c < keys; c += S) {
        const size_t base = ((size_t) c * kAttnKv + kv) * kAttnDim;
        if (threadIdx.x < kAttnDim) sk[threadIdx.x] = kc[base + threadIdx.x];
        else if (threadIdx.x < 2 * kAttnDim) sv[threadIdx.x - kAttnDim] = vc[base + (threadIdx.x - kAttnDim)];
        __syncthreads();
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qv[j], __half2float(__ushort_as_half(sk[lane + 32 * j])), dot);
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] = fmaf(p, __half2float(__ushort_as_half(sv[lane + 32 * j])), acc[j] * alpha);
        __syncthreads();
    }
    float* dst = part + ((size_t) head * S + split) * kAttnSplitStride;
    if (lane == 0) {
        dst[0] = m;
        dst[1] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[2 + lane + 32 * j] = acc[j];
}

__global__ void nope_attn_merge_kernel(const float* __restrict__ part, int S, float* __restrict__ out) {
    const int head = blockIdx.x;
    if (threadIdx.x >= kAttnDim) return;
    const int d = threadIdx.x;
    float gm = -INFINITY;
    for (int s = 0; s < S; ++s) {
        const float* ps = part + ((size_t) head * S + s) * kAttnSplitStride;
        if (ps[1] > 0.0f && ps[0] > gm) gm = ps[0];
    }
    float gl = 0.0f, ga = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float* ps = part + ((size_t) head * S + s) * kAttnSplitStride;
        if (ps[1] > 0.0f) {
            const float e = expf(ps[0] - gm);
            gl += ps[1] * e;
            ga += ps[2 + d] * e;
        }
    }
    out[(size_t) head * kAttnDim + d] = ga / gl;
}

}  // namespace

void kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int T, int64_t pos0, void* stream,
              const int64_t* pos_dev) {
    const int64_t n = (int64_t) T * kAttnKv * kAttnDim;
    if (n <= 0) return;
    kv_store_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(k, v, kc, vc, T, pos0, pos_dev);
}

void nope_attn(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int T, int64_t pos0, void* stream,
                const int64_t* pos_dev, float* scratch) {
    if (T <= 0) return;
    if (T == 1 && scratch != nullptr) {
        const dim3 grid((unsigned) kAttnKv, (unsigned) kAttnDecodeSplits);
        nope_attn_split_kernel<<<grid, 512, 0, (cudaStream_t) stream>>>(q, kc, vc, scratch, pos0, pos_dev);
        nope_attn_merge_kernel<<<kAttnHead, kAttnDim, 0, (cudaStream_t) stream>>>(scratch, kAttnDecodeSplits, out);
        return;
    }
    if (T <= 8) {
        const dim3 grid((unsigned) kAttnHead, (unsigned) T);
        nope_attn_decode_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, kc, vc, out, T, pos0, pos_dev);
        return;
    }
    const int warps = T * kAttnHead;
    const int blocks = (warps + 3) / 4;   // 4 warps per block
    nope_attn_kernel<<<(unsigned) blocks, 128, 0, (cudaStream_t) stream>>>(q, kc, vc, out, T, pos0, pos_dev);
}

}  // namespace halo::models::nemotron_h::k
