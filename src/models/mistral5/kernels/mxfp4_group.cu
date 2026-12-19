// src/models/mistral5/kernels/mxfp4_group.cu - grouped MXFP4 routed experts for prefill and verify blocks.
//
// One unique expert blob is used by every (row, selection) that chose it: w1 computes that selection's latent
// activation rows, w2 computes its unweighted latent contribution, and one combine kernel adds the top-k
// contributions in the original selection order (fused multiply-add, as the old w2 kernel did).  The arithmetic of
// w1 and w2 is the same per warp as mxfp4.cu's single-row kernels, so a row's result is bit-identical.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/narrow_bf16.cuh"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::bf16_from_f32;
using ::halo::kernels::e2m1x2_f32;
using ::halo::kernels::f32_from_bf16;

constexpr int kW1Bytes = 4096 * 384;
constexpr int kW2Off = kW1Bytes + 4096 * 24;
constexpr int kW2Bytes = 768 * 2048;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

__device__ __forceinline__ float group_scale(uint8_t b) { return ldexpf(1.0f, (int) b - 127); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

__global__ void w1_group_kernel(const uint64_t* __restrict__ blob_ptrs, const int32_t* __restrict__ rows, int start,
                                int count, const float* __restrict__ x_rows, float* __restrict__ h_group, int latent,
                                int hidden) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int g = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (g >= count * hidden) return;
    const int local = g / hidden, r = g % hidden;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(blob_ptrs[start + local]);
    const int32_t row = rows[start + local];
    const float* x = x_rows + (size_t) row * (size_t) latent;
    const uint8_t* codes = blob + (size_t) r * 384;
    const uint8_t* scales = blob + kW1Bytes + (size_t) r * 24;
    float acc = 0.f;
    for (int b = lane; b < 384; b += 32) {
        const uint8_t c = codes[b];
        const float sc = group_scale(scales[b >> 4]);
        float lo, hi;
        e2m1x2_f32(c, lo, hi);
        acc += sc * (lo * x[2 * b] + hi * x[2 * b + 1]);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float cl = 16.f * tanhf(acc / 16.f);
        const float cb = f32_from_bf16(bf16_from_f32(cl));
        const float r0 = cb > 0.f ? cb : 0.f;
        const float sq = r0 * r0;
        h_group[(size_t) local * (size_t) hidden + (size_t) r] = f32_from_bf16(bf16_from_f32(sq));
    }
}

__global__ void w2_group_kernel(const uint64_t* __restrict__ blob_ptrs, const int32_t* __restrict__ entries, int start,
                                int count, const float* __restrict__ h_group, float* __restrict__ partials, int latent,
                                int hidden) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int g = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (g >= count * latent) return;
    const int local = g / latent, row = g % latent;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(blob_ptrs[start + local]);
    const int32_t entry = entries[start + local];
    const uint8_t* codes = blob + kW2Off + (size_t) row * 2048;
    const uint8_t* scales = blob + kW2ScalesOff + (size_t) row * 128;
    const float* xe = h_group + (size_t) local * (size_t) hidden;
    float acc = 0.f;
    for (int b = lane; b < 2048; b += 32) {
        const uint8_t c = codes[b];
        const float sc = group_scale(scales[b >> 4]);
        float lo, hi;
        e2m1x2_f32(c, lo, hi);
        acc += sc * (lo * xe[2 * b] + hi * xe[2 * b + 1]);
    }
    acc = warp_sum(acc);
    if (lane == 0) partials[(size_t) entry * (size_t) latent + (size_t) row] = acc;
}

__global__ void combine_kernel(const float* __restrict__ weights, const float* __restrict__ partials, int rows, int topk,
                               int latent, float* __restrict__ out) {
    const size_t total = (size_t) rows * (size_t) latent;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) latent), c = (int) (i % (size_t) latent);
        float total_acc = 0.f;
        for (int s = 0; s < topk; ++s) {
            const size_t e = (size_t) r * (size_t) topk + (size_t) s;
            total_acc = __fmaf_rn(weights[e], partials[e * (size_t) latent + (size_t) c], total_acc);
        }
        out[i] = total_acc;
    }
}

}  // namespace

void mxfp4_expert_w1_group(const uint64_t* blob_ptrs, const int32_t* rows, int start, int count, const float* x_rows,
                           float* h_group, int latent, int hidden, void* stream) {
    if (count <= 0 || latent != 768 || hidden != 4096) return;
    const int warps = 8;
    const unsigned grid = (unsigned) ((count * hidden + warps - 1) / warps);
    w1_group_kernel<<<grid, warps * 32, 0, (cudaStream_t) stream>>>(blob_ptrs, rows, start, count, x_rows, h_group, latent,
                                                                   hidden);
    check("mxfp4 w1 group");
}

void mxfp4_expert_w2_group(const uint64_t* blob_ptrs, const int32_t* entries, int start, int count, const float* h_group,
                           float* partials, int latent, int hidden, void* stream) {
    if (count <= 0 || latent != 768 || hidden != 4096) return;
    const int warps = 8;
    const unsigned grid = (unsigned) ((count * latent + warps - 1) / warps);
    w2_group_kernel<<<grid, warps * 32, 0, (cudaStream_t) stream>>>(blob_ptrs, entries, start, count, h_group, partials, latent,
                                                                    hidden);
    check("mxfp4 w2 group");
}

void mxfp4_expert_combine(const float* weights, const float* partials, int rows, int topk, int latent, float* out,
                          void* stream) {
    if (rows <= 0 || topk <= 0 || latent <= 0) return;
    const size_t total = (size_t) rows * (size_t) latent;
    const unsigned blocks = (unsigned) std::min<size_t>(65535, (total + 255) / 256);
    combine_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(weights, partials, rows, topk, latent, out);
    check("mxfp4 combine");
}

}  // namespace halo::models::mistral5::kernels
