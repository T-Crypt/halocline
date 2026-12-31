// src/models/mistral5/kernels/mxfp4.cu - routed expert FFN on packed MXFP4 expert blobs.
#include "halo/models/mistral5/kernels.hpp"

#include "mxfp_scale.cuh"
#include "halo/kernels/narrow_bf16.cuh"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::native_bf16_from_f32;
using ::halo::kernels::e2m1x2_f32;
using ::halo::kernels::f32_from_bf16;

constexpr int kW1Bytes = 4096 * 384;
constexpr int kW1Scales = 4096 * 24;
constexpr int kW2Off = kW1Bytes + kW1Scales;
constexpr int kW2Bytes = 768 * 2048;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void w1_kernel(const uint8_t* const* __restrict__ blobs, const float* __restrict__ x, float* __restrict__ h, int n_exp,
                          int latent, int hidden) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int g = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (g >= n_exp * hidden) return;
    const int e = g / hidden, r = g % hidden;
    const uint8_t* blob = blobs[e];
    const uint8_t* codes = blob + (size_t) r * 384;
    const uint8_t* scales = blob + kW1Bytes + (size_t) r * 24;
    float acc = 0.f;
    for (int b = lane; b < 384; b += 32) {
        const uint8_t c = (uint8_t) __ldcs(reinterpret_cast<const char*>(codes + b));
        const float sc = group_scale((uint8_t) __ldcs(reinterpret_cast<const char*>(scales + (b >> 4))));
        float lo, hi;
        e2m1x2_f32(c, lo, hi);
        const float slo = sc * lo;
        const float shi = sc * hi;
        const float2 pair = reinterpret_cast<const float2*>(x)[b];
        acc = __fmaf_rn(slo, pair.x, acc);
        acc = __fmaf_rn(shi, pair.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        // clamped relu^2: 16*tanh(x/16), rounded to BF16, then relu squared and rounded to BF16.
        const float cl = 16.f * tanhf(acc / 16.f);
        const float cb = f32_from_bf16(native_bf16_from_f32(cl));
        const float r0 = cb > 0.f ? cb : 0.f;
        const float sq = r0 * r0;
        h[(size_t) e * hidden + r] = f32_from_bf16(native_bf16_from_f32(sq));
    }
}

__global__ void w2_kernel(const uint8_t* const* __restrict__ blobs, const float* __restrict__ h, const float* __restrict__ weights,
                          float* __restrict__ out, int n_exp) {
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x;
    extern __shared__ float partial[];
    for (int e = warp; e < n_exp; e += 10) {
        const uint8_t* blob = blobs[e];
        const uint8_t* codes = blob + kW2Off + (size_t) row * 2048;
        const uint8_t* scales = blob + kW2ScalesOff + (size_t) row * 128;
        const float* xe = h + (size_t) e * 4096;
        float acc = 0.f;
        #pragma unroll 8
        for (int b = lane; b < 2048; b += 32) {
            const uint8_t c = (uint8_t) __ldcs(reinterpret_cast<const char*>(codes + b));
            const float sc = group_scale((uint8_t) __ldcs(reinterpret_cast<const char*>(scales + (b >> 4))));
            float lo, hi;
            e2m1x2_f32(c, lo, hi);
            const float slo = sc * lo;
            const float shi = sc * hi;
            const float2 pair = reinterpret_cast<const float2*>(xe)[b];
            acc = __fmaf_rn(slo, pair.x, acc);
            acc = __fmaf_rn(shi, pair.y, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) partial[e] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int e = 0; e < n_exp; ++e) total = __fmaf_rn(weights[e], partial[e], total);
        out[row] = total;
    }
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

void mxfp4_expert_ffn(const uint8_t* const* blobs, int n_exp, const float* x, const float* weights, int latent, int hidden,
                      float* scratch_h, float* out, void* stream) {
    if (n_exp <= 0 || latent != 768 || hidden != 4096) {
        halo::log::error("halo mistral5", "mxfp4_expert_ffn: bad shape");
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const unsigned g1 = (unsigned) ((n_exp * hidden + warps - 1) / warps);
    w1_kernel<<<g1, threads, 0, (cudaStream_t) stream>>>(blobs, x, scratch_h, n_exp, latent, hidden);
    check("mxfp4 w1");
    w2_kernel<<<latent, 10 * 32, (size_t) n_exp * sizeof(float), (cudaStream_t) stream>>>(blobs, scratch_h, weights, out, n_exp);
    check("mxfp4 w2");
}

}  // namespace halo::models::mistral5::kernels
