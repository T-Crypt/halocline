// src/models/mistral5/kernels/mxfp8.cu - MXFP8 block-32 trunk projection (E4M3 codes, UE8M0 scales).
#include "halo/models/mistral5/kernels.hpp"
#include "mxfp_scale.cuh"
#include "halo/log.hpp"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t code) {
    const __half h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    return __half2float(h);
}

__device__ __forceinline__ float4 e4m3x4_to_f32(uint32_t w) {
    unsigned lo, hi;
    const unsigned short a = (unsigned short) w, b = (unsigned short) (w >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(a));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(b));
    const __half2 h0 = *reinterpret_cast<const __half2*>(&lo);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&hi);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <int NT, bool Aligned, int OR>
__global__ void mxfp8_proj_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                  const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int row = ((int) blockIdx.x * (int) (blockDim.x >> 5) + warp) * OR;
    if (row + OR > n_out) return;
    const int blocks = n_in >> 5;
    const uint8_t* c[OR];
    const uint8_t* s[OR];
#pragma unroll
    for (int o = 0; o < OR; ++o) {
        c[o] = codes + (size_t) (row + o) * (size_t) n_in;
        s[o] = scales + (size_t) (row + o) * (size_t) blocks;
    }
    float acc[OR][NT];
#pragma unroll
    for (int o = 0; o < OR; ++o)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[o][t] = 0.f;
    for (int k0 = lane * 4; k0 < n_in; k0 += 128) {
        if (Aligned || k0 + 3 < n_in) {
            float4 w[OR];
#pragma unroll
            for (int o = 0; o < OR; ++o) {
                const uint32_t cw = __ldcs(reinterpret_cast<const uint32_t*>(c[o] + k0));
                const float sc = group_scale(s[o][k0 >> 5]);
                w[o] = e4m3x4_to_f32(cw);
                w[o].x *= sc; w[o].y *= sc; w[o].z *= sc; w[o].w *= sc;
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + k0);
#pragma unroll
                for (int o = 0; o < OR; ++o) {
                    float a = acc[o][t];
                    a = __fmaf_rn(w[o].x, xv.x, a); a = __fmaf_rn(w[o].y, xv.y, a);
                    a = __fmaf_rn(w[o].z, xv.z, a); a = __fmaf_rn(w[o].w, xv.w, a);
                    acc[o][t] = a;
                }
            }
        } else {
            for (int q = 0; q < 4 && k0 + q < n_in; ++q) {
                float w[OR];
#pragma unroll
                for (int o = 0; o < OR; ++o) {
                    const float sc = group_scale(s[o][(k0 + q) >> 5]);
                    w[o] = sc * e4m3_to_f32(c[o][k0 + q]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float xv = x[(size_t) t * n_in + k0 + q];
#pragma unroll
                    for (int o = 0; o < OR; ++o) acc[o][t] = __fmaf_rn(w[o], xv, acc[o][t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            const float v = warp_sum(acc[o][t]);
            if (lane == 0) y[(size_t) t * n_out + row + o] = v;
        }
    }
}

__global__ void mxfp8_proj_rows_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                       const int32_t* __restrict__ map, const float* __restrict__ x,
                                       float* __restrict__ y, int n_in, int n_out, int n_tok) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t* scodes = smem;
    uint8_t* sscales = smem + n_in;
    const int out_row = (int) blockIdx.x;
    const int row = map != nullptr ? map[out_row] : out_row;
    if (row < 0) return;
    const int blocks = n_in >> 5;
    const uint8_t* c = codes + (size_t) row * (size_t) n_in;
    const uint8_t* s = scales + (size_t) row * (size_t) blocks;
    const int n_words = n_in >> 2;
    for (int i = (int) threadIdx.x; i < n_words; i += (int) blockDim.x)
        reinterpret_cast<uint32_t*>(scodes)[i] = __ldcs(reinterpret_cast<const uint32_t*>(c) + i);
    for (int i = (int) threadIdx.x; i < blocks; i += (int) blockDim.x) sscales[i] = s[i];
    __syncthreads();
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int t = t0 + warp;
        if (t >= n_tok) continue;
        const float* xt = x + (size_t) t * (size_t) n_in;
        float acc = 0.f;
        for (int k0 = lane * 4; k0 < n_in; k0 += 128) {
            if (k0 + 3 < n_in) {
                const uint32_t cw = *reinterpret_cast<const uint32_t*>(scodes + k0);
                const float sc = group_scale(sscales[k0 >> 5]);
                float4 w = e4m3x4_to_f32(cw);
                w.x *= sc; w.y *= sc; w.z *= sc; w.w *= sc;
                const float4 xv = *reinterpret_cast<const float4*>(xt + k0);
                acc = __fmaf_rn(w.x, xv.x, acc); acc = __fmaf_rn(w.y, xv.y, acc);
                acc = __fmaf_rn(w.z, xv.z, acc); acc = __fmaf_rn(w.w, xv.w, acc);
            } else {
                for (int q = 0; q < 4 && k0 + q < n_in; ++q) {
                    const float sc = group_scale(sscales[(k0 + q) >> 5]);
                    const float w = sc * e4m3_to_f32(scodes[k0 + q]);
                    acc = __fmaf_rn(w, xt[k0 + q], acc);
                }
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(size_t) t * (size_t) n_out + out_row] = acc;
    }
}

__global__ void mxfp8_to_bf16_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                     uint16_t* __restrict__ out, int n_in, int n_out) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp_id = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int blocks_per_row = n_in >> 5;
    const int total = n_out * blocks_per_row;
    if (warp_id >= total) return;
    const int row = warp_id / blocks_per_row;
    const int blk = warp_id - row * blocks_per_row;
    float scale = 0.0f;
    if (lane == 0) scale = group_scale(scales[warp_id]);
    scale = __shfl_sync(0xFFFFFFFFu, scale, 0);
    const size_t k = (size_t) row * (size_t) n_in + (size_t) blk * 32 + (size_t) lane;
    const float v = scale * e4m3_to_f32(codes[k]);
    out[k] = ::halo::kernels::native_bf16_from_f32(v);
}

__device__ __forceinline__ uint8_t e4m3_from_f32(float scaled) {
    const unsigned bits = __float_as_uint(scaled);
    const uint8_t sign = (uint8_t) (((bits >> 31) & 1u) << 7);
    const float a = fabsf(scaled);
    uint8_t pos;
    if (a < 1.0f / 64.0f) {
        const int r = __float2int_rn(a * 512.0f);
        pos = (uint8_t) min(r, 8);
    } else {
        int e = 0;
        const float m = frexpf(a, &e);
        int r = __float2int_rn(m * 16.0f);
        const bool carry = r == 16;
        if (carry) r = 8;
        int ef = e + 6 + (carry ? 1 : 0);
        if (ef > 15) ef = 15;
        const int frac = ef >= 15 ? min(r - 8, 6) : r - 8;
        if (r - 8 > 7) ef = 15;
        pos = (uint8_t) ((ef << 3) | frac);
    }
    return (uint8_t) (sign | pos);
}

__global__ void mxfp8_quantize_bf16_kernel(const uint16_t* __restrict__ weight_bf16,
                                           const uint32_t* __restrict__ qscale_f32,
                                           uint8_t* __restrict__ codes,
                                           uint8_t* __restrict__ scales,
                                           int n_in, int n_out) {
    const int block = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int lane = (int) (threadIdx.x & 31);
    const int blocks = n_in >> 5;
    const int total_blocks = n_out * blocks;
    if (block >= total_blocks) return;
    const int row = block / blocks;
    const int bi = block - row * blocks;
    const size_t at = (size_t) row * (size_t) n_in + (size_t) bi * 32u + (size_t) lane;
    const uint32_t q = qscale_f32[block];
    if (lane == 0) scales[block] = (uint8_t) ((q >> 23) & 0xffu);
    const float scale = __uint_as_float(q);
    const float w = __uint_as_float((uint32_t) weight_bf16[at] << 16);
    codes[at] = e4m3_from_f32(fmaxf(-448.0f, fminf(448.0f, w / scale)));
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

void mxfp8_to_bf16(const uint8_t* codes, const uint8_t* scales, uint16_t* out, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0) {
        halo::log::error("halo mistral5", "mxfp8_to_bf16: bad shape %d x %d", n_out, n_in);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const int64_t total = (int64_t) n_out * (n_in >> 5);
    const unsigned grid = (unsigned) ((total + warps - 1) / warps);
    mxfp8_to_bf16_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(codes, scales, out, n_in, n_out);
    check("mxfp8_to_bf16");
}

void mxfp8_quantize_bf16(const uint16_t* weight_bf16, const uint32_t* qscale_f32, uint8_t* codes,
                         uint8_t* scales, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 31) != 0) {
        halo::log::error("halo mistral5", "mxfp8_quantize_bf16: bad shape %d x %d", n_out, n_in);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const int64_t total = (int64_t) n_out * (n_in >> 5);
    const unsigned grid = (unsigned) ((total + warps - 1) / warps);
    mxfp8_quantize_bf16_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(weight_bf16, qscale_f32, codes, scales,
                                                                            n_in, n_out);
    check("mxfp8_quantize_bf16");
}

void mxfp8_proj(const uint8_t* codes, const uint8_t* scales, const float* x, float* y, int n_in, int n_out, int n_tok,
                void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 31) != 0 || n_tok < 1 || n_tok > 4096) {
        halo::log::error("halo mistral5", "mxfp8_proj: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    if (n_tok > 8) {
        const size_t shmem = (size_t) n_in + (size_t) (n_in >> 5);
        mxfp8_proj_rows_kernel<<<(unsigned) n_out, threads, shmem, (cudaStream_t) stream>>>(codes, scales, nullptr, x, y,
                                                                                         n_in, n_out, n_tok);
        check("mxfp8_proj_rows");
        return;
    }
    const bool pair = (n_out & 1) == 0;
    const unsigned pair_grid = (unsigned) ((n_out + warps * 2 - 1) / (warps * 2));
    const unsigned single_grid = (unsigned) ((n_out + warps - 1) / warps);
#define MXFP8_CASE(N, OR, G)                                                                                \
    case N:                                                                                                 \
        if ((n_in & 127) == 0)                                                                              \
            mxfp8_proj_kernel<N, true, OR><<<G, threads, 0, (cudaStream_t) stream>>>(                       \
                codes, scales, x, y, n_in, n_out);                                                          \
        else                                                                                                \
            mxfp8_proj_kernel<N, false, OR><<<G, threads, 0, (cudaStream_t) stream>>>(                      \
                codes, scales, x, y, n_in, n_out);                                                          \
        break
    if (pair) {
        switch (n_tok) {
            MXFP8_CASE(1, 2, pair_grid); MXFP8_CASE(2, 2, pair_grid);
            MXFP8_CASE(3, 2, pair_grid); MXFP8_CASE(4, 2, pair_grid);
            MXFP8_CASE(5, 2, pair_grid); MXFP8_CASE(6, 2, pair_grid);
            MXFP8_CASE(7, 2, pair_grid); MXFP8_CASE(8, 2, pair_grid);
            default: break;
        }
    } else {
        switch (n_tok) {
            MXFP8_CASE(1, 1, single_grid); MXFP8_CASE(2, 1, single_grid);
            MXFP8_CASE(3, 1, single_grid); MXFP8_CASE(4, 1, single_grid);
            MXFP8_CASE(5, 1, single_grid); MXFP8_CASE(6, 1, single_grid);
            MXFP8_CASE(7, 1, single_grid); MXFP8_CASE(8, 1, single_grid);
            default: break;
        }
    }
#undef MXFP8_CASE
    check("mxfp8_proj");
}

void mxfp8_proj_map_rows(const uint8_t* codes, const uint8_t* scales, const int32_t* map, const float* x, float* y,
                         int n_in, int n_out, int n_tok, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 31) != 0 || n_tok < 1 || map == nullptr) {
        halo::log::error("halo mistral5", "mxfp8_proj_map_rows: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const size_t shmem = (size_t) n_in + (size_t) (n_in >> 5);
    mxfp8_proj_rows_kernel<<<(unsigned) n_out, threads, shmem, (cudaStream_t) stream>>>(codes, scales, map, x, y, n_in,
                                                                                      n_out, n_tok);
    check("mxfp8_proj_map_rows");
}

}  // namespace halo::models::mistral5::kernels
