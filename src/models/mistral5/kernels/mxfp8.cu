// src/models/mistral5/kernels/mxfp8.cu - MXFP8 block-32 trunk projection (E4M3 codes, UE8M0 scales).
#include "halo/models/mistral5/kernels.hpp"
#include "mxfp_scale.cuh"
#include "halo/log.hpp"

#include <cuda_fp8.h>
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

__global__ void mxfp8_proj_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                  const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int n_tok) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int row = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (row >= n_out) return;
    const int blocks = n_in >> 5;
    const uint8_t* c = codes + (size_t) row * (size_t) n_in;
    const uint8_t* s = scales + (size_t) row * (size_t) blocks;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const int k = b * 32 + lane;
        const float sc = group_scale(s[b]);
        const float scale_code = sc * e4m3_to_f32(c[k]);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < n_tok) acc[t] += scale_code * x[(size_t) t * n_in + k];
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < n_tok) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * n_out + row] = v;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(8 * 32)
mxfp8_proj_split_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                        const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int n_tok) {
    constexpr int R = 8, SPLIT = 8;
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int r0 = (int) blockIdx.x * R;
    if (r0 >= n_out) return;
    const int rows = min(R, n_out - r0);
    const int groups = n_in >> 5;
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.f;
    for (int b = warp; b < groups; b += SPLIT) {
        const int k = b * 32 + lane;
        float xv[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) xv[t] = t < n_tok ? x[(size_t) t * n_in + k] : 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const uint8_t sc = scales[(size_t) (r0 + r) * groups + b];
                const float s = group_scale(sc);
                const float w = s * e4m3_to_f32(codes[(size_t) (r0 + r) * n_in + k]);
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[r][t] += w * xv[t];
            }
        }
    }
    __shared__ float part[SPLIT][R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[r][t]);
            if (lane == 0) part[warp][r][t] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= rows) continue;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = 0.f;
#pragma unroll
                for (int w = 0; w < SPLIT; ++w) v += part[w][r][t];
                if (lane == 0) y[(size_t) t * n_out + r0 + r] = v;
            }
        }
    }
}

__global__ void mxfp8_proj_rows_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                       const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int n_tok) {
    extern __shared__ unsigned char smem[];
    uint8_t* scodes = smem;
    uint8_t* sscales = smem + n_in;
    const int row = (int) blockIdx.x;
    const int blocks = n_in >> 5;
    const uint8_t* c = codes + (size_t) row * (size_t) n_in;
    const uint8_t* s = scales + (size_t) row * (size_t) blocks;
    for (int i = (int) threadIdx.x; i < n_in; i += (int) blockDim.x) scodes[i] = c[i];
    for (int i = (int) threadIdx.x; i < blocks; i += (int) blockDim.x) sscales[i] = s[i];
    __syncthreads();
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int t = t0 + warp;
        if (t >= n_tok) continue;
        const float* xt = x + (size_t) t * (size_t) n_in;
        float acc = 0.f;
        for (int b = 0; b < blocks; ++b) {
            const int k = b * 32 + lane;
            const float sc = group_scale(sscales[b]);
            const float scale_code = sc * e4m3_to_f32(scodes[k]);
            acc += scale_code * xt[k];
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(size_t) t * (size_t) n_out + row] = acc;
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
    out[k] = ::halo::kernels::bf16_from_f32(v);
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

void mxfp8_proj(const uint8_t* codes, const uint8_t* scales, const float* x, float* y, int n_in, int n_out, int n_tok,
                void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 31) != 0 || n_tok < 1 || n_tok > 4096) {
        halo::log::error("halo mistral5", "mxfp8_proj: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    if (n_tok > 8) {
        const size_t shmem = (size_t) n_in + (size_t) (n_in >> 5);
        mxfp8_proj_rows_kernel<<<(unsigned) n_out, threads, shmem, (cudaStream_t) stream>>>(codes, scales, x, y, n_in, n_out,
                                                                                         n_tok);
        check("mxfp8_proj_rows");
        return;
    }
    if (n_tok <= 4 && n_out >= 128) {
        const dim3 grid((unsigned) ((n_out + 7) / 8));
        const dim3 block(8 * 32);
        const cudaStream_t st = (cudaStream_t) stream;
        if (n_tok == 1)
            mxfp8_proj_split_kernel<1><<<grid, block, 0, st>>>(codes, scales, x, y, n_in, n_out, 1);
        else if (n_tok == 2)
            mxfp8_proj_split_kernel<2><<<grid, block, 0, st>>>(codes, scales, x, y, n_in, n_out, 2);
        else
            mxfp8_proj_split_kernel<4><<<grid, block, 0, st>>>(codes, scales, x, y, n_in, n_out, n_tok);
        check("mxfp8_proj_split");
        return;
    }
    const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
    mxfp8_proj_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(codes, scales, x, y, n_in, n_out, n_tok);
    check("mxfp8_proj");
}

}  // namespace halo::models::mistral5::kernels
