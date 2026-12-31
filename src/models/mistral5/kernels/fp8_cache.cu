// src/models/mistral5/kernels/fp8_cache.cu - reference FP8 sparse KV and indexer cache kernels (--kv fp8).
#include "halo/models/mistral5/kernels.hpp"
#include "models/mistral5/kernels/score.cuh"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::native_bf16_from_f32;
using ::halo::kernels::f32_from_bf16;

constexpr int kKvDim = 256;
constexpr int kKvGroup = 128;
constexpr int kKvRowBytes = 528;
constexpr int kIdxDim = 128;
constexpr int kIdxRowBytes = 132;
constexpr int kFp8QueryTile = 8;
constexpr float kFp8Max = 448.0f;

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float bf_round(float x) { return f32_from_bf16(native_bf16_from_f32(x)); }

// Per-row valid selection count. k_dev == nullptr keeps the host k_base + row convention;
// otherwise the device word is the last causal position, so row r has min(*k_dev + 1 + r, 2048) entries.
__device__ __forceinline__ int sparse_attn_width(int k_base, int row, const int32_t* k_dev) {
    if (k_dev == nullptr) return min(k_base + row, 2048);
    const int64_t end = (int64_t) *k_dev + 1 + (int64_t) row;
    return end <= 0 ? 0 : end >= 2048 ? 2048 : (int) end;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t c) {
    const __half h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    return __half2float(h);
}

__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint16_t x) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
    return out;
}

// Sequential FP32 FMA order matches the scalar d = 0..kKvGroup-1 loops; 16-byte row loads
// remove the divergent per-byte LDG wavefronts while keeping every accumulator bit-identical.
__device__ __forceinline__ void fp8_kv_dot_vec(const uint8_t* __restrict__ row, const float* __restrict__ sq,
                                              float& out0, float& out1) {
    const uint4* r4 = reinterpret_cast<const uint4*>(row);
    float d0 = 0.0f;
#pragma unroll 2
    for (int c = 0; c < 8; ++c) {
        const uint4 v = r4[c];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int base = c * 16 + w * 4;
            const float4 q = *reinterpret_cast<const float4*>(sq + base);
            const uint32_t h01 = e4m3x2_f16x2((uint16_t) (words[w] & 0xFFFFu));
            const uint32_t h23 = e4m3x2_f16x2((uint16_t) (words[w] >> 16));
            const __half2 a = *reinterpret_cast<const __half2*>(&h01);
            const __half2 b = *reinterpret_cast<const __half2*>(&h23);
            d0 = __fmaf_rn(q.x, __low2float(a), d0);
            d0 = __fmaf_rn(q.y, __high2float(a), d0);
            d0 = __fmaf_rn(q.z, __low2float(b), d0);
            d0 = __fmaf_rn(q.w, __high2float(b), d0);
        }
    }
    float d1 = 0.0f;
#pragma unroll 2
    for (int c = 0; c < 8; ++c) {
        const uint4 v = r4[8 + c];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int base = c * 16 + w * 4;
            const float4 q = *reinterpret_cast<const float4*>(sq + kKvGroup + base);
            const uint32_t h01 = e4m3x2_f16x2((uint16_t) (words[w] & 0xFFFFu));
            const uint32_t h23 = e4m3x2_f16x2((uint16_t) (words[w] >> 16));
            const __half2 a = *reinterpret_cast<const __half2*>(&h01);
            const __half2 b = *reinterpret_cast<const __half2*>(&h23);
            d1 = __fmaf_rn(q.x, __low2float(a), d1);
            d1 = __fmaf_rn(q.y, __high2float(a), d1);
            d1 = __fmaf_rn(q.z, __low2float(b), d1);
            d1 = __fmaf_rn(q.w, __high2float(b), d1);
        }
    }
    out0 = d0;
    out1 = d1;
}

__device__ __forceinline__ void fp8_kv_dot_scalar(const uint8_t* __restrict__ row, const float* __restrict__ sq,
                                                  float& out0, float& out1) {
    float d0 = 0.0f, d1 = 0.0f;
    for (int d = 0; d < kKvGroup; ++d) {
        d0 = __fmaf_rn(sq[d], e4m3_to_f32(row[d]), d0);
        d1 = __fmaf_rn(sq[kKvGroup + d], e4m3_to_f32(row[kKvGroup + d]), d1);
    }
    out0 = d0;
    out1 = d1;
}

__device__ __forceinline__ void fp8_kv_dot(const uint8_t* __restrict__ row, const float* __restrict__ sq,
                                           bool aligned, float& d0, float& d1) {
    if (aligned)
        fp8_kv_dot_vec(row, sq, d0, d1);
    else
        fp8_kv_dot_scalar(row, sq, d0, d1);
}

template <int G>
__device__ __forceinline__ void fp8_kv_dot_vec_heads(const uint8_t* __restrict__ row,
                                                     const float* __restrict__ sq, float (&d0)[G],
                                                     float (&d1)[G]) {
    const uint4* r4 = reinterpret_cast<const uint4*>(row);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        d0[g] = 0.0f;
        d1[g] = 0.0f;
    }
#pragma unroll 2
    for (int c = 0; c < 8; ++c) {
        const uint4 v = r4[c];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int base = c * 16 + w * 4;
            const uint32_t h01 = e4m3x2_f16x2((uint16_t) (words[w] & 0xFFFFu));
            const uint32_t h23 = e4m3x2_f16x2((uint16_t) (words[w] >> 16));
            const __half2 a = *reinterpret_cast<const __half2*>(&h01);
            const __half2 b = *reinterpret_cast<const __half2*>(&h23);
            const float f0 = __low2float(a), f1 = __high2float(a);
            const float f2 = __low2float(b), f3 = __high2float(b);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4 q = *reinterpret_cast<const float4*>(sq + g * kKvDim + base);
                d0[g] = __fmaf_rn(q.x, f0, d0[g]);
                d0[g] = __fmaf_rn(q.y, f1, d0[g]);
                d0[g] = __fmaf_rn(q.z, f2, d0[g]);
                d0[g] = __fmaf_rn(q.w, f3, d0[g]);
            }
        }
    }
#pragma unroll 2
    for (int c = 0; c < 8; ++c) {
        const uint4 v = r4[8 + c];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int base = c * 16 + w * 4;
            const uint32_t h01 = e4m3x2_f16x2((uint16_t) (words[w] & 0xFFFFu));
            const uint32_t h23 = e4m3x2_f16x2((uint16_t) (words[w] >> 16));
            const __half2 a = *reinterpret_cast<const __half2*>(&h01);
            const __half2 b = *reinterpret_cast<const __half2*>(&h23);
            const float f0 = __low2float(a), f1 = __high2float(a);
            const float f2 = __low2float(b), f3 = __high2float(b);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4 q = *reinterpret_cast<const float4*>(sq + g * kKvDim + kKvGroup + base);
                d1[g] = __fmaf_rn(q.x, f0, d1[g]);
                d1[g] = __fmaf_rn(q.y, f1, d1[g]);
                d1[g] = __fmaf_rn(q.z, f2, d1[g]);
                d1[g] = __fmaf_rn(q.w, f3, d1[g]);
            }
        }
    }
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    x = fminf(fmaxf(x, -kFp8Max), kFp8Max);
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

struct Scale {
    float scale;
    float quant;
};

__device__ __forceinline__ Scale scale_from_amax(float amax, float floor) {
    const float a = fmaxf(amax, floor);
    const float raw = a / kFp8Max;
    const uint32_t bits = __float_as_uint(raw);
    const float scale = __uint_as_float((bits + 0x007FFFFFu) & 0x7F800000u);
    return {scale, scale == 0.0f ? 0.0f : 1.0f / scale};
}

// One block of 256 threads writes one 528-byte row for token `pos`, and its recent-window ring copy when present.
__device__ __forceinline__ void store_kv_fp8_row(uint8_t* __restrict__ row, uint8_t* __restrict__ ring_row,
                                                  const float* __restrict__ k, const float* __restrict__ v,
                                                  float scale_floor) {
    const int tid = (int) threadIdx.x;   // 0..255
    const float kx = bf_round(k[tid]);
    const float vx = bf_round(v[tid]);
    __shared__ float red_k[8], red_v[8];
    __shared__ float s_quant[4];
    float mk = warp_max(fabsf(kx));
    float mv = warp_max(fabsf(vx));
    if ((tid & 31) == 0) {
        red_k[tid >> 5] = mk;
        red_v[tid >> 5] = mv;
    }
    __syncthreads();
    if (tid < 2) {
        float amk = 0.0f, amv = 0.0f;
        for (int w = 0; w < 4; ++w) {
            amk = fmaxf(amk, red_k[tid * 4 + w]);
            amv = fmaxf(amv, red_v[tid * 4 + w]);
        }
        const Scale sk = scale_from_amax(amk, scale_floor);
        const Scale sv = scale_from_amax(amv, scale_floor);
        float* sp = reinterpret_cast<float*>(row + 2 * kKvDim);
        sp[tid] = sk.scale;
        sp[2 + tid] = sv.scale;
        if (ring_row != nullptr) {
            float* rp = reinterpret_cast<float*>(ring_row + 2 * kKvDim);
            rp[tid] = sk.scale;
            rp[2 + tid] = sv.scale;
        }
        s_quant[tid] = sk.quant;
        s_quant[2 + tid] = sv.quant;
    }
    __syncthreads();
    const int g = tid >> 7;
    const uint8_t kc = f32_to_e4m3(kx * s_quant[g]);
    const uint8_t vc = f32_to_e4m3(vx * s_quant[2 + g]);
    row[tid] = kc;
    row[kKvDim + tid] = vc;
    if (ring_row != nullptr) {
        ring_row[tid] = kc;
        ring_row[kKvDim + tid] = vc;
    }
}

__global__ void store_kv_fp8_kernel(uint8_t* __restrict__ rows, int pos, const float* __restrict__ k,
                                    const float* __restrict__ v, float scale_floor) {
    store_kv_fp8_row(rows + (size_t) pos * kKvRowBytes, nullptr, k, v, scale_floor);
}

__global__ void store_kv_fp8_dyn_kernel(const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows,
                                        int kv_resident, int ring_cells, int32_t* __restrict__ ring_tags,
                                        const int32_t* __restrict__ cell_dev, int add, const float* __restrict__ k,
                                        const float* __restrict__ v, float scale_floor) {
    const int cell = *cell_dev + add;
    const bool on_dev = cell < kv_resident;
    uint8_t* row = const_cast<uint8_t*>(on_dev ? dev_rows + (size_t) cell * kKvRowBytes
                                               : host_rows + (size_t) (cell - kv_resident) * kKvRowBytes);
    uint8_t* ring_row = nullptr;
    if (!on_dev && ring_cells > 0) {
        const int slot = cell & (ring_cells - 1);
        ring_row = const_cast<uint8_t*>(dev_rows) + (size_t) (kv_resident + slot) * kKvRowBytes;
        if (threadIdx.x == 0) ring_tags[slot] = cell;
    }
    store_kv_fp8_row(row, ring_row, k, v, scale_floor);
}

__global__ void store_kv_fp8_rows_kernel(const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows,
                                         int64_t keep_cells, int ring_cells, int32_t* __restrict__ ring_tags,
                                         int64_t pos, int rows, const float* __restrict__ k,
                                         const float* __restrict__ v, float scale_floor) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const int64_t cell = pos + t;
    const bool on_dev = cell < keep_cells;
    uint8_t* row = const_cast<uint8_t*>(on_dev ? dev_rows + (size_t) cell * kKvRowBytes
                                               : host_rows + (size_t) (cell - keep_cells) * kKvRowBytes);
    uint8_t* ring_row = nullptr;
    if (!on_dev && ring_cells > 0 && (int64_t) t + (int64_t) ring_cells >= (int64_t) rows) {
        const int slot = (int) (cell & (ring_cells - 1));
        ring_row = const_cast<uint8_t*>(dev_rows) + (size_t) (keep_cells + slot) * kKvRowBytes;
        if (threadIdx.x == 0) ring_tags[slot] = (int32_t) cell;
    }
    store_kv_fp8_row(row, ring_row, k + (size_t) t * kKvDim, v + (size_t) t * kKvDim, scale_floor);
}

__global__ void store_kv_fp8_rows_dyn_ring_kernel(const uint8_t* __restrict__ dev_rows,
                                                  const uint8_t* __restrict__ host_rows, int kv_resident,
                                                  int ring_cells, int32_t* __restrict__ ring_tags,
                                                  const int32_t* __restrict__ pos_dev, int base_off, int rows,
                                                  const float* __restrict__ k, const float* __restrict__ v,
                                                  float scale_floor) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const int cell = *pos_dev + base_off + t;
    const bool on_dev = cell < kv_resident;
    uint8_t* row = const_cast<uint8_t*>(on_dev ? dev_rows + (size_t) cell * kKvRowBytes
                                               : host_rows + (size_t) (cell - kv_resident) * kKvRowBytes);
    uint8_t* ring_row = nullptr;
    // Only the last row that maps to a ring slot writes it, so rows > ring_cells match sequential order.
    if (!on_dev && ring_cells > 0 && rows - t <= ring_cells) {
        const int slot = cell & (ring_cells - 1);
        ring_row = const_cast<uint8_t*>(dev_rows) + (size_t) (kv_resident + slot) * kKvRowBytes;
        if (threadIdx.x == 0) ring_tags[slot] = cell;
    }
    store_kv_fp8_row(row, ring_row, k + (size_t) t * kKvDim, v + (size_t) t * kKvDim, scale_floor);
}

__global__ void store_kv_bf16_rows_ring_kernel(uint16_t* __restrict__ dev_k, uint16_t* __restrict__ dev_v,
                                               uint16_t* __restrict__ host_k, uint16_t* __restrict__ host_v,
                                               int kv_resident, int ring_cells, int32_t* __restrict__ ring_tags,
                                               int64_t pos, int rows, const float* __restrict__ k,
                                               const float* __restrict__ v) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const int i = (int) threadIdx.x;
    const int64_t cell = pos + t;
    const int64_t end = pos + rows;
    const uint16_t kb = native_bf16_from_f32(k[(size_t) t * kKvDim + i]);
    const uint16_t vb = native_bf16_from_f32(v[(size_t) t * kKvDim + i]);
    if (cell < kv_resident) {
        const size_t at = (size_t) cell * kKvDim + (size_t) i;
        dev_k[at] = kb;
        dev_v[at] = vb;
    } else {
        const size_t at = (size_t) (cell - kv_resident) * kKvDim + (size_t) i;
        host_k[at] = kb;
        host_v[at] = vb;
        if (ring_cells > 0 && cell + ring_cells >= end) {
            const int slot = (int) (cell & (ring_cells - 1));
            const size_t rat = ((size_t) kv_resident + (size_t) slot) * kKvDim + (size_t) i;
            dev_k[rat] = kb;
            dev_v[rat] = vb;
            if (i == 0) ring_tags[slot] = (int32_t) cell;
        }
    }
}

__global__ void sparse_attn_fp8_kernel(const float* __restrict__ q, const uint8_t* __restrict__ rows,
                                       const int32_t* __restrict__ idx, int kk, int heads, float scale,
                                       float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ __align__(16) float sq[256];
    __shared__ float ss[2048];
    __shared__ float coef1[2048];
    __shared__ uint32_t s_off[2048];
    __shared__ int s_big;
    __shared__ float red[8];
    __shared__ float sval;
    const int warp = tid >> 5, lane = tid & 31;
    sq[tid] = bf_round(q[h * kKvDim + tid]);
    if (tid == 0) s_big = 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(rows) & 15u) == 0;
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
        const int p = idx[j];
        const uint8_t* row = rows + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0 = 0.0f, d1 = 0.0f;
        fp8_kv_dot(row, sq, aligned, d0, d1);
        ss[j] = (d0 * sc[0] + d1 * sc[1]) * scale;
    }
    __syncthreads();
    float m = -3.402823466e+38f;
    for (int j = tid; j < kk; j += 256) m = fmaxf(m, ss[j]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
        sval = mx;
    }
    __syncthreads();
    const float mx = sval;
    float sum = 0.0f;
    for (int j = tid; j < kk; j += 256) {
        const float e = __expf(ss[j] - mx);
        ss[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w];
        red[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv = red[0];
    for (int j = tid; j < kk; j += 256) {
        const int p = idx[j];
        const uint8_t* row = rows + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        const float pr = ss[j] * inv;
        ss[j] = pr * sc[2];
        coef1[j] = pr * sc[3];
        const uint64_t off = (uint64_t) (uint32_t) p * (uint64_t) kKvRowBytes;
        if (p < 0 || off > 0xFFFFFFFFull) atomicOr(&s_big, 1);
        s_off[j] = (uint32_t) off;
    }
    __syncthreads();
    const int g = tid >> 7;
    const float* coef = g == 0 ? ss : coef1;
    const uint8_t* base_tid = rows + kKvDim + tid;
    float acc = 0.0f;
    if (s_big == 0) {
#pragma unroll 16
        for (int j = 0; j < kk; ++j) {
            const uint32_t off = s_off[j];
            acc += coef[j] * e4m3_to_f32(base_tid[off]);
        }
    } else {
#pragma unroll 4
        for (int j = 0; j < kk; ++j) {
            const int p = idx[j];
            const uint8_t* row = rows + (size_t) p * kKvRowBytes;
            acc += coef[j] * e4m3_to_f32(row[kKvDim + tid]);
        }
    }
    out[h * kKvDim + tid] = acc;
}

__global__ void sparse_attn_fp8_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ rows,
                                             int64_t cache_row_stride, const int32_t* __restrict__ idx, int kk_base,
                                             int heads, float scale, float* __restrict__ out,
                                             const int32_t* __restrict__ k_dev) {
    const int h = (int) blockIdx.x;
    const int row_id = (int) blockIdx.y;
    const int kk = sparse_attn_width(kk_base, row_id, k_dev);
    const float* qr = q + (size_t) row_id * (size_t) heads * kKvDim;
    const int32_t* idxr = idx + (size_t) row_id * 2048;
    float* outr = out + (size_t) row_id * (size_t) heads * kKvDim;
    const uint8_t* cache = rows + (size_t) row_id * (size_t) cache_row_stride;
    const int tid = (int) threadIdx.x;
    __shared__ __align__(16) float sq[256];
    __shared__ float ss[2048];
    __shared__ float coef1[2048];
    __shared__ uint32_t s_off[2048];
    __shared__ int s_big;
    __shared__ float red[8];
    __shared__ float sval;
    const int warp = tid >> 5, lane = tid & 31;
    sq[tid] = bf_round(qr[h * kKvDim + tid]);
    if (tid == 0) s_big = 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(cache) & 15u) == 0;
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0 = 0.0f, d1 = 0.0f;
        fp8_kv_dot(row, sq, aligned, d0, d1);
        ss[j] = (d0 * sc[0] + d1 * sc[1]) * scale;
    }
    __syncthreads();
    float m = -3.402823466e+38f;
    for (int j = tid; j < kk; j += 256) m = fmaxf(m, ss[j]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
        sval = mx;
    }
    __syncthreads();
    const float mx = sval;
    float sum = 0.0f;
    for (int j = tid; j < kk; j += 256) {
        const float e = __expf(ss[j] - mx);
        ss[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w];
        red[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv = red[0];
    for (int j = tid; j < kk; j += 256) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        const float pr = ss[j] * inv;
        ss[j] = pr * sc[2];
        coef1[j] = pr * sc[3];
        const uint64_t off = (uint64_t) (uint32_t) p * (uint64_t) kKvRowBytes;
        if (p < 0 || off > 0xFFFFFFFFull) atomicOr(&s_big, 1);
        s_off[j] = (uint32_t) off;
    }
    __syncthreads();
    const int g = tid >> 7;
    const float* coef = g == 0 ? ss : coef1;
    const uint8_t* base_tid = cache + kKvDim + tid;
    float acc = 0.0f;
    if (s_big == 0) {
#pragma unroll 16
        for (int j = 0; j < kk; ++j) {
            const uint32_t off = s_off[j];
            acc += coef[j] * e4m3_to_f32(base_tid[off]);
        }
    } else {
#pragma unroll 4
        for (int j = 0; j < kk; ++j) {
            const int p = idxr[j];
            const uint8_t* row = cache + (size_t) p * kKvRowBytes;
            acc += coef[j] * e4m3_to_f32(row[kKvDim + tid]);
        }
    }
    outr[h * kKvDim + tid] = acc;
}

struct Fp8Span {
    const uint8_t* cache;
    int64_t stride;
    const int32_t* indices;
    int count;
    const int32_t* count_dev;
};

__device__ __forceinline__ SparseFp8Batch::Row fp8_row(const Fp8Span& span, int row) {
    return {span.cache + row * span.stride, span.indices + (size_t) row * 2048,
            sparse_attn_width(span.count, row, span.count_dev)};
}
__device__ __forceinline__ SparseFp8Batch::Row fp8_row(const SparseFp8Batch& batch, int row) {
    return batch.row[row];
}

template <class Layout>
__global__ void sparse_attn_fp8_split_kernel(const float* __restrict__ q, const __grid_constant__ Layout input,
                                             int heads, int splits, float scale, float* __restrict__ partial_out,
                                             float* __restrict__ partial_m, float* __restrict__ partial_l) {
    const int h = (int) blockIdx.x, row_id = (int) blockIdx.y, split = (int) blockIdx.z;
    const auto row = fp8_row(input, row_id);
    const int start = row.count * split / splits;
    const int end = row.count * (split + 1) / splits;
    const int count = end - start;
    const size_t base = ((size_t) row_id * (size_t) heads + (size_t) h) * (size_t) splits + (size_t) split;
    const int tid = (int) threadIdx.x;
    if (count <= 0) {
        partial_out[base * kKvDim + tid] = 0.0f;
        if (tid == 0) {
            partial_m[base] = -3.402823466e+38f;
            partial_l[base] = 0.0f;
        }
        return;
    }
    const float* qr = q + (size_t) row_id * (size_t) heads * kKvDim;
    const int32_t* idxr = row.indices;
    const uint8_t* cache = row.cache;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float sq[256];
    extern __shared__ float ss[];
    float* coef1 = ss + count;
    uint32_t* s_off = reinterpret_cast<uint32_t*>(coef1 + count);
    __shared__ int s_big;
    __shared__ float red[8];
    __shared__ float sval;
    sq[tid] = bf_round(qr[h * kKvDim + tid]);
    if (tid == 0) s_big = 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(cache) & 15u) == 0;
    __syncthreads();
    for (int jj = tid; jj < count; jj += 256) {
        const int j = start + jj;
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0 = 0.0f, d1 = 0.0f;
        fp8_kv_dot(row, sq, aligned, d0, d1);
        ss[jj] = (d0 * sc[0] + d1 * sc[1]) * scale;
    }
    __syncthreads();
    float m = -3.402823466e+38f;
    for (int jj = tid; jj < count; jj += 256) m = fmaxf(m, ss[jj]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
        sval = mx;
    }
    __syncthreads();
    const float mx = sval;
    float sum = 0.0f;
    for (int jj = tid; jj < count; jj += 256) {
        const float e = __expf(ss[jj] - mx);
        ss[jj] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w];
        partial_m[base] = mx;
        partial_l[base] = s;
    }
    for (int jj = tid; jj < count; jj += 256) {
        const int p = idxr[start + jj];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        const float e = ss[jj];
        ss[jj] = e * sc[2];
        coef1[jj] = e * sc[3];
        const uint64_t off = (uint64_t) (uint32_t) p * (uint64_t) kKvRowBytes;
        if (p < 0 || off > 0xFFFFFFFFull) atomicOr(&s_big, 1);
        s_off[jj] = (uint32_t) off;
    }
    __syncthreads();
    const int g = tid >> 7;
    const float* coef = g == 0 ? ss : coef1;
    const uint8_t* base_tid = cache + kKvDim + tid;
    float acc = 0.0f;
    if (s_big == 0) {
#pragma unroll 16
        for (int jj = 0; jj < count; ++jj) {
            const uint32_t off = s_off[jj];
            acc += coef[jj] * e4m3_to_f32(base_tid[off]);
        }
    } else {
#pragma unroll 4
        for (int jj = 0; jj < count; ++jj) {
            const int p = idxr[start + jj];
            const uint8_t* row = cache + (size_t) p * kKvRowBytes;
            acc += coef[jj] * e4m3_to_f32(row[kKvDim + tid]);
        }
    }
    partial_out[base * kKvDim + tid] = acc;
}

__global__ void sparse_attn_fp8_combine_kernel(const float* __restrict__ partial_out,
                                               const float* __restrict__ partial_m,
                                               const float* __restrict__ partial_l, int heads, int splits,
                                               float* __restrict__ out) {
    const int h = (int) blockIdx.x, row_id = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row_id * (size_t) heads + (size_t) h) * (size_t) splits;
    __shared__ float smx;
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int s = 0; s < splits; ++s)
            if (partial_l[base + s] > 0.0f) mx = fmaxf(mx, partial_m[base + s]);
        smx = mx;
    }
    __syncthreads();
    const float mx = smx;
    float denom = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float l = partial_l[base + s];
        if (l <= 0.0f) continue;
        const float w = __expf(partial_m[base + s] - mx);
        denom += w * l;
        acc += w * partial_out[(base + (size_t) s) * kKvDim + tid];
    }
    out[((size_t) row_id * (size_t) heads + (size_t) h) * kKvDim + tid] = denom > 0.0f ? acc / denom : 0.0f;
}

template <int G>
__global__ void __launch_bounds__(256) sparse_attn_fp8_tile_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ rows, int64_t cache_row_stride,
    const int32_t* __restrict__ idx, int kk_base, int heads, float scale, float* __restrict__ out,
    const int32_t* __restrict__ k_dev) {
    const int hb = (int) blockIdx.x * G;
    const int row_id = (int) blockIdx.y;
    const int kk = sparse_attn_width(kk_base, row_id, k_dev);
    const float* qr = q + (size_t) row_id * (size_t) heads * kKvDim;
    const int32_t* idxr = idx + (size_t) row_id * 2048;
    float* outr = out + (size_t) row_id * (size_t) heads * kKvDim;
    const uint8_t* cache = rows + (size_t) row_id * (size_t) cache_row_stride;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    extern __shared__ __align__(16) float sh[];
    float* sq = sh;
    float* ss = sh + G * kKvDim;
    __shared__ float red_m[8][G], red_s[8][G];
    __shared__ float mx_s[G], inv_s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sq[g * kKvDim + tid] = bf_round(qr[(hb + g) * kKvDim + tid]);
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0[G], d1[G];
        fp8_kv_dot_vec_heads<G>(row, sq, d0, d1);
#pragma unroll
        for (int g = 0; g < G; ++g) ss[g * 2048 + j] = (d0[g] * sc[0] + d1[g] * sc[1]) * scale;
    }
    __syncthreads();
    float m[G];
#pragma unroll
    for (int g = 0; g < G; ++g) m[g] = -3.402823466e+38f;
    for (int j = tid; j < kk; j += 256) {
#pragma unroll
        for (int g = 0; g < G; ++g) m[g] = fmaxf(m[g], ss[g * 2048 + j]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float wm = warp_max(m[g]);
        if (lane == 0) red_m[warp][g] = wm;
    }
    __syncthreads();
    if (tid < G) {
        float mx = -3.402823466e+38f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red_m[w][tid]);
        mx_s[tid] = mx;
    }
    __syncthreads();
    float sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = 0.0f;
    for (int j = tid; j < kk; j += 256) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float e = __expf(ss[g * 2048 + j] - mx_s[g]);
            ss[g * 2048 + j] = e;
            sum[g] += e;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float ws = warp_sum(sum[g]);
        if (lane == 0) red_s[warp][g] = ws;
    }
    __syncthreads();
    if (tid < G) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red_s[w][tid];
        inv_s[tid] = 1.0f / s;
    }
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
#pragma unroll
        for (int g = 0; g < G; ++g) ss[g * 2048 + j] *= inv_s[g];
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.0f;
    const int vg = tid >> 7;
#pragma unroll 4
    for (int j = 0; j < kk; ++j) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        const float v = e4m3_to_f32(row[kKvDim + tid]);
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] += ss[g * 2048 + j] * sc[2 + vg] * v;
    }
#pragma unroll
    for (int g = 0; g < G; ++g) outr[(hb + g) * kKvDim + tid] = acc[g];
}

bool ensure_sparse_attn_fp8_tile_attr() {
    static bool attr_set = false;
    if (attr_set) return true;
    constexpr size_t shmem = (size_t) 8 * (kKvDim + 2048) * sizeof(float);
    if (cudaFuncSetAttribute(sparse_attn_fp8_tile_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) shmem) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    attr_set = true;
    return true;
}

void launch_sparse_attn_fp8_batch(const float* q, const uint8_t* rows, int64_t cache_row_stride,
                                  const int32_t* idx, int k_base, const int32_t* k_dev, int n_rows, int heads,
                                  float scale, float* out, void* stream) {
    if (n_rows >= 64 && heads % 8 == 0) {
        constexpr size_t shmem = (size_t) 8 * (kKvDim + 2048) * sizeof(float);
        sparse_attn_fp8_tile_kernel<8><<<dim3((unsigned) (heads / 8), (unsigned) n_rows), 256, shmem,
                                          (cudaStream_t) stream>>>(
            q, rows, cache_row_stride, idx, k_base, heads, scale, out, k_dev);
    } else if (n_rows >= 32 && heads % 4 == 0) {
        constexpr size_t shmem = (size_t) 4 * (kKvDim + 2048) * sizeof(float);
        sparse_attn_fp8_tile_kernel<4><<<dim3((unsigned) (heads / 4), (unsigned) n_rows), 256, shmem,
                                          (cudaStream_t) stream>>>(
            q, rows, cache_row_stride, idx, k_base, heads, scale, out, k_dev);
    } else {
        sparse_attn_fp8_batch_kernel<<<dim3((unsigned) heads, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
            q, rows, cache_row_stride, idx, k_base, heads, scale, out, k_dev);
    }
}

template <class Layout>
void launch_sparse_attn_fp8_split(const float* q, const Layout& input, int n_rows, int heads, float scale,
                                  float* partial_out, float* partial_m, float* partial_l, int splits,
                                  float* out, void* stream) {
    const size_t shared = ((2048 + splits - 1) / splits) * (2 * sizeof(float) + sizeof(uint32_t));
    sparse_attn_fp8_split_kernel<<<dim3((unsigned) heads, (unsigned) n_rows, (unsigned) splits), 256, shared,
                                   (cudaStream_t) stream>>>(q, input, heads, splits, scale, partial_out, partial_m, partial_l);
    check("sparse_attn_fp8_split");
    sparse_attn_fp8_combine_kernel<<<dim3((unsigned) heads, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        partial_out, partial_m, partial_l, heads, splits, out);
    check("sparse_attn_fp8_combine");
}

constexpr int kOnlineHeads = 16;
constexpr int kSingleC = 32;
constexpr size_t kSingleSmemBytes =
    (size_t) 16 * 256 * 2 +       // Q F16
    (size_t) kSingleC * 256 * 2 + // K/V F16 tile
    2 * 16 * kSingleC * 2 +       // P hi/lo
    kSingleC * 2 * sizeof(float) + 16 * 4 * sizeof(float) +
    16 * 256 * sizeof(float);     // output tile

__device__ __forceinline__ const uint8_t* resolve_split_cache_row(
    const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows, int prefix, int ring_cells,
    const int32_t* __restrict__ ring_tags, int cell) {
    if (cell < prefix) return dev_rows + (size_t) cell * kKvRowBytes;
    if (ring_cells > 0) {
        const int slot = cell & (ring_cells - 1);
        if (__ldg(ring_tags + slot) == cell)
            return dev_rows + (size_t) (prefix + slot) * kKvRowBytes;
    }
    return host_rows + (size_t) (cell - prefix) * kKvRowBytes;
}

template <bool kSplitCache>
__global__ void __launch_bounds__(256) sparse_attn_fp8_online_tc1_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ rows, int64_t cache_row_stride,
    const uint8_t* __restrict__ host_rows, int prefix, int ring_cells, const int32_t* __restrict__ ring_tags,
    const int32_t* __restrict__ idx, int kk_base, int heads, float scale, float* __restrict__ out,
    int n_splits, float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l) {
    using namespace nvcuda;
    const int row_id = (int) blockIdx.x;
    const int split = (int) blockIdx.y;
    const int kk = min(kk_base + row_id, 2048);
    const int start = (int) (((int64_t) kk * split) / n_splits);
    const int end = (int) (((int64_t) kk * (split + 1)) / n_splits);
    const float* qr = q + (size_t) row_id * (size_t) heads * kKvDim;
    const int32_t* idxr = idx + (size_t) row_id * 2048;
    float* outr = out + (size_t) row_id * (size_t) heads * kKvDim;
    auto row_at = [&](int p) -> const uint8_t* {
        if constexpr (kSplitCache)
            return resolve_split_cache_row(rows, host_rows, prefix, ring_cells, ring_tags, p);
        else
            return rows + (size_t) row_id * (size_t) cache_row_stride + (size_t) p * kKvRowBytes;
    };
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    extern __shared__ __align__(32) unsigned char smem[];
    __half* sq = reinterpret_cast<__half*>(smem);
    __half* skv = sq + 16 * 256;
    __half* p16 = skv + kSingleC * 256;
    float* scales = reinterpret_cast<float*>(p16 + 2 * 16 * kSingleC);
    float* mh = scales + 2 * kSingleC;
    float* lh = mh + 16;
    float* alpha_s = lh + 16;
    float* otile = alpha_s + 16;
    if (tid < 16) {
        mh[tid] = -3.402823466e+38f;
        lh[tid] = 0.f;
        alpha_s[tid] = 0.f;
    }
    for (int i = tid; i < 16 * 256; i += 256) sq[i] = __float2half(bf_round(qr[i]));
    float acc[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) acc[h] = 0.f;
    __syncthreads();

    constexpr int kTilePasses = (kSingleC * 16 + 255) / 256;
    const uint8_t* tile_rows[kTilePasses];
    auto load_k = [&](int base, int c) {
        for (int pass = 0; pass < kTilePasses; ++pass) {
            const int idx_t = tid + pass * 256;
            const int j = idx_t >> 4, ch = idx_t & 15;
            uint4 raw = make_uint4(0, 0, 0, 0);
            const uint8_t* row = nullptr;
            if (j < c) {
                const int p = __ldg(idxr + base + j);
                row = row_at(p);
                raw = *reinterpret_cast<const uint4*>(row + ch * 16);
                if (ch == 0) {
                    const float* rs = reinterpret_cast<const float*>(row + 2 * kKvDim);
                    scales[2 * j] = rs[0];
                    scales[2 * j + 1] = rs[1];
                }
            }
            tile_rows[pass] = row;
            const uint32_t in[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[2 * i] = e4m3x2_f16x2((uint16_t) (in[i] & 0xFFFFu));
                w[2 * i + 1] = e4m3x2_f16x2((uint16_t) (in[i] >> 16));
            }
            uint4* dst = reinterpret_cast<uint4*>(skv + j * 256 + ch * 16);
            dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
            dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };
    auto load_v = [&](int c) {
        for (int pass = 0; pass < kTilePasses; ++pass) {
            const int idx_t = tid + pass * 256;
            const int j = idx_t >> 4, ch = idx_t & 15;
            uint4 raw = make_uint4(0, 0, 0, 0);
            float vscale = 1.f;
            const uint8_t* row = tile_rows[pass];
            if (row != nullptr) {
                vscale = reinterpret_cast<const float*>(row + 2 * kKvDim)[2 + (ch >= 8)];
                raw = *reinterpret_cast<const uint4*>(row + kKvDim + ch * 16);
            }
            const uint32_t in[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t w[8];
            const __half2 vs = __float2half2_rn(vscale);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a = e4m3x2_f16x2((uint16_t) (in[i] & 0xFFFFu));
                uint32_t b = e4m3x2_f16x2((uint16_t) (in[i] >> 16));
                __half2 ha = *reinterpret_cast<__half2*>(&a);
                __half2 hb = *reinterpret_cast<__half2*>(&b);
                ha = __hmul2(ha, vs);
                hb = __hmul2(hb, vs);
                w[2 * i] = *reinterpret_cast<uint32_t*>(&ha);
                w[2 * i + 1] = *reinterpret_cast<uint32_t*>(&hb);
            }
            uint4* dst = reinterpret_cast<uint4*>(skv + j * 256 + ch * 16);
            dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
            dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };
    const int g = warp >> 2, qtr = warp & 3;
    for (int base = start; base < end; base += kSingleC) {
        const int c = min(kSingleC, end - base);
        load_k(base, c);
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> qk;
        wmma::fill_fragment(qk, 0.f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma::load_matrix_sync(fa, skv + (g * 16) * 256 + qtr * 64 + ks * 16, 256);
            wmma::load_matrix_sync(fb, sq + qtr * 64 + ks * 16, 256);
            wmma::mma_sync(qk, fa, fb, qk);
        }
        float* sdot = reinterpret_cast<float*>(otile);
        wmma::store_matrix_sync(sdot + qtr * (16 * kSingleC) + g * 16, qk, kSingleC, wmma::mem_col_major);
        __syncthreads();

        for (int hh = 0; hh < 2; ++hh) {
            const int h = warp + hh * 8;
            float sv = -3.402823466e+38f;
            if (lane < c) {
                const float d0 = sdot[h * kSingleC + lane] +
                                 sdot[16 * kSingleC + h * kSingleC + lane];
                const float d1 = sdot[2 * 16 * kSingleC + h * kSingleC + lane] +
                                 sdot[3 * 16 * kSingleC + h * kSingleC + lane];
                sv = (d0 * scales[2 * lane] + d1 * scales[2 * lane + 1]) * scale;
            }
            float mx = sv;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float old_m = mh[h], new_m = fmaxf(old_m, mx);
            const float alpha = old_m == -3.402823466e+38f ? 0.f : __expf(old_m - new_m);
            const float p = lane < c ? __expf(sv - new_m) : 0.f;
            float sum = p;
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const __half hi = __float2half(p);
            const __half lo = __float2half(p - __half2float(hi));
            p16[h * kSingleC + lane] = hi;
            p16[16 * kSingleC + h * kSingleC + lane] = lo;
            if (lane == 0) {
                mh[h] = new_m;
                lh[h] = lh[h] * alpha + sum;
                alpha_s[h] = alpha;
            }
        }
        __syncthreads();
        load_v(c);
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> t0, t1;
        wmma::fill_fragment(t0, 0.f);
        wmma::fill_fragment(t1, 0.f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa_hi, pa_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        const int n0 = warp * 32, n1 = n0 + 16;
        const int ksteps = (c + 15) / 16;
        for (int ks = 0; ks < ksteps; ++ks) {
            wmma::load_matrix_sync(pa_hi, p16 + ks * 16, kSingleC);
            wmma::load_matrix_sync(pa_lo, p16 + 16 * kSingleC + ks * 16, kSingleC);
            wmma::load_matrix_sync(vb, skv + (ks * 16) * 256 + n0, 256);
            wmma::mma_sync(t0, pa_hi, vb, t0);
            wmma::mma_sync(t0, pa_lo, vb, t0);
            wmma::load_matrix_sync(vb, skv + (ks * 16) * 256 + n1, 256);
            wmma::mma_sync(t1, pa_hi, vb, t1);
            wmma::mma_sync(t1, pa_lo, vb, t1);
        }
        wmma::store_matrix_sync(otile + n0, t0, 256, wmma::mem_row_major);
        wmma::store_matrix_sync(otile + n1, t1, 256, wmma::mem_row_major);
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] = acc[h] * alpha_s[h] + otile[h * 256 + tid];
    }
    if (n_splits == 1) {
#pragma unroll
        for (int h = 0; h < 16; ++h) outr[h * 256 + tid] = acc[h] / lh[h];
        return;
    }
    const size_t split_base = ((size_t) row_id * (size_t) n_splits + (size_t) split) * 16u;
#pragma unroll
    for (int h = 0; h < 16; ++h)
        part_out[(split_base + (size_t) h) * 256u + (size_t) tid] = acc[h];
    if (tid < 16) {
        part_m[split_base + (size_t) tid] = mh[tid];
        part_l[split_base + (size_t) tid] = lh[tid];
    }
}

__global__ void sparse_attn_fp8_online_combine_kernel(
    const float* __restrict__ part_out, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_splits, float* __restrict__ out) {
    const int row_id = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t row_base = (size_t) row_id * (size_t) n_splits * 16u + (size_t) h;
    __shared__ float sw[16];
    __shared__ float sdenom;
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t at = row_base + (size_t) s * 16u;
            if (part_l[at] > 0.f) mx = fmaxf(mx, part_m[at]);
        }
        float denom = 0.f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t at = row_base + (size_t) s * 16u;
            const float l = part_l[at];
            if (l <= 0.f) {
                sw[s] = -1.f;
                continue;
            }
            const float w = __expf(part_m[at] - mx);
            denom += w * l;
            sw[s] = w;
        }
        sdenom = denom;
    }
    __syncthreads();
    float acc = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        if (sw[s] < 0.f) continue;
        const size_t at = row_base + (size_t) s * 16u;
        acc += sw[s] * part_out[at * 256u + (size_t) tid];
    }
    out[((size_t) row_id * 16u + (size_t) h) * 256u + (size_t) tid] = sdenom > 0.f ? acc / sdenom : 0.f;
}

__global__ void quantize_indexer_q_fp8_kernel(const float* __restrict__ q, const float* __restrict__ weights,
                                              int heads, float weights_scale, float amax_floor,
                                              uint8_t* __restrict__ q_codes, float* __restrict__ weights_out) {
    const int block = (int) blockIdx.x;    // token * heads + head
    const int tid = (int) threadIdx.x;     // 0..127
    const float x = bf_round(q[(size_t) block * kIdxDim + tid]);
    __shared__ float red[4];
    __shared__ float s_quant;
    float mk = warp_max(fabsf(x));
    if ((tid & 31) == 0) red[tid >> 5] = mk;
    __syncthreads();
    if (tid == 0) {
        const int token = block / heads, head = block % heads;
        float amax = 0.0f;
        for (int w = 0; w < 4; ++w) amax = fmaxf(amax, red[w]);
        const Scale s = scale_from_amax(amax, amax_floor);
        s_quant = s.quant;
        weights_out[(size_t) token * heads + head] =
            bf_round(weights[(size_t) token * heads + head]) * s.scale * weights_scale;
    }
    __syncthreads();
    const float qs = s_quant;
    q_codes[(size_t) block * kIdxDim + tid] = f32_to_e4m3(x * qs);
}

__device__ __forceinline__ void store_indexer_k_norm_fp8_row(const float* __restrict__ raw,
                                                               const uint16_t* __restrict__ w,
                                                               const uint16_t* __restrict__ b, float eps,
                                                               float amax_floor, uint8_t* __restrict__ row) {
    const int tid = (int) threadIdx.x;   // 0..127
    __shared__ float red[4];
    __shared__ float sh_mean, sh_rstd, sh_quant;
    const float x = bf_round(raw[tid]);
    float sum = warp_sum(x);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += red[i];
        sh_mean = s / (float) kIdxDim;
    }
    __syncthreads();
    const float mean = sh_mean;
    const float d = x - mean;
    float var = warp_sum(d * d);
    if ((tid & 31) == 0) red[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += red[i];
        sh_rstd = rsqrtf(s / (float) kIdxDim + eps);
    }
    __syncthreads();
    const float normed = bf_round(d * sh_rstd * f32_from_bf16(w[tid]) + f32_from_bf16(b[tid]));
    float mk = warp_max(fabsf(normed));
    if ((tid & 31) == 0) red[tid >> 5] = mk;
    __syncthreads();
    if (tid == 0) {
        float amax = 0.0f;
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, red[i]);
        const Scale s = scale_from_amax(amax, amax_floor);
        sh_quant = s.quant;
        reinterpret_cast<float*>(row + kIdxDim)[0] = s.scale;
    }
    __syncthreads();
    row[tid] = f32_to_e4m3(normed * sh_quant);
}

__global__ void store_indexer_k_norm_fp8_kernel(const float* __restrict__ raw, const uint16_t* __restrict__ w,
                                                const uint16_t* __restrict__ b, float eps, float amax_floor,
                                                uint8_t* __restrict__ row) {
    store_indexer_k_norm_fp8_row(raw, w, b, eps, amax_floor, row);
}

__global__ void store_indexer_k_norm_fp8_dyn_kernel(const float* __restrict__ raw, const uint16_t* __restrict__ w,
                                                    const uint16_t* __restrict__ b, float eps, float amax_floor,
                                                    uint8_t* __restrict__ base, const int32_t* __restrict__ cell_dev,
                                                    int add) {
    const size_t cell = (size_t) (*cell_dev + add);
    store_indexer_k_norm_fp8_row(raw, w, b, eps, amax_floor, base + cell * kIdxRowBytes);
}

__global__ void store_indexer_k_norm_fp8_cell_mod_kernel(
    const float* __restrict__ raw, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b, float eps,
    float amax_floor, uint8_t* __restrict__ base, const int32_t* __restrict__ cell_dev, int add, int mod) {
    const int cell = *cell_dev + add;
    const int slot = mod > 0 ? cell % mod : cell;
    store_indexer_k_norm_fp8_row(raw, w, b, eps, amax_floor, base + (size_t) slot * kIdxRowBytes);
}

__global__ void store_indexer_k_norm_fp8_rows_kernel(const float* __restrict__ raw, const uint16_t* __restrict__ w,
                                                     const uint16_t* __restrict__ b, float eps, float amax_floor,
                                                     uint8_t* __restrict__ base, int64_t pos, int rows) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    store_indexer_k_norm_fp8_row(raw + (size_t) t * kIdxDim, w, b, eps, amax_floor,
                                 base + (size_t) (pos + t) * kIdxRowBytes);
}

__global__ void store_indexer_k_norm_fp8_rows_dyn_kernel(const float* __restrict__ raw,
                                                         const uint16_t* __restrict__ w,
                                                         const uint16_t* __restrict__ b, float eps, float amax_floor,
                                                         uint8_t* __restrict__ base,
                                                         const int32_t* __restrict__ pos_dev, int rows) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const size_t cell = (size_t) (*pos_dev + t);
    store_indexer_k_norm_fp8_row(raw + (size_t) t * kIdxDim, w, b, eps, amax_floor, base + cell * kIdxRowBytes);
}

__device__ __forceinline__ void score_fp8_key(const uint8_t* row, const float* q, const float* weights,
                                              int heads, float* dst) {
    const ScoreKey key(row, [](uint8_t x) { return e4m3_to_f32(x); });
    const float scale = *reinterpret_cast<const float*>(row + kIdxDim);
    const float score = key.score(q, weights, heads, scale);
    if (threadIdx.x % kScoreLanes == 0) *dst = score;
}

__global__ void indexer_scores_fp8_kernel(const uint8_t* __restrict__ q_codes, const float* __restrict__ weights_out,
                                          const uint8_t* __restrict__ rows, const int32_t* __restrict__ pos_dev,
                                          int base, int heads, float* __restrict__ scores) {
    extern __shared__ float s_q[];
    const int tid = (int) threadIdx.x;
    const int n = (pos_dev ? *pos_dev : 0) + base;
    const int first = (int) blockIdx.x * kScorePositions;
    if (first >= n) return;
    for (int i = tid; i < heads * kIdxDim; i += kScoreThreads) s_q[i] = e4m3_to_f32(q_codes[i]);
    __syncthreads();
    for (int s = first + tid / kScoreLanes; s < n; s += (int) gridDim.x * kScorePositions)
        score_fp8_key(rows + (size_t) s * kIdxRowBytes, s_q, weights_out, heads, scores + s);
}

__global__ void indexer_scores_fp8_rows_dyn_kernel(
    const uint8_t* __restrict__ q_codes, const float* __restrict__ weights_out, int64_t q_row_stride,
    int64_t w_row_stride, const uint8_t* __restrict__ rows, const int32_t* __restrict__ pos_dev, int base_off,
    int n_rows, int stride_off, int heads, int head_dim, float* __restrict__ scores) {
    extern __shared__ float s_q[];
    const int first = (int) blockIdx.y * kFp8QueryTile;
    const int tile_rows = min(kFp8QueryTile, n_rows - first);
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    for (int i = tid; i < tile_rows * heads * head_dim; i += nt) {
        const int r = i / (heads * head_dim);
        const int rem = i - r * heads * head_dim;
        s_q[i] = e4m3_to_f32(q_codes[(size_t) (first + r) * (size_t) q_row_stride + (size_t) rem]);
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int n_base = *pos_dev + base_off;
    const int64_t score_stride = (int64_t) (*pos_dev + stride_off);
    const int n_max = n_base + (n_rows - 1);
    const int step = (int) gridDim.x * (int) (blockDim.x >> 5);
    for (int s = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp; s < n_max; s += step) {
        const uint8_t* row = rows + (size_t) s * kIdxRowBytes;
        const float kscale = lane == 0 ? reinterpret_cast<const float*>(row + kIdxDim)[0] : 0.f;
        float kv[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) kv[w] = e4m3_to_f32(row[w * 32 + lane]);
        for (int r = 0; r < tile_rows; ++r) {
            if (s >= n_base + first + r) continue;
            const float* q = s_q + (size_t) r * heads * head_dim;
            const float* wr = weights_out + (size_t) (first + r) * (size_t) w_row_stride;
            float total = 0.0f;
            for (int h = 0; h < heads; ++h) {
                float dot = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float part = warp_sum(q[h * head_dim + w * 32 + lane] * kv[w]);
                    if (lane == 0) dot += part;
                }
                if (lane == 0) total += fmaxf(dot * kscale, 0.0f) * wr[h];
            }
            if (lane == 0) scores[(size_t) (first + r) * (size_t) score_stride + (size_t) s] = total;
        }
    }
}

// Scores the drafter ring against the draft query for position `*cell_dev + add`, writing scores in logical order
// (0 = oldest live position) and storing n_pos - 1 in `*npos_dev` for the dynamic top-k.  The active window has
// n_pos = min(cell + 1, window) entries; physical slot s maps to logical rel = (s - slot_start) mod cells.
__global__ void mtp_indexer_scores_fp8_ring_dyn_kernel(
    const uint8_t* __restrict__ q_codes, const float* __restrict__ weights_out, const uint8_t* __restrict__ rows,
    const int32_t* __restrict__ cell_dev, int add, int window, int cells, float* __restrict__ scores,
    int32_t* __restrict__ npos_dev) {
    extern __shared__ float s_q[];
    const int tid = (int) threadIdx.x;
    const int cell = *cell_dev + add;
    const int start = max(0, cell + 1 - window);
    const int n_pos = cell + 1 - start;
    if (blockIdx.x == 0 && tid == 0 && npos_dev != nullptr) *npos_dev = n_pos > 0 ? n_pos - 1 : 0;
    const int first = (int) blockIdx.x * kScorePositions;
    if (first >= n_pos) return;
    for (int i = tid; i < 4 * kIdxDim; i += kScoreThreads) s_q[i] = e4m3_to_f32(q_codes[i]);
    __syncthreads();
    const int slot_start = start % cells;
    for (int rel = first + tid / kScoreLanes; rel < n_pos; rel += (int) gridDim.x * kScorePositions) {
        const int slot = slot_start + rel;
        const int s = slot < cells ? slot : slot - cells;
        score_fp8_key(rows + (size_t) s * kIdxRowBytes, s_q, weights_out, 4, scores + rel);
    }
}

__global__ void indexer_ring_add_mod_dyn_kernel(int32_t* __restrict__ idx, int n, const int32_t* __restrict__ cell_dev,
                                                int add, int window, int cells) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const int cell = *cell_dev + add;
    const int start = window > 0 && cell + 1 > window ? cell + 1 - window : 0;
    const int slot_start = window > 0 ? start % cells : start;
    const int v = idx[i] + slot_start;
    idx[i] = v >= cells ? v - cells : v;
}

__global__ void indexer_scores_fp8_rows_kernel(const uint8_t* __restrict__ q_codes,
                                               const float* __restrict__ weights_out, int64_t q_row_stride,
                                               int64_t w_row_stride, const uint8_t* __restrict__ rows,
                                               int n_base, int n_inc, int n_rows, int heads, int head_dim,
                                               int64_t score_stride, float* __restrict__ scores) {
    extern __shared__ float s_q[];
    const int first = (int) blockIdx.y * kFp8QueryTile;
    const int tile_rows = min(kFp8QueryTile, n_rows - first);
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    for (int i = tid; i < tile_rows * heads * head_dim; i += nt) {
        const int r = i / (heads * head_dim);
        const int rem = i - r * heads * head_dim;
        s_q[i] = e4m3_to_f32(q_codes[(size_t) (first + r) * (size_t) q_row_stride + (size_t) rem]);
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int s = (int) blockIdx.x * (nt >> 5) + warp;
    const int n_max = n_base + (n_rows - 1) * n_inc;
    if (s >= n_max) return;
    const uint8_t* row = rows + (size_t) s * kIdxRowBytes;
    const float kscale = lane == 0 ? reinterpret_cast<const float*>(row + kIdxDim)[0] : 0.f;
    float kv[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) kv[w] = e4m3_to_f32(row[w * 32 + lane]);
    for (int r = 0; r < tile_rows; ++r) {
        if (s >= n_base + (first + r) * n_inc) continue;
        const float* q = s_q + (size_t) r * heads * head_dim;
        const float* wr = weights_out + (size_t) (first + r) * (size_t) w_row_stride;
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float part = warp_sum(q[h * head_dim + w * 32 + lane] * kv[w]);
                if (lane == 0) dot += part;
            }
            if (lane == 0) total += fmaxf(dot * kscale, 0.0f) * wr[h];
        }
        if (lane == 0) scores[(size_t) (first + r) * (size_t) score_stride + (size_t) s] = total;
    }
}

}  // namespace

void store_sparse_kv_fp8(uint8_t* cache_rows, int pos, const float* k, const float* v, void* stream) {
    store_kv_fp8_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(cache_rows, pos, k, v, 0.0f);
    check("store_sparse_kv_fp8");
}

void store_sparse_kv_fp8_dyn(const uint8_t* dev_rows, const uint8_t* host_rows, int kv_resident,
                             const int32_t* cell_dev, int add, const float* k, const float* v, void* stream) {
    store_kv_fp8_dyn_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(dev_rows, host_rows, kv_resident, 0, nullptr,
                                                                   cell_dev, add, k, v, 0.0f);
    check("store_sparse_kv_fp8_dyn");
}

void store_sparse_kv_fp8_dyn_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int kv_resident, int ring_cells,
                                  int32_t* ring_tags, const int32_t* cell_dev, int add, const float* k, const float* v,
                                  void* stream) {
    if (ring_cells < 0 || (ring_cells > 0 && ((ring_cells & (ring_cells - 1)) != 0 || ring_tags == nullptr))) {
        halo::log::error("halo mistral5", "store_sparse_kv_fp8_dyn_ring: bad ring geometry cells=%d", ring_cells);
        std::abort();
    }
    store_kv_fp8_dyn_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(dev_rows, host_rows, kv_resident, ring_cells,
                                                                   ring_tags, cell_dev, add, k, v, 0.0f);
    check("store_sparse_kv_fp8_dyn_ring");
}

void store_sparse_kv_fp8_rows(const uint8_t* dev_rows, const uint8_t* host_rows, int64_t keep_cells, int64_t pos,
                              int rows, const float* k, const float* v, void* stream) {
    if (rows <= 0) return;
    store_kv_fp8_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(dev_rows, host_rows, keep_cells, 0,
                                                                                 nullptr, pos, rows, k, v, 0.0f);
    check("store_sparse_kv_fp8_rows");
}

void store_sparse_kv_fp8_rows_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int64_t keep_cells,
                                   int ring_cells, int32_t* ring_tags, int64_t pos, int rows, const float* k,
                                   const float* v, void* stream) {
    if (ring_cells < 0 || (ring_cells > 0 && ((ring_cells & (ring_cells - 1)) != 0 || ring_tags == nullptr))) {
        halo::log::error("halo mistral5", "store_sparse_kv_fp8_rows_ring: bad ring geometry cells=%d", ring_cells);
        std::abort();
    }
    if (rows <= 0) return;
    store_kv_fp8_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(dev_rows, host_rows, keep_cells,
                                                                                ring_cells, ring_tags, pos, rows, k, v,
                                                                                0.0f);
    check("store_sparse_kv_fp8_rows_ring");
}

bool store_sparse_kv_bf16_rows_ring(uint16_t* dev_k, uint16_t* dev_v, uint16_t* host_k, uint16_t* host_v,
                                    int kv_resident, int ring_cells, int32_t* ring_tags, int64_t pos, int rows,
                                    const float* k, const float* v, void* stream) {
    if (rows <= 0 || rows > 65535 || pos < 0 || pos > (int64_t) 0x7fffffff - rows || kv_resident < 0 ||
        ring_cells < 0 || (ring_cells > 0 && ((ring_cells & (ring_cells - 1)) != 0 || ring_tags == nullptr)) ||
        !dev_k || !dev_v || !k || !v)
        return false;
    if (pos + rows > kv_resident && (!host_k || !host_v)) return false;
    store_kv_bf16_rows_ring_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        dev_k, dev_v, host_k, host_v, kv_resident, ring_cells, ring_tags, pos, rows, k, v);
    check("store_sparse_kv_bf16_rows_ring");
    return true;
}

bool store_sparse_kv_fp8_rows_dyn_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int kv_resident,
                                       int ring_cells, int32_t* ring_tags, const int32_t* pos_dev, int base_off,
                                       int rows, const float* k, const float* v, void* stream) {
    if (rows <= 0 || rows > 65535 || base_off < 0 || kv_resident < 0 || ring_cells < 0 ||
        (ring_cells > 0 && ((ring_cells & (ring_cells - 1)) != 0 || ring_tags == nullptr)) ||
        !dev_rows || !pos_dev || !k || !v)
        return false;
    store_kv_fp8_rows_dyn_ring_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        dev_rows, host_rows, kv_resident, ring_cells, ring_tags, pos_dev, base_off, rows, k, v, 0.0f);
    check("store_sparse_kv_fp8_rows_dyn_ring");
    return true;
}

void sparse_attn_fp8(const float* q, const uint8_t* cache_rows, const int32_t* idx, int k, int heads, float scale,
                     float* out, void* stream) {
    if (k <= 0 || k > 2048) {
        halo::log::error("halo mistral5", "sparse_attn_fp8: bad geometry k=%d", k);
        std::abort();
    }
    sparse_attn_fp8_kernel<<<heads, 256, 0, (cudaStream_t) stream>>>(q, cache_rows, idx, k, heads, scale, out);
    check("sparse_attn_fp8");
}

void sparse_attn_fp8_batch(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride, const int32_t* idx,
                           int k, int n_rows, int heads, float scale, float* out, void* stream) {
    if (k <= 0 || k > 2048 || n_rows <= 0 || n_rows > 65535 || heads <= 0 || cache_row_stride < 0 ||
        !q || !cache_rows || !idx || !out) {
        halo::log::error("halo mistral5", "sparse_attn_fp8_batch: bad geometry k=%d rows=%d heads=%d", k, n_rows, heads);
        std::abort();
    }
    if (n_rows >= 64 && heads % 8 == 0 && !ensure_sparse_attn_fp8_tile_attr()) {
        halo::log::error("halo mistral5", "sparse_attn_fp8_batch: shared memory request failed");
        std::abort();
    }
    launch_sparse_attn_fp8_batch(q, cache_rows, cache_row_stride, idx, k, nullptr, n_rows, heads, scale, out,
                                 stream);
    check("sparse_attn_fp8_batch");
}

void sparse_attn_fp8_split(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride, const int32_t* idx,
                           int k, int n_rows, int heads, float scale, float* partial_out, float* partial_m,
                           float* partial_l, int splits, float* out, void* stream) {
    if (k <= 0 || k > 2048 || n_rows <= 0 || n_rows > 65535 || heads <= 0 || cache_row_stride < 0 || splits < 1 ||
        splits > 16 || !q || !cache_rows || !idx || !partial_out || !partial_m || !partial_l || !out) {
        halo::log::error("halo mistral5", "sparse_attn_fp8_split: bad geometry k=%d rows=%d heads=%d splits=%d", k,
                         n_rows, heads, splits);
        std::abort();
    }
    launch_sparse_attn_fp8_split(q, Fp8Span{cache_rows, cache_row_stride, idx, k, nullptr}, n_rows, heads, scale,
                                 partial_out, partial_m, partial_l, splits, out, stream);
}

void sparse_attn_fp8_sessions(const float* q, const SparseFp8Batch& batch, int n_rows, int heads, float scale,
                              float* partial_out, float* partial_m, float* partial_l, int splits, float* out, void* stream) {
    if (n_rows < 1 || n_rows > (int) std::size(batch.row) || heads < 1 || splits < 2 || splits > 16) {
        halo::log::error("halo mistral5", "sparse_attn_fp8_sessions: bad geometry");
        std::abort();
    }
    for (int i = 0; i < n_rows; ++i) {
        const auto& r = batch.row[i];
        if (!r.cache || !r.indices || r.count < 1 || r.count > 2048) {
            halo::log::error("halo mistral5", "sparse_attn_fp8_sessions: invalid row %d", i);
            std::abort();
        }
    }
    launch_sparse_attn_fp8_split(q, batch, n_rows, heads, scale, partial_out, partial_m, partial_l, splits, out, stream);
}

bool sparse_attn_fp8_dyn_k(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride,
                           const int32_t* idx, const int32_t* k_dev, int n_rows, int heads, float scale,
                           float* out, void* stream, int splits, float* partial_out, float* partial_m,
                           float* partial_l) {
    if (!q || !cache_rows || !idx || !k_dev || !out || n_rows <= 0 || n_rows > 65535 || heads <= 0 ||
        cache_row_stride < 0 || splits < 1 || splits > 16)
        return false;
    if (splits == 1) {
        if (n_rows >= 64 && heads % 8 == 0 && !ensure_sparse_attn_fp8_tile_attr()) return false;
        launch_sparse_attn_fp8_batch(q, cache_rows, cache_row_stride, idx, 0, k_dev, n_rows, heads, scale, out,
                                     stream);
        check("sparse_attn_fp8_dyn_k");
        return true;
    }
    if (!partial_out || !partial_m || !partial_l) return false;
    launch_sparse_attn_fp8_split(q, Fp8Span{cache_rows, cache_row_stride, idx, 0, k_dev}, n_rows, heads, scale,
                                 partial_out, partial_m, partial_l, splits, out, stream);
    return true;
}

void sparse_attn_fp8_online(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride, const int32_t* idx,
                            int k, int n_rows, int heads, float scale, float* out, void* stream) {
    if (k <= 0 || k > 2048 || n_rows <= 0 || n_rows > 65535 || heads <= 0 || heads % 8 != 0 ||
        cache_row_stride < 0 || !q || !cache_rows || !idx || !out) {
        halo::log::error("halo mistral5",
                         "sparse_attn_fp8_online: bad geometry k=%d rows=%d heads=%d stride=%lld", k, n_rows, heads,
                         (long long) cache_row_stride);
        std::abort();
    }
    if (heads != kOnlineHeads) {
        halo::log::error("halo mistral5", "sparse_attn_fp8_online: unsupported heads=%d", heads);
        std::abort();
    }
    sparse_attn_fp8_online_tc1_kernel<false><<<dim3((unsigned) n_rows, 1), 256, kSingleSmemBytes,
                                                (cudaStream_t) stream>>>(
        q, cache_rows, cache_row_stride, nullptr, 0, 0, nullptr, idx, k, heads, scale, out, 1, nullptr, nullptr,
        nullptr);
    check("sparse_attn_fp8_online");
}

void sparse_attn_fp8_online_split(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride,
                                  const int32_t* idx, int k, int n_rows, int heads, float scale,
                                  float* partial_out, float* partial_m, float* partial_l, int splits, float* out,
                                  void* stream) {
    if (k <= 0 || k > 2048 || n_rows <= 0 || n_rows > 65535 || heads != kOnlineHeads || splits <= 0 ||
        splits > 16 || cache_row_stride < 0 || !q || !cache_rows || !idx || !out || !partial_out || !partial_m ||
        !partial_l) {
        halo::log::error("halo mistral5",
                         "sparse_attn_fp8_online_split: bad geometry k=%d rows=%d heads=%d splits=%d", k, n_rows,
                         heads, splits);
        std::abort();
    }
    sparse_attn_fp8_online_tc1_kernel<false><<<dim3((unsigned) n_rows, (unsigned) splits), 256, kSingleSmemBytes,
                                                (cudaStream_t) stream>>>(
        q, cache_rows, cache_row_stride, nullptr, 0, 0, nullptr, idx, k, heads, scale, out, splits, partial_out,
        partial_m, partial_l);
    check("sparse_attn_fp8_online_split");
    sparse_attn_fp8_online_combine_kernel<<<dim3((unsigned) n_rows, (unsigned) heads), 256, 0,
                                            (cudaStream_t) stream>>>(partial_out, partial_m, partial_l, splits, out);
    check("sparse_attn_fp8_online_combine");
}

bool sparse_attn_fp8_online_split_cache(const float* q, const uint8_t* dev_rows, const uint8_t* host_rows,
                                        int prefix, int ring_cells, const int32_t* ring_tags, const int32_t* idx,
                                        int k, int n_rows, int heads, float scale, float* out, void* stream,
                                        int splits, float* partial_out, float* partial_m, float* partial_l) {
    if (!q || !dev_rows || !host_rows || !idx || !out || k <= 0 || k > 2048 || n_rows <= 0 || n_rows > 65535 ||
        heads != kOnlineHeads || prefix < 0 || ring_cells < 0 ||
        (ring_cells > 0 && ((ring_cells & (ring_cells - 1)) != 0 || ring_tags == nullptr)) || splits < 1 ||
        splits > 16 || (splits > 1 && (!partial_out || !partial_m || !partial_l)))
        return false;
    if (splits == 1) {
        sparse_attn_fp8_online_tc1_kernel<true><<<dim3((unsigned) n_rows, 1), 256, kSingleSmemBytes,
                                                   (cudaStream_t) stream>>>(
            q, dev_rows, 0, host_rows, prefix, ring_cells, ring_tags, idx, k, heads, scale, out, 1, nullptr, nullptr,
            nullptr);
        check("sparse_attn_fp8_online_split_cache");
        return true;
    }
    sparse_attn_fp8_online_tc1_kernel<true><<<dim3((unsigned) n_rows, (unsigned) splits), 256, kSingleSmemBytes,
                                               (cudaStream_t) stream>>>(
        q, dev_rows, 0, host_rows, prefix, ring_cells, ring_tags, idx, k, heads, scale, out, splits, partial_out,
        partial_m, partial_l);
    check("sparse_attn_fp8_online_split_cache");
    sparse_attn_fp8_online_combine_kernel<<<dim3((unsigned) n_rows, (unsigned) heads), 256, 0,
                                            (cudaStream_t) stream>>>(partial_out, partial_m, partial_l, splits, out);
    check("sparse_attn_fp8_online_split_cache combine");
    return true;
}

void quantize_indexer_q_fp8(const float* q, const float* weights, int n_tokens, int heads, float weights_scale,
                            float amax_floor, uint8_t* q_codes, float* weights_out, void* stream) {
    if (n_tokens <= 0 || heads <= 0) {
        halo::log::error("halo mistral5", "quantize_indexer_q_fp8: bad geometry tokens=%d heads=%d", n_tokens, heads);
        std::abort();
    }
    quantize_indexer_q_fp8_kernel<<<(unsigned) (n_tokens * heads), 128, 0, (cudaStream_t) stream>>>(
        q, weights, heads, weights_scale, amax_floor, q_codes, weights_out);
    check("quantize_indexer_q_fp8");
}

bool quantize_indexer_q_fp8_dyn(const float* q, const float* weights, const int32_t* pos_dev, int rows, int heads,
                                float weights_scale, float amax_floor, uint8_t* q_codes, float* weights_out,
                                void* stream) {
    if (rows <= 0 || rows > 65535 || heads <= 0 || (int64_t) rows * heads > 0x7fffffff || !q || !weights ||
        !pos_dev || !q_codes || !weights_out)
        return false;
    quantize_indexer_q_fp8_kernel<<<(unsigned) ((int64_t) rows * heads), 128, 0, (cudaStream_t) stream>>>(
        q, weights, heads, weights_scale, amax_floor, q_codes, weights_out);
    check("quantize_indexer_q_fp8_dyn");
    return true;
}

void store_indexer_k_norm_fp8(const float* k_raw, const uint16_t* norm_w, const uint16_t* norm_b, float eps,
                              float amax_floor, uint8_t* row, void* stream) {
    store_indexer_k_norm_fp8_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(k_raw, norm_w, norm_b, eps, amax_floor, row);
    check("store_indexer_k_norm_fp8");
}

void store_indexer_k_norm_fp8_dyn(uint8_t* base, const int32_t* cell_dev, int add, const float* raw,
                                  const uint16_t* norm_w, const uint16_t* norm_b, float eps, float amax_floor,
                                  void* stream) {
    store_indexer_k_norm_fp8_dyn_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(
        raw, norm_w, norm_b, eps, amax_floor, base, cell_dev, add);
    check("store_indexer_k_norm_fp8_dyn");
}

void store_indexer_k_norm_fp8_cell_mod(uint8_t* base, const int32_t* cell_dev, int add, int mod, const float* raw,
                                       const uint16_t* norm_w, const uint16_t* norm_b, float eps, float amax_floor,
                                       void* stream) {
    store_indexer_k_norm_fp8_cell_mod_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(
        raw, norm_w, norm_b, eps, amax_floor, base, cell_dev, add, mod);
    check("store_indexer_k_norm_fp8_cell_mod");
}

void store_indexer_k_norm_fp8_rows(uint8_t* base, int64_t pos, int rows, const float* raw, const uint16_t* norm_w,
                                   const uint16_t* norm_b, float eps, float amax_floor, void* stream) {
    if (rows <= 0) return;
    store_indexer_k_norm_fp8_rows_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        raw, norm_w, norm_b, eps, amax_floor, base, pos, rows);
    check("store_indexer_k_norm_fp8_rows");
}

bool store_indexer_k_norm_fp8_rows_dyn(uint8_t* base, const int32_t* pos_dev, int rows, const float* raw,
                                       const uint16_t* norm_w, const uint16_t* norm_b, float eps, float amax_floor,
                                       void* stream) {
    if (rows <= 0 || rows > 65535 || !base || !pos_dev || !raw || !norm_w || !norm_b) return false;
    store_indexer_k_norm_fp8_rows_dyn_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        raw, norm_w, norm_b, eps, amax_floor, base, pos_dev, rows);
    check("store_indexer_k_norm_fp8_rows_dyn");
    return true;
}

void indexer_scores_fp8(const uint8_t* q_codes, const float* weights_out, const uint8_t* cache_rows, int n, int heads,
                        int head_dim, float* scores, void* stream) {
    if (head_dim != 128 || heads <= 0 || n <= 0) {
        halo::log::error("halo mistral5", "indexer_scores_fp8: bad geometry n=%d heads=%d head_dim=%d", n, heads, head_dim);
        std::abort();
    }
    const unsigned grid = (unsigned) ((n + kScorePositions - 1) / kScorePositions);
    const size_t shmem = (size_t) heads * (size_t) head_dim * sizeof(float);
    indexer_scores_fp8_kernel<<<grid, kScoreThreads, shmem, (cudaStream_t) stream>>>(
        q_codes, weights_out, cache_rows, nullptr, n, heads, scores);
    check("indexer_scores_fp8");
}

void indexer_scores_fp8_dyn(const uint8_t* q_codes, const float* weights_out, const uint8_t* cache_rows,
                            const int32_t* pos_dev, int base_off, int heads, int head_dim, float* scores, void* stream) {
    if (head_dim != 128 || heads <= 0) {
        halo::log::error("halo mistral5", "indexer_scores_fp8_dyn: bad geometry heads=%d head_dim=%d", heads,
                         head_dim);
        std::abort();
    }
    const size_t shmem = (size_t) heads * (size_t) head_dim * sizeof(float);
    indexer_scores_fp8_kernel<<<1024, kScoreThreads, shmem, (cudaStream_t) stream>>>(
        q_codes, weights_out, cache_rows, pos_dev, base_off, heads, scores);
    check("indexer_scores_fp8_dyn");
}

void indexer_scores_fp8_rows(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                             int64_t w_row_stride, const uint8_t* cache_rows, int n_base, int n_inc, int n_rows,
                             int heads, int head_dim, float* scores, int64_t score_stride, void* stream) {
    if (head_dim != 128 || heads <= 0 || n_rows <= 0 || n_rows > 256 || n_base <= 0 || n_inc < 0 ||
        q_row_stride < (int64_t) heads * head_dim || w_row_stride < heads || score_stride < 0) {
        halo::log::error("halo mistral5",
                         "indexer_scores_fp8_rows: bad geometry n_rows=%d base=%d inc=%d heads=%d head_dim=%d",
                         n_rows, n_base, n_inc, heads, head_dim);
        std::abort();
    }
    if (heads == 4 && head_dim == 128 && n_rows >= 1) {
        indexer_scores_fp8_rows_tc(q_codes, weights_out, q_row_stride, w_row_stride, cache_rows, n_base, n_inc,
                                   n_rows, scores, score_stride, stream);
        return;
    }
    const int warps = 8, threads = warps * 32;
    const int n_max = n_base + (n_rows - 1) * n_inc;
    const dim3 grid((unsigned) ((n_max + warps - 1) / warps),
                    (unsigned) ((n_rows + kFp8QueryTile - 1) / kFp8QueryTile));
    const size_t shmem = (size_t) kFp8QueryTile * (size_t) heads * (size_t) head_dim * sizeof(float);
    indexer_scores_fp8_rows_kernel<<<grid, threads, shmem, (cudaStream_t) stream>>>(
        q_codes, weights_out, q_row_stride, w_row_stride, cache_rows, n_base, n_inc, n_rows, heads, head_dim,
        score_stride, scores);
    check("indexer_scores_fp8_rows");
}

void indexer_scores_fp8_rows_dyn(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                                 int64_t w_row_stride, const uint8_t* cache_rows, const int32_t* pos_dev,
                                 int base_off, int n_rows, int stride_off, int heads, int head_dim, float* scores,
                                 void* stream) {
    if (head_dim != 128 || heads <= 0 || n_rows <= 0 || n_rows > 256 ||
        q_row_stride < (int64_t) heads * head_dim || w_row_stride < heads) {
        halo::log::error("halo mistral5",
                         "indexer_scores_fp8_rows_dyn: bad geometry n_rows=%d heads=%d head_dim=%d", n_rows, heads,
                         head_dim);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const dim3 grid(1024, (unsigned) ((n_rows + kFp8QueryTile - 1) / kFp8QueryTile));
    const size_t shmem = (size_t) kFp8QueryTile * (size_t) heads * (size_t) head_dim * sizeof(float);
    indexer_scores_fp8_rows_dyn_kernel<<<grid, threads, shmem, (cudaStream_t) stream>>>(
        q_codes, weights_out, q_row_stride, w_row_stride, cache_rows, pos_dev, base_off, n_rows, stride_off, heads,
        head_dim, scores);
    check("indexer_scores_fp8_rows_dyn");
}

void mtp_indexer_scores_fp8_ring_dyn(const uint8_t* q_codes, const float* weights_out, const uint8_t* rows,
                                     const int32_t* cell_dev, int add, int window, int cells, float* scores,
                                     int32_t* npos_dev, void* stream) {
    if (cells <= 0 || window <= 0 || cells < window || cell_dev == nullptr) {
        halo::log::error("halo mistral5",
                         "mtp_indexer_scores_fp8_ring_dyn: bad geometry window=%d cells=%d", window, cells);
        std::abort();
    }
    const unsigned blocks = (unsigned) std::min<int64_t>((window + kScorePositions - 1) / kScorePositions, 1024);
    const size_t shmem = 4 * kIdxDim * sizeof(float);
    mtp_indexer_scores_fp8_ring_dyn_kernel<<<blocks, kScoreThreads, shmem, (cudaStream_t) stream>>>(
        q_codes, weights_out, rows, cell_dev, add, window, cells, scores, npos_dev);
    check("mtp_indexer_scores_fp8_ring_dyn");
}

void indexer_ring_add_mod_dyn(int32_t* idx, int n, const int32_t* cell_dev, int add, int window, int cells,
                              void* stream) {
    if (n <= 0 || cell_dev == nullptr || window <= 0 || cells < window) {
        halo::log::error("halo mistral5", "indexer_ring_add_mod_dyn: bad geometry n=%d window=%d cells=%d", n, window,
                         cells);
        std::abort();
    }
    const int blocks = (n + 255) / 256;
    indexer_ring_add_mod_dyn_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(idx, n, cell_dev, add, window, cells);
    check("indexer_ring_add_mod_dyn");
}

}  // namespace halo::models::mistral5::kernels
