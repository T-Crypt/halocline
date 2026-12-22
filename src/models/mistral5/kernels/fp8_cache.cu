// src/models/mistral5/kernels/fp8_cache.cu - reference FP8 sparse KV and indexer cache kernels (--kv fp8).
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::bf16_from_f32;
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

__device__ __forceinline__ float bf_round(float x) { return f32_from_bf16(bf16_from_f32(x)); }

__device__ __forceinline__ float e4m3_to_f32(uint8_t c) {
    const __half h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    return __half2float(h);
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

// One block of 256 threads writes one 528-byte row for token `pos`.
__global__ void store_kv_fp8_kernel(uint8_t* __restrict__ rows, int pos, const float* __restrict__ k,
                                    const float* __restrict__ v, float scale_floor) {
    const int tid = (int) threadIdx.x;   // 0..255
    uint8_t* row = rows + (size_t) pos * kKvRowBytes;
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
        s_quant[tid] = sk.quant;
        s_quant[2 + tid] = sv.quant;
    }
    __syncthreads();
    const int g = tid >> 7;
    row[tid] = f32_to_e4m3(kx * s_quant[g]);
    row[kKvDim + tid] = f32_to_e4m3(vx * s_quant[2 + g]);
}

__global__ void sparse_attn_fp8_kernel(const float* __restrict__ q, const uint8_t* __restrict__ rows,
                                       const int32_t* __restrict__ idx, int kk, int heads, float scale,
                                       float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float sq[256];
    __shared__ float ss[2048];
    __shared__ float probs[2048];
    __shared__ float red[8];
    __shared__ float sval;
    const int warp = tid >> 5, lane = tid & 31;
    sq[tid] = bf_round(q[h * kKvDim + tid]);
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
        const int p = idx[j];
        const uint8_t* row = rows + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0 = 0.0f, d1 = 0.0f;
        for (int d = 0; d < kKvGroup; ++d) {
            d0 += sq[d] * e4m3_to_f32(row[d]);
            d1 += sq[kKvGroup + d] * e4m3_to_f32(row[kKvGroup + d]);
        }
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
        const float e = expf(ss[j] - mx);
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
    for (int j = tid; j < kk; j += 256) probs[j] = ss[j] * inv;
    __syncthreads();
    const int g = tid >> 7;
    float acc = 0.0f;
    for (int j = 0; j < kk; ++j) {
        const int p = idx[j];
        const uint8_t* row = rows + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        acc += probs[j] * sc[2 + g] * e4m3_to_f32(row[kKvDim + tid]);
    }
    out[h * kKvDim + tid] = acc;
}

__global__ void sparse_attn_fp8_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ rows,
                                             int64_t cache_row_stride, const int32_t* __restrict__ idx, int kk_base,
                                             int heads, float scale, float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int row_id = (int) blockIdx.y;
    const int kk = min(kk_base + row_id, 2048);
    const float* qr = q + (size_t) row_id * (size_t) heads * kKvDim;
    const int32_t* idxr = idx + (size_t) row_id * 2048;
    float* outr = out + (size_t) row_id * (size_t) heads * kKvDim;
    const uint8_t* cache = rows + (size_t) row_id * (size_t) cache_row_stride;
    const int tid = (int) threadIdx.x;
    __shared__ float sq[256];
    __shared__ float ss[2048];
    __shared__ float probs[2048];
    __shared__ float red[8];
    __shared__ float sval;
    const int warp = tid >> 5, lane = tid & 31;
    sq[tid] = bf_round(qr[h * kKvDim + tid]);
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0 = 0.0f, d1 = 0.0f;
        for (int d = 0; d < kKvGroup; ++d) {
            d0 += sq[d] * e4m3_to_f32(row[d]);
            d1 += sq[kKvGroup + d] * e4m3_to_f32(row[kKvGroup + d]);
        }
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
        const float e = expf(ss[j] - mx);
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
    for (int j = tid; j < kk; j += 256) probs[j] = ss[j] * inv;
    __syncthreads();
    const int g = tid >> 7;
    float acc = 0.0f;
    for (int j = 0; j < kk; ++j) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        acc += probs[j] * sc[2 + g] * e4m3_to_f32(row[kKvDim + tid]);
    }
    outr[h * kKvDim + tid] = acc;
}

template <int G>
__global__ void __launch_bounds__(256) sparse_attn_fp8_tile_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ rows, int64_t cache_row_stride,
    const int32_t* __restrict__ idx, int kk_base, int heads, float scale, float* __restrict__ out) {
    const int hb = (int) blockIdx.x * G;
    const int row_id = (int) blockIdx.y;
    const int kk = min(kk_base + row_id, 2048);
    const float* qr = q + (size_t) row_id * (size_t) heads * kKvDim;
    const int32_t* idxr = idx + (size_t) row_id * 2048;
    float* outr = out + (size_t) row_id * (size_t) heads * kKvDim;
    const uint8_t* cache = rows + (size_t) row_id * (size_t) cache_row_stride;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    extern __shared__ float sh[];
    float* sq = sh;
    float* ss = sh + G * kKvDim;
    __shared__ float red[8];
    __shared__ float sval;
#pragma unroll
    for (int g = 0; g < G; ++g) sq[g * kKvDim + tid] = bf_round(qr[(hb + g) * kKvDim + tid]);
    __syncthreads();
    for (int j = tid; j < kk; j += 256) {
        const int p = idxr[j];
        const uint8_t* row = cache + (size_t) p * kKvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 2 * kKvDim);
        float d0[G], d1[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            d0[g] = 0.0f;
            d1[g] = 0.0f;
        }
        for (int d = 0; d < kKvGroup; ++d) {
            const float k0 = e4m3_to_f32(row[d]);
            const float k1 = e4m3_to_f32(row[kKvGroup + d]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                d0[g] += sq[g * kKvDim + d] * k0;
                d1[g] += sq[g * kKvDim + kKvGroup + d] * k1;
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) ss[g * 2048 + j] = (d0[g] * sc[0] + d1[g] * sc[1]) * scale;
    }
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        float* sg = ss + (size_t) g * 2048;
        float m = -3.402823466e+38f;
        for (int j = tid; j < kk; j += 256) m = fmaxf(m, sg[j]);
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
            const float e = expf(sg[j] - mx);
            sg[j] = e;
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
        for (int j = tid; j < kk; j += 256) sg[j] = sg[j] * inv;
        __syncthreads();
    }
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.0f;
    const int vg = tid >> 7;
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

__global__ void quantize_indexer_q_fp8_kernel(const float* __restrict__ q, const float* __restrict__ weights,
                                              int heads, float weights_scale, float amax_floor,
                                              uint8_t* __restrict__ q_codes, float* __restrict__ weights_out) {
    const int block = (int) blockIdx.x;    // token * heads + head
    const int token = block / heads, head = block % heads;
    const int tid = (int) threadIdx.x;     // 0..127
    const float x = bf_round(q[(size_t) block * kIdxDim + tid]);
    __shared__ float red[4];
    __shared__ float s_quant;
    float mk = warp_max(fabsf(x));
    if ((tid & 31) == 0) red[tid >> 5] = mk;
    __syncthreads();
    if (tid == 0) {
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

__global__ void store_indexer_k_norm_fp8_kernel(const float* __restrict__ raw, const uint16_t* __restrict__ w,
                                                const uint16_t* __restrict__ b, float eps, float amax_floor,
                                                uint8_t* __restrict__ row) {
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
    __syncthreads();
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

__global__ void indexer_scores_fp8_kernel(const uint8_t* __restrict__ q_codes, const float* __restrict__ weights_out,
                                          const uint8_t* __restrict__ rows, int n, int heads, int head_dim,
                                          float* __restrict__ scores) {
    extern __shared__ float s_q[];
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < heads * head_dim; i += (int) blockDim.x) s_q[i] = e4m3_to_f32(q_codes[i]);
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int s = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (s >= n) return;
    const uint8_t* row = rows + (size_t) s * kIdxRowBytes;
    const float kscale = reinterpret_cast<const float*>(row + kIdxDim)[0];
    float kv[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) kv[w] = e4m3_to_f32(row[w * 32 + lane]);
    float total = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float part = warp_sum(s_q[h * head_dim + w * 32 + lane] * kv[w]);
            if (lane == 0) dot += part;
        }
        if (lane == 0) total += fmaxf(dot * kscale, 0.0f) * weights_out[h];
    }
    if (lane == 0) scores[s] = total;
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
    const float kscale = reinterpret_cast<const float*>(row + kIdxDim)[0];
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
    if (n_rows >= 64 && heads % 8 == 0) {
        constexpr size_t shmem = (size_t) 8 * (kKvDim + 2048) * sizeof(float);
        static bool attr_set = false;
        if (!attr_set) {
            if (cudaFuncSetAttribute(sparse_attn_fp8_tile_kernel<8>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shmem) != cudaSuccess) {
                halo::log::error("halo mistral5", "sparse_attn_fp8_batch: shared memory request failed");
                std::abort();
            }
            attr_set = true;
        }
        sparse_attn_fp8_tile_kernel<8><<<dim3((unsigned) (heads / 8), (unsigned) n_rows), 256, shmem,
                                          (cudaStream_t) stream>>>(q, cache_rows, cache_row_stride, idx, k, heads,
                                                                   scale, out);
    } else if (n_rows >= 32 && heads % 4 == 0) {
        constexpr size_t shmem = (size_t) 4 * (kKvDim + 2048) * sizeof(float);
        sparse_attn_fp8_tile_kernel<4><<<dim3((unsigned) (heads / 4), (unsigned) n_rows), 256, shmem,
                                          (cudaStream_t) stream>>>(q, cache_rows, cache_row_stride, idx, k, heads,
                                                                   scale, out);
    } else if (n_rows >= 8 && heads % 2 == 0) {
        constexpr size_t shmem = (size_t) 2 * (kKvDim + 2048) * sizeof(float);
        sparse_attn_fp8_tile_kernel<2><<<dim3((unsigned) (heads / 2), (unsigned) n_rows), 256, shmem,
                                          (cudaStream_t) stream>>>(q, cache_rows, cache_row_stride, idx, k, heads,
                                                                   scale, out);
    }
    else
        sparse_attn_fp8_batch_kernel<<<dim3((unsigned) heads, (unsigned) n_rows), 256, 0,
                                        (cudaStream_t) stream>>>(q, cache_rows, cache_row_stride, idx, k, heads, scale,
                                                                 out);
    check("sparse_attn_fp8_batch");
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

void store_indexer_k_norm_fp8(const float* k_raw, const uint16_t* norm_w, const uint16_t* norm_b, float eps,
                              float amax_floor, uint8_t* row, void* stream) {
    store_indexer_k_norm_fp8_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(k_raw, norm_w, norm_b, eps, amax_floor, row);
    check("store_indexer_k_norm_fp8");
}

void indexer_scores_fp8(const uint8_t* q_codes, const float* weights_out, const uint8_t* cache_rows, int n, int heads,
                        int head_dim, float* scores, void* stream) {
    if (head_dim != 128 || heads <= 0 || n <= 0) {
        halo::log::error("halo mistral5", "indexer_scores_fp8: bad geometry n=%d heads=%d head_dim=%d", n, heads, head_dim);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const unsigned grid = (unsigned) ((n + warps - 1) / warps);
    const size_t shmem = (size_t) heads * (size_t) head_dim * sizeof(float);
    indexer_scores_fp8_kernel<<<grid, threads, shmem, (cudaStream_t) stream>>>(q_codes, weights_out, cache_rows, n, heads,
                                                                             head_dim, scores);
    check("indexer_scores_fp8");
}

void indexer_scores_fp8_rows(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                             int64_t w_row_stride, const uint8_t* cache_rows, int n_base, int n_inc, int n_rows,
                             int heads, int head_dim, float* scores, int64_t score_stride, void* stream) {
    if (head_dim != 128 || heads <= 0 || n_rows <= 0 || n_rows > 128 || n_base <= 0 || n_inc < 0 ||
        q_row_stride < (int64_t) heads * head_dim || w_row_stride < heads || score_stride < 0) {
        halo::log::error("halo mistral5",
                         "indexer_scores_fp8_rows: bad geometry n_rows=%d base=%d inc=%d heads=%d head_dim=%d",
                         n_rows, n_base, n_inc, heads, head_dim);
        std::abort();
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

}  // namespace halo::models::mistral5::kernels
