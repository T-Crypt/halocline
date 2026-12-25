// src/models/mistral5/kernels/ops.cu - elementwise, recurrence and attention kernels for mistral5.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/q8_1_finite.hpp"
#include "halo/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace halo::models::mistral5::kernels {
namespace {

__device__ __forceinline__ float bf_to_f(uint16_t h) { return ::halo::kernels::f32_from_bf16(h); }
__device__ __forceinline__ uint16_t f_to_bf(float x) { return ::halo::kernels::native_bf16_from_f32(x); }
__device__ __forceinline__ float bf_round(float x) { return bf_to_f(f_to_bf(x)); }

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);

// Same arithmetic and warp order as iq_kernels.cu's quantize_q8_1_kernel for one 32-value block held by a warp.
__device__ __forceinline__ void q8_store_lane(float xi, Q81Block* __restrict__ dst, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = ::halo::kernels::q8_1_finite(amax / 127.0f);
    dst->qs[lane] = ::halo::kernels::q8_1_quant(xi, d, amax);
    if (lane == 0) dst->ds = ::halo::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void q8_quant_shared(const float* __restrict__ src, int n_blocks, Q81Block* __restrict__ dst,
                                                int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    for (int b = warp; b < n_blocks; b += 8) q8_store_lane(src[b * 32 + lane], dst + b, lane);
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

inline GdpBatch make_gdp_batch(const GdpBatchSeg* segs, int nseg) {
    GdpBatch batch{};
    batch.nseg = nseg;
    for (int i = 0; i < nseg; ++i) batch.seg[i] = segs[i];
    return batch;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float silence_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ---- embedding
__global__ void embed_kernel(const uint16_t* __restrict__ table, int32_t token, int H, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= H) return;
    out[i] = bf_to_f(table[(size_t) token * H + i]);
}

__global__ void embed_dev_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ token, int H,
                                 float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= H) return;
    out[i] = bf_to_f(table[(size_t) (*token) * H + i]);
}

__global__ void residual_add_kernel(const float* __restrict__ a, const float* __restrict__ b, int n, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

template <typename T>
__global__ void wide_init_kernel(const T* __restrict__ embed, int H, uint16_t* __restrict__ streams) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= H) return;
    const size_t row = blockIdx.y;
    streams += row * 3 * H;
    uint16_t v;
    if constexpr (std::is_same_v<T, float>) v = f_to_bf(embed[row * H + i]);
    else v = f_to_bf(bf_to_f(embed[row * H + i]));
    streams[(size_t) 0 * H + i] = v;
    streams[(size_t) 1 * H + i] = v;
    streams[(size_t) 2 * H + i] = v;
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int n, float eps,
                               float* __restrict__ out) {
    __shared__ float red[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    float sq = 0.f;
    for (int i = tid; i < n; i += nt) sq += x[i] * x[i];
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) n + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += nt) out[i] = x[i] * inv * bf_to_f(w[i]);
}

__global__ void rmsnorm_vec_q8_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int n, float eps,
                                      float* __restrict__ out, Q81Block* __restrict__ q8_out) {
    __shared__ float red[8];
    extern __shared__ float s_out[];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    float sq = 0.f;
    for (int i = tid; i < n; i += nt) sq += x[i] * x[i];
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) n + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += nt) {
        const float v = x[i] * inv * bf_to_f(w[i]);
        out[i] = v;
        s_out[i] = v;
    }
    __syncthreads();
    q8_quant_shared(s_out, n / 32, q8_out, tid);
}

// ---- wide residual read + RMSNorm
__global__ void wide_read_kernel(const uint16_t* __restrict__ streams, const uint16_t* __restrict__ read_logit,
                                 const uint16_t* __restrict__ norm_w, int H, float eps, float* __restrict__ out) {
    streams += (size_t) blockIdx.x * 3 * H;
    out += (size_t) blockIdx.x * H;
    extern __shared__ float smem[];
    float* buf = smem;           // H floats
    __shared__ float red[8];
    __shared__ float s_fac[3];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    if (tid == 0) {
        for (int s = 0; s < 3; ++s)
            s_fac[s] = bf_round(silence_sigmoid(bf_to_f(read_logit[s])));
    }
    __syncthreads();
    float fac[3];
    for (int s = 0; s < 3; ++s) fac[s] = s_fac[s];
    float sq = 0.f;
    for (int i = tid; i < H; i += nt) {
        float v = 0.f;
        for (int s = 0; s < 3; ++s) v += fac[s] * bf_to_f(streams[(size_t) s * H + i]);
        buf[i] = v;
        sq += v * v;
    }
    // block sum (blockDim 256)
    sq = warp_sum(sq);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < (int) (nt >> 5); ++w) total += red[w];
        red[0] = rsqrtf(total / (float) H + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < H; i += nt) out[i] = buf[i] * inv * bf_to_f(norm_w[i]);
}

__device__ __forceinline__ float4 bf16x4_to_float4(uint2 v) {
    return make_float4(bf_to_f((uint16_t) (v.x & 0xFFFFu)), bf_to_f((uint16_t) (v.x >> 16)),
                       bf_to_f((uint16_t) (v.y & 0xFFFFu)), bf_to_f((uint16_t) (v.y >> 16)));
}

__device__ __forceinline__ uint2 float4_to_bf16x4(float4 v) {
    return make_uint2((uint32_t) f_to_bf(v.x) | ((uint32_t) f_to_bf(v.y) << 16),
                      (uint32_t) f_to_bf(v.z) | ((uint32_t) f_to_bf(v.w) << 16));
}

template <int H>
__device__ __forceinline__ void wide_read_fixed_compute(const uint16_t* __restrict__ streams,
                                                        const uint16_t* __restrict__ norm_w, float eps,
                                                        float* __restrict__ out, float* red, const float fac[3],
                                                        int tid, float* __restrict__ s_out = nullptr) {
    static_assert(H % 1024 == 0);
    constexpr int kChunks = H / (256 * 4);
    float vals[kChunks * 4];
    float sq = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int base = (tid + c * 256) * 4;
        const float4 v0 = bf16x4_to_float4(*reinterpret_cast<const uint2*>(streams + base));
        const float4 v1 = bf16x4_to_float4(*reinterpret_cast<const uint2*>(streams + H + base));
        const float4 v2 = bf16x4_to_float4(*reinterpret_cast<const uint2*>(streams + 2 * H + base));
        const float x[3][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}, {v2.x, v2.y, v2.z, v2.w}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = 0.f;
            for (int s = 0; s < 3; ++s) v += fac[s] * x[s][j];
            vals[c * 4 + j] = v;
            sq += v * v;
        }
    }
    sq = warp_sum(sq);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += red[w];
        red[0] = rsqrtf(total / (float) H + eps);
    }
    __syncthreads();
    const float inv = red[0];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int base = (tid + c * 256) * 4;
        const float4 nw = bf16x4_to_float4(*reinterpret_cast<const uint2*>(norm_w + base));
        const float n[4] = {nw.x, nw.y, nw.z, nw.w};
        float4 o;
        o.x = vals[c * 4] * inv * n[0];
        o.y = vals[c * 4 + 1] * inv * n[1];
        o.z = vals[c * 4 + 2] * inv * n[2];
        o.w = vals[c * 4 + 3] * inv * n[3];
        *reinterpret_cast<float4*>(out + base) = o;
        if (s_out != nullptr) *reinterpret_cast<float4*>(s_out + base) = o;
    }
}

template <int H>
__device__ __forceinline__ void wide_write_fixed_compute(uint16_t* __restrict__ streams,
                                                         const float* __restrict__ update,
                                                         const float* __restrict__ add, const float wfac[3],
                                                         const float rfac[3], int tid) {
    static_assert(H % 1024 == 0);
    constexpr int kChunks = H / (256 * 4);
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int base = (tid + c * 256) * 4;
        const float4 u = *reinterpret_cast<const float4*>(update + base);
        float4 up = u;
        if (add != nullptr) {
            const float4 a = *reinterpret_cast<const float4*>(add + base);
            up.x += a.x;
            up.y += a.y;
            up.z += a.z;
            up.w += a.w;
        }
        const float ups[4] = {bf_round(up.x), bf_round(up.y), bf_round(up.z), bf_round(up.w)};
        for (int s = 0; s < 3; ++s) {
            uint16_t* sp = streams + (size_t) s * H + base;
            const float4 old = bf16x4_to_float4(*reinterpret_cast<const uint2*>(sp));
            const float oldv[4] = {old.x, old.y, old.z, old.w};
            float4 nv;
            nv.x = ups[0] * wfac[s] + oldv[0] * rfac[s];
            nv.y = ups[1] * wfac[s] + oldv[1] * rfac[s];
            nv.z = ups[2] * wfac[s] + oldv[2] * rfac[s];
            nv.w = ups[3] * wfac[s] + oldv[3] * rfac[s];
            *reinterpret_cast<uint2*>(sp) = float4_to_bf16x4(nv);
        }
    }
}

template <int H>
__device__ __forceinline__ void wide_write_fixed_to_regs(uint16_t* __restrict__ streams,
                                                         const float* __restrict__ update,
                                                         const float* add, const float wfac[3],
                                                         const float rfac[3], int tid,
                                                         uint2 (&upd)[3][H / (256 * 4)]) {
    static_assert(H % 1024 == 0);
    constexpr int kChunks = H / (256 * 4);
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int base = (tid + c * 256) * 4;
        const float4 u = *reinterpret_cast<const float4*>(update + base);
        float4 up = u;
        if (add != nullptr) {
            const float4 a = *reinterpret_cast<const float4*>(add + base);
            up.x += a.x;
            up.y += a.y;
            up.z += a.z;
            up.w += a.w;
        }
        const float ups[4] = {bf_round(up.x), bf_round(up.y), bf_round(up.z), bf_round(up.w)};
        for (int s = 0; s < 3; ++s) {
            uint16_t* sp = streams + (size_t) s * H + base;
            const float4 old = bf16x4_to_float4(*reinterpret_cast<const uint2*>(sp));
            const float oldv[4] = {old.x, old.y, old.z, old.w};
            float4 nv;
            nv.x = ups[0] * wfac[s] + oldv[0] * rfac[s];
            nv.y = ups[1] * wfac[s] + oldv[1] * rfac[s];
            nv.z = ups[2] * wfac[s] + oldv[2] * rfac[s];
            nv.w = ups[3] * wfac[s] + oldv[3] * rfac[s];
            const uint2 packed = float4_to_bf16x4(nv);
            *reinterpret_cast<uint2*>(sp) = packed;
            upd[s][c] = packed;
        }
    }
}

template <int H>
__device__ __forceinline__ void wide_read_regs_compute(const uint2 (&upd)[3][H / (256 * 4)],
                                                        const uint16_t* __restrict__ norm_w, float eps,
                                                        float* out, float* red, const float fac[3],
                                                        int tid, float* __restrict__ s_out = nullptr) {
    static_assert(H % 1024 == 0);
    constexpr int kChunks = H / (256 * 4);
    float vals[kChunks * 4];
    float sq = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const float4 v0 = bf16x4_to_float4(upd[0][c]);
        const float4 v1 = bf16x4_to_float4(upd[1][c]);
        const float4 v2 = bf16x4_to_float4(upd[2][c]);
        const float x[3][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}, {v2.x, v2.y, v2.z, v2.w}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = 0.f;
            for (int s = 0; s < 3; ++s) v += fac[s] * x[s][j];
            vals[c * 4 + j] = v;
            sq += v * v;
        }
    }
    sq = warp_sum(sq);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += red[w];
        red[0] = rsqrtf(total / (float) H + eps);
    }
    __syncthreads();
    const float inv = red[0];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int base = (tid + c * 256) * 4;
        const float4 nw = bf16x4_to_float4(*reinterpret_cast<const uint2*>(norm_w + base));
        const float n[4] = {nw.x, nw.y, nw.z, nw.w};
        float4 o;
        o.x = vals[c * 4] * inv * n[0];
        o.y = vals[c * 4 + 1] * inv * n[1];
        o.z = vals[c * 4 + 2] * inv * n[2];
        o.w = vals[c * 4 + 3] * inv * n[3];
        *reinterpret_cast<float4*>(out + base) = o;
        if (s_out != nullptr) *reinterpret_cast<float4*>(s_out + base) = o;
    }
}

template <int H, bool QUANT>
__global__ void wide_read_fixed_kernel(const uint16_t* __restrict__ streams, const uint16_t* __restrict__ read_logit,
                                       const uint16_t* __restrict__ norm_w, float eps, float* __restrict__ out,
                                       Q81Block* __restrict__ q8_out) {
    streams += (size_t) blockIdx.x * 3 * H;
    out += (size_t) blockIdx.x * H;
    if constexpr (QUANT) q8_out += (size_t) blockIdx.x * (H / 32);
    __shared__ float red[8];
    __shared__ float s_fac[3];
    alignas(16) __shared__ float s_out[QUANT ? H : 1];
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        for (int s = 0; s < 3; ++s)
            s_fac[s] = bf_round(silence_sigmoid(bf_to_f(read_logit[s])));
    }
    __syncthreads();
    const float fac[3] = {s_fac[0], s_fac[1], s_fac[2]};
    wide_read_fixed_compute<H>(streams, norm_w, eps, out, red, fac, tid, QUANT ? s_out : nullptr);
    if constexpr (QUANT) {
        __syncthreads();
        q8_quant_shared(s_out, H / 32, q8_out, tid);
    }
}

__global__ void wide_write_kernel(uint16_t* __restrict__ streams, const float* __restrict__ update,
                                  const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit, int H,
                                  float max_forget, const float* __restrict__ add) {
    const int tid = (int) threadIdx.x;
    const int i = (int) blockIdx.x * (int) blockDim.x + tid;
    __shared__ float sw[3], sr[3];
    if (tid == 0) {
        for (int s = 0; s < 3; ++s) {
            sw[s] = bf_round(2.f * silence_sigmoid(bf_to_f(write_logit[s])));
            sr[s] = bf_round(1.f - max_forget * silence_sigmoid(-bf_to_f(retention_logit[s])));
        }
    }
    __syncthreads();
    if (i >= H) return;
    streams += (size_t) blockIdx.y * 3 * H;
    const size_t idx = (size_t) blockIdx.y * H + i;
    float up = update[idx];
    if (add != nullptr) up += add[idx];
    up = bf_round(up);
    for (int s = 0; s < 3; ++s) {
        const float old = bf_to_f(streams[(size_t) s * H + i]);
        streams[(size_t) s * H + i] = f_to_bf(up * sw[s] + old * sr[s]);
    }
}

template <int H>
__global__ void wide_write_fixed_kernel(uint16_t* __restrict__ streams, const float* __restrict__ update,
                                        const uint16_t* __restrict__ write_logit,
                                        const uint16_t* __restrict__ retention_logit, float max_forget,
                                        const float* __restrict__ add) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    streams += (size_t) row * 3 * H;
    update += (size_t) row * H;
    if (add != nullptr) add += (size_t) row * H;
    __shared__ float sw[3], sr[3];
    if (tid == 0) {
        for (int s = 0; s < 3; ++s) {
            sw[s] = bf_round(2.f * silence_sigmoid(bf_to_f(write_logit[s])));
            sr[s] = bf_round(1.f - max_forget * silence_sigmoid(-bf_to_f(retention_logit[s])));
        }
    }
    __syncthreads();
    const float wfac[3] = {sw[0], sw[1], sw[2]};
    const float rfac[3] = {sr[0], sr[1], sr[2]};
    wide_write_fixed_compute<H>(streams, update, add, wfac, rfac, tid);
}

template <int H, bool QUANT>
__global__ void wide_write_read_fixed_kernel(uint16_t* __restrict__ streams, const float* __restrict__ update,
                                             const uint16_t* __restrict__ write_logit,
                                             const uint16_t* __restrict__ retention_logit, float max_forget,
                                             const float* add,
                                             const uint16_t* __restrict__ next_read_logit,
                                             const uint16_t* __restrict__ next_norm_w, float eps,
                                             float* next_out, Q81Block* __restrict__ q8_out,
                                             const uint16_t* __restrict__ next2_read_logit,
                                             const uint16_t* __restrict__ next2_norm_w,
                                             float* next2_out, Q81Block* __restrict__ q8_out2) {
    static_assert(H % 1024 == 0);
    constexpr int kChunks = H / (256 * 4);
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    streams += (size_t) row * 3 * H;
    update += (size_t) row * H;
    if (add != nullptr) add += (size_t) row * H;
    next_out += (size_t) row * H;
    if (next2_out != nullptr) next2_out += (size_t) row * H;
    if constexpr (QUANT) {
        if (q8_out != nullptr) q8_out += (size_t) row * (H / 32);
        if (q8_out2 != nullptr) q8_out2 += (size_t) row * (H / 32);
    }
    __shared__ float red[8];
    __shared__ float sw[3], sr[3], sf[3], sf2[3];
    alignas(16) __shared__ float s_out[QUANT ? H : 1];
    if (tid == 0) {
        for (int s = 0; s < 3; ++s) {
            sw[s] = bf_round(2.f * silence_sigmoid(bf_to_f(write_logit[s])));
            sr[s] = bf_round(1.f - max_forget * silence_sigmoid(-bf_to_f(retention_logit[s])));
            sf[s] = bf_round(silence_sigmoid(bf_to_f(next_read_logit[s])));
        }
        if (next2_out != nullptr) {
            for (int s = 0; s < 3; ++s)
                sf2[s] = bf_round(silence_sigmoid(bf_to_f(next2_read_logit[s])));
        }
    }
    __syncthreads();
    const float wfac[3] = {sw[0], sw[1], sw[2]};
    const float rfac[3] = {sr[0], sr[1], sr[2]};
    uint2 upd[3][kChunks];
    wide_write_fixed_to_regs<H>(streams, update, add, wfac, rfac, tid, upd);
    const float fac[3] = {sf[0], sf[1], sf[2]};
    float* s_first = nullptr;
    if constexpr (QUANT) {
        if (q8_out != nullptr) s_first = s_out;
    }
    wide_read_regs_compute<H>(upd, next_norm_w, eps, next_out, red, fac, tid, s_first);
    if constexpr (QUANT) {
        if (q8_out != nullptr) {
            __syncthreads();
            q8_quant_shared(s_out, H / 32, q8_out, tid);
        }
    }
    if (next2_out != nullptr) {
        __syncthreads();
        const float fac2[3] = {sf2[0], sf2[1], sf2[2]};
        float* s_second = nullptr;
        if constexpr (QUANT) {
            if (q8_out2 != nullptr) s_second = s_out;
        }
        wide_read_regs_compute<H>(upd, next2_norm_w, eps, next2_out, red, fac2, tid, s_second);
        if constexpr (QUANT) {
            if (q8_out2 != nullptr) {
                __syncthreads();
                q8_quant_shared(s_out, H / 32, q8_out2, tid);
            }
        }
    }
}

// ---- clamped relu^2
__global__ void clamped_relu2_kernel(const float* __restrict__ in, int n, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float c = bf_round(16.f * __tanhf(in[i] / 16.f));
    const float r = c > 0.f ? c : 0.f;
    out[i] = bf_round(r * r);
}

__global__ void clamped_relu2_bf16_kernel(const float* __restrict__ in, int n, uint16_t* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float c = bf_round(16.f * __tanhf(in[i] / 16.f));
    const float r = c > 0.f ? c : 0.f;
    out[i] = f_to_bf(r * r);
}

// ---- causal conv width 4 + SiLU
__global__ void conv4_kernel(const float* __restrict__ raw, float* __restrict__ hist, const uint16_t* __restrict__ w, int C,
                             float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= C) return;
    const float x0 = hist[0 * C + i], x1 = hist[1 * C + i], x2 = hist[2 * C + i], x3 = raw[i];
    hist[0 * C + i] = x1;
    hist[1 * C + i] = x2;
    hist[2 * C + i] = x3;
    const float acc = bf_to_f(w[i * 4 + 0]) * x0 + bf_to_f(w[i * 4 + 1]) * x1 + bf_to_f(w[i * 4 + 2]) * x2 +
                      bf_to_f(w[i * 4 + 3]) * x3;
    out[i] = acc / (1.0f + __expf(-acc));
}

// ---- gated RMSNorm per group
__global__ void rmsnorm_gated_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                     const uint16_t* __restrict__ w, int groups, int gs, float eps, float* __restrict__ out,
                                     Q81Block* __restrict__ q8_out) {
    const int g = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    __shared__ float red[8];
    const int nt = (int) blockDim.x;
    const int warp = t >> 5, lane = t & 31;
    float xv = 0.f;
    if (t < gs) {
        const int i = g * gs + t;
        const float z = gate[i];
        const float silu = z / (1.0f + __expf(-z));
        xv = x[i] * silu;
    }
    float sq = warp_sum(xv * xv);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) gs + eps);
    }
    __syncthreads();
    if (t < gs) {
        const int i = g * gs + t;
        const float o = xv * red[0] * bf_to_f(w[i]);
        out[i] = o;
        if (q8_out != nullptr) q8_store_lane(o, q8_out + i / 32, lane);
    }
}

// ---- LayerNorm over one vector
__global__ void layernorm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
                                 int n, float eps, float* __restrict__ out) {
    __shared__ float red[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    float sum = 0.f;
    for (int i = tid; i < n; i += nt) sum += x[i];
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = s / (float) n;
    }
    __syncthreads();
    const float mean = red[0];
    float var = 0.f;
    for (int i = tid; i < n; i += nt) {
        const float d = x[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    __syncthreads();
    if (lane == 0) red[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) n + eps);
    }
    __syncthreads();
    const float rstd = red[0];
    for (int i = tid; i < n; i += nt) out[i] = (x[i] - mean) * rstd * bf_to_f(w[i]) + bf_to_f(b[i]);
}

// ---- sparse cache stores
__global__ void store_kv_kernel(uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int pos, const float* __restrict__ k,
                                const float* __restrict__ v, int head_dim) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= head_dim) return;
    kc[(size_t) pos * head_dim + i] = f_to_bf(k[i]);
    vc[(size_t) pos * head_dim + i] = f_to_bf(v[i]);
}

__global__ void store_ik_kernel(uint16_t* __restrict__ kc, int pos, const float* __restrict__ k, int head_dim) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= head_dim) return;
    kc[(size_t) pos * head_dim + i] = f_to_bf(k[i]);
}

// ---- batched MTP history rows (branches/halo-mistral/MTP-HISTORY.md)
// The staged embedding row is paired with the preceding hidden row.
__global__ void embed_rmsnorm2_kernel(const uint16_t* __restrict__ table,
                                      const float* __restrict__ hidden, int H, float eps,
                                      const uint16_t* __restrict__ w_e, const uint16_t* __restrict__ w_h,
                                      float* __restrict__ cat) {
    const int row = (int) blockIdx.x;
    __shared__ float red_e[8], red_h[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const uint16_t* trow = table + (size_t) row * H;
    const float* hrow = hidden + (size_t) row * H;
    float* cat_e = cat + (size_t) row * 2 * H;
    float* cat_h = cat_e + H;
    float se = 0.f, sh = 0.f;
    for (int i = tid; i < H; i += nt) {
        const float ev = bf_to_f(trow[i]);
        const float hv = hrow[i];
        cat_e[i] = ev;
        cat_h[i] = hv;
        se += ev * ev;
        sh += hv * hv;
    }
    se = warp_sum(se);
    sh = warp_sum(sh);
    if (lane == 0) { red_e[warp] = se; red_h[warp] = sh; }
    __syncthreads();
    if (tid == 0) {
        float a = 0.f, b = 0.f;
        for (int j = 0; j < nt / 32; ++j) { a += red_e[j]; b += red_h[j]; }
        red_e[0] = rsqrtf(a / (float) H + eps);
        red_h[0] = rsqrtf(b / (float) H + eps);
    }
    __syncthreads();
    const float ie = red_e[0], ih = red_h[0];
    for (int i = tid; i < H; i += nt) {
        // (x * inv) * w, the association rmsnorm_vec uses, so the rows are bitwise its per-row result
        cat_e[i] = cat_e[i] * ie * bf_to_f(w_e[i]);
        cat_h[i] = cat_h[i] * ih * bf_to_f(w_h[i]);
    }
}

__global__ void embed_rmsnorm2_f32_kernel(const float* __restrict__ embed, const float* __restrict__ hidden, int H,
                                          float eps, const uint16_t* __restrict__ w_e,
                                          const uint16_t* __restrict__ w_h, float* __restrict__ cat) {
    const int row = (int) blockIdx.x;
    __shared__ float red_e[8], red_h[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* erow = embed + (size_t) row * H;
    const float* hrow = hidden + (size_t) row * H;
    float* cat_e = cat + (size_t) row * 2 * H;
    float* cat_h = cat_e + H;
    float se = 0.f, sh = 0.f;
    for (int i = tid; i < H; i += nt) {
        const float ev = erow[i], hv = hrow[i];
        cat_e[i] = ev;
        cat_h[i] = hv;
        se += ev * ev;
        sh += hv * hv;
    }
    se = warp_sum(se);
    sh = warp_sum(sh);
    if (lane == 0) { red_e[warp] = se; red_h[warp] = sh; }
    __syncthreads();
    if (tid == 0) {
        float a = 0.f, b = 0.f;
        for (int j = 0; j < nt / 32; ++j) { a += red_e[j]; b += red_h[j]; }
        red_e[0] = rsqrtf(a / (float) H + eps);
        red_h[0] = rsqrtf(b / (float) H + eps);
    }
    __syncthreads();
    const float ie = red_e[0], ih = red_h[0];
    for (int i = tid; i < H; i += nt) {
        cat_e[i] = cat_e[i] * ie * bf_to_f(w_e[i]);
        cat_h[i] = cat_h[i] * ih * bf_to_f(w_h[i]);
    }
}

// One block per row: RMSNorm over one row of an n-row input into the matching output row.
__global__ void rmsnorm_rows_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int n, float eps,
                                    float* __restrict__ out) {
    const int row = (int) blockIdx.x;
    __shared__ float red[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) row * n;
    float sq = 0.f;
    for (int i = tid; i < n; i += nt) sq += xr[i] * xr[i];
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) n + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += nt) out[(size_t) row * n + i] = xr[i] * inv * bf_to_f(w[i]);
}

__global__ void rmsnorm_rows_q8_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int n, float eps,
                                       float* __restrict__ out, Q81Block* __restrict__ q8_out) {
    const int row = (int) blockIdx.x;
    __shared__ float red[8];
    extern __shared__ float s_out[];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) row * n;
    float sq = 0.f;
    for (int i = tid; i < n; i += nt) sq += xr[i] * xr[i];
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) n + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += nt) {
        const float v = xr[i] * inv * bf_to_f(w[i]);
        out[(size_t) row * n + i] = v;
        s_out[i] = v;
    }
    __syncthreads();
    q8_quant_shared(s_out, n / 32, q8_out + (size_t) row * (n / 32), tid);
}

// One block per row: LayerNorm over one row of an n-row input into the matching output row.
__global__ void layernorm_rows_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                      const uint16_t* __restrict__ b, int n, float eps, float* __restrict__ out) {
    const int row = (int) blockIdx.x;
    __shared__ float red[8];
    __shared__ float mean_s;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) row * n;
    float sum = 0.f;
    for (int i = tid; i < n; i += nt) sum += xr[i];
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        mean_s = s / (float) n;
    }
    __syncthreads();
    const float mean = mean_s;
    float var = 0.f;
    for (int i = tid; i < n; i += nt) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0) red[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) n + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += nt) {
        const float v = (xr[i] - mean) * inv * bf_to_f(w[i]);
        out[(size_t) row * n + i] = b != nullptr ? v + bf_to_f(b[i]) : v;
    }
}

// Rows at consecutive cache positions p0, p0+1, ...; the draft-history K/V stores preserve the cell order.
__global__ void store_sparse_kv_rows_kernel(uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int p0,
                                            const float* __restrict__ k, const float* __restrict__ v, int head_dim) {
    const int row = (int) blockIdx.y;
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= head_dim) return;
    const size_t pos = (size_t) (p0 + row);
    kc[pos * head_dim + i] = f_to_bf(k[(size_t) row * head_dim + i]);
    vc[pos * head_dim + i] = f_to_bf(v[(size_t) row * head_dim + i]);
}
__global__ void store_sparse_kv_cell_mod_kernel(uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                                                const int32_t* __restrict__ cell_dev, int add, int mod,
                                                const float* __restrict__ k, const float* __restrict__ v,
                                                int head_dim) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= head_dim) return;
    const int cell = *cell_dev + add;
    const size_t slot = mod > 0 ? (size_t) (cell % mod) : (size_t) cell;
    kc[slot * (size_t) head_dim + i] = f_to_bf(k[i]);
    vc[slot * (size_t) head_dim + i] = f_to_bf(v[i]);
}
__global__ void store_ik_rows_kernel(uint16_t* __restrict__ kc, int p0, const float* __restrict__ k, int head_dim) {
    const int row = (int) blockIdx.y;
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= head_dim) return;
    kc[(size_t) (p0 + row) * head_dim + i] = f_to_bf(k[(size_t) row * head_dim + i]);
}

// ---- sparse MQA attention
__global__ void sparse_attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                   const uint16_t* __restrict__ vc, const int32_t* __restrict__ idx, int kk, int heads,
                                   int head_dim, float scale, float* __restrict__ out) {
    // One block per query head, 256 threads.
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float sq[256];
    __shared__ float ss[2048];
    __shared__ float probs[2048];
    __shared__ float red[8];
    __shared__ float sval;
    const int warp = tid >> 5, lane = tid & 31;
    sq[tid] = q[h * head_dim + tid];
    __syncthreads();

    for (int j = tid; j < kk; j += 256) {
        const int p = idx != nullptr ? idx[j] : j;
        const uint16_t* row = kc + (size_t) p * head_dim;
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) dot += sq[d] * bf_to_f(row[d]);
        ss[j] = dot * scale;
    }
    __syncthreads();

    float m = -3.402823466e+38f;
    for (int j = tid; j < kk; j += 256) m = fmaxf(m, ss[j]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
        sval = mx;
    }
    __syncthreads();
    const float mx = sval;

    float sum = 0.f;
    for (int j = tid; j < kk; j += 256) {
        const float e = __expf(ss[j] - mx);
        ss[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int w = 0; w < 8; ++w) s += red[w];
        red[0] = s;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    for (int j = tid; j < kk; j += 256) probs[j] = ss[j] * inv;
    __syncthreads();  // Every warp reads probabilities written by other warps.

    float acc = 0.f;
    for (int j = 0; j < kk; ++j) {
        const int p = idx != nullptr ? idx[j] : j;
        acc += probs[j] * bf_to_f(vc[(size_t) p * head_dim + tid]);
    }
    out[h * head_dim + tid] = acc;
}
// The shared K/V tile kernel (the model's only sparse attention path) follows the anonymous namespace:
// its geometry constants and shared-size helper are public in the header, and the gpu parity test
// references the kernel by name. bf_to_f and warp_sum above are the shared rounding helpers it uses.

__global__ void sparse_attn_tile_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, const int32_t* __restrict__ idx, int k_in,
                                        const int32_t* __restrict__ k_dev, float scale, float* __restrict__ out,
                                        int64_t cache_row_stride) {
    extern __shared__ float dyn[];
    const int row = (int) blockIdx.y;
    const size_t cache_offset = (size_t) row * (size_t) cache_row_stride;
    kc += cache_offset;
    vc += cache_offset;
    const size_t offset = (size_t) row * gridDim.x * kSparseTileG * 256;
    q += offset;
    out += offset;
    if (idx) idx += (size_t) row * 2048;
    const int kk = k_dev ? min(*k_dev + 1 + row, 2048) : min(k_in + row, 2048);
    float* s_ = dyn;                                       // [G][2048] scores, then probabilities
    float* q_ = s_ + kSparseTileG * 2048;                  // [G][kSparseQStride] query rows
    uint32_t* tile = reinterpret_cast<uint32_t*>(q_ + kSparseTileG * kSparseQStride);  // [C][129 words] one gathered row
    __shared__ float red[8];
    static_assert(kSparseTileG * 2048 * 4 + kSparseTileG * kSparseQStride * 4 + kSparseTileC * 516 == 84488,
                  "tile layout changed");
    static_assert(kSparseTileC == 256 / kSparseTileG, "one dot per thread needs C = 256 / G");
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int h_base = (int) blockIdx.x * kSparseTileG;
    float acc[kSparseTileG];
    #pragma unroll
    for (int g = 0; g < kSparseTileG; ++g) acc[g] = 0.f;
    for (int i = tid; i < kSparseTileG * 256; i += 256) {
        const int gg = i / 256, d = i % 256;
        q_[gg * kSparseQStride + d] = q[(h_base + gg) * 256 + d];
    }
    __syncthreads();

    for (int base = 0; base < kk; base += kSparseTileC) {
        const int nt = kk - base < kSparseTileC ? kk - base : kSparseTileC;
        for (int r = warp; r < nt; r += 8) {
            const int pos = idx != nullptr ? idx[base + r] : base + r;
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(kc + (size_t) pos * 256);
            uint32_t* trow = tile + r * 129;
            #pragma unroll
            for (int w = 0; w < 4; ++w) trow[w * 32 + lane] = srow[w * 32 + lane];
        }
        __syncthreads();
        {
            const int g = tid % kSparseTileG, j = tid / kSparseTileG;
            if (j < nt) {
                const uint16_t* trow = reinterpret_cast<const uint16_t*>(tile + j * 129);
                const float* qrow = q_ + g * kSparseQStride;
                float dot = 0.f;
                #pragma unroll
                for (int d = 0; d < 256; d += 2) {
                    const uint32_t pair = reinterpret_cast<const uint32_t*>(trow)[d >> 1];
                    dot = __fmaf_rn(qrow[d], __uint_as_float(pair << 16), dot);
                    dot = __fmaf_rn(qrow[d + 1], __uint_as_float(pair & 0xffff0000u), dot);
                }
                s_[g * 2048 + base + j] = dot * scale;
            }
        }
        __syncthreads();
    }

    // Softmax phase, per head g ascending: identical map, tree and rounding to the single-head kernel.
    // The head loop is serial, so each __syncthreads below is reached the same number of times by all
    // threads for every head, including heads whose scores are partially unused at the last tile.
    #pragma unroll
    for (int g = 0; g < kSparseTileG; ++g) {
        float* srow = s_ + g * 2048;
        float m = -3.402823466e+38f;
        for (int j = tid; j < kk; j += 256) m = fmaxf(m, srow[j]);
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        if (tid == 0) {
            float mx = -3.402823466e+38f;
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
            q_[0] = mx;  // scratch: the head loop is serial, q_ rows of g are consumed already
        }
        __syncthreads();
        const float mx = q_[0];
        float sum = 0.f;
        for (int j = tid; j < kk; j += 256) {
            const float e = __expf(srow[j] - mx);
            srow[j] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        if (lane == 0) red[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int w = 0; w < 8; ++w) s += red[w];
            red[0] = s;
        }
        __syncthreads();
        const float inv = 1.0f / red[0];
        // probs[j] = exp * inv stays an explicit rounded fp32 value; the old probs buffer is srow itself.
        for (int j = tid; j < kk; j += 256) srow[j] = srow[j] * inv;
        __syncthreads();
    }

    for (int base = 0; base < kk; base += kSparseTileC) {
        const int nt = kk - base < kSparseTileC ? kk - base : kSparseTileC;
        for (int r = warp; r < nt; r += 8) {
            const int pos = idx != nullptr ? idx[base + r] : base + r;
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(vc + (size_t) pos * 256);
            uint32_t* trow = tile + r * 129;
            #pragma unroll
            for (int w = 0; w < 4; ++w) trow[w * 32 + lane] = srow[w * 32 + lane];
        }
        __syncthreads();
        #pragma unroll 4
        for (int j = 0; j < nt; ++j) {
            const uint16_t* vrow = reinterpret_cast<const uint16_t*>(tile + j * 129);
            const float v = bf_to_f(vrow[tid]);
            #pragma unroll
            for (int g = 0; g < kSparseTileG; ++g) acc[g] += s_[g * 2048 + base + j] * v;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < kSparseTileG; ++g) out[(h_base + g) * 256 + tid] = acc[g];
}

constexpr int kOnlineG = 8;
constexpr int kOnlineC = 64;
constexpr int kOnlineJ = 256 / kOnlineG;
constexpr int kOnlineS = kOnlineC / kOnlineJ;
constexpr int kOnlineQStride = 257;
constexpr size_t kOnlineShared =
    (size_t) kOnlineG * kOnlineQStride * 4 + (size_t) kOnlineG * kOnlineC * 4 + (size_t) kOnlineC * 516;

__global__ void sparse_attn_online_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                          const uint16_t* __restrict__ vc, const int32_t* __restrict__ idx, int kk,
                                          float scale, float* __restrict__ out, int64_t cache_row_stride) {
    extern __shared__ float dyn[];
    const int row = (int) blockIdx.y;
    const size_t cache_offset = (size_t) row * (size_t) cache_row_stride;
    kc += cache_offset;
    vc += cache_offset;
    const size_t offset = (size_t) row * gridDim.x * kOnlineG * 256;
    q += offset;
    out += offset;
    if (idx) idx += (size_t) row * 2048;
    kk = min(kk + row, 2048);
    float* q_ = dyn;
    float* sc = q_ + kOnlineG * kOnlineQStride;
    uint32_t* tile = reinterpret_cast<uint32_t*>(sc + kOnlineG * kOnlineC);
    __shared__ float red_m[8][kOnlineG], red_s[8][kOnlineG];
    __shared__ float tile_m[kOnlineG], m_run[kOnlineG], l_run[kOnlineG], alpha_s[kOnlineG], beta_s[kOnlineG];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h_base = (int) blockIdx.x * kOnlineG;
    for (int i = tid; i < kOnlineG * 256; i += 256) {
        const int gg = i / 256, d = i % 256;
        q_[gg * kOnlineQStride + d] = q[(h_base + gg) * 256 + d];
    }
    if (tid < kOnlineG) {
        m_run[tid] = -3.402823466e+38f;
        l_run[tid] = 0.f;
    }
    float acc[kOnlineG];
#pragma unroll
    for (int g = 0; g < kOnlineG; ++g) acc[g] = 0.f;
    __syncthreads();
    const int g = tid % kOnlineG, j = tid / kOnlineG;
    const int qg = g * kOnlineQStride;
    for (int base = 0; base < kk; base += kOnlineC) {
        const int nt = kk - base < kOnlineC ? kk - base : kOnlineC;
        for (int r = warp; r < nt; r += 8) {
            const int pos = idx != nullptr ? idx[base + r] : base + r;
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(kc + (size_t) pos * 256);
            uint32_t* trow = tile + r * 129;
#pragma unroll
            for (int w = 0; w < 4; ++w) trow[w * 32 + lane] = srow[w * 32 + lane];
        }
        __syncthreads();
        float val[kOnlineS];
        if constexpr (kOnlineS == 2) {
            if (j + kOnlineJ < nt) {
                const uint32_t* k0 = tile + j * 129;
                const uint32_t* k1 = tile + (j + kOnlineJ) * 129;
                float d0 = 0.f, d1 = 0.f;
#pragma unroll
                for (int d = 0; d < 128; ++d) {
                    const uint32_t p0 = k0[d], p1 = k1[d];
                    const float q0 = q_[qg + d * 2], q1 = q_[qg + d * 2 + 1];
                    d0 = __fmaf_rn(q0, __uint_as_float(p0 << 16), d0);
                    d1 = __fmaf_rn(q0, __uint_as_float(p1 << 16), d1);
                    d0 = __fmaf_rn(q1, __uint_as_float(p0 & 0xffff0000u), d0);
                    d1 = __fmaf_rn(q1, __uint_as_float(p1 & 0xffff0000u), d1);
                }
                val[0] = d0 * scale;
                val[1] = d1 * scale;
            } else {
#pragma unroll
                for (int s = 0; s < kOnlineS; ++s) {
                    const int jj = j + s * kOnlineJ;
                    float v = -3.402823466e+38f;
                    if (jj < nt) {
                        const uint32_t* krow = tile + jj * 129;
                        float dot = 0.f;
#pragma unroll
                        for (int d = 0; d < 128; ++d) {
                            const uint32_t pair = krow[d];
                            dot = __fmaf_rn(q_[qg + d * 2], __uint_as_float(pair << 16), dot);
                            dot = __fmaf_rn(q_[qg + d * 2 + 1], __uint_as_float(pair & 0xffff0000u), dot);
                        }
                        v = dot * scale;
                    }
                    val[s] = v;
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < kOnlineS; ++s) {
                const int jj = j + s * kOnlineJ;
                float v = -3.402823466e+38f;
                if (jj < nt) {
                    const uint32_t* krow = tile + jj * 129;
                    float dot = 0.f;
#pragma unroll
                    for (int d = 0; d < 128; ++d) {
                        const uint32_t pair = krow[d];
                        dot = __fmaf_rn(q_[qg + d * 2], __uint_as_float(pair << 16), dot);
                        dot = __fmaf_rn(q_[qg + d * 2 + 1], __uint_as_float(pair & 0xffff0000u), dot);
                    }
                    v = dot * scale;
                }
                val[s] = v;
            }
        }
        float mx = val[0];
#pragma unroll
        for (int s = 1; s < kOnlineS; ++s) mx = fmaxf(mx, val[s]);
#pragma unroll
        for (int m = kOnlineG; m < 32; m <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
        if (lane < kOnlineG) red_m[warp][lane] = mx;
        __syncthreads();
        float tm = red_m[0][g];
#pragma unroll
        for (int w = 1; w < 8; ++w) tm = fmaxf(tm, red_m[w][g]);
        if (tid < kOnlineG) tile_m[tid] = tm;
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < kOnlineS; ++s) {
            const int jj = j + s * kOnlineJ;
            const float pv = jj < nt ? __expf(val[s] - tm) : 0.f;
            sc[jj * kOnlineG + g] = pv;
            sum += pv;
        }
#pragma unroll
        for (int m = kOnlineG; m < 32; m <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
        if (lane < kOnlineG) red_s[warp][lane] = sum;
        __syncthreads();
        if (tid < kOnlineG) {
            float ts = red_s[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) ts += red_s[w][tid];
            const float mo = m_run[tid], mn = fmaxf(mo, tile_m[tid]);
            const float alpha = mo == -3.402823466e+38f ? 0.f : __expf(mo - mn);
            const float beta = __expf(tile_m[tid] - mn);
            m_run[tid] = mn;
            l_run[tid] = l_run[tid] * alpha + ts * beta;
            alpha_s[tid] = alpha;
            beta_s[tid] = beta;
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < kOnlineS; ++s) sc[(j + s * kOnlineJ) * kOnlineG + g] *= beta_s[g];
        for (int r = warp; r < nt; r += 8) {
            const int pos = idx != nullptr ? idx[base + r] : base + r;
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(vc + (size_t) pos * 256);
            uint32_t* trow = tile + r * 129;
#pragma unroll
            for (int w = 0; w < 4; ++w) trow[w * 32 + lane] = srow[w * 32 + lane];
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < kOnlineG; ++h) acc[h] *= alpha_s[h];
#pragma unroll 4
        for (int jj = 0; jj < nt; ++jj) {
            const uint16_t* vrow = reinterpret_cast<const uint16_t*>(tile + jj * 129);
            const float v = bf_to_f(vrow[tid]);
            const float4 p0 = *reinterpret_cast<const float4*>(sc + jj * kOnlineG);
            const float4 p1 = *reinterpret_cast<const float4*>(sc + jj * kOnlineG + 4);
            acc[0] += p0.x * v; acc[1] += p0.y * v; acc[2] += p0.z * v; acc[3] += p0.w * v;
            acc[4] += p1.x * v; acc[5] += p1.y * v; acc[6] += p1.z * v; acc[7] += p1.w * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < kOnlineG; ++h) out[(h_base + h) * 256 + tid] = acc[h] / l_run[h];
}

}  // namespace

void embed_row(const uint16_t* table, int32_t token, int n_embd, float* out, void* stream) {
    const int threads = 256, blocks = (n_embd + threads - 1) / threads;
    embed_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(table, token, n_embd, out);
    check("embed_row");
}

void embed_row_dev(const uint16_t* table, const int32_t* token, int n_embd, float* out, void* stream) {
    const int threads = 256, blocks = (n_embd + threads - 1) / threads;
    embed_dev_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(table, token, n_embd, out);
    check("embed_row_dev");
}

void residual_add(const float* a, const float* b, int n, float* out, void* stream) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    residual_add_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(a, b, n, out);
    check("residual_add");
}

__global__ void round_bf16_inplace_kernel(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf_round(x[i]);
}

void round_bf16_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    round_bf16_inplace_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(x, n);
    check("round_bf16_inplace");
}

void wide_init(const float* embed, int H, int rows, uint16_t* streams, void* stream) {
    wide_init_kernel<<<dim3((H + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(embed, H, streams);
    check("wide_init");
}

void wide_init(const uint16_t* embed, int H, int rows, uint16_t* streams, void* stream) {
    wide_init_kernel<<<dim3((H + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(embed, H, streams);
    check("wide_init");
}

void rmsnorm_vec(const float* x, const uint16_t* w, int n, float eps, float* out, void* stream, void* q8_out,
                 int q8_block_offset) {
    if (q8_out != nullptr && n > 0 && (n & 31) == 0 && q8_block_offset >= 0 &&
        (size_t) n * sizeof(float) <= 48 * 1024)
        rmsnorm_vec_q8_kernel<<<1, 256, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(
            x, w, n, eps, out, static_cast<Q81Block*>(q8_out) + q8_block_offset);
    else
        rmsnorm_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("rmsnorm_vec");
}

void wide_read_rms(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* norm_w, int H, int rows,
                   float eps, float* out, void* stream, void* q8_out) {
    if (H == 3072
        && q8_out != nullptr)
        wide_read_fixed_kernel<3072, true><<<rows, 256, 0, (cudaStream_t) stream>>>(
            streams, read_logit, norm_w, eps, out, static_cast<Q81Block*>(q8_out));
    else if (H == 3072)
        wide_read_fixed_kernel<3072, false><<<rows, 256, 0, (cudaStream_t) stream>>>(
            streams, read_logit, norm_w, eps, out, nullptr);
    else
        wide_read_kernel<<<rows, 256, (size_t) H * sizeof(float), (cudaStream_t) stream>>>(streams, read_logit, norm_w, H,
                                                                                         eps, out);
    check("wide_read_rms");
}

void wide_write(uint16_t* streams, const float* update, const uint16_t* write_logit, const uint16_t* retention_logit, int H,
                int rows, float max_forget, const float* add, void* stream) {
    if (H == 3072) {
        wide_write_fixed_kernel<3072><<<rows, 256, 0, (cudaStream_t) stream>>>(
            streams, update, write_logit, retention_logit, max_forget, add);
        check("wide_write");
        return;
    }
    const dim3 grid((H + 255) / 256, rows);
    wide_write_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(streams, update, write_logit, retention_logit, H, max_forget,
                                                                add);
    check("wide_write");
}

void wide_write_read(uint16_t* streams, const float* update, const uint16_t* write_logit,
                     const uint16_t* retention_logit, int H, int rows, float max_forget, const float* add,
                     const uint16_t* next_read_logit, const uint16_t* next_norm_w, float eps, float* next_out,
                     void* stream, void* q8_out, const uint16_t* next2_read_logit, const uint16_t* next2_norm_w,
                     float* next2_out, void* next2_q8_out) {
    if (next2_out == nullptr) {
        next2_read_logit = nullptr;
        next2_norm_w = nullptr;
        next2_q8_out = nullptr;
    }
    const bool any_q8 = q8_out != nullptr || next2_q8_out != nullptr;
    if (H == 3072 && any_q8) {
        wide_write_read_fixed_kernel<3072, true><<<rows, 256, 0, (cudaStream_t) stream>>>(
            streams, update, write_logit, retention_logit, max_forget, add, next_read_logit, next_norm_w, eps,
            next_out, static_cast<Q81Block*>(q8_out), next2_read_logit, next2_norm_w, next2_out,
            static_cast<Q81Block*>(next2_q8_out));
        check("wide_write_read");
        return;
    }
    if (H == 3072) {
        wide_write_read_fixed_kernel<3072, false><<<rows, 256, 0, (cudaStream_t) stream>>>(
            streams, update, write_logit, retention_logit, max_forget, add, next_read_logit, next_norm_w, eps,
            next_out, nullptr, next2_read_logit, next2_norm_w, next2_out, nullptr);
        check("wide_write_read");
        return;
    }
    wide_write(streams, update, write_logit, retention_logit, H, rows, max_forget, add, stream);
    wide_read_rms(streams, next_read_logit, next_norm_w, H, rows, eps, next_out, stream, q8_out);
    if (next2_out != nullptr)
        wide_read_rms(streams, next2_read_logit, next2_norm_w, H, rows, eps, next2_out, stream, next2_q8_out);
}

void clamped_relu2(const float* in, int n, float* out, void* stream) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    clamped_relu2_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(in, n, out);
    check("clamped_relu2");
}

void clamped_relu2_bf16(const float* in, int n, uint16_t* out, void* stream) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    clamped_relu2_bf16_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(in, n, out);
    check("clamped_relu2_bf16");
}

void conv4_silu(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, void* stream) {
    const int threads = 256, blocks = (C + threads - 1) / threads;
    conv4_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(raw, hist, conv_w, C, out);
    check("conv4_silu");
}

// Only the first tile reads or updates live history. Other tiles take their three
// predecessors directly from the immutable prompt, so time tiles need no barrier.
constexpr int kConvTile = 16;
__global__ void conv4_window_kernel(const float* __restrict__ raw, float* __restrict__ hist, const uint16_t* __restrict__ w,
                                    int C, float* __restrict__ out, float* __restrict__ conv_slot, size_t slot_stride,
                                    size_t layer_base, int T) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= C) return;
    const int first = (int) blockIdx.y * kConvTile;
    const float* prev = first ? raw + (size_t) (first - 3) * C : hist;
    float x0 = prev[i], x1 = prev[C + i], x2 = prev[2 * C + i];
    const float c0 = bf_to_f(w[i * 4 + 0]), c1 = bf_to_f(w[i * 4 + 1]);
    const float c2 = bf_to_f(w[i * 4 + 2]), c3 = bf_to_f(w[i * 4 + 3]);
    for (int t = first; t < min(first + kConvTile, T); ++t) {
        const float x3 = raw[(size_t) t * C + i];
        const float acc = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
        out[(size_t) t * C + i] = acc / (1.0f + __expf(-acc));
        x0 = x1;
        x1 = x2;
        x2 = x3;
        if (slot_stride > 0 && t < T - 1) {
            float* dst = conv_slot + (size_t) (t + 1) * slot_stride + layer_base + i;
            dst[0] = x0;
            dst[C] = x1;
            dst[2 * C] = x2;
        }
    }
    if (first == 0) {
        const float* last = T > kConvTile ? raw + (size_t) (T - 3) * C + i : nullptr;
        hist[i] = last ? last[0] : x0;
        hist[C + i] = last ? last[C] : x1;
        hist[2 * C + i] = last ? last[2 * C] : x2;
    }
}

void conv4_silu_window(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, float* conv_slot,
                       size_t slot_stride, int gdp_index, int T, void* stream) {
    if (T < 1 || (slot_stride && T > 8)) {
        halo::log::error("halo mistral5", "conv4_window: bad rows T=%d", T);
        std::abort();
    }
    const int section = conv4_window_section_offset(C);
    if (section < 0) {
        halo::log::error("halo mistral5", "conv4_window: unsupported C=%d", C);
        std::abort();
    }
    if (slot_stride != 0 && conv_slot == nullptr) {
        halo::log::error("halo mistral5", "gdp_window: missing slot buffer");
        std::abort();
    }
    if (gdp_index < 0) {
        halo::log::error("halo mistral5", "gdp_window: bad layer %d", gdp_index);
        std::abort();
    }
    const int threads = 256, blocks = (C + threads - 1) / threads;
    const size_t layer_base = (size_t) gdp_index * 3 * (3072 + 9216 + 4608) + (size_t) section;
    const dim3 grid(blocks, (T + kConvTile - 1) / kConvTile);
    conv4_window_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(raw, hist, conv_w, C, out, conv_slot, slot_stride,
                                                                  layer_base, T);
    check("conv4_silu_window");
}

__global__ void conv4_qkv_window_kernel(Conv4Qkv p, float* conv_slot, size_t slot_stride, size_t gdp_base, int T) {
    int section = 0, C = 3072, local = (int) blockIdx.x;
    const float* raw = p.qraw;
    float* hist = p.qhist;
    const uint16_t* w = p.qw;
    float* out = p.qout;
    if (blockIdx.x >= 48) {
        section = 3 * 3072 + 3 * 9216;
        C = 4608;
        local = (int) blockIdx.x - 48;
        raw = p.vraw;
        hist = p.vhist;
        w = p.vw;
        out = p.vout;
    } else if (blockIdx.x >= 12) {
        section = 3 * 3072;
        C = 9216;
        local = (int) blockIdx.x - 12;
        raw = p.kraw;
        hist = p.khist;
        w = p.kw;
        out = p.kout;
    }
    const int i = local * (int) blockDim.x + (int) threadIdx.x;
    if (i >= C) return;
    const int first = (int) blockIdx.y * kConvTile;
    const float* prev = first ? raw + (size_t) (first - 3) * C : hist;
    float x0 = prev[i], x1 = prev[C + i], x2 = prev[2 * C + i];
    const float c0 = bf_to_f(w[i * 4 + 0]), c1 = bf_to_f(w[i * 4 + 1]);
    const float c2 = bf_to_f(w[i * 4 + 2]), c3 = bf_to_f(w[i * 4 + 3]);
    for (int t = first; t < min(first + kConvTile, T); ++t) {
        const float x3 = raw[(size_t) t * C + i];
        const float acc = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
        out[(size_t) t * C + i] = acc / (1.0f + __expf(-acc));
        x0 = x1;
        x1 = x2;
        x2 = x3;
        if (slot_stride > 0 && t < T - 1) {
            float* dst = conv_slot + (size_t) (t + 1) * slot_stride + gdp_base + (size_t) section + i;
            dst[0] = x0;
            dst[C] = x1;
            dst[2 * C] = x2;
        }
    }
    if (first == 0) {
        const float* last = T > kConvTile ? raw + (size_t) (T - 3) * C + i : nullptr;
        hist[i] = last ? last[0] : x0;
        hist[C + i] = last ? last[C] : x1;
        hist[2 * C + i] = last ? last[2 * C] : x2;
    }
}

void conv4_silu_qkv_window(const Conv4Qkv& p, float* conv_slot, size_t slot_stride, int gdp_index, int T,
                           void* stream) {
    if (T < 1 || (slot_stride && T > 8)) {
        halo::log::error("halo mistral5", "conv4_window: bad rows T=%d", T);
        std::abort();
    }
    if (slot_stride != 0 && conv_slot == nullptr) {
        halo::log::error("halo mistral5", "gdp_window: missing slot buffer");
        std::abort();
    }
    if (gdp_index < 0) {
        halo::log::error("halo mistral5", "gdp_window: bad layer %d", gdp_index);
        std::abort();
    }
    constexpr int blocks = (3072 + 9216 + 4608) / 256;
    const dim3 grid(blocks, (T + kConvTile - 1) / kConvTile);
    conv4_qkv_window_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        p, conv_slot, slot_stride, (size_t) gdp_index * 3 * (3072 + 9216 + 4608), T);
    check("conv4_silu_qkv_window");
}

__global__ void conv4_qkv_batch_kernel(const __grid_constant__ GdpBatch batch, const uint16_t* __restrict__ qw,
                                       const uint16_t* __restrict__ kw, const uint16_t* __restrict__ vw,
                                       size_t gdp_base) {
    const GdpBatchSeg& s = batch.seg[blockIdx.z];
    int section = 0, C = 3072, local = (int) blockIdx.x;
    const float* raw = s.qraw;
    float* hist = s.qhist;
    const uint16_t* w = qw;
    float* out = s.qconv;
    if (blockIdx.x >= 48) {
        section = 3 * 3072 + 3 * 9216;
        C = 4608;
        local = (int) blockIdx.x - 48;
        raw = s.vraw;
        hist = s.vhist;
        w = vw;
        out = s.vconv;
    } else if (blockIdx.x >= 12) {
        section = 3 * 3072;
        C = 9216;
        local = (int) blockIdx.x - 12;
        raw = s.kraw;
        hist = s.khist;
        w = kw;
        out = s.kconv;
    }
    const int i = local * (int) blockDim.x + (int) threadIdx.x;
    if (i >= C) return;
    const int T = s.rows;
    const float* prev = hist;
    float x0 = prev[i], x1 = prev[C + i], x2 = prev[2 * C + i];
    const float c0 = bf_to_f(w[i * 4 + 0]), c1 = bf_to_f(w[i * 4 + 1]);
    const float c2 = bf_to_f(w[i * 4 + 2]), c3 = bf_to_f(w[i * 4 + 3]);
    float* conv_slot = s.conv_slot;
    const size_t slot_stride = s.conv_slot_stride;
    for (int t = 0; t < T; ++t) {
        const float x3 = raw[(size_t) t * C + i];
        const float acc = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
        out[(size_t) t * C + i] = acc / (1.0f + __expf(-acc));
        x0 = x1;
        x1 = x2;
        x2 = x3;
        if (slot_stride > 0 && t < T - 1) {
            float* dst = conv_slot + (size_t) (t + 1) * slot_stride + gdp_base + (size_t) section + i;
            dst[0] = x0;
            dst[C] = x1;
            dst[2 * C] = x2;
        }
    }
    hist[i] = x0;
    hist[C + i] = x1;
    hist[2 * C + i] = x2;
}

void conv4_silu_qkv_batch(const GdpBatchSeg* segs, int nseg, const uint16_t* qw, const uint16_t* kw,
                          const uint16_t* vw, int gdp_index, void* stream) {
    if (nseg < 1 || nseg > 8 || gdp_index < 0) {
        halo::log::error("halo mistral5", "conv4_qkv_batch: bad batch n=%d layer=%d", nseg, gdp_index);
        std::abort();
    }
    constexpr int blocks = (3072 + 9216 + 4608) / 256;
    const GdpBatch batch = make_gdp_batch(segs, nseg);
    conv4_qkv_batch_kernel<<<dim3(blocks, 1, nseg), 256, 0, (cudaStream_t) stream>>>(
        batch, qw, kw, vw, (size_t) gdp_index * 3 * (3072 + 9216 + 4608));
    check("conv4_silu_qkv_batch");
}

template <typename OutT>
__global__ void conv4_silu_norm_window_kernel(const float* __restrict__ raw, float* __restrict__ hist,
                                              const uint16_t* __restrict__ w, int C, OutT* __restrict__ out, int T,
                                              bool scale_q) {
    const int tid = (int) threadIdx.x;
    const int i = (int) blockIdx.x * 256 + tid;
    const int first = (int) blockIdx.y * kConvTile;
    const float* prev = first ? raw + (size_t) (first - 3) * C : hist;
    float x0 = prev[i], x1 = prev[C + i], x2 = prev[2 * C + i];
    const int warp = tid >> 5, lane = tid & 31, half = tid >> 7;
    __shared__ float parts[kConvTile][8];
    float val[kConvTile];
    const int nt = min(kConvTile, T - first);
    const float c0 = bf_to_f(w[i * 4 + 0]), c1 = bf_to_f(w[i * 4 + 1]);
    const float c2 = bf_to_f(w[i * 4 + 2]), c3 = bf_to_f(w[i * 4 + 3]);
    const float qscale = rsqrtf(128.f);
    for (int l = 0; l < nt; ++l) {
        const int t = first + l;
        const float x3 = raw[(size_t) t * C + i];
        const float acc = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
        const float v = acc / (1.0f + __expf(-acc));
        val[l] = v;
        const float sq = warp_sum(v * v);
        if (!lane) parts[l][warp] = sq;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    __syncthreads();
    for (int l = 0; l < nt; ++l) {
        float total = 0.f;
        for (int w = 0; w < 4; ++w) total += parts[l][half * 4 + w];
        const float inv = rsqrtf(total + 1e-6f);
        const float factor = scale_q ? inv * qscale : inv;
        const float y = val[l] * factor;
        if constexpr (std::is_same_v<OutT, uint16_t>)
            out[(size_t) (first + l) * C + i] = f_to_bf(y);
        else
            out[(size_t) (first + l) * C + i] = y;
    }
    if (first == 0) {
        const float* last = T > kConvTile ? raw + (size_t) (T - 3) * C + i : nullptr;
        hist[i] = last ? last[0] : x0;
        hist[C + i] = last ? last[C] : x1;
        hist[2 * C + i] = last ? last[2 * C] : x2;
    }
}

void conv4_silu_norm_window(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, int T,
                            bool scale_q, void* stream) {
    if (T < 1 || C <= 0 || (C % 256) != 0) {
        halo::log::error("halo mistral5", "conv4_silu_norm_window: bad geometry C=%d T=%d", C, T);
        std::abort();
    }
    const dim3 grid((unsigned) (C / 256), (unsigned) ((T + kConvTile - 1) / kConvTile));
    conv4_silu_norm_window_kernel<float><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, hist, conv_w, C, out, T, scale_q);
    check("conv4_silu_norm_window");
}

bool conv4_silu_norm_window_bf16(const float* raw, float* hist, const uint16_t* conv_w, int C, uint16_t* out, int T,
                                 bool scale_q, void* stream) {
    if (T < 64 || C <= 0 || (C % 256) != 0) return false;
    const dim3 grid((unsigned) (C / 256), (unsigned) ((T + kConvTile - 1) / kConvTile));
    conv4_silu_norm_window_kernel<uint16_t><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, hist, conv_w, C, out, T,
                                                                                    scale_q);
    check("conv4_silu_norm_window_bf16");
    return true;
}

// Prompt rows need only the final state. Normalize Q and K once before the sequential scan.
__global__ void gdp_prepare(float* q, float* k, float* decay, float* beta, const uint16_t* a_log,
                            const uint16_t* dt_bias) {
    const int r = (int) blockIdx.x, i = (int) threadIdx.x;
    const int warp = i >> 5, lane = i & 31;
    __shared__ float parts[4][4];
    float x[4];
    x[0] = q[r * 128 + i];
#pragma unroll
    for (int j = 0; j < 3; ++j) x[j + 1] = k[(r * 3 + j) * 128 + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sq = warp_sum(x[j] * x[j]);
        if (!lane) parts[j][warp] = sq;
    }
    __syncthreads();
    if (i < 4) {
        float sq = 0.f;
        for (int j = 0; j < 4; ++j) sq += parts[i][j];
        parts[i][0] = rsqrtf(sq + 1e-6f);
    }
    if (!i) {
        const float d = decay[r] + bf_to_f(dt_bias[r % 24]);
        decay[r] = __expf(-__expf(bf_to_f(a_log[r % 24])) * (d > 20.f ? d : log1pf(__expf(d))));
    }
    if (i < 3) beta[3 * r + i] = silence_sigmoid(beta[3 * r + i]);
    __syncthreads();
    q[r * 128 + i] = x[0] * (parts[0][0] * rsqrtf(128.f));
#pragma unroll
    for (int j = 0; j < 3; ++j) k[(r * 3 + j) * 128 + i] = x[j + 1] * parts[j + 1][0];
}

template <int Lanes>
__device__ __forceinline__ float gdp_dot(const float4* x, const float4* y) {
    constexpr int I = 32 / Lanes;
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < I; ++i) {
        dot += x[i].x * y[i].x;
        dot += x[i].y * y[i].y;
        dot += x[i].z * y[i].z;
        dot += x[i].w * y[i].w;
    }
#pragma unroll
    for (int mask = Lanes / 2; mask; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
    return dot;
}

// Lanes own one value channel. The reduction order differs from exact verification.
template <int Lanes>
__global__ void gdp_scan(const float4* __restrict__ q, const float4* __restrict__ k, const float* __restrict__ v,
                         const float* __restrict__ decay, const float* __restrict__ beta, float4* __restrict__ state,
                         int rows, float* __restrict__ out) {
    constexpr int I = 32 / Lanes;
    const int tid = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int channel = tid / Lanes, lane = tid % Lanes, head = channel / 64;
    float4 s[I];
#pragma unroll
    for (int i = 0; i < I; ++i) s[i] = state[channel * 32 + lane + i * Lanes];
    float cur_d = 0.f;
    float4 cur_key[3][I];
    float4 cur_query[I];
    float cur_vv[3], cur_bb[3];
    auto load_row = [&](int t, float& d, float4 (&key)[3][I], float4 (&query)[I], float (&vv)[3], float (&bb)[3]) {
        const int r = t * 24 + head;
        d = decay[r];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int h = r * 3 + j;
#pragma unroll
            for (int i = 0; i < I; ++i) key[j][i] = k[h * 32 + lane + i * Lanes];
            vv[j] = v[h * 64 + channel % 64];
            bb[j] = beta[h];
        }
#pragma unroll
        for (int i = 0; i < I; ++i) query[i] = q[r * 32 + lane + i * Lanes];
    };
    if (rows <= 0) return;
    load_row(0, cur_d, cur_key, cur_query, cur_vv, cur_bb);
    for (int t = 0; t < rows; ++t) {
        float next_d = 0.f;
        float4 next_key[3][I];
        float4 next_query[I];
        float next_vv[3], next_bb[3];
        if (t + 1 < rows) load_row(t + 1, next_d, next_key, next_query, next_vv, next_bb);
#pragma unroll
        for (int i = 0; i < I; ++i) {
            s[i].x *= cur_d; s[i].y *= cur_d; s[i].z *= cur_d; s[i].w *= cur_d;
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float delta = cur_bb[j] * (cur_vv[j] - gdp_dot<Lanes>(s, cur_key[j]));
#pragma unroll
            for (int i = 0; i < I; ++i) {
                s[i].x += delta * cur_key[j][i].x; s[i].y += delta * cur_key[j][i].y;
                s[i].z += delta * cur_key[j][i].z; s[i].w += delta * cur_key[j][i].w;
            }
        }
        const float result = gdp_dot<Lanes>(s, cur_query);
        if (!lane) out[t * 1536 + channel] = result;
        if (t + 1 < rows) {
            cur_d = next_d;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                cur_vv[j] = next_vv[j]; cur_bb[j] = next_bb[j];
#pragma unroll
                for (int i = 0; i < I; ++i) cur_key[j][i] = next_key[j][i];
            }
#pragma unroll
            for (int i = 0; i < I; ++i) cur_query[i] = next_query[i];
        }
    }
#pragma unroll
    for (int i = 0; i < I; ++i) state[channel * 32 + lane + i * Lanes] = s[i];
}

void gdp_prefill(float* q, float* k, const float* v, float* decay, float* beta, const uint16_t* a_log,
                 const uint16_t* dt_bias, float* state, int rows, float* out, void* stream, void* tc_scratch) {
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int kLanes = 32;
    gdp_prepare<<<rows * 24, 128, 0, st>>>(q, k, decay, beta, a_log, dt_bias);
    check("gdp_prepare");
    if (gdp_scan_tc(q, k, v, decay, beta, state, state, rows, out, tc_scratch, stream)) return;
    gdp_scan<kLanes><<<(24 * 64 * kLanes) / 128, 128, 0, st>>>(reinterpret_cast<const float4*>(q),
        reinterpret_cast<const float4*>(k), v, decay, beta, reinterpret_cast<float4*>(state), rows, out);
    check("gdp_scan");
}

__global__ void gdp_prepare_controls(float* decay, float* beta, const uint16_t* a_log, const uint16_t* dt_bias,
                                     int count) {
    const int r = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (r >= count) return;
    const float d = decay[r] + bf_to_f(dt_bias[r % 24]);
    decay[r] = __expf(-__expf(bf_to_f(a_log[r % 24])) * (d > 20.f ? d : log1pf(__expf(d))));
    for (int i = 0; i < 3; ++i) beta[3 * r + i] = silence_sigmoid(beta[3 * r + i]);
}

void gdp_prefill_normalized(float* q, float* k, const float* v, float* decay, float* beta, const uint16_t* a_log,
                            const uint16_t* dt_bias, float* state, int rows, float* out, void* stream,
                            void* tc_scratch) {
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int kLanes = 32;
    const int count = rows * 24;
    gdp_prepare_controls<<<(count + 255) / 256, 256, 0, st>>>(decay, beta, a_log, dt_bias, count);
    check("gdp_prepare_controls");
    if (gdp_scan_tc(q, k, v, decay, beta, state, state, rows, out, tc_scratch, stream)) return;
    gdp_scan<kLanes><<<(24 * 64 * kLanes) / 128, 128, 0, st>>>(reinterpret_cast<const float4*>(q),
        reinterpret_cast<const float4*>(k), v, decay, beta, reinterpret_cast<float4*>(state), rows, out);
    check("gdp_scan");
}

bool gdp_prefill_normalized_bf16(const uint16_t* q, const uint16_t* k, const float* v, float* decay, float* beta,
                                 const uint16_t* a_log, const uint16_t* dt_bias, float* state, int rows, float* out,
                                 void* stream, void* tc_scratch) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (!gdp_scan_tc_eligible(q, k, v, state, state, rows, out, tc_scratch)) return false;
    const int count = rows * 24;
    gdp_prepare_controls<<<(count + 255) / 256, 256, 0, st>>>(decay, beta, a_log, dt_bias, count);
    check("gdp_prepare_controls");
    return gdp_scan_tc_bf16(q, k, v, decay, beta, state, state, rows, out, tc_scratch, stream);
}

// Each of the first 64 threads keeps one state row across the sequence. The padded tile
// transposes state at the global memory boundary, including the intermediate verify snapshots.
__global__ void gdp_window_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
                                  const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, int heads,
                                  int kdim, float* __restrict__ state, float* __restrict__ gdp_slot,
                                  size_t slot_stride, int layer_base, int T, size_t q_stride, size_t k_stride,
                                  size_t v_stride, float* __restrict__ out, size_t out_stride) {
    constexpr int vdim = 64, house = 3;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float qn[128];
    __shared__ float kn[3][128];
    __shared__ float red[4][4];
    __shared__ float gsh;
    __shared__ float betash[3];
    __shared__ float tile[128][65];
    const int warp = tid >> 5, lane = tid & 31;
    float values[128];
    for (int i = 0; i < 64; ++i) tile[tid][i] = state[((size_t) h * 64 + i) * 128 + tid];
    __syncthreads();
    if (tid < 64) {
#pragma unroll
        for (int d = 0; d < 128; ++d) values[d] = tile[d][tid];
    }
    for (int t = 0; t < T; ++t) {
        const float qv = q[(size_t) t * q_stride + (size_t) h * 128 + tid];
        float kv[3];
        const float qsq = warp_sum(qv * qv);
        if (lane == 0) red[0][warp] = qsq;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            kv[j] = k[(size_t) t * k_stride + (size_t) (h * 3 + j) * 128 + tid];
            const float sq = warp_sum(kv[j] * kv[j]);
            if (lane == 0) red[j + 1][warp] = sq;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.f;
            for (int w = 0; w < 4; ++w) sum += red[tid][w];
            red[tid][0] = rsqrtf(sum + 1e-6f);
        }
        if (tid == 0) {
            const float dl = decay_logits[(size_t) t * heads + h] + bf_to_f(dt_bias[h]);
            const float sp = dl > 20.f ? dl : log1pf(__expf(dl));
            gsh = -__expf(bf_to_f(a_log[h])) * sp;
            for (int j = 0; j < house; ++j)
                betash[j] = silence_sigmoid(beta_logits[(size_t) t * heads * house + (size_t) h * house + j]);
        }
        __syncthreads();

        // Keep kdim runtime: constant folding rsqrtf changes the reference bits.
        qn[tid] = qv * (red[0][0] * rsqrtf((float) kdim));
#pragma unroll
        for (int j = 0; j < 3; ++j) kn[j][tid] = kv[j] * red[j + 1][0];
        __syncthreads();
        if (tid < vdim) {
            const int vi = tid;
            const float decay = __expf(gsh);
            // Fold each state update into the next dot product without changing its summation order.
            float o = 0.f;
#pragma unroll
            for (int d = 0; d < 128; ++d) {
                values[d] *= decay;
                o += values[d] * kn[0][d];
            }
#pragma unroll 1
            for (int j = 0; j < 3; ++j) {
                const float vj = v[(size_t) t * v_stride + (size_t) (h * house + j) * vdim + vi];
                const float delta = betash[j] * (vj - o);
                const float* next = j == 2 ? qn : kn[j + 1];
                o = 0.f;
#pragma unroll
                for (int d = 0; d < 128; ++d) {
                    values[d] += delta * kn[j][d];
                    o += values[d] * next[d];
                }
            }
            out[(size_t) t * out_stride + (size_t) h * vdim + vi] = o;
        }
        if (tid < 64 && (gdp_slot || t == T - 1)) {
#pragma unroll
            for (int d = 0; d < 128; ++d) tile[d][tid] = values[d];
        }
        __syncthreads();
        if (gdp_slot != nullptr && t < T - 1) {
            float* base = gdp_slot + (size_t) (t + 1) * slot_stride + layer_base + (size_t) h * vdim * kdim;
            for (int k = 0; k < vdim; ++k) {
                base[(size_t) k * kdim + tid] = tile[tid][k];
            }
        }
    }

    for (int k = 0; k < vdim; ++k) {
        state[((size_t) h * vdim + k) * kdim + tid] = tile[tid][k];
    }
}

void gdp_recurrence_window(const float* q, const float* k, const float* v, const float* decay_logits,
                           const float* beta_logits, const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim,
                           int vdim, int house, int T, int gdp_index, size_t q_stride, size_t k_stride, size_t v_stride,
                           float* state, float* gdp_slot, size_t slot_stride, float* out, size_t out_stride, void* stream) {
    if (T < 1 || (slot_stride && T > 8)) {
        halo::log::error("halo mistral5", "gdp_window: bad rows T=%d", T);
        std::abort();
    }
    if (kdim != 128 || vdim != 64 || house != 3) {
        halo::log::error("halo mistral5", "gdp_window: unsupported geometry");
        std::abort();
    }
    if ((slot_stride != 0) != (gdp_slot != nullptr)) {
        halo::log::error("halo mistral5", "gdp_window: missing slot buffer");
        std::abort();
    }
    if (gdp_index < 0) {
        halo::log::error("halo mistral5", "gdp_window: bad layer %d", gdp_index);
        std::abort();
    }
    gdp_window_kernel<<<heads, 128, 0, (cudaStream_t) stream>>>(
        q, k, v, decay_logits, beta_logits, a_log, dt_bias, heads, kdim, state, gdp_slot, slot_stride,
        (size_t) gdp_index * 24 * 64 * 128, T, q_stride, k_stride, v_stride, out, out_stride);
    check("gdp_recurrence_window");
}

__global__ void gdp_window_batch_kernel(const __grid_constant__ GdpBatch batch,
                                        const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                                        int kdim, size_t layer_base) {
    if (blockIdx.y >= (unsigned) batch.nseg) return;
    const int h = (int) blockIdx.x, tid = (int) threadIdx.x;
    const GdpBatchSeg& s = batch.seg[blockIdx.y];
    const float* q = s.qconv;
    const float* k = s.kconv;
    const float* v = s.vconv;
    const float* decay_logits = s.decay;
    const float* beta_logits = s.beta;
    float* state = s.state;
    float* gdp_slot = s.gdp_slot;
    const size_t slot_stride = s.gdp_slot_stride;
    float* out = s.raw;
    const int T = s.rows;
    constexpr int vdim = 64, house = 3;
    constexpr size_t q_stride = 3072, k_stride = 9216, v_stride = 4608, out_stride = 1536;
    __shared__ float qn[128];
    __shared__ float kn[3][128];
    __shared__ float red[4][4];
    __shared__ float gsh;
    __shared__ float betash[3];
    __shared__ float tile[128][65];
    const int warp = tid >> 5, lane = tid & 31;
    float values[128];
    for (int i = 0; i < 64; ++i) tile[tid][i] = state[((size_t) h * 64 + i) * 128 + tid];
    __syncthreads();
    if (tid < 64) {
#pragma unroll
        for (int d = 0; d < 128; ++d) values[d] = tile[d][tid];
    }
    for (int t = 0; t < T; ++t) {
        const float qv = q[(size_t) t * q_stride + (size_t) h * 128 + tid];
        float kv[3];
        const float qsq = warp_sum(qv * qv);
        if (lane == 0) red[0][warp] = qsq;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            kv[j] = k[(size_t) t * k_stride + (size_t) (h * 3 + j) * 128 + tid];
            const float sq = warp_sum(kv[j] * kv[j]);
            if (lane == 0) red[j + 1][warp] = sq;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.f;
            for (int w = 0; w < 4; ++w) sum += red[tid][w];
            red[tid][0] = rsqrtf(sum + 1e-6f);
        }
        if (tid == 0) {
            const float dl = decay_logits[(size_t) t * 24 + h] + bf_to_f(dt_bias[h]);
            const float sp = dl > 20.f ? dl : log1pf(__expf(dl));
            gsh = -__expf(bf_to_f(a_log[h])) * sp;
            for (int j = 0; j < house; ++j)
                betash[j] = silence_sigmoid(beta_logits[(size_t) t * 24 * house + (size_t) h * house + j]);
        }
        __syncthreads();
        qn[tid] = qv * (red[0][0] * rsqrtf((float) kdim));
#pragma unroll
        for (int j = 0; j < 3; ++j) kn[j][tid] = kv[j] * red[j + 1][0];
        __syncthreads();
        if (tid < vdim) {
            const int vi = tid;
            const float decay = __expf(gsh);
            float o = 0.f;
#pragma unroll
            for (int d = 0; d < 128; ++d) {
                values[d] *= decay;
                o += values[d] * kn[0][d];
            }
#pragma unroll 1
            for (int j = 0; j < 3; ++j) {
                const float vj = v[(size_t) t * v_stride + (size_t) (h * house + j) * vdim + vi];
                const float delta = betash[j] * (vj - o);
                const float* next = j == 2 ? qn : kn[j + 1];
                o = 0.f;
#pragma unroll
                for (int d = 0; d < 128; ++d) {
                    values[d] += delta * kn[j][d];
                    o += values[d] * next[d];
                }
            }
            out[(size_t) t * out_stride + (size_t) h * vdim + vi] = o;
        }
        if (tid < 64 && (gdp_slot || t == T - 1)) {
#pragma unroll
            for (int d = 0; d < 128; ++d) tile[d][tid] = values[d];
        }
        __syncthreads();
        if (gdp_slot != nullptr && t < T - 1) {
            float* base = gdp_slot + (size_t) (t + 1) * slot_stride + layer_base + (size_t) h * vdim * kdim;
            for (int k = 0; k < vdim; ++k) base[(size_t) k * kdim + tid] = tile[tid][k];
        }
    }
    for (int k = 0; k < vdim; ++k) state[((size_t) h * vdim + k) * kdim + tid] = tile[tid][k];
}

void gdp_recurrence_batch(const GdpBatchSeg* segs, int nseg, const uint16_t* a_log, const uint16_t* dt_bias,
                          int gdp_index, void* stream) {
    if (nseg < 1 || nseg > 8 || gdp_index < 0) {
        halo::log::error("halo mistral5", "gdp_window_batch: bad batch n=%d layer=%d", nseg, gdp_index);
        std::abort();
    }
    const GdpBatch batch = make_gdp_batch(segs, nseg);
    gdp_window_batch_kernel<<<dim3(24, (unsigned) nseg), 128, 0, (cudaStream_t) stream>>>(
        batch, a_log, dt_bias, 128, (size_t) gdp_index * 24 * 64 * 128);
    check("gdp_recurrence_batch");
}

void rmsnorm_gated_groups(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size, float eps,
                          float* out, void* stream, void* q8_out) {
    rmsnorm_gated_kernel<<<groups, group_size, 0, (cudaStream_t) stream>>>(
        x, gate, weight, groups, group_size, eps, out, static_cast<Q81Block*>(q8_out));
    check("rmsnorm_gated_groups");
}

// The same gated RMSNorm as rmsnorm_gated_kernel for a window of T rows: one block per group per row,
// row t = blockIdx.x / groups. The group arithmetic is unchanged and per-row, so the rows share nothing.
__global__ void rmsnorm_gated_window_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                            const uint16_t* __restrict__ w, int groups, int gs, float eps,
                                            float* __restrict__ out, size_t row_stride, size_t out_stride, int T,
                                            Q81Block* __restrict__ q8_out) {
    const int t = (int) blockIdx.x / groups;
    const int g = (int) blockIdx.x % groups;
    if (t >= T) return;
    const int th = (int) threadIdx.x;
    __shared__ float red[8];
    const int nt = (int) blockDim.x;
    const int warp = th >> 5, lane = th & 31;
    const size_t base = (size_t) t * row_stride + (size_t) g * gs;
    float xv = 0.f;
    if (th < gs) {
        const int i = (int) base + th;
        const float z = gate[i];
        const float silu = z / (1.0f + __expf(-z));
        xv = x[i] * silu;
    }
    float sq = warp_sum(xv * xv);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (th == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / (float) gs + eps);
    }
    __syncthreads();
    if (th < gs) {
        const size_t o = (size_t) t * out_stride + (size_t) g * gs + th;
        const float v = xv * red[0] * bf_to_f(w[(size_t) g * gs + th]);
        out[o] = v;
        if (q8_out != nullptr) q8_store_lane(v, q8_out + o / 32, lane);
    }
}

void rmsnorm_gated_groups_window(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size,
                                 float eps, int T, size_t row_stride, float* out, size_t out_stride, void* stream,
                                 void* q8_out) {
    if (T < 1) {
        halo::log::error("halo mistral5", "gdp_window: bad rows T=%d", T);
        std::abort();
    }
    rmsnorm_gated_window_kernel<<<groups * T, group_size, 0, (cudaStream_t) stream>>>(
        x, gate, weight, groups, group_size, eps, out, row_stride, out_stride, T, static_cast<Q81Block*>(q8_out));
    check("rmsnorm_gated_groups_window");
}

__global__ void rmsnorm_gated_batch_kernel(const __grid_constant__ GdpBatch batch,
                                           const uint16_t* __restrict__ w, int groups, int gs, float eps,
                                           size_t row_stride, size_t out_stride) {
    if (blockIdx.z >= (unsigned) batch.nseg) return;
    const GdpBatchSeg& s = batch.seg[blockIdx.z];
    const int t = (int) blockIdx.y, g = (int) blockIdx.x;
    if (t >= s.rows) return;
    const int th = (int) threadIdx.x;
    __shared__ float red[8];
    const int nt = (int) blockDim.x;
    const int warp = th >> 5, lane = th & 31;
    const size_t base = (size_t) t * row_stride + (size_t) g * gs;
    float xv = 0.f;
    if (th < gs) {
        const int i = (int) base + th;
        const float z = s.gate[i];
        const float silu = z / (1.0f + __expf(-z));
        xv = s.raw[i] * silu;
    }
    float sq = warp_sum(xv * xv);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (th == 0) {
        float sum = 0.f;
        for (int i = 0; i < nt / 32; ++i) sum += red[i];
        red[0] = rsqrtf(sum / (float) gs + eps);
    }
    __syncthreads();
    if (th < gs)
        s.gated[(size_t) t * out_stride + (size_t) g * gs + th] =
            xv * red[0] * bf_to_f(w[(size_t) g * gs + th]);
}

void rmsnorm_gated_batch(const GdpBatchSeg* segs, int nseg, const uint16_t* weight, int groups, int group_size,
                         float eps, size_t row_stride, size_t out_stride, int max_rows, void* stream) {
    if (nseg < 1 || nseg > 8 || groups <= 0 || group_size <= 0 || max_rows < 1) {
        halo::log::error("halo mistral5", "rmsnorm_gated_batch: bad geometry");
        std::abort();
    }
    const GdpBatch batch = make_gdp_batch(segs, nseg);
    rmsnorm_gated_batch_kernel<<<dim3((unsigned) groups, (unsigned) max_rows, (unsigned) nseg), (unsigned) group_size,
                                 0, (cudaStream_t) stream>>>(batch, weight, groups, group_size, eps, row_stride,
                                                            out_stride);
    check("rmsnorm_gated_batch");
}

void layernorm_vec(const float* x, const uint16_t* w, const uint16_t* b, int n, float eps, float* out, void* stream) {
    layernorm_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x, w, b, n, eps, out);
    check("layernorm_vec");
}

void store_sparse_kv(uint16_t* k_cache, uint16_t* v_cache, int pos, const float* k, const float* v, int head_dim, void* stream) {
    const int threads = 256, blocks = (head_dim + threads - 1) / threads;
    store_kv_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(k_cache, v_cache, pos, k, v, head_dim);
    check("store_sparse_kv");
}

void store_indexer_k(uint16_t* k_cache, int pos, const float* k, int head_dim, void* stream) {
    const int threads = 256, blocks = (head_dim + threads - 1) / threads;
    store_ik_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(k_cache, pos, k, head_dim);
    check("store_indexer_k");
}
void embed_rmsnorm2_rows(const uint16_t* table, const float* hidden, int H, int rows, float eps,
                         const uint16_t* w_e, const uint16_t* w_h, float* cat, void* stream) {
    const int threads = 256;
    embed_rmsnorm2_kernel<<<(unsigned) rows, threads, 0, (cudaStream_t) stream>>>(table, hidden, H, eps, w_e, w_h, cat);
    check("embed_rmsnorm2_rows");
}

void embed_rmsnorm2_f32_rows(const float* embed, const float* hidden, int H, int rows, float eps,
                             const uint16_t* w_e, const uint16_t* w_h, float* cat, void* stream) {
    embed_rmsnorm2_f32_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(embed, hidden, H, eps, w_e, w_h,
                                                                                   cat);
    check("embed_rmsnorm2_f32_rows");
}

void rmsnorm_rows(const float* x, const uint16_t* w, int n, int rows, float eps, float* out, void* stream,
                  void* q8_out) {
    if (q8_out != nullptr && n > 0 && (n & 31) == 0 && (size_t) n * sizeof(float) <= 48 * 1024)
        rmsnorm_rows_q8_kernel<<<rows, 256, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(
            x, w, n, eps, out, static_cast<Q81Block*>(q8_out));
    else
        rmsnorm_rows_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("rmsnorm_rows");
}

void layernorm_rows(const float* x, const uint16_t* w, const uint16_t* b, int n, int rows, float eps, float* out,
                    void* stream) {
    layernorm_rows_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, w, b, n, eps, out);
    check("layernorm_rows");
}

void store_sparse_kv_rows(uint16_t* k_cache, uint16_t* v_cache, int p0, const float* k, const float* v, int head_dim,
                          int rows, void* stream) {
    const int threads = 256, bx = (head_dim + threads - 1) / threads;
    dim3 grid((unsigned) bx, (unsigned) rows);
    store_sparse_kv_rows_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(k_cache, v_cache, p0, k, v, head_dim);
    check("store_sparse_kv_rows");
}

void store_sparse_kv_cell_mod(uint16_t* k_cache, uint16_t* v_cache, const int32_t* cell_dev, int add, int mod,
                              const float* k, const float* v, int head_dim, void* stream) {
    const int threads = 256, bx = (head_dim + threads - 1) / threads;
    store_sparse_kv_cell_mod_kernel<<<bx, threads, 0, (cudaStream_t) stream>>>(k_cache, v_cache, cell_dev, add, mod,
                                                                               k, v, head_dim);
    check("store_sparse_kv_cell_mod");
}

void store_indexer_k_rows(uint16_t* k_cache, int p0, const float* k, int head_dim, int rows, void* stream) {
    const int threads = 256, bx = (head_dim + threads - 1) / threads;
    dim3 grid((unsigned) bx, (unsigned) rows);
    store_ik_rows_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(k_cache, p0, k, head_dim);
    check("store_indexer_k_rows");
}

void sparse_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx, int k, int rows,
                 int heads, int head_dim, float scale, float* out, void* stream, int64_t cache_row_stride) {
    // One fast path: the tile kernel serves every k this model runs (1..2048). Geometry the tile layout
    // excludes is refused, not switched away from at call time.
    if (head_dim != 256 || k <= 0 || k > 2048 || rows <= 0 || heads % kSparseTileG != 0 || cache_row_stride < 0) {
        halo::log::error("halo mistral5", "sparse_attn: bad geometry k=%d rows=%d heads=%d head_dim=%d",
                         k, rows, heads, head_dim);
        std::abort();
    }
    static bool attr_set = false;
    if (!attr_set) {
        if (cudaFuncSetAttribute(sparse_attn_tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sparse_tile_shared_bytes(kSparseTileG, kSparseTileC)) != cudaSuccess ||
            cudaFuncSetAttribute(sparse_attn_online_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) kOnlineShared) != cudaSuccess) {
            halo::log::error("halo mistral5", "sparse_attn: shared memory request failed");
            std::abort();
        }
        attr_set = true;
    }
    if (rows >= 32 && k >= 512 && heads % kOnlineG == 0) {
        sparse_attn_online_kernel<<<dim3(heads / kOnlineG, rows), 256, (int) kOnlineShared,
                                    (cudaStream_t) stream>>>(q, k_cache, v_cache, idx, k, scale, out,
                                                             cache_row_stride);
    } else {
        sparse_attn_tile_kernel<<<dim3(heads / kSparseTileG, rows), 256, (int) sparse_tile_shared_bytes(kSparseTileG, kSparseTileC),
                                   (cudaStream_t) stream>>>(q, k_cache, v_cache, idx, k, nullptr, scale, out,
                                                            cache_row_stride);
    }
    check("sparse_attn");
}

void sparse_attn_dyn_k(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx,
                       const int32_t* k_dev, int rows, int heads, int head_dim, float scale, float* out, void* stream,
                       int64_t cache_row_stride) {
    if (head_dim != 256 || rows <= 0 || heads % kSparseTileG != 0 || cache_row_stride < 0 || k_dev == nullptr) {
        halo::log::error("halo mistral5", "sparse_attn_dyn_k: bad geometry rows=%d heads=%d head_dim=%d", rows, heads,
                         head_dim);
        std::abort();
    }
    static bool attr_set = false;
    if (!attr_set) {
        if (cudaFuncSetAttribute(sparse_attn_tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sparse_tile_shared_bytes(kSparseTileG, kSparseTileC)) != cudaSuccess) {
            halo::log::error("halo mistral5", "sparse_attn_dyn_k: shared memory request failed");
            std::abort();
        }
        attr_set = true;
    }
    sparse_attn_tile_kernel<<<dim3(heads / kSparseTileG, rows), 256,
                               (int) sparse_tile_shared_bytes(kSparseTileG, kSparseTileC), (cudaStream_t) stream>>>(
        q, k_cache, v_cache, idx, 2048, k_dev, scale, out, cache_row_stride);
    check("sparse_attn_dyn_k");
}

// Test-only entry for the frozen per-head kernel: the gpu parity test's bitwise reference (SHARED-KV-TILES.md
// Control 0 names the current GPU kernel as the reference; a CPU transcription cannot be bitwise-equal to
// CUDA output). It bypasses the launcher guard, so the test keeps the guard's bounds. The engine never calls
// it; it exists so the reference's SASS stays the frozen kernel's.
void sparse_attn_ref_for_test(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx,
                              int k, int heads, int head_dim, float scale, float* out, void* stream) {
    if (head_dim != 256 || k <= 0 || k > 2048) {
        halo::log::error("halo mistral5", "sparse_attn_ref_for_test: bad geometry k=%d", k);
        std::abort();
    }
    sparse_attn_kernel<<<heads, 256, 0, (cudaStream_t) stream>>>(q, k_cache, v_cache, idx, k, heads, head_dim, scale, out);
    check("sparse_attn_ref_for_test");
}

}  // namespace halo::models::mistral5::kernels
