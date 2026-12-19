// src/models/nemotron_h/kernels/ops.cu - embedding gather, router matvec, routing/plan, ReLU^2, combine and copies
// for NemotronH-MoE.
#include "halo/models/nemotron_h/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace halo::models::nemotron_h::k {
namespace {

__device__ float warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ float warp_sum_all(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void embed_gather_kernel(const int32_t* __restrict__ tokens, const uint16_t* __restrict__ table, int T, int D,
                                    float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * D) return;
    const int t = (int) (i / D), c = (int) (i % D);
    const int32_t tok = tokens[t];
    const uint32_t bits = (uint32_t) table[(size_t) tok * D + c] << 16;
    out[i] = __uint_as_float(bits);
}

__global__ void f32_matvec_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int T,
                                  int n_in, int n_out) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp >= T * n_out) return;
    const int t = warp / n_out, o = warp % n_out;
    const float* wr = w + (size_t) o * n_in;
    const float* xr = x + (size_t) t * n_in;
    float s = 0.0f;
    for (int i = lane; i < n_in; i += 32) s = fmaf(wr[i], xr[i], s);
    s = warp_sum(s);
    if (lane == 0) y[(size_t) t * n_out + o] = s;
}

__global__ void f32_matvec_small_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                        float* __restrict__ y, int T, int n_in, int n_out) {
    const int idx = blockIdx.x;
    const int t = idx / n_out, o = idx % n_out;
    const float* wr = w + (size_t) o * n_in;
    const float* xr = x + (size_t) t * n_in;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) s = fmaf(wr[i], xr[i], s);
    s = warp_sum(s);
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) tot += red[k];
        y[(size_t) t * n_out + o] = tot;
    }
}

__global__ void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int T, int n_expert,
                             int k, float scale, int32_t* __restrict__ sel, float* __restrict__ weight) {
    if (threadIdx.x != 0) return;
    const int t = blockIdx.x;
    if (t >= T) return;
    // e_score_correction_bias is added for selection only; the weights use the un-biased sigmoid.
    // E = 128 and K <= 16 are checked at load; the arrays are fixed for that shape.
    float sc[kTopK];
    int id[kTopK];
    float scores[128];
    float choice[128];
    for (int e = 0; e < n_expert; ++e) {
        const float z = logits[(size_t) t * n_expert + e];
        const float p = 1.0f / (1.0f + expf(-z));
        scores[e] = p;
        choice[e] = p + (bias ? bias[e] : 0.0f);
    }
    for (int j = 0; j < k; ++j) {
        int best = -1;
        float bv = -INFINITY;
        for (int e = 0; e < n_expert; ++e) {
            if (choice[e] > bv) {
                bv = choice[e];
                best = e;
            }
        }
        id[j] = best;
        sc[j] = scores[best];
        choice[best] = -INFINITY;
    }
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += sc[j];
    const float inv = 1.0f / (sum + 1e-20f);
    for (int j = 0; j < k; ++j) {
        sel[(size_t) t * k + j] = id[j];
        weight[(size_t) t * k + j] = sc[j] * inv * scale;
    }
}

__global__ void moe_plan_kernel(const int32_t* __restrict__ sel, int T, int k, int n_expert, int32_t* __restrict__ bounds,
                                int32_t* __restrict__ row_of, int32_t* __restrict__ src_tok,
                                int32_t* __restrict__ expert_of) {
    if (threadIdx.x != 0) return;
    int counts[128];
    int cursor[128];
    for (int e = 0; e < n_expert; ++e) counts[e] = 0;
    const int R = T * k;
    for (int r = 0; r < R; ++r) ++counts[sel[r]];
    int acc = 0;
    for (int e = 0; e < n_expert; ++e) {
        bounds[e] = acc;
        cursor[e] = acc;
        acc += counts[e];
    }
    bounds[n_expert] = acc;
    for (int r = 0; r < R; ++r) {
        const int e = sel[r];
        const int sorted = cursor[e]++;
        row_of[r] = sorted;
        src_tok[sorted] = r / k;
        expert_of[sorted] = e;
    }
}

__global__ void route_plan_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int T, int n_expert,
                                  int k, float scale, int32_t* __restrict__ sel, float* __restrict__ weight,
                                  int32_t* __restrict__ bounds, int32_t* __restrict__ row_of,
                                  int32_t* __restrict__ src_tok, int32_t* __restrict__ expert_of) {
    __shared__ float sc[128], ch[128];
    __shared__ int32_t s_sel[64];
    __shared__ float s_w[64];
    __shared__ int32_t counts[128];
    const int tid = threadIdx.x;
    for (int t = 0; t < T; ++t) {
        for (int e = tid; e < n_expert; e += blockDim.x) {
            const float z = logits[(size_t) t * n_expert + e];
            const float p = 1.0f / (1.0f + expf(-z));
            sc[e] = p;
            ch[e] = p + (bias ? bias[e] : 0.0f);
        }
        __syncthreads();
        if (tid == 0) {
            int id[16];
            float wv[16];
            for (int j = 0; j < k; ++j) {
                int best = -1;
                float bv = -INFINITY;
                for (int e = 0; e < n_expert; ++e)
                    if (ch[e] > bv) { bv = ch[e]; best = e; }
                id[j] = best;
                wv[j] = sc[best];
                ch[best] = -INFINITY;
            }
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) sum += wv[j];
            const float inv = 1.0f / (sum + 1e-20f);
            for (int j = 0; j < k; ++j) {
                const int pick = t * k + j;
                s_sel[pick] = id[j];
                s_w[pick] = wv[j] * inv * scale;
                sel[pick] = id[j];
                weight[pick] = s_w[pick];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int R = T * k;
        for (int e = 0; e < n_expert; ++e) counts[e] = 0;
        for (int r = 0; r < R; ++r) ++counts[s_sel[r]];
        int acc = 0;
        for (int e = 0; e < n_expert; ++e) {
            bounds[e] = acc;
            const int c = counts[e];
            counts[e] = acc;   // cursor
            acc += c;
        }
        bounds[n_expert] = acc;
        for (int r = 0; r < R; ++r) {
            const int e = s_sel[r];
            const int sorted = counts[e]++;
            row_of[r] = sorted;
            src_tok[sorted] = r / k;
            expert_of[sorted] = e;
        }
    }
}

__global__ void relu2_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] > 0.0f ? x[i] : 0.0f;
    x[i] = v * v;
}

__global__ void moe_combine_kernel(const float* __restrict__ down, const int32_t* __restrict__ row_of,
                                   const float* __restrict__ weight, const float* __restrict__ shared, int T, int k, int D,
                                   float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * D) return;
    const int t = (int) (i / D), d = (int) (i % D);
    float v = shared ? shared[i] : 0.0f;
    for (int slot = 0; slot < k; ++slot) {
        const int r = t * k + slot;
        const int sorted = row_of[r];
        v = fmaf(weight[r], down[(size_t) sorted * D + d], v);
    }
    out[i] = v;
}

__global__ void copy_rows_kernel(const float* __restrict__ src, int64_t ld, float* __restrict__ dst, int64_t width,
                                 int rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * rows) return;
    dst[i] = src[(i / width) * ld + i % width];
}

// ---- grouped expert GEMV (block-32 GGUF formats) ------------------------------------------------------------
struct MQ81 { __half2 ds; int8_t qs[32]; };
struct MQ40 { __half d; uint8_t qs[16]; };
struct MQ50 { __half d; uint8_t qh[4]; uint8_t qs[16]; };
struct MQ80 { __half d; int8_t qs[32]; };
struct MIQ4NL { __half d; uint8_t qs[16]; };
static_assert(sizeof(MQ81) == 36 && sizeof(MQ40) == 18 && sizeof(MQ50) == 22 && sizeof(MQ80) == 34 &&
              sizeof(MIQ4NL) == 18, "GGUF block sizes");

__device__ __align__(4) int8_t moe_iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
__device__ __forceinline__ int moe_load_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    return int(x[2 * i32]) | (int(x[2 * i32 + 1]) << 16);
}
__device__ __forceinline__ int2 moe_iq4_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(moe_iq4nl_values);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ float moe_dot(const MQ40* w, const MQ81* x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = moe_load_b2(w->qs, iqs + i);
        sumi = __dp4a((v >> 0) & 0x0f0f0f0f, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = __dp4a((v >> 4) & 0x0f0f0f0f, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    return __half2float(w->d) * (sumi * ds.x - 4 * ds.y);
}
__device__ __forceinline__ float moe_dot(const MQ50* w, const MQ81* x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = moe_load_b2(w->qs, iqs + i);
        const int vh = moe_load_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010; vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000; vi0 |= (vh << 25) & 0x10000000;
        sumi = __dp4a(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010; vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000; vi1 |= (vh << 9) & 0x10000000;
        sumi = __dp4a(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    return __half2float(w->d) * (sumi * ds.x - 8 * ds.y);
}
__device__ __forceinline__ float moe_dot(const MQ80* w, const MQ81* x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = moe_load_b2(w->qs, iqs + i);
        sumi = __dp4a(v, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
    }
    return __half2float(w->d) * __low2float(x->ds) * float(sumi);
}
__device__ __forceinline__ float moe_dot(const MIQ4NL* w, const MQ81* x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = moe_iq4_lookup(moe_load_b2(w->qs, iqs + i));
        sumi = __dp4a(v.x, q8[i], sumi);
        sumi = __dp4a(v.y, q8[i + 4], sumi);
    }
    return __half2float(w->d) * __low2float(x->ds) * float(sumi);
}

template <typename W, int QI, bool SmallK>
__global__ void __launch_bounds__(128, 1) moe_gemv_kernel(const uint8_t* __restrict__ Wt, size_t expert_bytes,
                                                          const int32_t* __restrict__ expert_of,
                                                          const int32_t* __restrict__ src_tok,
                                                          const MQ81* __restrict__ x_base, float* __restrict__ out,
                                                          int n_in, int n_out) {
    constexpr int WARPS = 4, WARP = 32;
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / QI;
    const int s = blockIdx.y;
    const int e = expert_of[s];
    const int in_row = src_tok ? src_tok[s] : s;
    const int blocks_per_row = n_in / 32;
    const W* w = reinterpret_cast<const W*>(Wt + (size_t) e * expert_bytes);
    const MQ81* x = x_base + (size_t) in_row * blocks_per_row;
    float* y = out + (size_t) s * n_out;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (QI / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) tmp[i] += moe_dot(w + (size_t) (row0 + i) * blocks_per_row + kbx, x + kbx, kqs);
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum_all(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

template <typename W, int QI>
void launch_moe_gemv(const void* w, size_t expert_bytes, const int32_t* expert_of, const int32_t* src_tok,
                     const void* x_q8_1, int n_in, int n_out, int n_entries, float* out, cudaStream_t s) {
    constexpr int WARPS = 4, WARP = 32;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / QI;
    const int blocks_per_row = n_in / 32;
    const dim3 threads(WARP, WARPS);
    const dim3 grid_small((unsigned) ((n_out + WARPS - 1) / WARPS), (unsigned) n_entries);
    const dim3 grid_one((unsigned) n_out, (unsigned) n_entries);
    const auto* Wt = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const MQ81*>(x_q8_1);
    if (blocks_per_row < BLOCKS_PER_ITER)
        moe_gemv_kernel<W, QI, true><<<grid_small, threads, 0, s>>>(Wt, expert_bytes, expert_of, src_tok, x, out, n_in, n_out);
    else
        moe_gemv_kernel<W, QI, false><<<grid_one, threads, 0, s>>>(Wt, expert_bytes, expert_of, src_tok, x, out, n_in, n_out);
}

}  // namespace

bool moe_gemv_supported(int ggml_type) {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 8 || ggml_type == 20;
}

void moe_gemv(int ggml_type, const void* w, size_t expert_bytes, const int32_t* expert_of, const int32_t* src_tok,
              const void* x_q8_1, int n_in, int n_out, int n_entries, float* out, void* stream) {
    if (n_entries <= 0 || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    switch (ggml_type) {
        case 2: launch_moe_gemv<MQ40, 4>(w, expert_bytes, expert_of, src_tok, x_q8_1, n_in, n_out, n_entries, out, s); break;
        case 6: launch_moe_gemv<MQ50, 4>(w, expert_bytes, expert_of, src_tok, x_q8_1, n_in, n_out, n_entries, out, s); break;
        case 8: launch_moe_gemv<MQ80, 8>(w, expert_bytes, expert_of, src_tok, x_q8_1, n_in, n_out, n_entries, out, s); break;
        case 20: launch_moe_gemv<MIQ4NL, 4>(w, expert_bytes, expert_of, src_tok, x_q8_1, n_in, n_out, n_entries, out, s); break;
        default: break;
    }
}

void embed_gather(const int32_t* tokens, const uint16_t* table, int T, int D, float* out, void* stream) {
    const int64_t n = (int64_t) T * D;
    if (n <= 0) return;
    embed_gather_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(tokens, table, T, D, out);
}

void f32_matvec(const float* w, const float* x, float* y, int T, int n_in, int n_out, void* stream) {
    if (T <= 0 || n_out <= 0) return;
    if (T <= 5) {
        f32_matvec_small_kernel<<<(unsigned) (T * n_out), 256, 0, (cudaStream_t) stream>>>(w, x, y, T, n_in, n_out);
        return;
    }
    const int warps = T * n_out;
    const int threads = 256;
    f32_matvec_kernel<<<(warps * 32 + threads - 1) / threads, threads, 0, (cudaStream_t) stream>>>(w, x, y, T, n_in,
                                                                                                    n_out);
}

void moe_route(const float* logits, const float* bias, int T, int n_expert, int k, float scale, int32_t* sel,
               float* weight, void* stream) {
    if (T <= 0) return;
    route_kernel<<<(unsigned) T, 32, 0, (cudaStream_t) stream>>>(logits, bias, T, n_expert, k, scale, sel, weight);
}

void moe_route_plan(const float* logits, const float* bias, int T, int n_expert, int k, float scale, int32_t* sel,
                    float* weight, int32_t* bounds, int32_t* row_of, int32_t* src_tok, int32_t* expert_of,
                    void* stream) {
    if (T <= 0) return;
    route_plan_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(logits, bias, T, n_expert, k, scale, sel, weight, bounds,
                                                            row_of, src_tok, expert_of);
}

void moe_plan(const int32_t* sel, int T, int k, int n_expert, int32_t* bounds, int32_t* row_of, int32_t* src_tok,
              int32_t* expert_of, void* stream) {
    moe_plan_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(sel, T, k, n_expert, bounds, row_of, src_tok, expert_of);
}

void relu2_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    relu2_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, n);
}

void moe_combine(const float* down, const int32_t* row_of, const float* weight, const float* shared, int T, int k,
                 int D, float* out, void* stream) {
    const int64_t n = (int64_t) T * D;
    if (n <= 0) return;
    moe_combine_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(down, row_of, weight, shared,
                                                                                          T, k, D, out);
}

void copy_rows_f32(const float* src, int64_t ld, float* dst, int64_t width, int rows, void* stream) {
    const int64_t n = width * rows;
    if (n <= 0) return;
    copy_rows_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(src, ld, dst, width, rows);
}

}  // namespace halo::models::nemotron_h::k
