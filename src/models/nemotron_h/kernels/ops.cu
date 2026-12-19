// src/models/nemotron_h/kernels/ops.cu - embedding gather, router matvec, routing/plan, ReLU^2, combine and copies
// for NemotronH-MoE.
#include "halo/models/nemotron_h/kernels.hpp"

#include <cuda_runtime.h>

namespace halo::models::nemotron_h::k {
namespace {

__device__ float warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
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

}  // namespace

void embed_gather(const int32_t* tokens, const uint16_t* table, int T, int D, float* out, void* stream) {
    const int64_t n = (int64_t) T * D;
    if (n <= 0) return;
    embed_gather_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(tokens, table, T, D, out);
}

void f32_matvec(const float* w, const float* x, float* y, int T, int n_in, int n_out, void* stream) {
    if (T <= 0 || n_out <= 0) return;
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
