// src/models/mistral5/kernels/ops.cu - elementwise, recurrence and attention kernels for mistral5.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include "halo/log.hpp"

#include <cstdio>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {

__device__ __forceinline__ float bf_to_f(uint16_t h) { return ::halo::kernels::f32_from_bf16(h); }
__device__ __forceinline__ uint16_t f_to_bf(float x) { return ::halo::kernels::bf16_from_f32(x); }
__device__ __forceinline__ float bf_round(float x) { return bf_to_f(f_to_bf(x)); }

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

__device__ __forceinline__ float silence_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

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

__global__ void wide_init_kernel(const float* __restrict__ embed, int H, uint16_t* __restrict__ streams) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= H) return;
    const uint16_t v = f_to_bf(embed[i]);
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

// ---- wide residual read + RMSNorm
__global__ void wide_read_kernel(const uint16_t* __restrict__ streams, const uint16_t* __restrict__ read_logit,
                                 const uint16_t* __restrict__ norm_w, int H, float eps, float* __restrict__ out) {
    extern __shared__ float smem[];
    float* buf = smem;           // H floats
    __shared__ float red[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    float fac[3];
    for (int s = 0; s < 3; ++s) fac[s] = bf_round(silence_sigmoid(bf_to_f(read_logit[s])));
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

__global__ void wide_write_kernel(uint16_t* __restrict__ streams, const float* __restrict__ update,
                                  const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit, int H,
                                  float max_forget) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= H) return;
    const float up = bf_round(update[i]);
    for (int s = 0; s < 3; ++s) {
        const float w = bf_round(2.f * silence_sigmoid(bf_to_f(write_logit[s])));
        const float r = bf_round(1.f - max_forget * silence_sigmoid(-bf_to_f(retention_logit[s])));
        const float old = bf_to_f(streams[(size_t) s * H + i]);
        streams[(size_t) s * H + i] = f_to_bf(up * w + old * r);
    }
}

// ---- clamped relu^2
__global__ void clamped_relu2_kernel(const float* __restrict__ in, int n, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float c = bf_round(16.f * tanhf(in[i] / 16.f));
    const float r = c > 0.f ? c : 0.f;
    out[i] = bf_round(r * r);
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
    out[i] = acc / (1.0f + expf(-acc));
}

// ---- GDP recurrence
__global__ void gdp_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                           const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
                           const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, int heads, int kdim,
                           int vdim, int house, float* __restrict__ state, float* __restrict__ out) {
    // One block per head, 128 threads.
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float qn[128];
    __shared__ float kn[3][128];
    __shared__ float red[4];
    __shared__ float gsh;
    __shared__ float betash[3];
    const int warp = tid >> 5, lane = tid & 31;

    auto block_sum = [&](float val) {
        val = warp_sum(val);
        if (lane == 0) red[warp] = val;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int w = 0; w < 4; ++w) s += red[w];
            red[0] = s;
        }
        __syncthreads();
        const float r = red[0];
        __syncthreads();
        return r;
    };

    const float qv = (tid < kdim) ? q[h * kdim + tid] : 0.f;
    float qsq = block_sum(qv * qv);
    const float qscale = rsqrtf(qsq + 1e-6f) * rsqrtf((float) kdim);
    if (tid < kdim) qn[tid] = qv * qscale;

    for (int j = 0; j < house; ++j) {
        const float kv = (tid < kdim) ? k[(h * house + j) * kdim + tid] : 0.f;
        const float ksq = block_sum(kv * kv);
        if (tid < kdim) kn[j][tid] = kv * rsqrtf(ksq + 1e-6f);
    }

    if (tid == 0) {
        const float dl = decay_logits[h] + bf_to_f(dt_bias[h]);
        const float sp = dl > 20.f ? dl : log1pf(expf(dl));
        gsh = -expf(bf_to_f(a_log[h])) * sp;
        for (int j = 0; j < house; ++j) betash[j] = silence_sigmoid(beta_logits[h * house + j]);
    }
    __syncthreads();

    if (tid < vdim) {
        const int vi = tid;
        float* S = state + ((size_t) h * vdim + vi) * kdim;
        const float decay = expf(gsh);
        for (int d = 0; d < kdim; ++d) S[d] *= decay;
        for (int j = 0; j < house; ++j) {
            float pred = 0.f;
            for (int d = 0; d < kdim; ++d) pred += S[d] * kn[j][d];
            const float vj = v[(h * house + j) * vdim + vi];
            const float delta = betash[j] * (vj - pred);
            for (int d = 0; d < kdim; ++d) S[d] += delta * kn[j][d];
        }
        float o = 0.f;
        for (int d = 0; d < kdim; ++d) o += S[d] * qn[d];
        out[h * vdim + vi] = o;
    }
}

// ---- gated RMSNorm per group
__global__ void rmsnorm_gated_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                     const uint16_t* __restrict__ w, int groups, int gs, float eps, float* __restrict__ out) {
    const int g = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    __shared__ float red[8];
    const int nt = (int) blockDim.x;
    const int warp = t >> 5, lane = t & 31;
    float xv = 0.f;
    if (t < gs) {
        const int i = g * gs + t;
        const float z = gate[i];
        const float silu = z / (1.0f + expf(-z));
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
        out[i] = xv * red[0] * bf_to_f(w[i]);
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
        const int p = idx[j];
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
        const float e = expf(ss[j] - mx);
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

    float acc = 0.f;
    for (int j = 0; j < kk; ++j) {
        const int p = idx[j];
        acc += probs[j] * bf_to_f(vc[(size_t) p * head_dim + tid]);
    }
    out[h * head_dim + tid] = acc;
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

void wide_init(const float* embed, int H, uint16_t* streams, void* stream) {
    const int threads = 256, blocks = (H + threads - 1) / threads;
    wide_init_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(embed, H, streams);
    check("wide_init");
}

void rmsnorm_vec(const float* x, const uint16_t* w, int n, float eps, float* out, void* stream) {
    rmsnorm_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("rmsnorm_vec");
}

void wide_read_rms(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* norm_w, int H, float eps, float* out,
                   void* stream) {
    wide_read_kernel<<<1, 256, (size_t) H * sizeof(float), (cudaStream_t) stream>>>(streams, read_logit, norm_w, H, eps, out);
    check("wide_read_rms");
}

void wide_readout_rms(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* norm_w, int H, float eps, float* out,
                      void* stream) {
    wide_read_kernel<<<1, 256, (size_t) H * sizeof(float), (cudaStream_t) stream>>>(streams, read_logit, norm_w, H, eps, out);
    check("wide_readout_rms");
}

void wide_write(uint16_t* streams, const float* update, const uint16_t* write_logit, const uint16_t* retention_logit, int H,
                float max_forget, void* stream) {
    const int threads = 256, blocks = (H + threads - 1) / threads;
    wide_write_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(streams, update, write_logit, retention_logit, H, max_forget);
    check("wide_write");
}

void clamped_relu2(const float* in, int n, float* out, void* stream) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    clamped_relu2_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(in, n, out);
    check("clamped_relu2");
}

void conv4_silu(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, void* stream) {
    const int threads = 256, blocks = (C + threads - 1) / threads;
    conv4_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(raw, hist, conv_w, C, out);
    check("conv4_silu");
}

// The same arithmetic as conv4_kernel for a window of T rows. Thread i owns channel i in every row: the tap
// triple, the raw row and the output never cross threads, so the history shift across rows needs no barrier.
// Each row's post-row triple lands in slot t+1 (the caller's per-row conv slot) instead of a cudaMemcpyAsync.
// Slot write guard: slot_stride > 0 and t < T-1. Slot 0 is never touched; row T-1's triple stays the live hist.
__global__ void conv4_window_kernel(const float* __restrict__ raw, float* __restrict__ hist, const uint16_t* __restrict__ w,
                                    int C, float* __restrict__ out, float* __restrict__ conv_slot, size_t slot_stride,
                                    int layer_base, int T) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= C) return;
    float x1 = hist[1 * C + i], x2 = hist[2 * C + i];
    for (int t = 0; t < T; ++t) {
        const float x0 = hist[0 * C + i], x3 = raw[(size_t) t * C + i];
        hist[0 * C + i] = x1;
        hist[1 * C + i] = x2;
        hist[2 * C + i] = x3;
        const float acc = bf_to_f(w[i * 4 + 0]) * x0 + bf_to_f(w[i * 4 + 1]) * x1 + bf_to_f(w[i * 4 + 2]) * x2 +
                          bf_to_f(w[i * 4 + 3]) * x3;
        out[(size_t) t * C + i] = acc / (1.0f + expf(-acc));
        if (slot_stride > 0 && t < T - 1) {   // the post-row triple, oldest first: the live hist right now
            float* dst = conv_slot + (size_t) (t + 1) * slot_stride + layer_base + i;
            dst[0 * C] = hist[0 * C + i];
            dst[1 * C] = hist[1 * C + i];
            dst[2 * C] = hist[2 * C + i];
        }
        x1 = x2;
        x2 = x3;
    }
}

void conv4_silu_window(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, float* conv_slot,
                       size_t slot_stride, int gdp_index, int T, void* stream) {
    if (T < 1 || T > 4) {
        halo::log::error("halo mistral5", "conv4_window: bad rows T=%d", T);
        std::abort();
    }
    if (C != 3072 && C != 9216 && C != 4608) {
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
    conv4_window_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(raw, hist, conv_w, C, out, conv_slot, slot_stride,
                                                                       gdp_index * 3 * C, T);
    check("conv4_silu_window");
}

// The same recurrence as gdp_kernel for a window of T rows: one block per head, thread tid owning state row
// (h, tid) in its registers across every row. The row terms (qscale, kn, gsh, betash) are recomputed per row,
// never hoisted. After row t (t < T-1) the thread's state row is stored into gdp slot t+1; the live state keeps
// the post-row-T-1 values. Shared reductions stay inside the row loop so every thread reaches them the same
// number of times.
__global__ void gdp_window_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
                                  const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, int heads,
                                  int kdim, int vdim, int house, float* __restrict__ state, float* __restrict__ gdp_slot,
                                  size_t slot_stride, int layer_base, int T, size_t q_stride, size_t k_stride,
                                  size_t v_stride, float* __restrict__ out, size_t out_stride) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float qn[128];
    __shared__ float kn[3][128];
    __shared__ float red[4];
    __shared__ float gsh;
    __shared__ float betash[3];
    const int warp = tid >> 5, lane = tid & 31;

    auto block_sum = [&](float val) {
        val = warp_sum(val);
        if (lane == 0) red[warp] = val;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int w = 0; w < 4; ++w) s += red[w];
            red[0] = s;
        }
        __syncthreads();
        const float r = red[0];
        __syncthreads();
        return r;
    };

    for (int t = 0; t < T; ++t) {
        const float qv = (tid < kdim) ? q[(size_t) t * q_stride + (size_t) h * kdim + tid] : 0.f;
        float qsq = block_sum(qv * qv);
        const float qscale = rsqrtf(qsq + 1e-6f) * rsqrtf((float) kdim);
        if (tid < kdim) qn[tid] = qv * qscale;

        for (int j = 0; j < house; ++j) {
            const float kv = (tid < kdim) ? k[(size_t) t * k_stride + (size_t) (h * house + j) * kdim + tid] : 0.f;
            const float ksq = block_sum(kv * kv);
            if (tid < kdim) kn[j][tid] = kv * rsqrtf(ksq + 1e-6f);
        }

        if (tid == 0) {
            const float dl = decay_logits[(size_t) t * heads + h] + bf_to_f(dt_bias[h]);
            const float sp = dl > 20.f ? dl : log1pf(expf(dl));
            gsh = -expf(bf_to_f(a_log[h])) * sp;
            for (int j = 0; j < house; ++j)
                betash[j] = silence_sigmoid(beta_logits[(size_t) t * heads * house + (size_t) h * house + j]);
        }
        __syncthreads();

        if (tid < vdim) {
            const int vi = tid;
            float* S = state + ((size_t) h * vdim + vi) * kdim;
            const float decay = expf(gsh);
            for (int d = 0; d < kdim; ++d) S[d] *= decay;
            for (int j = 0; j < house; ++j) {
                float pred = 0.f;
                for (int d = 0; d < kdim; ++d) pred += S[d] * kn[j][d];
                const float vj = v[(size_t) t * v_stride + (size_t) (h * house + j) * vdim + vi];
                const float delta = betash[j] * (vj - pred);
                for (int d = 0; d < kdim; ++d) S[d] += delta * kn[j][d];
            }
            if (gdp_slot != nullptr && t < T - 1) {
                float* dst = gdp_slot + (size_t) (t + 1) * slot_stride + layer_base + ((size_t) h * vdim + vi) * kdim;
                for (int d = 0; d < kdim; ++d) dst[d] = S[d];
            }
            float o = 0.f;
            for (int d = 0; d < kdim; ++d) o += S[d] * qn[d];
            out[(size_t) t * out_stride + (size_t) h * vdim + vi] = o;
        }
        __syncthreads();
    }
}

void gdp_recurrence_window(const float* q, const float* k, const float* v, const float* decay_logits,
                           const float* beta_logits, const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim,
                           int vdim, int house, int T, int gdp_index, size_t q_stride, size_t k_stride, size_t v_stride,
                           float* state, float* gdp_slot, size_t slot_stride, float* out, size_t out_stride, void* stream) {
    if (T < 1 || T > 4) {
        halo::log::error("halo mistral5", "gdp_window: bad rows T=%d", T);
        std::abort();
    }
    if (kdim != 128 || vdim != 64 || house != 3) {
        halo::log::error("halo mistral5", "gdp_window: unsupported geometry");
        std::abort();
    }
    if (slot_stride != 0 && gdp_slot == nullptr) {
        halo::log::error("halo mistral5", "gdp_window: missing slot buffer");
        std::abort();
    }
    if (gdp_index < 0) {
        halo::log::error("halo mistral5", "gdp_window: bad layer %d", gdp_index);
        std::abort();
    }
    gdp_window_kernel<<<heads, 128, 0, (cudaStream_t) stream>>>(
        q, k, v, decay_logits, beta_logits, a_log, dt_bias, heads, kdim, vdim, house, state, gdp_slot, slot_stride,
        (size_t) gdp_index * 24 * 64 * 128, T, q_stride, k_stride, v_stride, out, out_stride);
    check("gdp_recurrence_window");
}

void gdp_recurrence(const float* q, const float* k, const float* v, const float* decay_logits, const float* beta_logits,
                    const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim, int vdim, int house, float* state,
                    float* out, void* stream) {
    if (kdim != 128 || vdim != 64 || house != 3) {
        halo::log::error("halo mistral5", "gdp_recurrence: unsupported geometry");
        std::abort();
    }
    gdp_kernel<<<heads, 128, 0, (cudaStream_t) stream>>>(q, k, v, decay_logits, beta_logits, a_log, dt_bias, heads, kdim, vdim,
                                                         house, state, out);
    check("gdp_recurrence");
}

void rmsnorm_gated_groups(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size, float eps,
                          float* out, void* stream) {
    rmsnorm_gated_kernel<<<groups, group_size, 0, (cudaStream_t) stream>>>(x, gate, weight, groups, group_size, eps, out);
    check("rmsnorm_gated_groups");
}

// The same gated RMSNorm as rmsnorm_gated_kernel for a window of T rows: one block per group per row,
// row t = blockIdx.x / groups. The group arithmetic is unchanged and per-row, so the rows share nothing.
__global__ void rmsnorm_gated_window_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                            const uint16_t* __restrict__ w, int groups, int gs, float eps,
                                            float* __restrict__ out, size_t row_stride, size_t out_stride, int T) {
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
        const float silu = z / (1.0f + expf(-z));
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
        const int i = (int) base + th;
        out[(size_t) t * out_stride + (size_t) g * gs + th] = xv * red[0] * bf_to_f(w[i]);
    }
}

void rmsnorm_gated_groups_window(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size,
                                 float eps, int T, size_t row_stride, float* out, size_t out_stride, void* stream) {
    if (T < 1 || T > 4) {
        halo::log::error("halo mistral5", "gdp_window: bad rows T=%d", T);
        std::abort();
    }
    rmsnorm_gated_window_kernel<<<groups * T, group_size, 0, (cudaStream_t) stream>>>(x, gate, weight, groups, group_size,
                                                                                      eps, out, row_stride, out_stride, T);
    check("rmsnorm_gated_groups_window");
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

void sparse_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx, int k, int heads,
                 int head_dim, float scale, float* out, void* stream) {
    if (head_dim != 256 || k <= 0 || k > 2048) {
        halo::log::error("halo mistral5", "sparse_attn: bad geometry k=%d", k);
        std::abort();
    }
    sparse_attn_kernel<<<heads, 256, 0, (cudaStream_t) stream>>>(q, k_cache, v_cache, idx, k, heads, head_dim, scale, out);
    check("sparse_attn");
}

}  // namespace halo::models::mistral5::kernels
