// src/models/mistral5/kernels/ops.cu - elementwise, recurrence and attention kernels for mistral5.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>
#include "halo/log.hpp"

#include <cmath>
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
        std::fprintf(stderr, "mistral5 %s: %s\n", what, cudaGetErrorString(e));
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
// The shared K/V tile kernel (the model's only sparse attention path) follows the anonymous namespace:
// its geometry constants and shared-size helper are public in the header, and the gpu parity test
// references the kernel by name. bf_to_f and warp_sum above are the shared rounding helpers it uses.

__global__ void sparse_attn_tile_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, const int32_t* __restrict__ idx, int kk,
                                        float scale, float* __restrict__ out) {
    extern __shared__ float dyn[];
    float* s_ = dyn;                                       // [G][2048] scores, then probabilities
    float* q_ = s_ + kSparseTileG * 2048;                  // [G][256] query rows
    uint32_t* tile = reinterpret_cast<uint32_t*>(q_ + kSparseTileG * 256);  // [C][129 words] one gathered row
    __shared__ float red[8];
    // The layout is the single source of the launcher's shared request; the header helper must agree.
    static_assert(kSparseTileG * 2048 * 4 + kSparseTileG * 256 * 4 + kSparseTileC * 516 == 84480, "tile layout changed");
    static_assert(kSparseTileC == 256 / kSparseTileG, "one dot per thread needs C = 256 / G");
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int h_base = (int) blockIdx.x * kSparseTileG;
    float acc[kSparseTileG];
    #pragma unroll
    for (int g = 0; g < kSparseTileG; ++g) acc[g] = 0.f;
    // Query staging: both rows at once, before the tile loop.
    for (int i = tid; i < kSparseTileG * 256; i += 256) {
        const int gg = i / 256, d = i % 256;
        q_[i] = q[(h_base + gg) * 256 + d];
    }
    __syncthreads();

    // Score phase, one tile of C rows per pass. The barrier after staging makes the tile visible to every
    // dot; the barrier at the loop end keeps a tile's scores readable until all threads consumed them and
    // holds the buffer until the next staging overwrites it. Threads with j >= nt skip work, never a barrier.
    for (int base = 0; base < kk; base += kSparseTileC) {
        const int nt = kk - base < kSparseTileC ? kk - base : kSparseTileC;  // rows in this tile
        // K staging: warp w stages rows w, w+8, ...; four passes of 32 four-byte words, no conflict.
        // idx is read only for staged rows: base + r < base + nt <= kk.
        for (int r = warp; r < nt; r += 8) {
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(kc + (size_t) idx[base + r] * 256);
            uint32_t* trow = tile + r * 129;
            #pragma unroll
            for (int w = 0; w < 4; ++w) trow[w * 32 + lane] = srow[w * 32 + lane];
        }
        __syncthreads();
        // One dot per thread, g = tid % G, row j = tid / G; the query copy reads q_[g][d] row-major. The two
        // head lanes for one row read addresses 256 words apart, so that copy is a recorded 2-way conflict.
        {
            const int g = tid % kSparseTileG, j = tid / kSparseTileG;
            if (j < nt) {
                const uint16_t* trow = reinterpret_cast<const uint16_t*>(tile + j * 129);
                float dot = 0.f;
                #pragma unroll
                for (int d = 0; d < 256; ++d) dot += q_[g * 256 + d] * bf_to_f(trow[d]);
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
            const float e = expf(srow[j] - mx);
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

    // Value phase: thread tid owns output dimension tid for all G heads, G register accumulators across
    // tiles. The tile buffer reappears as V rows; each row is read once for the G heads. Same barrier
    // discipline as the score phase: stage, barrier, consume, barrier before the next stage.
    for (int base = 0; base < kk; base += kSparseTileC) {
        const int nt = kk - base < kSparseTileC ? kk - base : kSparseTileC;
        for (int r = warp; r < nt; r += 8) {
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(vc + (size_t) idx[base + r] * 256);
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

void gdp_recurrence(const float* q, const float* k, const float* v, const float* decay_logits, const float* beta_logits,
                    const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim, int vdim, int house, float* state,
                    float* out, void* stream) {
    if (kdim != 128 || vdim != 64 || house != 3) {
        std::fprintf(stderr, "mistral5 gdp_recurrence: unsupported geometry\n");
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
    // One fast path: the tile kernel serves every k this model runs (1..2048). Geometry the tile layout
    // excludes is refused, not switched away from at call time.
    if (head_dim != 256 || k <= 0 || k > 2048 || heads % kSparseTileG != 0) {
        halo::log::error("halo mistral5", "sparse_attn: bad geometry k=%d heads=%d head_dim=%d", k, heads, head_dim);
        std::abort();
    }
    static bool attr_set = false;
    if (!attr_set) {
        if (cudaFuncSetAttribute(sparse_attn_tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sparse_tile_shared_bytes(kSparseTileG, kSparseTileC)) != cudaSuccess) {
            halo::log::error("halo mistral5", "sparse_attn: shared memory request failed");
            std::abort();
        }
        attr_set = true;
    }
    sparse_attn_tile_kernel<<<heads / kSparseTileG, 256, (int) sparse_tile_shared_bytes(kSparseTileG, kSparseTileC),
                               (cudaStream_t) stream>>>(q, k_cache, v_cache, idx, k, scale, out);
    check("sparse_attn");
}

// Test-only entry for the frozen per-head kernel: the gpu parity test's bitwise reference (SHARED-KV-TILES.md
// Control 0 names the current GPU kernel as the reference; a CPU transcription cannot be bitwise-equal to
// CUDA output). It bypasses the launcher guard, so the test keeps the guard's bounds. The engine never calls
// it; it exists so the reference's SASS stays the frozen kernel's.
void sparse_attn_ref_for_test(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx,
                              int k, int heads, int head_dim, float scale, float* out, void* stream) {
    if (head_dim != 256 || k <= 0 || k > 2048) {
        std::fprintf(stderr, "mistral5 sparse_attn_ref_for_test: bad geometry k=%d\n", k);
        std::abort();
    }
    sparse_attn_kernel<<<heads, 256, 0, (cudaStream_t) stream>>>(q, k_cache, v_cache, idx, k, heads, head_dim, scale, out);
    check("sparse_attn_ref_for_test");
}

}  // namespace halo::models::mistral5::kernels
