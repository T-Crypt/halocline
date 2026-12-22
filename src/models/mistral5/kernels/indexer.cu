// src/models/mistral5/kernels/indexer.cu - the DSA indexer scores and top-k selection.
#include "halo/models/mistral5/kernels.hpp"
#include "models/mistral5/topk_key.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::f32_from_bf16;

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

// One warp per cached position, eight warps per block.  The summation order is the old kernel's: four 32-wide
// segment sums (the old four warps), each a shfl_down tree, added in ascending segment order, then the four
// heads' relu(dot) * weight added in head order, then the scale.
__global__ void indexer_scores_kernel(const float* __restrict__ q, const float* __restrict__ weights, float wscale,
                                      const uint16_t* __restrict__ k_cache, int n, int heads, int head_dim,
                                      float* __restrict__ scores) {
    extern __shared__ float s_q[];
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < heads * head_dim; i += (int) blockDim.x) s_q[i] = q[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int s = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (s >= n) return;
    const uint16_t* kk = k_cache + (size_t) s * head_dim;
    float kv[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) kv[w] = f32_from_bf16(kk[w * 32 + lane]);
    float total = 0.f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float prod = s_q[h * head_dim + w * 32 + lane] * kv[w];
            const float part = warp_sum(prod);
            if (lane == 0) dot += part;
        }
        if (lane == 0) total += fmaxf(dot, 0.f) * weights[h];
    }
    if (lane == 0) scores[s] = total * wscale;
}

__device__ __forceinline__ uint64_t score_key(float score, int32_t index) {
    return halo::models::mistral5::topk_order_key(score, index);
}

// Each warp completes the last five merge distances in registers. Only cross-warp
// partners need the shared array and a block barrier.
__device__ __forceinline__ uint64_t warp_merge(uint64_t v, int span, int i, unsigned mask) {
    for (int d = min(16, span / 2); d; d >>= 1) {
        const uint64_t other = __shfl_xor_sync(mask, v, d);
        const bool high = ((i & span) == 0) == ((i & d) == 0);
        if ((other > v) == high) v = other;
    }
    return v;
}

__device__ void bitonic_sort_desc(uint64_t* keys, int n) {
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const unsigned mask = __ballot_sync(0xffffffffu, tid < n);
    for (int i = tid; i < n; i += nt) {
        uint64_t v = keys[i];
        for (int span = 2; span <= min(n, 32); span <<= 1) v = warp_merge(v, span, i, mask);
        keys[i] = v;
    }
    __syncthreads();
    for (int span = 64; span <= n; span <<= 1) {
        for (int d = span / 2; d >= 32; d >>= 1) {
            for (int pair = tid; pair < n / 2; pair += nt) {
                const int i = pair + (pair & -d);
                const uint64_t a = keys[i], b = keys[i + d];
                const bool swap = (a < b) == ((i & span) == 0);
                keys[i] = swap ? b : a;
                keys[i + d] = swap ? a : b;
            }
            __syncthreads();
        }
        for (int i = tid; i < n; i += nt) keys[i] = warp_merge(keys[i], span, i, mask);
        __syncthreads();
    }
}

constexpr int kTopkMax = 2048;

__global__ void indexer_topk_kernel(const float* __restrict__ scores, int64_t row_stride, int n_base, int n_inc, int k,
                                    int32_t* __restrict__ out_idx) {
    __shared__ uint64_t s_keys[kTopkMax];
    __shared__ unsigned int s_hist[256];
    __shared__ uint64_t s_prefix;
    __shared__ int s_remaining;
    __shared__ int s_count;
    const int row = (int) blockIdx.x;
    const int n = n_base + row * n_inc;
    const float* sc = scores + (size_t) row * (size_t) row_stride;
    int32_t* out = out_idx + (size_t) row * (size_t) k;
    const int kk = n < k ? n : k;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    if (n <= k) {
        int sort_n = 1;
        while (sort_n < kk) sort_n <<= 1;
        for (int i = tid; i < sort_n; i += nt) {
            if (i < n) s_keys[i] = score_key(sc[i], i);
            else s_keys[i] = 0;
        }
        __syncthreads();
        if (sort_n > 1) bitonic_sort_desc(s_keys, sort_n);
        for (int i = tid; i < kk; i += nt)
            out[i] = (int32_t) (0xFFFFFFFFu - (uint32_t) (s_keys[i] & 0xFFFFFFFFu));
        return;
    }
    // n > k: select the k largest 64-bit keys by an 8-bit radix descent (most significant byte first).
    uint64_t prefix = 0;
    int remaining = kk;
    for (int pass = 0; pass < 8; ++pass) {
        const int shift = 56 - 8 * pass;
        if (tid < 256) s_hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += nt) {
            const uint64_t key = score_key(sc[i], i);
            if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) {
                const uint32_t b = (uint32_t) ((key >> shift) & 0xFFu);
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int hi = 255 - tid * 8;
            int count = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) count += (int) s_hist[hi - i];
            int end = count;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int prev = __shfl_up_sync(0xffffffffu, end, d);
                if (tid >= d) end += prev;
            }
            int before = end - count;
            if (before < remaining && end >= remaining) {
                int b = hi;
                while (before + (int) s_hist[b] < remaining) before += (int) s_hist[b--];
                s_prefix = prefix | ((uint64_t) b << shift);
                // A complete bucket ends the search, including exact ties on score bits.
                s_remaining = before + (int) s_hist[b] == remaining ? 0 : remaining - before;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        remaining = s_remaining;
        if (remaining == 0) break;
    }
    if (tid == 0) s_count = 0;
    __syncthreads();
    for (int i = tid; i < n; i += nt) {
        const uint64_t key = score_key(sc[i], i);
        if (key >= prefix) {
            const int pos = atomicAdd(&s_count, 1);
            if (pos < k) s_keys[pos] = key;
        }
    }
    __syncthreads();
    const int cnt = s_count;
    for (int i = cnt + tid; i < k; i += nt) s_keys[i] = 0;
    __syncthreads();
    bitonic_sort_desc(s_keys, k);
    for (int i = tid; i < kk; i += nt)
        out[i] = (int32_t) (0xFFFFFFFFu - (uint32_t) (s_keys[i] & 0xFFFFFFFFu));
}

}  // namespace

__global__ void sum_heads_kernel(const float* __restrict__ dots, const float* __restrict__ weights, int width,
                                 float scale, float* __restrict__ scores, int64_t stride) {
    const int pos = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int row = (int) blockIdx.y;
    if (pos >= width - ((int) gridDim.y - 1 - row)) return;
    float sum = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h)
        sum += fmaxf(dots[(row * 4 + h) * width + pos], 0.f) * weights[row * 4 + h];
    scores[row * stride + pos] = sum * scale;
}

void indexer_sum_heads(const float* dots, const float* weights, int width, int rows, float scale,
                       float* scores, int64_t stride, void* stream) {
    sum_heads_kernel<<<dim3((width + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(
        dots, weights, width, scale, scores, stride);
    check("indexer_sum_heads");
}

void indexer_scores(const float* q, const float* weights, float weights_scale, const uint16_t* k_cache, int n, int heads,
                    int head_dim, float* scores, void* stream) {
    if (head_dim != 128 || heads <= 0 || n <= 0) {
        halo::log::error("halo mistral5", "indexer_scores: bad geometry n=%d heads=%d head_dim=%d", n, heads, head_dim);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const unsigned grid = (unsigned) ((n + warps - 1) / warps);
    const size_t shmem = (size_t) heads * (size_t) head_dim * sizeof(float);
    indexer_scores_kernel<<<grid, threads, shmem, (cudaStream_t) stream>>>(q, weights, weights_scale, k_cache, n, heads,
                                                                         head_dim, scores);
    check("indexer_scores");
}

// A tile of adjacent verification rows scores against the same BF16 key cache in one launch. Each warp owns one
// position: the key vector is read and converted once and reused for every row in the tile. The arithmetic per row is
// indexer_scores_kernel's, statement for statement, so every score is bit-identical to the single-row kernel on the
// same inputs; only the key reads are shared. Row r's causal length is n_base + r * n_inc, the same convention
// indexer_topk_kernel uses for the rows that consume these scores, and scores carries row stride score_stride.
constexpr int kQueryTile = 8;

__global__ void indexer_scores_rows_kernel(const float* __restrict__ q, const float* __restrict__ weights,
                                           int64_t q_stride, int64_t w_stride, float wscale,
                                           const uint16_t* __restrict__ k_cache, int n_base, int n_inc, int n_rows,
                                           int heads, int head_dim, int64_t score_stride, float* __restrict__ scores) {
    const int first = (int) blockIdx.y * kQueryTile;
    n_rows = min(kQueryTile, n_rows - first);
    n_base += first * n_inc;
    q += first * q_stride;
    weights += first * w_stride;
    scores += first * score_stride;
    extern __shared__ float s_q[];
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < n_rows * heads * head_dim; i += (int) blockDim.x) {
        const int r = i / (heads * head_dim);
        s_q[i] = q[(size_t) r * q_stride + (i - r * heads * head_dim)];
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int s = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (s >= n_base + (n_rows - 1) * n_inc) return;
    const uint16_t* kk = k_cache + (size_t) s * head_dim;
    float kv[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) kv[w] = f32_from_bf16(kk[w * 32 + lane]);
    for (int r = 0; r < n_rows; ++r) {
        if (s >= n_base + r * n_inc) continue;
        const float* qr = s_q + r * heads * head_dim;
        const float* wr = weights + (size_t) r * w_stride;
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float prod = qr[h * head_dim + w * 32 + lane] * kv[w];
                const float part = warp_sum(prod);
                if (lane == 0) dot += part;
            }
            if (lane == 0) total += fmaxf(dot, 0.f) * wr[h];
        }
        if (lane == 0) scores[(size_t) r * score_stride + (size_t) s] = total * wscale;
    }
}

void indexer_scores_rows(const float* q, const float* weights, int64_t q_row_stride, int64_t w_row_stride,
                         float weights_scale, const uint16_t* k_cache, int n_base, int n_inc, int n_rows, int heads,
                         int head_dim, float* scores, int64_t score_row_stride, void* stream) {
    if (head_dim != 128 || heads <= 0 || n_rows <= 0 || n_rows > 128 || n_base <= 0 || n_inc < 0) {
        halo::log::error("halo mistral5", "indexer_scores_rows: bad geometry rows=%d heads=%d head_dim=%d n_base=%d",
                         n_rows, heads, head_dim, n_base);
        std::abort();
    }
    const int warps = 8, threads = warps * 32;
    const int n_max = n_base + (n_rows - 1) * n_inc;
    const dim3 grid((n_max + warps - 1) / warps, (n_rows + kQueryTile - 1) / kQueryTile);
    const size_t shmem = (size_t) std::min(n_rows, kQueryTile) * heads * head_dim * sizeof(float);
    indexer_scores_rows_kernel<<<grid, threads, shmem, (cudaStream_t) stream>>>(
        q, weights, q_row_stride, w_row_stride, weights_scale, k_cache, n_base, n_inc, n_rows, heads, head_dim,
        score_row_stride, scores);
    check("indexer_scores_rows");
}

void indexer_topk(const float* scores, int n_rows, int64_t row_stride, int n_base, int n_inc, int k, int32_t* out_idx,
                  void* stream) {
    if (n_rows <= 0 || k <= 0 || k > kTopkMax || (k & (k - 1)) != 0 || n_base <= 0) {
        halo::log::error("halo mistral5", "indexer_topk: bad geometry rows=%d k=%d n_base=%d", n_rows, k, n_base);
        std::abort();
    }
    indexer_topk_kernel<<<(unsigned) n_rows, 512, 0, (cudaStream_t) stream>>>(scores, row_stride, n_base, n_inc, k, out_idx);
    check("indexer_topk");
}

__global__ void indexer_add_mod_kernel(int32_t* idx, int n, int add, int mod) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const long long v = (long long) idx[i] + (long long) add;
    idx[i] = (int32_t) (v % (long long) mod);
}

void indexer_add_mod(int32_t* idx, int n, int add, int mod, void* stream) {
    if (n <= 0 || mod <= 0) return;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    indexer_add_mod_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(idx, n, add, mod);
    check("indexer_add_mod");
}

}  // namespace halo::models::mistral5::kernels
