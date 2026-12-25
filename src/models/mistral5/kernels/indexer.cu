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
                                    int32_t* __restrict__ out_idx, const int32_t* __restrict__ pos_dev, int base_off,
                                    int stride_off) {
    __shared__ uint64_t s_keys[kTopkMax];
    __shared__ unsigned int s_hist[256];
    __shared__ uint64_t s_prefix;
    __shared__ int s_remaining;
    __shared__ int s_count;
    const int row = (int) blockIdx.x;
    const int n_base_eff = pos_dev != nullptr ? *pos_dev + base_off : n_base;
    const int64_t stride_eff = pos_dev != nullptr ? (int64_t) (*pos_dev + stride_off) : row_stride;
    const int n = n_base_eff + row * n_inc;
    const float* sc = scores + (size_t) row * (size_t) stride_eff;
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

__device__ uint16_t f_to_bf16(float x) { return ::halo::kernels::native_bf16_from_f32(x); }

__global__ void store_indexer_k_norm_bf16_cell_mod_kernel(const float* __restrict__ raw,
                                                          const uint16_t* __restrict__ w,
                                                          const uint16_t* __restrict__ b, float eps,
                                                          uint16_t* __restrict__ base,
                                                          const int32_t* __restrict__ cell_dev, int add, int mod) {
    __shared__ float red[8];
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int cell = *cell_dev + add;
    const int slot = mod > 0 ? cell % mod : cell;
    uint16_t* out = base + (size_t) slot * 128;
    float sum = 0.f;
    for (int i = tid; i < 128; i += nt) sum += raw[i];
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = s / 128.0f;
    }
    __syncthreads();
    const float mean = red[0];
    float var = 0.f;
    for (int i = tid; i < 128; i += nt) {
        const float d = raw[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    __syncthreads();
    if (lane == 0) red[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < nt / 32; ++i) s += red[i];
        red[0] = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    const float rstd = red[0];
    for (int i = tid; i < 128; i += nt)
        out[i] = f_to_bf16((raw[i] - mean) * rstd * f32_from_bf16(w[i]) + f32_from_bf16(b[i]));
}

__global__ void mtp_indexer_scores_bf16_ring_dyn_kernel(
    const float* __restrict__ q, const float* __restrict__ weights, float wscale, const uint16_t* __restrict__ rows,
    const int32_t* __restrict__ cell_dev, int add, int window, int cells, float* __restrict__ scores,
    int32_t* __restrict__ npos_dev) {
    extern __shared__ float s_q[];
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < 4 * 128; i += (int) blockDim.x) s_q[i] = q[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int cell = *cell_dev + add;
    const int start = window > 0 && cell + 1 > window ? cell + 1 - window : 0;
    const int n_pos = cell + 1 - start;
    const int slot_start = window > 0 ? start % cells : start;
    if (blockIdx.x == 0 && tid == 0 && npos_dev != nullptr) *npos_dev = n_pos > 0 ? n_pos - 1 : 0;
    for (int s = (int) blockIdx.x * 8 + warp; s < cells; s += (int) gridDim.x * 8) {
        const int rel = (s - slot_start + cells) % cells;
        if (n_pos <= 0 || rel >= n_pos) continue;
        const uint16_t* kk = rows + (size_t) s * 128;
        float kv[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) kv[w] = f32_from_bf16(kk[w * 32 + lane]);
        float total = 0.f;
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float part = warp_sum(s_q[h * 128 + w * 32 + lane] * kv[w]);
                if (lane == 0) dot += part;
            }
            if (lane == 0) total += fmaxf(dot, 0.f) * weights[h];
        }
        if (lane == 0) scores[rel] = total * wscale;
    }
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

void store_indexer_k_norm_bf16_cell_mod(uint16_t* base, const int32_t* cell_dev, int add, int mod, const float* raw,
                                        const uint16_t* norm_w, const uint16_t* norm_b, float eps, void* stream) {
    if (base == nullptr || cell_dev == nullptr || raw == nullptr || mod <= 0) {
        halo::log::error("halo mistral5", "store_indexer_k_norm_bf16_cell_mod: bad arguments");
        std::abort();
    }
    store_indexer_k_norm_bf16_cell_mod_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        raw, norm_w, norm_b, eps, base, cell_dev, add, mod);
    check("store_indexer_k_norm_bf16_cell_mod");
}

void mtp_indexer_scores_bf16_ring_dyn(const float* q, const float* weights, float wscale, const uint16_t* rows,
                                      const int32_t* cell_dev, int add, int window, int cells, float* scores,
                                      int32_t* npos_dev, void* stream) {
    if (cells <= 0 || window <= 0 || cells < window || cell_dev == nullptr) {
        halo::log::error("halo mistral5", "mtp_indexer_scores_bf16_ring_dyn: bad geometry window=%d cells=%d", window,
                         cells);
        std::abort();
    }
    const unsigned blocks = (unsigned) std::min<int64_t>((cells + 7) / 8, 1024);
    mtp_indexer_scores_bf16_ring_dyn_kernel<<<blocks, 256, 4 * 128 * sizeof(float), (cudaStream_t) stream>>>(
        q, weights, wscale, rows, cell_dev, add, window, cells, scores, npos_dev);
    check("mtp_indexer_scores_bf16_ring_dyn");
}

// A tile of adjacent verification rows scores against the same BF16 key cache in one launch. Each warp owns one
// position: the key vector is read and converted once and reused for every row in the tile. The arithmetic per row is
// indexer_scores_kernel's, statement for statement, so every score is bit-identical to the single-row kernel on the
// same inputs; only the key reads are shared. Row r's causal length is n_base + r * n_inc, the same convention
// indexer_topk_kernel uses for the rows that consume these scores, and scores carries row stride score_stride.
constexpr int kQueryTile = 16;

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
    if (head_dim != 128 || heads <= 0 || n_rows <= 0 || n_rows > 256 || n_base <= 0 || n_inc < 0) {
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
    indexer_topk_kernel<<<(unsigned) n_rows, 512, 0, (cudaStream_t) stream>>>(scores, row_stride, n_base, n_inc, k,
                                                                           out_idx, nullptr, 0, 0);
    check("indexer_topk");
}

void indexer_topk_dyn(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                      int n_inc, int k, int32_t* out_idx, void* stream) {
    if (n_rows <= 0 || k <= 0 || k > kTopkMax || (k & (k - 1)) != 0 || pos_dev == nullptr || base_off <= 0) {
        halo::log::error("halo mistral5", "indexer_topk_dyn: bad geometry rows=%d k=%d base_off=%d", n_rows, k,
                         base_off);
        std::abort();
    }
    indexer_topk_kernel<<<(unsigned) n_rows, 512, 0, (cudaStream_t) stream>>>(scores, 0, 0, n_inc, k, out_idx, pos_dev,
                                                                           base_off, stride_off);
    check("indexer_topk_dyn");
}

namespace {

constexpr int kTopkCompact = 8192;
constexpr int kTopkCompactMax = 65536;
constexpr int kTopkWsRows = 256;
constexpr int kTopkTotalCompactSlots = kTopkWsRows * kTopkCompact;
constexpr size_t kTopkAlign8(size_t v) { return (v + 7u) & ~size_t(7u); }
constexpr size_t kTopkHistBytes = (size_t) kTopkWsRows * 256 * sizeof(uint32_t);
constexpr size_t kTopkPrefixOff = kTopkAlign8(kTopkHistBytes);
constexpr size_t kTopkRemainingOff = kTopkPrefixOff + (size_t) kTopkWsRows * sizeof(uint64_t);
constexpr size_t kTopkCountOff = kTopkRemainingOff + (size_t) kTopkWsRows * sizeof(int32_t);
constexpr size_t kTopkBucketOff = kTopkCountOff + (size_t) kTopkWsRows * sizeof(uint32_t);
constexpr size_t kTopkUseCompactOff = kTopkBucketOff + (size_t) kTopkWsRows * sizeof(uint32_t);
constexpr size_t kTopkCompactNOff = kTopkUseCompactOff + (size_t) kTopkWsRows * sizeof(uint32_t);
constexpr size_t kTopkCompactCountOff = kTopkCompactNOff + (size_t) kTopkWsRows * sizeof(uint32_t);
constexpr size_t kTopkKeysOff = kTopkAlign8(kTopkCompactCountOff + (size_t) kTopkWsRows * sizeof(uint32_t));
constexpr size_t kTopkCompactKeysOff = kTopkKeysOff + (size_t) kTopkWsRows * (size_t) kTopkMax * sizeof(uint64_t);
constexpr size_t kTopkWsBytes = kTopkCompactKeysOff + (size_t) kTopkTotalCompactSlots * sizeof(uint64_t);
constexpr int kTopkBlocks = 128;

int topk_compact_cap(int n_rows) {
    int cap = kTopkTotalCompactSlots / n_rows;
    if (cap > kTopkCompactMax) cap = kTopkCompactMax;
    if (cap < kTopkCompact) cap = kTopkCompact;
    int rounded = 1;
    while ((rounded << 1) <= cap) rounded <<= 1;
    return rounded;
}

__global__ void topk_ws_init_kernel(uint32_t* hist, uint64_t* prefix, int32_t* remaining, uint32_t* count,
                                    uint32_t* bucket_count, uint32_t* use_compact, uint32_t* compact_n,
                                    uint32_t* compact_count, int rows, int k) {
    const int row = (int) blockIdx.x;
    if (row >= rows) return;
    if (threadIdx.x == 0) {
        prefix[row] = 0;
        remaining[row] = k;
        count[row] = 0;
        bucket_count[row] = 0xFFFFFFFFu;
        use_compact[row] = 0;
        compact_n[row] = 0;
        compact_count[row] = 0;
    }
    if (threadIdx.x < 256) hist[(size_t) row * 256 + threadIdx.x] = 0;
}

template <bool kHostPos>
__global__ void topk_ws_hist_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos_dev,
                                    int base_off, int stride_off, int64_t host_row_stride, int host_n_base,
                                    int n_inc, int shift, int compact_cap, uint32_t* hist, const uint64_t* prefix,
                                    const int32_t* remaining, uint64_t* compact_keys,
                                    const uint32_t* use_compact, const uint32_t* compact_n,
                                    uint32_t* compact_count, const uint32_t* bucket_count) {
    const int row = (int) blockIdx.y;
    if (remaining[row] == 0) return;
    const uint64_t pref = prefix[row];
    const int tid = (int) threadIdx.x;
    __shared__ uint32_t sh[256];
    if (tid < 256) sh[tid] = 0;
    __syncthreads();
    const int step = (int) gridDim.x * (int) blockDim.x;
    if (use_compact[row]) {
        const int n = (int) compact_n[row];
        const uint64_t* ck = compact_keys + (size_t) row * (size_t) compact_cap;
        for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n; i += step) {
            const uint64_t key = ck[i];
            if (shift != 56 && (key >> (shift + 8)) != (pref >> (shift + 8))) continue;
            atomicAdd(&sh[(key >> shift) & 255u], 1u);
        }
    } else {
        int n;
        int64_t stride;
        if constexpr (kHostPos) {
            n = host_n_base + row * n_inc;
            stride = host_row_stride;
        } else {
            const int pos = *pos_dev;
            n = pos + base_off + row * n_inc;
            stride = (int64_t) (pos + stride_off);
        }
        const float* sc = scores + (size_t) row * (size_t) stride;
        const bool do_compact = bucket_count[row] <= (uint32_t) (compact_cap - kTopkMax);
        uint64_t* ck = compact_keys + (size_t) row * (size_t) compact_cap;
        for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n; i += step) {
            const uint64_t key = score_key(sc[i], i);
            if (do_compact && key >= pref) {
                const uint32_t at = atomicAdd(&compact_count[row], 1u);
                if (at < (uint32_t) compact_cap) ck[at] = key;
            }
            if (shift != 56 && (key >> (shift + 8)) != (pref >> (shift + 8))) continue;
            atomicAdd(&sh[(key >> shift) & 255u], 1u);
        }
    }
    __syncthreads();
    if (tid < 256 && sh[tid] != 0) atomicAdd(&hist[(size_t) row * 256 + tid], sh[tid]);
}

__global__ void topk_ws_select_kernel(uint32_t* hist, uint64_t* prefix, int32_t* remaining, int shift,
                                      int compact_cap, uint32_t* bucket_count, uint32_t* use_compact,
                                      uint32_t* compact_n, uint32_t* compact_count) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ uint64_t sp;
    __shared__ int srem;
    __shared__ uint32_t sbuck;
    if (tid == 0) {
        sp = prefix[row];
        srem = remaining[row];
        sbuck = 0;
    }
    __syncthreads();
    if (srem > 0 && tid < 32) {
        const int hi = 255 - tid * 8;
        int count = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) count += (int) hist[(size_t) row * 256 + (hi - i)];
        int end = count;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, end, d);
            if (tid >= d) end += prev;
        }
        int before = end - count;
        if (before < srem && end >= srem) {
            int b = hi;
            while (before + (int) hist[(size_t) row * 256 + b] < srem) {
                before += (int) hist[(size_t) row * 256 + b];
                --b;
            }
            const uint32_t buck = hist[(size_t) row * 256 + b];
            sp |= (uint64_t) (uint32_t) b << shift;
            srem = before + (int) buck == srem ? 0 : srem - before;
            sbuck = buck;
        }
    }
    __syncthreads();
    if (tid == 0) {
        prefix[row] = sp;
        remaining[row] = srem;
        if (sbuck != 0) {
            bucket_count[row] = sbuck;
            const uint32_t cnt = compact_count[row];
            if (!use_compact[row] && cnt > 0 && cnt <= (uint32_t) compact_cap) {
                use_compact[row] = 1;
                compact_n[row] = cnt;
            }
        }
        compact_count[row] = 0;
    }
    if (tid < 256) hist[(size_t) row * 256 + tid] = 0;
}

template <bool kHostPos>
__global__ void topk_ws_collect_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos_dev,
                                       int base_off, int stride_off, int64_t host_row_stride, int host_n_base,
                                       int n_inc, int k, int compact_cap, const uint64_t* prefix, uint32_t* count,
                                       uint64_t* keys, const uint64_t* compact_keys, const uint32_t* use_compact,
                                       const uint32_t* compact_n) {
    const int row = (int) blockIdx.y;
    const uint64_t pref = prefix[row];
    const int step = (int) gridDim.x * (int) blockDim.x;
    const int tid = (int) threadIdx.x;
    if (use_compact[row]) {
        const int n = (int) compact_n[row];
        const uint64_t* ck = compact_keys + (size_t) row * (size_t) compact_cap;
        for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n; i += step) {
            const uint64_t key = ck[i];
            if (key >= pref) {
                const uint32_t at = atomicAdd(&count[row], 1u);
                if (at < (uint32_t) k) keys[(size_t) row * (size_t) k + at] = key;
            }
        }
        return;
    }
    int n;
    int64_t stride;
    if constexpr (kHostPos) {
        n = host_n_base + row * n_inc;
        stride = host_row_stride;
    } else {
        const int pos = *pos_dev;
        n = pos + base_off + row * n_inc;
        stride = (int64_t) (pos + stride_off);
    }
    const float* sc = scores + (size_t) row * (size_t) stride;
    for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n; i += step) {
        const uint64_t key = score_key(sc[i], i);
        if (key >= pref) {
            const uint32_t at = atomicAdd(&count[row], 1u);
            if (at < (uint32_t) k) keys[(size_t) row * (size_t) k + at] = key;
        }
    }
}

__global__ void topk_ws_sort_kernel(const uint64_t* __restrict__ keys, const uint32_t* __restrict__ count, int rows,
                                    int k, int32_t* __restrict__ out_idx) {
    __shared__ uint64_t s[kTopkMax];
    const int row = (int) blockIdx.x;
    if (row >= rows) return;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int have = (int) count[row];
    for (int i = tid; i < k; i += nt) s[i] = i < have ? keys[(size_t) row * (size_t) k + i] : 0ull;
    __syncthreads();
    bitonic_sort_desc(s, k);
    for (int i = tid; i < k; i += nt)
        out_idx[(size_t) row * (size_t) k + i] =
            (int32_t) (0xFFFFFFFFu - (uint32_t) (s[i] & 0xFFFFFFFFu));
}

template <bool kHostPos>
void topk_ws_launch(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                    int64_t row_stride, int n_base, int n_inc, int k, int32_t* out_idx, void* workspace,
                    cudaStream_t st) {
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    uint32_t* hist = reinterpret_cast<uint32_t*>(ws);
    uint64_t* prefix = reinterpret_cast<uint64_t*>(ws + kTopkPrefixOff);
    int32_t* remaining = reinterpret_cast<int32_t*>(ws + kTopkRemainingOff);
    uint32_t* count = reinterpret_cast<uint32_t*>(ws + kTopkCountOff);
    uint32_t* bucket_count = reinterpret_cast<uint32_t*>(ws + kTopkBucketOff);
    uint32_t* use_compact = reinterpret_cast<uint32_t*>(ws + kTopkUseCompactOff);
    uint32_t* compact_n = reinterpret_cast<uint32_t*>(ws + kTopkCompactNOff);
    uint32_t* compact_count = reinterpret_cast<uint32_t*>(ws + kTopkCompactCountOff);
    uint64_t* keys = reinterpret_cast<uint64_t*>(ws + kTopkKeysOff);
    uint64_t* compact_keys = reinterpret_cast<uint64_t*>(ws + kTopkCompactKeysOff);
    topk_ws_init_kernel<<<n_rows, 256, 0, st>>>(hist, prefix, remaining, count, bucket_count, use_compact,
                                               compact_n, compact_count, n_rows, k);
    check("indexer_topk_ws init");
    const int compact_cap = topk_compact_cap(n_rows);
    const dim3 hist_grid(kTopkBlocks, (unsigned) n_rows);
    for (int pass = 0; pass < 8; ++pass) {
        const int shift = 56 - 8 * pass;
        topk_ws_hist_kernel<kHostPos><<<hist_grid, 256, 0, st>>>(
            scores, pos_dev, base_off, stride_off, row_stride, n_base, n_inc, shift, compact_cap, hist, prefix,
            remaining, compact_keys, use_compact, compact_n, compact_count, bucket_count);
        check("indexer_topk_ws hist");
        topk_ws_select_kernel<<<n_rows, 256, 0, st>>>(hist, prefix, remaining, shift, compact_cap, bucket_count,
                                                     use_compact, compact_n, compact_count);
        check("indexer_topk_ws select");
    }
    topk_ws_collect_kernel<kHostPos><<<hist_grid, 256, 0, st>>>(
        scores, pos_dev, base_off, stride_off, row_stride, n_base, n_inc, k, compact_cap, prefix, count, keys,
        compact_keys, use_compact, compact_n);
    check("indexer_topk_ws collect");
    topk_ws_sort_kernel<<<n_rows, 512, 0, st>>>(keys, count, n_rows, k, out_idx);
    check("indexer_topk_ws sort");
}

}  // namespace

size_t indexer_topk_workspace_bytes() { return kTopkWsBytes; }

void indexer_topk_dyn_ws(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                         int n_inc, int k, int32_t* out_idx, void* workspace, void* stream) {
    if (n_rows <= 0 || n_rows > kTopkWsRows || k <= 0 || k > kTopkMax || (k & (k - 1)) != 0 ||
        pos_dev == nullptr || base_off <= 0 || workspace == nullptr) {
        halo::log::error("halo mistral5",
                         "indexer_topk_dyn_ws: bad geometry rows=%d k=%d base_off=%d", n_rows, k, base_off);
        std::abort();
    }
    topk_ws_launch<false>(scores, n_rows, pos_dev, base_off, stride_off, 0, 0, n_inc, k, out_idx, workspace,
                          (cudaStream_t) stream);
}

void indexer_topk_ws_host(const float* scores, int n_rows, int64_t row_stride, int n_base, int n_inc, int k,
                          int32_t* out_idx, void* workspace, void* stream) {
    if (n_rows <= 0 || n_rows > kTopkWsRows || k <= 0 || k > kTopkMax || (k & (k - 1)) != 0 || n_base <= 0 ||
        n_inc < 0 || workspace == nullptr) {
        halo::log::error("halo mistral5", "indexer_topk_ws_host: bad geometry rows=%d k=%d n_base=%d", n_rows, k,
                         n_base);
        std::abort();
    }
    if ((int64_t) n_base + (int64_t) (n_rows - 1) * n_inc <= k) {
        indexer_topk(scores, n_rows, row_stride, n_base, n_inc, k, out_idx, stream);
        return;
    }
    topk_ws_launch<true>(scores, n_rows, nullptr, 0, 0, row_stride, n_base, n_inc, k, out_idx, workspace,
                         (cudaStream_t) stream);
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
