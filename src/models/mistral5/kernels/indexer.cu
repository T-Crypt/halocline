// src/models/mistral5/kernels/indexer.cu - the DSA indexer scores and top-k selection.
#include "halo/models/mistral5/kernels.hpp"
#include "models/mistral5/kernels/score.cuh"
#include "models/mistral5/topk_key.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_fp8.h>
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

__device__ __forceinline__ uint64_t score_key(float score, int32_t index) {
    return halo::models::mistral5::topk_order_key(score, index);
}

// Each warp completes the last five merge distances in registers. Only cross-warp
// partners need the shared array and a block barrier.
__device__ __forceinline__ uint64_t warp_merge(uint64_t v, int span, int i, unsigned mask) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        if (d >= span) continue;
        const uint64_t other = __shfl_xor_sync(mask, v, d);
        const bool high = ((i & span) == 0) == ((i & d) == 0);
        if ((other > v) == high) v = other;
    }
    return v;
}

// One warp holds a 128-key run. The last two cross-warp distances become local compare-exchanges.
__device__ __forceinline__ void sort_full(uint64_t* keys) {
    const int tid = (int) threadIdx.x;
    const int base = (tid >> 5) * 128 + (tid & 31);
    uint64_t v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = base + j * 32;
        v[j] = keys[i];
#pragma unroll
        for (int span = 2; span <= 32; span <<= 1) v[j] = warp_merge(v[j], span, i, 0xffffffffu);
    }
    auto pair = [](uint64_t& a, uint64_t& b, bool desc) {
        const uint64_t x = a, y = b;
        const bool swap = (x < y) == desc;
        a = swap ? y : x;
        b = swap ? x : y;
    };
    pair(v[0], v[1], true);
    pair(v[2], v[3], false);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = warp_merge(v[j], 64, base + 32 * j, 0xffffffffu);
    for (int span = 128; span <= 2048; span <<= 1) {
        if (span > 128) {
            for (int d = span / 2; d >= 128; d >>= 1) {
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int p = tid + 512 * j;
                    const int i = p + (p & -d);
                    uint64_t a = keys[i], b = keys[i + d];
                    pair(a, b, (i & span) == 0);
                    keys[i] = a;
                    keys[i + d] = b;
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = keys[base + j * 32];
        }
        const bool desc = (base & span) == 0;
        pair(v[0], v[2], desc);
        pair(v[1], v[3], desc);
        pair(v[0], v[1], desc);
        pair(v[2], v[3], desc);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j * 32;
            keys[i] = v[j] = warp_merge(v[j], span, i, 0xffffffffu);
        }
    }
    __syncthreads();
}

__device__ void bitonic_sort_desc(uint64_t* keys, int n) {
    if (n == 2048) return sort_full(keys);
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const unsigned mask = __ballot_sync(0xffffffffu, tid < n);
    for (int i = tid; i < n; i += nt) {
        uint64_t v = keys[i];
#pragma unroll
        for (int span = 2; span <= 32; span <<= 1)
            if (span <= n) v = warp_merge(v, span, i, mask);
        keys[i] = v;
    }
    if (n >= 64) __syncthreads();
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
        if (span * 2 <= n) __syncthreads();
    }
}

constexpr int kTopkMax = 2048;

struct ScoreSpan {
    const float* scores;
    const int32_t* pos_dev;
    int64_t stride;
    int base, inc;
};

__device__ __forceinline__ TopkBatch::Row score_row(const ScoreSpan& span, int row) {
    const int pos = span.pos_dev ? *span.pos_dev : 0;
    return {span.scores + row * (span.stride + pos), span.base + pos + row * span.inc};
}

__device__ __forceinline__ TopkBatch::Row score_row(const TopkBatch& batch, int row) { return batch.row[row]; }

template <class Layout>
__global__ void indexer_topk_kernel(const __grid_constant__ Layout input, int k, int32_t* __restrict__ out_idx) {
    __shared__ uint64_t s_keys[kTopkMax];
    __shared__ unsigned int s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_remaining;
    __shared__ int s_count;
    const int row = (int) blockIdx.x;
    const auto [sc, n] = score_row(input, row);
    if (!n) return;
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
    // Descend through score bits only. Positions already arrive in tie-break order.
    uint32_t prefix = 0;
    int remaining = kk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t mask = ~(0xffffffffu >> (24 - shift));
        if (tid < 256) s_hist[tid] = 0;
        __syncthreads();
        for (int base = 0; base < n; base += nt) {
            const int i = base + tid;
            const uint32_t key = i < n ? score_key(sc[i], i) >> 32 : 0;
            const bool match = i < n && (key & mask) == prefix;
            const uint32_t b = match ? (uint32_t) ((key >> shift) & 0xFFu) : 0xFFFFFFFFu;
            const unsigned m = __match_any_sync(0xFFFFFFFFu, b);
            if (match && (tid & 31) == __ffs(m) - 1) atomicAdd(&s_hist[b], (uint32_t) __popc(m));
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
                int buck = (int) s_hist[b];
                while (before + buck < remaining) {
                    before += buck;
                    buck = (int) s_hist[--b];
                }
                s_prefix = prefix | ((uint32_t) b << shift);
                // A complete bucket ends the search, including exact ties on score bits.
                s_remaining = before + buck == remaining ? 0 : remaining - before;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        remaining = s_remaining;
        if (remaining == 0) break;
    }
    if (tid == 0) s_count = 0;
    __syncthreads();
    int at = k - remaining;
    const int lane = tid & 31, warp = tid >> 5;
    for (int base = 0; base < n; base += nt) {
        const int i = base + tid;
        const uint64_t key = i < n ? score_key(sc[i], i) : 0;
        const uint32_t high = key >> 32;
        if (i < n && (high > prefix || (!remaining && high == prefix)))
            s_keys[atomicAdd(&s_count, 1)] = key;
        if (at < k) {
            const unsigned votes = __ballot_sync(0xffffffffu, i < n && high == prefix);
            if (!lane) s_hist[warp] = __popc(votes);
            __syncthreads();
            int pos = at + __popc(votes & ((1u << lane) - 1));
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < warp) pos += s_hist[w];
                at += s_hist[w];
            }
            if (i < n && high == prefix && pos < k) s_keys[pos] = key;
            __syncthreads();
        }
    }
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

__global__ void fp8_sessions_kernel(const uint8_t* q, const float* weights, const __grid_constant__ Fp8ScoreBatch batch,
                                    float* scores, int64_t pitch) {
    const int r = blockIdx.y, first = blockIdx.x * kScorePositions;
    const auto& row = batch.row[r];
    if (first >= row.length) return;
    __shared__ float query[512];
    auto decode = [](uint8_t x) { return __half2float(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3)); };
    for (int i = threadIdx.x; i < 512; i += kScoreThreads) query[i] = decode(q[r * 512 + i]);
    __syncthreads();
    for (int s = first + threadIdx.x / kScoreLanes; s < row.length; s += gridDim.x * kScorePositions) {
        const uint8_t* key = row.cache + (size_t) s * 132;
        const ScoreKey values(key, decode);
        const float scale = *reinterpret_cast<const float*>(key + 128);
        const float score = values.score(query, weights + r * 4, 4, scale);
        if (threadIdx.x % kScoreLanes == 0) scores[r * pitch + s] = score;
    }
}

__global__ void mtp_indexer_scores_bf16_ring_dyn_kernel(
    const float* __restrict__ q, const float* __restrict__ weights, float wscale, const uint16_t* __restrict__ rows,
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
    for (int i = tid; i < 4 * 128; i += kScoreThreads) s_q[i] = q[i];
    __syncthreads();
    const int slot_start = start % cells;
    for (int rel = first + tid / kScoreLanes; rel < n_pos; rel += (int) gridDim.x * kScorePositions) {
        const int slot = slot_start + rel;
        const int s = slot >= cells ? slot - cells : slot;
        const ScoreKey key(rows + (size_t) s * 128, [](uint16_t x) { return f32_from_bf16(x); });
        const float score = key.score(s_q, weights, 4, 1.f) * wscale;
        if (tid % kScoreLanes == 0) scores[rel] = score;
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
    indexer_scores_rows(q, weights, heads * head_dim, heads, weights_scale, k_cache, n, 0, 1, heads, head_dim,
                        scores, n, stream);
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
    const unsigned blocks = (unsigned) std::min<int64_t>((window + kScorePositions - 1) / kScorePositions, 1024);
    mtp_indexer_scores_bf16_ring_dyn_kernel<<<blocks, kScoreThreads, 4 * 128 * sizeof(float), (cudaStream_t) stream>>>(
        q, weights, wscale, rows, cell_dev, add, window, cells, scores, npos_dev);
    check("mtp_indexer_scores_bf16_ring_dyn");
}

// Each subgroup reuses its converted key for all causal queries in the tile.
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
    const int s = (int) blockIdx.x * kScorePositions + tid / kScoreLanes;
    if (s >= n_base + (n_rows - 1) * n_inc) return;
    const ScoreKey key(k_cache + (size_t) s * head_dim, [](uint16_t x) { return f32_from_bf16(x); });
    for (int r = 0; r < n_rows; ++r) {
        if (s >= n_base + r * n_inc) continue;
        const float* qr = s_q + r * heads * head_dim;
        const float* wr = weights + (size_t) r * w_stride;
        const float score = key.score(qr, wr, heads, 1.f) * wscale;
        if (tid % kScoreLanes == 0) scores[(size_t) r * score_stride + (size_t) s] = score;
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
    const int n_max = n_base + (n_rows - 1) * n_inc;
    const dim3 grid((n_max + kScorePositions - 1) / kScorePositions, (n_rows + kQueryTile - 1) / kQueryTile);
    const size_t shmem = (size_t) std::min(n_rows, kQueryTile) * heads * head_dim * sizeof(float);
    indexer_scores_rows_kernel<<<grid, kScoreThreads, shmem, (cudaStream_t) stream>>>(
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
    indexer_topk_kernel<<<(unsigned) n_rows, 512, 0, (cudaStream_t) stream>>>(
        ScoreSpan{scores, nullptr, row_stride, n_base, n_inc}, k, out_idx);
    check("indexer_topk");
}

void indexer_topk_dyn(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                      int n_inc, int k, int32_t* out_idx, void* stream) {
    if (n_rows <= 0 || k <= 0 || k > kTopkMax || (k & (k - 1)) != 0 || pos_dev == nullptr || base_off <= 0) {
        halo::log::error("halo mistral5", "indexer_topk_dyn: bad geometry rows=%d k=%d base_off=%d", n_rows, k,
                         base_off);
        std::abort();
    }
    indexer_topk_kernel<<<(unsigned) n_rows, 512, 0, (cudaStream_t) stream>>>(
        ScoreSpan{scores, pos_dev, stride_off, base_off, n_inc}, k, out_idx);
    check("indexer_topk_dyn");
}

namespace {

constexpr int kTopkWsRows = 256;
constexpr int kTopkBlocks = 128;

struct TopkRow {
    uint32_t hist[256];
    uint32_t prefix, count;
    int remaining, length, span;
    const float* scores;
    uint64_t keys[kTopkMax];
};

template <class Layout>
__global__ void topk_ws_init_kernel(TopkRow* ws, const __grid_constant__ Layout input, int k) {
    const int row = (int) blockIdx.x;
    TopkRow& r = ws[row];
    if (threadIdx.x == 0) {
        const auto range = score_row(input, row);
        r.length = range.length;
        // Align ranges to whole sort blocks so a short row with many ties needs few scans.
        r.span = ((r.length - 1) / (512 * kTopkBlocks) + 1) * 512;
        r.scores = range.scores;
        r.prefix = r.count = 0;
        r.remaining = r.length > k ? k : 0;
    }
    r.hist[threadIdx.x] = 0;
}

__global__ void topk_ws_hist_kernel(TopkRow* ws, int shift) {
    TopkRow& r = ws[blockIdx.y];
    if (!r.remaining) return;
    const int tid = (int) threadIdx.x;
    const uint32_t mask = ~(0xffffffffu >> (24 - shift));
    __shared__ uint32_t sh[256];
    sh[tid] = 0;
    __syncthreads();
    for (int base = blockIdx.x * 256; base < r.length; base += kTopkBlocks * 256) {
        const int i = base + tid;
        const uint32_t key = i < r.length ? score_key(r.scores[i], i) >> 32 : 0;
        const bool match = i < r.length && (key & mask) == r.prefix;
        const unsigned b = match ? (key >> shift) & 255u : 256u;
        const unsigned peers = __match_any_sync(0xffffffffu, b);
        if (match && (tid & 31) == __ffs(peers) - 1) atomicAdd(&sh[b], __popc(peers));
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&r.hist[tid], sh[tid]);
}

__global__ void topk_ws_select_kernel(TopkRow* ws, int shift) {
    TopkRow& r = ws[blockIdx.x];
    const int tid = (int) threadIdx.x;
    const int remaining = r.remaining;
    if (!remaining) return;
    __shared__ int hist[256];
    hist[tid] = (int) r.hist[tid];
    if (shift) r.hist[tid] = 0;
    __syncthreads();
    if (tid < 32) {
        const int hi = 255 - tid * 8;
        int bins[8];
        int count = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            bins[i] = hist[hi - i];
            count += bins[i];
        }
        int end = count;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, end, d);
            if (tid >= d) end += prev;
        }
        int before = end - count;
        if (before < remaining && end >= remaining) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (before < remaining && before + bins[i] >= remaining) {
                    r.prefix |= (uint32_t) (hi - i) << shift;
                    r.remaining = before + bins[i] == remaining ? 0 : remaining - before;
                }
                before += bins[i];
            }
        }
    }
}

__global__ void topk_ws_collect_kernel(TopkRow* ws, int k) {
    TopkRow& r = ws[blockIdx.y];
    const bool ties = r.remaining != 0;
    const int first = blockIdx.x * r.span, last = min(first + r.span, r.length);
    if (first >= last) return;
    bool equal = false;
    for (int i = first + threadIdx.x; i < last; i += 256) {
        const uint64_t key = score_key(r.scores[i], i);
        const uint32_t high = key >> 32;
        equal |= high == r.prefix;
        if (high > r.prefix || (!ties && high == r.prefix)) {
            const unsigned at = atomicAdd(&r.count, 1u);
            if (at < (unsigned) k) r.keys[at] = key;
        }
    }
    if (ties) {
        const int any = __syncthreads_or(equal);
        if (!threadIdx.x) r.hist[blockIdx.x] = any;
    }
}

__global__ void topk_ws_sort_kernel(const TopkRow* ws, int k, int32_t* __restrict__ out_idx) {
    __shared__ uint64_t s[kTopkMax];
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const TopkRow& r = ws[row];
    if (!r.length) return;
    const int have = (int) r.count;
    for (int i = tid; i < k; i += nt) s[i] = i < have ? r.keys[i] : 0ull;
    __syncthreads();
    // Only a cutoff tie needs position bits. Visit nonempty ranges in index order, lowest position first.
    if (r.remaining) {
        __shared__ int warp_counts[16];
        const int warp = tid / 32, lane = tid % 32;
        int at = have;
        for (int b = 0; b * r.span < r.length && at < k; ++b) {
            if (!r.hist[b]) continue;
            const int end = min((b + 1) * r.span, r.length);
            for (int start = b * r.span; start < end && at < k; start += nt) {
                const int i = start + tid;
                const bool tie = i < end && (score_key(r.scores[i], i) >> 32) == r.prefix;
                const unsigned votes = __ballot_sync(0xffffffffu, tie);
                if (!lane) warp_counts[warp] = __popc(votes);
                __syncthreads();
                int pos = at + __popc(votes & ((1u << lane) - 1));
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    if (w < warp) pos += warp_counts[w];
                    at += warp_counts[w];
                }
                if (tie && pos < k) s[pos] = ((uint64_t) r.prefix << 32) | (uint32_t) ~i;
                __syncthreads();
            }
        }
    }
    bitonic_sort_desc(s, k);
    for (int i = tid; i < min(k, r.length); i += nt)
        out_idx[(size_t) row * (size_t) k + i] =
            (int32_t) (0xFFFFFFFFu - (uint32_t) (s[i] & 0xFFFFFFFFu));
}

template <class Layout>
void topk_ws_launch(const Layout& input, int n_rows, int k, int32_t* out_idx, void* workspace, cudaStream_t st) {
    auto* ws = static_cast<TopkRow*>(workspace);
    topk_ws_init_kernel<<<n_rows, 256, 0, st>>>(ws, input, k);
    check("indexer_topk_ws init");
    const dim3 hist_grid(kTopkBlocks, (unsigned) n_rows);
    for (int shift = 24; shift >= 0; shift -= 8) {
        topk_ws_hist_kernel<<<hist_grid, 256, 0, st>>>(ws, shift);
        check("indexer_topk_ws hist");
        topk_ws_select_kernel<<<n_rows, 256, 0, st>>>(ws, shift);
        check("indexer_topk_ws select");
    }
    topk_ws_collect_kernel<<<hist_grid, 256, 0, st>>>(ws, k);
    check("indexer_topk_ws collect");
    topk_ws_sort_kernel<<<n_rows, 512, 0, st>>>(ws, k, out_idx);
    check("indexer_topk_ws sort");
}

}  // namespace

void indexer_scores_fp8_sessions(const uint8_t* q, const float* weights, const Fp8ScoreBatch& batch, int rows,
                                 float* scores, int64_t pitch, void* stream) {
    if (rows < 1 || rows > (int) std::size(batch.row) || pitch < 1) {
        halo::log::error("halo mistral5", "indexer_scores_fp8_sessions: bad geometry");
        std::abort();
    }
    const int blocks = std::min<int64_t>(1024, (pitch + kScorePositions - 1) / kScorePositions);
    fp8_sessions_kernel<<<dim3(blocks, rows), kScoreThreads, 0, (cudaStream_t) stream>>>(q, weights, batch, scores, pitch);
    check("indexer_scores_fp8_sessions");
}

size_t indexer_topk_workspace_bytes() { return sizeof(TopkRow) * kTopkWsRows; }

void indexer_topk_sessions(const TopkBatch& batch, int rows, int k, int32_t* out_idx, void* workspace, void* stream) {
    if (rows < 1 || rows > (int) std::size(batch.row) || k < 1 || k > kTopkMax || (k & (k - 1))) {
        halo::log::error("halo mistral5", "indexer_topk_sessions: bad geometry");
        std::abort();
    }
    if (workspace) {
        topk_ws_launch(batch, rows, k, out_idx, workspace, (cudaStream_t) stream);
    } else {
        indexer_topk_kernel<<<rows, 512, 0, (cudaStream_t) stream>>>(batch, k, out_idx);
        check("indexer_topk_sessions");
    }
}

void indexer_topk_dyn_ws(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                         int n_inc, int k, int32_t* out_idx, void* workspace, void* stream) {
    if (n_rows <= 0 || n_rows > kTopkWsRows || k <= 0 || k > kTopkMax || (k & (k - 1)) != 0 ||
        pos_dev == nullptr || base_off <= 0 || workspace == nullptr) {
        halo::log::error("halo mistral5",
                         "indexer_topk_dyn_ws: bad geometry rows=%d k=%d base_off=%d", n_rows, k, base_off);
        std::abort();
    }
    topk_ws_launch(ScoreSpan{scores, pos_dev, stride_off, base_off, n_inc}, n_rows, k, out_idx, workspace,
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
    topk_ws_launch(ScoreSpan{scores, nullptr, row_stride, n_base, n_inc}, n_rows, k, out_idx, workspace,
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
