// tests/models/qwen4exp/kernels/qsa_indexer_ref.hpp - the CPU double reference for the QSA indexer's block scores
// and cell selection, shared by the 16 x 256 CPU test and the GPU parity test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace qsa_ref {

/// One block's score in double: relu per head, heads summed in order.
inline double block_score(const float* key, const float* q, int heads, int dim) {
    double score = 0.0;
    for (int h = 0; h < heads; ++h) {
        double d = 0.0;
        for (int j = 0; j < dim; ++j) d += (double) key[j] * (double) q[(size_t) h * dim + j];
        score += d > 0.0 ? d : 0.0;
    }
    return score;
}

/// Scores blocks 0..n_bid: completed blocks from `pooled`, the tail block from `dead` plus 1e9 when n_kv % block != 0.
inline void block_scores(const float* pooled, const float* dead, const float* q, int heads, int dim, int block,
                         int64_t n_kv, int64_t n_bid, double* out) {
    for (int64_t b = 0; b <= n_bid; ++b) {
        const float* key = b == n_bid ? dead : pooled + (size_t) b * dim;
        double score = block_score(key, q, heads, dim);
        if (b == n_bid && n_kv % block != 0) score += 1e9;
        out[b] = score;
    }
}

/// Selects the `min(n_kv, top_k + block - 1)` cells by score descending, ties by ascending cell index, and returns
/// the selected cell ids ascending.  Every cell of a block carries that block's score; the tail block carries the
/// cells it actually holds.
inline std::vector<int32_t> select_cells(const double* block_scores_, int64_t n_kv, int64_t n_bid, int block,
                                         int64_t top_k) {
    const int64_t width = std::min<int64_t>(n_kv, top_k + block - 1);
    std::vector<int32_t> ids((size_t) width);
    if (n_kv <= width) {
        std::iota(ids.begin(), ids.end(), 0);
        return ids;
    }
    std::vector<double> cell((size_t) n_kv);
    for (int64_t b = 0; b <= n_bid; ++b) {
        const int64_t lo = b * block;
        const int64_t hi = b < n_bid ? lo + block : n_kv;
        for (int64_t j = lo; j < hi; ++j) cell[(size_t) j] = block_scores_[b];
    }
    std::vector<int32_t> all((size_t) n_kv);
    std::iota(all.begin(), all.end(), 0);
    std::stable_sort(all.begin(), all.end(), [&](int32_t i, int32_t j) {
        if (cell[(size_t) i] != cell[(size_t) j]) return cell[(size_t) i] > cell[(size_t) j];
        return i < j;
    });
    std::copy(all.begin(), all.begin() + (ptrdiff_t) width, ids.begin());
    std::sort(ids.begin(), ids.end());
    return ids;
}

}  // namespace qsa_ref
