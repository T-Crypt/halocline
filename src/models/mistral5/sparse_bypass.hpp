// src/models/mistral5/sparse_bypass.hpp - the host predicate that skips sparse selection on short prefixes,
// and the HALO_MISTRAL5_FORCE override parsing. Pure host code; no CUDA, so a host test covers it.
#pragma once

#include <cstdint>
#include <cstring>

namespace halo::models::mistral5 {

// HALO_MISTRAL5_FORCE: full keeps the indexer score and top-k on every window; bypass runs the contiguous
// attention on every window (test mode, wrong past the threshold); Auto keeps the shipped predicate; Invalid
// is any other value, which the engine logs and treats as Auto.
enum class SparseForceMode { Auto, Full, Bypass, Invalid };

// Parse the HALO_MISTRAL5_FORCE value: unset or empty is Auto, "full" and "bypass" their modes, anything
// else Invalid.
inline SparseForceMode parse_sparse_force(const char* force_env) {
    if (force_env == nullptr || *force_env == '\0') return SparseForceMode::Auto;
    if (std::strcmp(force_env, "full") == 0) return SparseForceMode::Full;
    if (std::strcmp(force_env, "bypass") == 0) return SparseForceMode::Bypass;
    return SparseForceMode::Invalid;
}

// A forward_rows window covers the positions [pos, pos+n). Its last row (pos+n-1) attends the cached
// positions [0, pos+n), so the window's largest causal context length is pos+n. The indexer top-k selects
// min(k, ctx) positions from the ctx scores, so at ctx <= k it selects every position and the selection
// only reorders them. True when that largest context does not exceed threshold.
inline bool skip_sparse_selection(int64_t pos, int n, int threshold) {
    return pos + (int64_t) n <= (int64_t) threshold;
}

}  // namespace halo::models::mistral5
