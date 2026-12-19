// src/models/mistral5/prefill_budget.hpp - the prefill block choice and the expert-cache slots it leaves
// (branches/halo-mistral/PREFILL-BUDGET.md). Pure host code, so a host test covers the choice rule.
//
// Baseline (control): the automatic ladder {max_rows, 1024, 512, min_rows}, tried largest first; the first
// block that fits the free-memory budget wins. Fitting means:
//   free >= fixed + rows * row_bytes + reserve + min_cache
// with min_cache = min(expert_cap, 96) * cache_layers * blob_bytes, the automatic cache floor the session
// requires before any block is chosen. The expert cache then takes floor((free - fixed - rows * row_bytes -
// reserve) / blob / cache_layers) slots per layer, capped at expert_cap, and is built only when that per-layer
// count reaches the verification width.
//
// Cache-biased policy (--prefill-cache-bias, off by default): evaluate every fitting block, predict the slots
// per layer each leaves, and take a smaller block only when it predicts strictly more slots per layer than the
// control choice. A tie keeps the larger block: a smaller block slows prefill and must pay for it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5 {

// Predicted slots per layer after charging a block. Same math as the session's cache sizing, without CUDA.
inline uint64_t predicted_slots_per_layer(size_t free_at_start, size_t fixed_bytes, size_t row_bytes, int rows,
                                          size_t reserve, size_t blob_bytes, int cache_layers, int expert_cap) {
    const size_t used = fixed_bytes + (size_t) rows * row_bytes + reserve;
    if (free_at_start < used || cache_layers < 1 || blob_bytes == 0) return 0;
    const uint64_t slots = (uint64_t) (free_at_start - used) / (uint64_t) blob_bytes;
    const uint64_t per = slots / (uint64_t) cache_layers;
    return per > (uint64_t) expert_cap ? (uint64_t) expert_cap : per;
}

// The automatic block choice. control=true is the current policy (largest fitting block). control=false is the
// cache-biased policy: the fitting block with strictly more predicted slots per layer; ties keep the larger
// block. When no block fits the floor, both policies return min_rows, like the current code.
inline int pick_prefill_rows(size_t free_at_start, size_t fixed_bytes, size_t row_bytes, size_t reserve,
                             size_t min_cache, size_t blob_bytes, int cache_layers, int expert_cap, int min_rows,
                             int max_rows, bool cache_bias) {
    const int ladder[] = {max_rows, 1024, 512, min_rows};
    int control = min_rows;
    bool fits = false;
    for (const int cand : ladder) {
        const size_t need = fixed_bytes + (size_t) cand * row_bytes + reserve + min_cache;
        if (free_at_start >= need) {
            control = cand;
            fits = true;
            break;
        }
    }
    if (!fits || !cache_bias) return control;
    const uint64_t control_per =
        predicted_slots_per_layer(free_at_start, fixed_bytes, row_bytes, control, reserve, blob_bytes, cache_layers, expert_cap);
    int best = control;
    uint64_t best_per = control_per;
    for (const int cand : ladder) {
        if (cand == control) continue;
        const size_t need = fixed_bytes + (size_t) cand * row_bytes + reserve + min_cache;
        if (free_at_start < need) continue;
        const uint64_t per =
            predicted_slots_per_layer(free_at_start, fixed_bytes, row_bytes, cand, reserve, blob_bytes, cache_layers, expert_cap);
        if (per > best_per) {
            best = cand;
            best_per = per;
        }
    }
    return best;
}

}  // namespace halo::models::mistral5
