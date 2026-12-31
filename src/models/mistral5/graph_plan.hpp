// src/models/mistral5/graph_plan.hpp - the capture/replay/skip state machine for the CUDA-graph replay of the
// single-token GDP mixer (branches/halo-mistral/GDP-GRAPH.md). Pure host code; no CUDA, so a host test covers it.
//
// The gate rejects every call the captured sequence would not match exactly: only single-row decode-window calls
// with logits capture or replay. Prefill's last chunk and prefill_embeddings also run one row, so single-row
// alone is NOT the gate - the caller threads an explicit is_decode flag (review point 1). The graph key must
// cover everything baked into a capture: the layer's weight/state addresses, the BF16-vs-tensor-core projection
// path (bf16_tc_on()) and the KV format. A key that drops a dimension merges two captures into one graph -
// wrong results.
#pragma once

#include <cstdint>

namespace halo::models::mistral5 {

enum class GraphPlan {
    kSkip,     // run the direct launch sequence (not a capturable single-row decode call)
    kCapture,  // first capturable row for this key: record and instantiate the graph
    kReplay,   // a captured graph exists for this key: launch it instead of the sequence
};

// The dimensions that change a capture's baked arguments (per-row-argument audit, GDP-GRAPH.md): the GDP layer
// index, the KV cache format and the tensor-core projection flag. Keep in sync with kGraphKeyBits.
constexpr int kGraphLayerShift = 0;
constexpr int kGraphKvFp8Bit = 16;
constexpr int kGraphTcBit = 17;
constexpr int kGraphKeyBits = 18;

inline uint64_t graph_plan_key(int gdp_layer, bool kv_fp8, bool tc) {
    return ((uint64_t) (uint32_t) gdp_layer << kGraphLayerShift) | ((uint64_t) kv_fp8 << kGraphKvFp8Bit) |
           ((uint64_t) tc << kGraphTcBit);
}

// The decision for one forward_rows call. seen == whether a graph is already instantiated for this key.
// A poisoned session never captures or replays again (capture/launch failures disable graphs entirely).
inline GraphPlan graph_plan_decision(bool is_decode, int T, bool need_logits, bool profiling, bool need_hidden,
                                     bool save_state_rows, bool seen, bool poisoned) {
    (void) need_hidden;
    if (poisoned) return GraphPlan::kSkip;
    if (!is_decode || T != 1 || !need_logits || profiling || save_state_rows) return GraphPlan::kSkip;
    return seen ? GraphPlan::kReplay : GraphPlan::kCapture;
}

}  // namespace halo::models::mistral5
