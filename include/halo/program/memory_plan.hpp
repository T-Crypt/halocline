// include/halo/program/memory_plan.hpp - the memory section of --gpu-plan: a dry run of the start's plan.
//
// A model adapter fills a MemoryProfile from the pack's tables (its meta and index sections; no weight bytes are
// read and the card is not opened for weights), and the planner functions of the model's start compute the bytes.
// compute_memory_plan totals them and says whether they fit the card's free VRAM.  The section is printed as the
// "memory" object of the --gpu-plan JSON line.
#pragma once

#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace halo::program {

/// One named weight section placed on the card (for example "dense", "head", "drafter", "layers").
struct WeightSection {
    std::string name;
    uint64_t bytes = 0;
};

/// The start's figures, as the model's planner computed them.  All bytes are exact.
struct MemoryProfile {
    std::string arch, model;
    std::string kv_format;          ///< --kv as the model names it ("int8", "fp16", ...; empty: the default)
    int64_t context = 0;            ///< the asked context in cells
    std::vector<WeightSection> weights; ///< weights placed on the card, by section
    uint64_t host_weights = 0;      ///< weights kept in page-locked host RAM (outside the VRAM total)
    uint64_t kv = 0;                ///< KV cache at `context` (dense: the session's KV and state together)
    uint64_t state = 0;             ///< recurrent state and session buffers (sparse: the session total minus its KV)
    bool sparse = false;            ///< the model keeps a VRAM expert cache; false: dense
    uint64_t dense = 0;             ///< dense model: its on-card weights (the sum of `weights`; 0 for sparse)
    uint64_t expert_cache = 0;      ///< sparse: bytes of the expert cache's slots
    int64_t expert_slots = 0;       ///< sparse: slots the cache holds
    uint64_t expert_blob = 0;       ///< sparse: bytes of the largest expert slot
    int64_t experts_total = 0;      ///< sparse: routed experts over all layers
    uint64_t scratch = 0;           ///< workspace scratch (windows, prompt chunk, streaming stage)
    uint64_t capture = 0;           ///< graph capture and window buffers the planner keeps
    uint64_t reserve = 0;           ///< VRAM the start keeps free beside the total
    uint64_t free_bytes = 0;        ///< free VRAM read when the plan was asked
    uint64_t total_vram = 0;        ///< the card's VRAM as read
};

/// The plan: the totals, the verdict, and what is left free.
struct MemoryPlan {
    bool ok = false;                ///< false: no profile could be computed; `reason` says why
    std::string reason;
    uint64_t weights = 0;           ///< sum of the weight sections
    uint64_t total = 0;             ///< weights + kv + state + expert cache + scratch + capture
    uint64_t free_after = 0;        ///< free_bytes - total - reserve (0 when it does not fit)
    bool fits = false;
    std::string verdict;            ///< "fits" or "no"
    std::string why;                ///< for "no": what is short, in bytes
};

/// Totals the profile and tests it against the card's free VRAM.  A profile with no free figure (0) cannot say it
/// fits: the plan is then "no" with that reason.  A sparse model needs at least one expert slot.
inline MemoryPlan compute_memory_plan(const MemoryProfile& p) {
    MemoryPlan m;
    m.ok = true;
    for (const WeightSection& w : p.weights) m.weights += w.bytes;
    m.total = m.weights + p.kv + p.state + p.expert_cache + p.scratch + p.capture;
    if (p.free_bytes == 0) {
        m.verdict = "no";
        m.why = "free VRAM is unknown";
        return m;
    }
    if (p.sparse && p.expert_slots < 1) {
        m.verdict = "no";
        m.why = "no room for an expert cache slot";
        return m;
    }
    const uint64_t need = m.total + p.reserve;
    if (need > p.free_bytes) {
        m.verdict = "no";
        m.why = std::to_string((unsigned long long) (need - p.free_bytes)) + " bytes short";
        return m;
    }
    m.fits = true;
    m.verdict = "fits";
    m.free_after = p.free_bytes - need;
    return m;
}

namespace detail {
inline std::string memory_json_str(const std::string& s) {
    std::string o = "\"";
    for (const char ch : s) {
        const unsigned char c = (unsigned char) ch;
        if (c == '"' || c == '\\') { o += '\\'; o += ch; }
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += ch;
    }
    return o + "\"";
}
inline std::string memory_json_u64(uint64_t v) { return std::to_string((unsigned long long) v); }
inline std::string memory_json_i64(int64_t v) { return std::to_string((long long) v); }
}  // namespace detail

/// The plan as a JSON object (the "memory" value of the --gpu-plan answer).  The numbers printed are exactly the
/// profile's and the plan's fields.
inline std::string memory_plan_json(const MemoryProfile& p, const MemoryPlan& m) {
    using detail::memory_json_str;
    using detail::memory_json_u64;
    using detail::memory_json_i64;
    std::string weights;
    for (const WeightSection& w : p.weights)
        weights += (weights.empty() ? "" : ",") + memory_json_str(w.name) + ":" + memory_json_u64(w.bytes);
    std::ostringstream o;
    o << "{\"ok\":" << (m.ok ? "true" : "false") << ",\"reason\":" << memory_json_str(m.reason)
      << ",\"arch\":" << memory_json_str(p.arch) << ",\"model\":" << memory_json_str(p.model)
      << ",\"context\":" << memory_json_i64(p.context) << ",\"kv\":" << memory_json_str(p.kv_format)
      << ",\"weights\":{" << weights << "},\"weights_bytes\":" << memory_json_u64(m.weights)
      << ",\"host_bytes\":" << memory_json_u64(p.host_weights)
      << ",\"kv_bytes\":" << memory_json_u64(p.kv) << ",\"state_bytes\":" << memory_json_u64(p.state)
      << ",\"dense_bytes\":" << memory_json_u64(p.dense)
      << ",\"expert_cache\":{\"bytes\":" << memory_json_u64(p.expert_cache)
      << ",\"slots\":" << memory_json_i64(p.expert_slots) << ",\"blob\":" << memory_json_u64(p.expert_blob)
      << ",\"experts\":" << memory_json_i64(p.experts_total) << "}"
      << ",\"scratch_bytes\":" << memory_json_u64(p.scratch) << ",\"capture_bytes\":" << memory_json_u64(p.capture)
      << ",\"reserve_bytes\":" << memory_json_u64(p.reserve) << ",\"total_bytes\":" << memory_json_u64(m.total)
      << ",\"free_bytes\":" << memory_json_u64(p.free_bytes) << ",\"total_vram_bytes\":" << memory_json_u64(p.total_vram)
      << ",\"free_after_bytes\":" << memory_json_u64(m.free_after) << ",\"fits\":" << (m.fits ? "true" : "false")
      << ",\"verdict\":" << memory_json_str(m.verdict) << ",\"why\":" << memory_json_str(m.why) << "}";
    return o.str();
}

/// A memory section that could not be computed: ok false, the reason named.
inline std::string memory_plan_null_json(const std::string& reason) {
    return "{\"ok\":false,\"reason\":" + detail::memory_json_str(reason) + "}";
}

}  // namespace halo::program
