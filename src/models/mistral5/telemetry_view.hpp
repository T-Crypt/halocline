// src/models/mistral5/telemetry_view.hpp - the fixed Mistral 5 glass-box snapshot and page packer (host only).
//
// One snapshot holds the expert tiers for every (layer, expert) cell of the Mistral 5 geometry: 28 target MoE
// layers plus the MTP layer (ordinal 28), 512 experts each = 14848 cells, inside the 28672-cell page.  The decode
// thread fills it at a decode boundary under run_mu; the sampler thread copies it under a seqlock and never reads
// the model's own containers.  Fields with no Mistral 5 meaning stay zero and the header flags mark the layout.
#pragma once

#include "expert_group.hpp"
#include "halo/core/telemetry_shm.hpp"

#include <array>
#include <cstdint>
#include <cstring>

namespace halo::models::mistral5 {

inline constexpr int kTelemExperts = 512;
inline constexpr int kTelemMaxLayers = kMoeLayers + 1;   // target MoE layers plus the MTP layer
inline constexpr int kTelemCells = kTelemMaxLayers * kTelemExperts;
inline constexpr uint16_t kTelemNoMtpLayer = 0xffffu;
static_assert(kTelemCells <= (int) halo::core::kHaloTelemCells);

/// Fixed storage copied at a decode boundary.  No pointers or resizable containers.
struct TelemSnapshot {
    std::array<int32_t, kTelemCells> res;        // slot index (>=0) or -1 (not in VRAM)
    std::array<int32_t, kTelemCells> at_start;   // 1 = in VRAM at READY, -1 = not
    std::array<float, kTelemCells> usage;        // routing usage / heat
    std::array<uint8_t, kTelemCells> ram;        // 1 = RAM-resident copy
    int64_t arena_reserved_bytes = 0;
    int64_t arena_mapped_bytes = 0;
    int64_t arena_full_bytes = 0;
    int64_t arena_head_bytes = 0;
    int64_t arena_elastic_bytes = 0;
    int64_t arena_tail_expert_bytes = 0;
    int64_t ram_pinned_bytes = 0;
    int64_t guard_reserve_bytes = 0;
    uint16_t n_layers = 0;
    uint16_t n_experts = (uint16_t) kTelemExperts;
    uint16_t n_routed = 0;
    uint16_t mtp_layer = kTelemNoMtpLayer;
    uint16_t slots_live = 0;
    uint16_t slots_full = 0;
    uint16_t slots_inflight = 0;
    uint16_t inflight_count = 0;
    std::array<uint16_t, halo::core::kHaloTelemInflightMax> inflight{};
};

/// Record a VRAM slot only when the forward mapping still names that slot for (layer, expert).
inline bool telem_record_slot(TelemSnapshot& sn, int32_t layer, int32_t expert, int32_t slot, int32_t forward_slot) {
    if (layer < 0 || layer >= (int32_t) sn.n_layers || expert < 0 || expert >= (int32_t) sn.n_experts) return false;
    if (forward_slot != slot) return false;
    sn.res[(size_t) layer * kTelemExperts + (size_t) expert] = slot;
    return true;
}

inline void telem_add_inflight(TelemSnapshot& sn, int32_t layer, int32_t expert) {
    if (layer < 0 || layer >= (int32_t) sn.n_layers || expert < 0 || expert >= (int32_t) sn.n_experts) return;
    const uint16_t cell = (uint16_t) ((size_t) layer * kTelemExperts + (size_t) expert);
    for (uint16_t i = 0; i < sn.inflight_count; ++i)
        if (sn.inflight[i] == cell) return;
    if (sn.inflight_count >= halo::core::kHaloTelemInflightMax) return;
    sn.inflight[sn.inflight_count++] = cell;
}

/// An adaptive swap holds the incoming expert and, when it copies the old expert out, the old expert too.
inline void telem_add_swap_inflight(TelemSnapshot& sn, int32_t in_layer, int32_t in_expert, int32_t old_layer,
                                    int32_t old_expert, bool save_old) {
    telem_add_inflight(sn, in_layer, in_expert);
    if (save_old) telem_add_inflight(sn, old_layer, old_expert);
}

/// Values the sampler reads from shared atomics and CUDA, not from model containers.
struct TelemRuntime {
    char stage[32] = {};
    int64_t stage_detail = -1;
    int64_t stage_chunk = -1;
    uint64_t stage_ticks = 0;
    uint64_t stage_beats = 0;
    int64_t stage_age_ms = -1;
    int64_t vram_total_bytes = 0;
    int64_t vram_used_bytes = 0;
};

/// Packs a Mistral 5 snapshot into the page.  Fields that have no Mistral 5 meaning stay zero; flags bit 0 says
/// the layout is Mistral 5 and mtp_layer/slots_inflight/inflight_cell carry their values.
inline void telem_pack_snapshot(halo::core::HaloTelemShm& page, const TelemSnapshot& snap,
                                const TelemRuntime& rt) {
    halo::core::HaloTelemScalars s{};
    s.flags = halo::core::kHaloTelemFlagMistral5;
    std::memcpy(s.stage, rt.stage, sizeof s.stage);
    s.stage[sizeof s.stage - 1] = '\0';
    s.stage_detail = rt.stage_detail;
    s.stage_chunk = rt.stage_chunk;
    s.stage_ticks = rt.stage_ticks;
    s.stage_beats = rt.stage_beats;
    s.stage_age_ms = rt.stage_age_ms;
    s.vram_total_bytes = rt.vram_total_bytes;
    s.vram_used_bytes = rt.vram_used_bytes;
    s.arena_reserved_bytes = snap.arena_reserved_bytes;
    s.arena_mapped_bytes = snap.arena_mapped_bytes;
    s.arena_full_bytes = snap.arena_full_bytes;
    s.arena_head_bytes = snap.arena_head_bytes;
    s.arena_elastic_bytes = snap.arena_elastic_bytes;
    s.arena_tail_expert_bytes = snap.arena_tail_expert_bytes;
    s.ram_pinned_bytes = snap.ram_pinned_bytes;
    s.guard_reserve_bytes = snap.guard_reserve_bytes;
    s.n_layers = snap.n_layers;
    s.n_experts = snap.n_experts;
    s.n_routed = snap.n_routed;
    s.slots_live = snap.slots_live;
    s.slots_full = snap.slots_full;
    s.slots_inflight = snap.slots_inflight;
    s.mtp_layer = snap.mtp_layer;
    s.inflight_count = snap.inflight_count > halo::core::kHaloTelemInflightMax
                           ? (uint16_t) halo::core::kHaloTelemInflightMax
                           : snap.inflight_count;
    std::memcpy(s.inflight_cell, snap.inflight.data(), sizeof s.inflight_cell);
    // loaned_bytes, kv_cells, ssd_spill_bytes/experts, xq_*, qsa_*, spec_*, suffix_draft, draft_policy,
    // mtp_max_t and draft_cost_us keep their zero defaults: Mistral 5 has no meaning for them here.

    halo::core::HaloTelemArrays a{};
    a.host_res = snap.res.data();
    a.res_at_start = snap.at_start.data();
    a.usage = snap.usage.data();
    a.ram_resident = snap.ram.data();
    a.n_cells = (size_t) snap.n_layers * (size_t) snap.n_experts;
    halo::core::telem_write(page, s, a);
}

}  // namespace halo::models::mistral5
