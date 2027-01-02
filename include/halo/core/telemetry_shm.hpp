// include/halo/core/telemetry_shm.hpp - the Console's zero-tax glass-box telemetry page.
//
// One fixed 32 KiB page per serving engine at /dev/shm/halo-telem-<port>, written by the engine only while a viewer
// is connected.  The console (console/collector.py) writes `time.monotonic_ns()` into viewer_ns while its SSE page
// is open; the engine checks that word first (one relaxed u64 load) and returns when it is 0 or older than 2 s.
// Nothing is allocated, locked or flushed on the token path while nobody watches.
//
// Layout (shared with console/telemetry.py; change both together):
//     0x000..0x3ff  HaloTelemHeader
//     0x400..0x73ff  cells[28672]: bits 7..6 tier (0 SSD spill, 1 pinned DDR5, 2 VRAM prior, 3 VRAM adapted/loaned),
//                                    bits 5..0 quantized log heat (0..63)
//     0x7400..0x7fff prior_bits[3072]: bit i = expert i was resident in VRAM at READY (res_at_start >= 0)
//
// Seqlock: a writer stores an odd seq (release), packs host arrays, stores the next even seq (release).  A reader
// loads seq, copies, and loads seq again; equal and even means the copy is consistent.  No locks, syscalls or heap
// in the writer.
#pragma once

#include "halo/platform/shared_file.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace halo::core {

inline constexpr uint32_t kHaloTelemMagic = 0x48414C4Fu;   // "HALO"
inline constexpr uint16_t kHaloTelemVersion = 1;
inline constexpr size_t kHaloTelemHeaderSize = 1024;
inline constexpr size_t kHaloTelemCells = 28672;
inline constexpr size_t kHaloTelemPriorBytes = 3072;
inline constexpr size_t kHaloTelemPriorBits = kHaloTelemPriorBytes * 8;   // 24576 bits, one per prior expert
inline constexpr size_t kHaloTelemMaxLayers = 64;
inline constexpr size_t kHaloTelemDraftCosts = 17;
inline constexpr uint64_t kHaloTelemViewerMaxAgeNs = 2000000000ull;       // 2 s
inline constexpr uint16_t kHaloTelemFlagMistral5 = 1u;                    // writer flags: bit 0 = Mistral 5 layout
inline constexpr size_t kHaloTelemInflightMax = 252;                      // header list entries that fit in pad2

struct alignas(64) HaloTelemHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint64_t seq;             // seqlock: odd while a write is in flight
    uint64_t viewer_ns;       // time.monotonic_ns() of the console's last SSE wake-up (0: no viewer)
    char stage[32];           // 0x18
    int64_t stage_detail;     // 0x38
    int64_t stage_chunk;      // 0x40
    uint64_t stage_ticks;     // 0x48
    uint64_t stage_beats;     // 0x50
    int64_t stage_age_ms;     // 0x58
    int64_t vram_total_bytes; // 0x60
    int64_t vram_used_bytes;  // 0x68
    int64_t arena_reserved_bytes;   // 0x70
    int64_t arena_mapped_bytes;     // 0x78
    int64_t arena_full_bytes;       // 0x80
    int64_t arena_head_bytes;       // 0x88
    int64_t arena_elastic_bytes;    // 0x90
    int64_t arena_tail_expert_bytes;// 0x98
    int64_t loaned_bytes;           // 0xa0
    int64_t kv_cells;               // 0xa8
    int64_t kv_ceiling_cells;       // 0xb0
    int64_t ram_pinned_bytes;       // 0xb8
    int64_t ssd_spill_bytes;        // 0xc0
    int64_t ssd_spill_experts;      // 0xc8
    int64_t guard_reserve_bytes;    // 0xd0
    int64_t xq_swapped;             // 0xd8
    int64_t xq_noplace;             // 0xe0
    uint32_t xq_saturated;          // 0xe8
    uint32_t xq_stage;              // 0xec
    uint32_t xq_now;                // 0xf0
    uint16_t n_layers;              // 0xf4
    uint16_t n_experts;             // 0xf6
    uint16_t n_routed;              // 0xf8
    uint16_t qsa_interval;          // 0xfa
    uint16_t qsa_layers;            // 0xfc
    uint16_t slots_live;            // 0xfe
    uint16_t slots_full;            // 0x100
    uint16_t spec_S;                // 0x102
    uint16_t spec_S_mtp;            // 0x104
    uint16_t suffix_draft;          // 0x106
    uint16_t draft_policy;          // 0x108: 0 measured, 1 dense fixed, 2 sparse fixed
    uint16_t mtp_max_t;             // 0x10a
    uint32_t pad0;                  // 0x10c
    uint32_t draft_cost_us[kHaloTelemDraftCosts];  // 0x110: cost_ms(t) * 1000 for each window size, 0 = unknown
    uint8_t pad1[44];               // 0x154..0x17f
    uint16_t vram_per_layer[kHaloTelemMaxLayers];  // 0x180: VRAM-resident experts per layer
    uint16_t mtp_layer;             // 0x200: MTP layer ordinal, or 0xffff when the writer has none
    uint16_t slots_inflight;        // 0x202: slots whose expert copy is in flight
    uint16_t inflight_count;        // 0x204: valid entries in inflight_cell (at most kHaloTelemInflightMax)
    uint16_t inflight_reserved;     // 0x206
    uint16_t inflight_cell[kHaloTelemInflightMax];  // 0x208: layer * n_experts + expert
};

static_assert(sizeof(HaloTelemHeader) == kHaloTelemHeaderSize, "HaloTelemHeader must be 1024 bytes");
static_assert(offsetof(HaloTelemHeader, seq) == 0x08);
static_assert(offsetof(HaloTelemHeader, viewer_ns) == 0x10);
static_assert(offsetof(HaloTelemHeader, stage) == 0x18);
static_assert(offsetof(HaloTelemHeader, stage_detail) == 0x38);
static_assert(offsetof(HaloTelemHeader, vram_total_bytes) == 0x60);
static_assert(offsetof(HaloTelemHeader, xq_swapped) == 0xd8);
static_assert(offsetof(HaloTelemHeader, n_layers) == 0xf4);
static_assert(offsetof(HaloTelemHeader, draft_cost_us) == 0x110);
static_assert(offsetof(HaloTelemHeader, vram_per_layer) == 0x180);
static_assert(offsetof(HaloTelemHeader, mtp_layer) == 0x200);
static_assert(offsetof(HaloTelemHeader, inflight_cell) == 0x208);
static_assert(offsetof(HaloTelemHeader, inflight_cell) + kHaloTelemInflightMax * sizeof(uint16_t) == 0x400);

struct alignas(64) HaloTelemShm {
    HaloTelemHeader header;
    uint8_t cells[kHaloTelemCells];
    uint8_t prior_bits[kHaloTelemPriorBytes];
};

static_assert(offsetof(HaloTelemShm, cells) == 0x400);
static_assert(offsetof(HaloTelemShm, prior_bits) == 0x400 + kHaloTelemCells);
static_assert(sizeof(HaloTelemShm) == 32768, "HaloTelemShm is one 32 KiB page");

inline std::string telem_path(int port) { return "/dev/shm/halo-telem-" + std::to_string(port); }

inline uint64_t telem_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// ---- seqlock and viewer word (plain fields accessed atomically, so the page stays POD)
inline uint64_t telem_seq_load(const HaloTelemHeader& h, int order = __ATOMIC_ACQUIRE) {
    return __atomic_load_n(&h.seq, order);
}
inline uint64_t telem_viewer_load(const HaloTelemHeader& h) {
    return __atomic_load_n(&h.viewer_ns, __ATOMIC_RELAXED);
}
inline bool telem_viewer_fresh(const HaloTelemShm& s, uint64_t now_ns,
                               uint64_t max_age_ns = kHaloTelemViewerMaxAgeNs) {
    const uint64_t v = telem_viewer_load(s.header);
    return v != 0 && now_ns >= v && now_ns - v <= max_age_ns;
}
inline bool telem_begin_read(const HaloTelemShm& s, uint64_t& seq_out) {
    const uint64_t s1 = telem_seq_load(s.header, __ATOMIC_ACQUIRE);
    seq_out = s1;
    return (s1 & 1u) == 0;
}
inline bool telem_end_read(const HaloTelemShm& s, uint64_t seq_in) {
    const uint64_t s2 = telem_seq_load(s.header, __ATOMIC_ACQUIRE);
    return s2 == seq_in && (s2 & 1u) == 0;
}

struct HaloTelemScalars {
    char stage[32];
    int64_t stage_detail, stage_chunk;
    uint64_t stage_ticks, stage_beats;
    int64_t stage_age_ms;
    int64_t vram_total_bytes, vram_used_bytes;
    int64_t arena_reserved_bytes, arena_mapped_bytes, arena_full_bytes, arena_head_bytes, arena_elastic_bytes,
        arena_tail_expert_bytes;
    int64_t loaned_bytes, kv_cells, kv_ceiling_cells;
    int64_t ram_pinned_bytes, ssd_spill_bytes, ssd_spill_experts, guard_reserve_bytes;
    int64_t xq_swapped, xq_noplace;
    uint32_t xq_saturated, xq_stage, xq_now;
    uint16_t n_layers, n_experts, n_routed, qsa_interval, qsa_layers, slots_live, slots_full;
    uint16_t spec_S, spec_S_mtp, suffix_draft, draft_policy, mtp_max_t;
    uint32_t draft_cost_us[kHaloTelemDraftCosts];
    uint16_t flags = 0;
    uint16_t mtp_layer = 0xffffu;
    uint16_t slots_inflight = 0;
    uint16_t inflight_count = 0;
    uint16_t inflight_cell[kHaloTelemInflightMax] = {};
};

struct HaloTelemArrays {
    const int32_t* host_res = nullptr;       // n_cells: slot >= 0 = VRAM, negative = not resident
    const int32_t* res_at_start = nullptr;   // n_cells: VRAM residency at READY (or nullptr)
    const float* usage = nullptr;            // n_cells: adaptive usage counts (or nullptr)
    const double* heat = nullptr;            // n_cells: cumulative learned heat (or nullptr)
    const uint8_t* ram_resident = nullptr;   // n_cells: 1 = pinned RAM copy (or nullptr)
    size_t n_cells = 0;
};

inline uint8_t telem_heat6(double heat, double log_max) {
    if (!(heat > 0.0) || !(log_max > 0.0)) return 0;
    const double f = std::log1p(heat) / log_max;
    const long q = std::lround(f * 63.0);
    return (uint8_t) (q < 0 ? 0 : q > 63 ? 63 : q);
}

inline uint8_t telem_encode_cell(uint8_t tier, uint8_t heat6) {
    return (uint8_t) (((tier & 3u) << 6) | (heat6 & 63u));
}

inline void telem_fill_payload(HaloTelemShm& page, const HaloTelemScalars& s, const HaloTelemArrays& a) {
    const size_t n_layers = (size_t) s.n_layers < kHaloTelemMaxLayers ? (size_t) s.n_layers : kHaloTelemMaxLayers;
    const size_t n_experts = (size_t) s.n_experts;
    const size_t n = a.n_cells < kHaloTelemCells ? a.n_cells : kHaloTelemCells;
    const double* heat_src = (a.usage != nullptr || a.heat == nullptr) ? nullptr : a.heat;
    double max_heat = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double h = a.usage != nullptr ? (double) a.usage[i] : (heat_src != nullptr ? heat_src[i] : 0.0);
        if (h > max_heat) max_heat = h;
    }
    const double log_max = max_heat > 0.0 ? std::log1p(max_heat) : 0.0;
    std::memset(page.cells, 0, sizeof page.cells);
    std::memset(page.prior_bits, 0, sizeof page.prior_bits);
    for (size_t i = 0; i < n; ++i) {
        const bool in_vram = a.host_res != nullptr && a.host_res[i] >= 0;
        uint8_t tier;
        if (in_vram) {
            const bool at_start = a.res_at_start != nullptr && a.res_at_start[i] >= 0;
            tier = at_start ? 2 : 3;   // VRAM prior vs adapted/loaned
        } else {
            tier = (a.ram_resident != nullptr && a.ram_resident[i]) ? 1 : 0;
        }
        const double h = a.usage != nullptr ? (double) a.usage[i] : (heat_src != nullptr ? heat_src[i] : 0.0);
        page.cells[i] = telem_encode_cell(tier, telem_heat6(h, log_max));
        if (a.res_at_start != nullptr && a.res_at_start[i] >= 0 && i < kHaloTelemPriorBits)
            page.prior_bits[i >> 3] |= (uint8_t) (1u << (i & 7u));
    }
    std::memset(page.header.vram_per_layer, 0, sizeof page.header.vram_per_layer);
    if (a.host_res != nullptr && n_experts > 0) {
        for (size_t l = 0; l < n_layers; ++l) {
            uint32_t count = 0;
            for (size_t e = 0; e < n_experts; ++e) {
                const size_t i = l * n_experts + e;
                if (i < n && a.host_res[i] >= 0) ++count;
            }
            page.header.vram_per_layer[l] = (uint16_t) (count > 65535u ? 65535u : count);
        }
    }
}

inline void telem_write(HaloTelemShm& page, const HaloTelemScalars& s, const HaloTelemArrays& a) {
    HaloTelemHeader& h = page.header;
    const uint64_t s0 = __atomic_load_n(&h.seq, __ATOMIC_RELAXED) & ~1ull;   // a crashed writer leaves it odd: recover
    __atomic_store_n(&h.seq, s0 + 1u, __ATOMIC_RELEASE);   // odd: write in flight
    h.magic = kHaloTelemMagic;
    h.version = kHaloTelemVersion;
    h.flags = s.flags;
    std::memcpy(h.stage, s.stage, sizeof h.stage);
    h.stage[sizeof h.stage - 1] = '\0';
    h.stage_detail = s.stage_detail;
    h.stage_chunk = s.stage_chunk;
    h.stage_ticks = s.stage_ticks;
    h.stage_beats = s.stage_beats;
    h.stage_age_ms = s.stage_age_ms;
    h.vram_total_bytes = s.vram_total_bytes;
    h.vram_used_bytes = s.vram_used_bytes;
    h.arena_reserved_bytes = s.arena_reserved_bytes;
    h.arena_mapped_bytes = s.arena_mapped_bytes;
    h.arena_full_bytes = s.arena_full_bytes;
    h.arena_head_bytes = s.arena_head_bytes;
    h.arena_elastic_bytes = s.arena_elastic_bytes;
    h.arena_tail_expert_bytes = s.arena_tail_expert_bytes;
    h.loaned_bytes = s.loaned_bytes;
    h.kv_cells = s.kv_cells;
    h.kv_ceiling_cells = s.kv_ceiling_cells;
    h.ram_pinned_bytes = s.ram_pinned_bytes;
    h.ssd_spill_bytes = s.ssd_spill_bytes;
    h.ssd_spill_experts = s.ssd_spill_experts;
    h.guard_reserve_bytes = s.guard_reserve_bytes;
    h.xq_swapped = s.xq_swapped;
    h.xq_noplace = s.xq_noplace;
    h.xq_saturated = s.xq_saturated;
    h.xq_stage = s.xq_stage;
    h.xq_now = s.xq_now;
    h.n_layers = s.n_layers;
    h.n_experts = s.n_experts;
    h.n_routed = s.n_routed;
    h.qsa_interval = s.qsa_interval;
    h.qsa_layers = s.qsa_layers;
    h.slots_live = s.slots_live;
    h.slots_full = s.slots_full;
    h.spec_S = s.spec_S;
    h.spec_S_mtp = s.spec_S_mtp;
    h.suffix_draft = s.suffix_draft;
    h.draft_policy = s.draft_policy;
    h.mtp_max_t = s.mtp_max_t;
    std::memcpy(h.draft_cost_us, s.draft_cost_us, sizeof h.draft_cost_us);
    h.mtp_layer = s.mtp_layer;
    h.slots_inflight = s.slots_inflight;
    h.inflight_count = s.inflight_count;
    h.inflight_reserved = 0;
    std::memcpy(h.inflight_cell, s.inflight_cell, sizeof h.inflight_cell);
    telem_fill_payload(page, s, a);
    __atomic_store_n(&h.seq, s0 + 2u, __ATOMIC_RELEASE);   // even: consistent
}

inline void telem_unmap(HaloTelemShm* page) {
    platform::unmap_shared_file(page, sizeof(HaloTelemShm));
}

/// Only the creator may initialize a short or incompatible page.
inline HaloTelemShm* telem_map(const char* path, bool create, bool* created_out = nullptr) {
    bool extended = false;
    auto* page = static_cast<HaloTelemShm*>(platform::map_shared_file(path, sizeof(HaloTelemShm), create, extended));
    if (!page) return nullptr;
    const bool fresh = extended || page->header.magic != kHaloTelemMagic || page->header.version != kHaloTelemVersion;
    if (fresh) {
        if (!create) {
            telem_unmap(page);
            return nullptr;
        }
        std::memset(page, 0, sizeof(HaloTelemShm));
        page->header.magic = kHaloTelemMagic;
        page->header.version = kHaloTelemVersion;
        __atomic_store_n(&page->header.seq, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&page->header.viewer_ns, 0u, __ATOMIC_RELEASE);
    }
    if (created_out) *created_out = fresh;
    return page;
}

}  // namespace halo::core
