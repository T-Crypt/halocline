#pragma once

#include <cstdint>

namespace halo::models::mistral5 {

inline constexpr int kDevMoeMaxRows = 8;
inline constexpr int kDevMoeTaskRows = 16;
inline constexpr int kDevMoeMaxEntries = kDevMoeMaxRows * 10;
inline constexpr int kDevMoeLatent = 768;

/// One layer's device-built MoE plan for a decode window.  The resident entries are sorted by expert for the
/// grouped MXFP4 kernels; CPU entries carry their output offsets in the layer's mapped mailbox.
struct DeviceMoeLayerPlan {
    int32_t n_entries;
    int32_t n_vram;
    int32_t n_vram_tasks;
    int32_t n_cpu;
    int32_t n_cpu_groups;
    int32_t kind[kDevMoeMaxEntries];       // 0: VRAM resident, 1: CPU pool
    int32_t order[kDevMoeMaxEntries];      // selection entry -> partial row in its tier
    int32_t vram_rows[kDevMoeMaxEntries];  // token row per resident entry
    int32_t vram_start[kDevMoeMaxEntries]; // first resident entry of each unique-expert task
    int32_t vram_count[kDevMoeMaxEntries]; // resident entries in each unique-expert task
    uint64_t vram_blobs[kDevMoeMaxEntries];
    uint32_t wait_release;
};

/// The host/device mailbox of one MoE layer in a decode window.  The plan kernel writes the layer's routing and
/// CPU jobs into mapped host memory and raises `ready`; the service thread computes the CPU experts into
/// `partials` and raises `ack`; the device wait kernel holds the layer's combine until it sees the ack.
struct alignas(128) MoeLayerMailbox {
    uint32_t ready;
    uint32_t pad0[31];
    uint32_t ack;
    int32_t n_entries;
    int32_t n_cpu;
    int32_t n_cpu_groups;
    int32_t ids[kDevMoeMaxEntries];
    int32_t kind[kDevMoeMaxEntries];
    int32_t cpu_rows[kDevMoeMaxEntries];
    int32_t cpu_selection[kDevMoeMaxEntries];
    int32_t cpu_group_expert[kDevMoeMaxEntries];
    int32_t cpu_group_offset[kDevMoeMaxEntries];
    int32_t cpu_group_count[kDevMoeMaxEntries];
    float x[kDevMoeMaxRows * kDevMoeLatent];
    float partials[kDevMoeMaxEntries * kDevMoeLatent];
};

}  // namespace halo::models::mistral5
