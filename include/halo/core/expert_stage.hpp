// include/halo/core/expert_stage.hpp - shared expert PCIe staging limits and rate-based staging count.
#pragma once

#include <algorithm>
#include <cstdint>

namespace halo::core {

// Staging slots the grouped host plan reserves for the PCIe share.
inline constexpr int kPcieStageBlobs = 16;

// A link slower than this carries an expert byte more slowly than the CPU pool reads it: staging cannot pay.
inline constexpr double kStageMinLinkGbps = 8.0;

// The number of a layer's `misses` distinct CPU misses a batch window stages over PCIe: the count whose copy time
// balances the pool's time for the rest. `pool_gbps` is the measured host RAM read rate and `link_gbps` the probed
// host-to-device rate. Returns 0 when the link is below kStageMinLinkGbps, the inputs are invalid, or the pool is
// already the faster path for every count.
inline int staged_experts_for(int misses, double pool_gbps, double link_gbps, int64_t blob_bytes, int slots,
                              double pool_fix_us = 15.0, double stage_fix_us = 35.0) {
    if (misses <= 0 || slots <= 0 || blob_bytes <= 0 || pool_gbps <= 0.0 || link_gbps < kStageMinLinkGbps)
        return 0;
    const double cpu_us = (double) blob_bytes / (pool_gbps * 1e3);
    const double link_us = (double) blob_bytes / (link_gbps * 1e3);
    double best = pool_fix_us + (double) misses * cpu_us;
    int best_k = 0;
    for (int k = 1; k <= std::min(misses, slots); ++k) {
        const double t = std::max(pool_fix_us + (double) (misses - k) * cpu_us,
                                  stage_fix_us + (double) k * link_us);
        if (t < best) {
            best = t;
            best_k = k;
        }
    }
    return best_k;
}

}  // namespace halo::core
