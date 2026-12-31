// include/halo/core/pcie_probe.hpp - startup PCIe host-to-device probe and its share rules.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <string>

namespace halo::core {

// The share of missed experts for a Gen4 x16 link; slower links scale it down in proportion.
inline constexpr double kPcieFracBase = 0.55;

// The PCIe share of missed experts for a link measured at `gbps`: `base` (the share for x16) from 20 GB/s up,
// and below that in proportion to the bandwidth, so the link's share costs about the same time.
inline double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// Converts a fractional share to the pcie_num/256 units the dispatch plans use.
inline int pcie_num_for_frac(double frac) {
    return std::clamp((int) (frac * 256.0 + 0.5), 0, 256);
}

// The number of distinct misses that take the PCIe share.
inline int pcie_share_misses(int misses, int pcie_num) {
    return misses > 0 && pcie_num > 0 ? (int) (((int64_t) misses * pcie_num) >> 8) : 0;
}

// A sysfs `current_link_speed` or `max_link_speed` line as a GT/s number: "16.0 GT/s PCIe" -> 16.0, junk -> -1.
inline double pcie_link_speed_gt(const char* line) {
    double gt = -1.0;
    return line != nullptr && std::sscanf(line, "%lf", &gt) == 1 ? gt : -1.0;
}

// Whether the link runs at the speed the device reports as its maximum.
inline bool pcie_link_at_maximum(double cur_gt, int cur_width, double max_gt, int max_width) {
    return cur_gt > 0.0 && max_gt > 0.0 && cur_gt >= max_gt && cur_width >= max_width;
}

// Measures effective host->device bandwidth of the PCIe link using 64 MiB bursts from pinned memory.
// Returns < 0 when the probe cannot run.
double probe_pcie_h2d_gbps(std::string* samples = nullptr);

}  // namespace halo::core
