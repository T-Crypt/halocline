// src/program/serve/vram_budget.hpp - the serve start's VRAM floor and what is left free at READY.
#pragma once

#include "halo/platform/system.hpp"

#include <cstdint>
#include <string>

namespace halo::program::serve {

// Below this much free VRAM a later allocation (a first-used window's buffers, the desktop, another program) can make
// a driver that pages GPU memory do so, and a graph spinning on a host flag then never finishes.  A driver that
// fails such an allocation instead needs room only for what is allocated after loading (lazily loaded kernels, graphs,
// a streaming state's residency map).
inline constexpr int kVramStallMib = 256;
inline constexpr int kVramFloorMib = 128;
inline int vram_floor_mib() { return halo::platform::gpu_memory_pages() ? kVramStallMib : kVramFloorMib; }

/// The verdict on the free VRAM left when the start has captured its graphs: the free and floor figures in MiB in,
/// whether the line is a warning and its text out.  Pure host arithmetic, so a CPU test pins the boundary and the
/// wording.  The low line carries the stable marker LOW-VRAM and the free figure; the ok line names both figures.
struct VramVerdict {
    bool low = false;       ///< true: WARN; false: INFO
    std::string message;    ///< one line, no level prefix (halo::log adds it)
};

inline VramVerdict vram_verdict(int64_t free_mib, int64_t floor_mib) {
    if (free_mib >= floor_mib)
        return {false, "VRAM ok: " + std::to_string((long long) free_mib) + " MiB free at READY, floor " +
                           std::to_string((long long) floor_mib) + " MiB"};
    return {true, "LOW-VRAM: " + std::to_string((long long) free_mib) + " MiB free at READY, below the " +
                      std::to_string((long long) floor_mib) +
                      " MiB floor; requests may stall, close other programs that use the GPU"};
}

}  // namespace halo::program::serve
