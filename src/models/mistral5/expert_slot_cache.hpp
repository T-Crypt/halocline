// src/models/mistral5/expert_slot_cache.hpp - cross-chunk scratch slot reuse for one grouped MoE call
// (branches/halo-mistral/LAYERWISE-PREFILL.md). Pure host code, so a host test covers the policy.
//
// The grouped expert step streams cache misses through the fixed scratch blobs, one chunk at a time. The
// baseline assigns scratch slots greedily per chunk and forgets the mapping at the chunk end, so an expert
// used by a later chunk is uploaded again. This cache keeps the expert-to-slot mapping for the whole
// run_grouped_moe call: a hit returns the slot and skips the upload, and an expert that left the resident
// set keeps its scratch slot. A miss with no free slot evicts the slot with the oldest use stamp. The
// mapping is a host-side table only; slot bytes live in the same scratch blobs the chunk loop already
// allocates, so the device footprint is unchanged.
#pragma once

#include <cstdint>
#include <vector>

namespace halo::models::mistral5 {

// One scratch reuse window: expert ids in [0, experts), slot capacity in [0, slots).
// The window is one grouped expert step. A slot bound inside it stays bound for that whole
// step, across its chunks; nothing here promises reuse between steps.
class ExpertSlotCache {
  public:
    ExpertSlotCache(int experts, int slots)
        : slot_of_(static_cast<size_t>(experts), -1), expert_of_(static_cast<size_t>(slots), -1),
          stamp_(static_cast<size_t>(slots), 0) {}

    int slots() const { return static_cast<int>(expert_of_.size()); }

    // Expert holding slot `slot`, or -1.
    int expert(int slot) const { return expert_of_[static_cast<size_t>(slot)]; }

    // Slot bound to `expert`, or -1 when the expert is not cached. A hit refreshes the use stamp.
    int find(int expert) {
        const int slot = slot_of_[static_cast<size_t>(expert)];
        if (slot >= 0) stamp_[static_cast<size_t>(slot)] = ++clock_;
        return slot;
    }

    // Bind `expert` to a free slot; when none is free, evict the slot with the oldest use stamp.
    // Returns the slot (never -1 when capacity > 0) and the evicted expert (-1 when a free slot was used).
    struct Bind {
        int slot = -1;
        int evicted = -1;
    };
    Bind bind(int expert) {
        Bind out;
        int chosen = -1;
        for (size_t s = 0; s < expert_of_.size(); ++s) {
            if (expert_of_[s] < 0) {
                chosen = static_cast<int>(s);
                break;
            }
        }
        if (chosen < 0) {
            uint64_t best = stamp_[0];
            chosen = 0;
            for (size_t s = 1; s < stamp_.size(); ++s) {
                if (stamp_[s] < best) {  // strict: ties keep the lower slot, so eviction is deterministic
                    best = stamp_[s];
                    chosen = static_cast<int>(s);
                }
            }
            out.evicted = expert_of_[static_cast<size_t>(chosen)];
            slot_of_[static_cast<size_t>(out.evicted)] = -1;
        }
        expert_of_[static_cast<size_t>(chosen)] = expert;
        slot_of_[static_cast<size_t>(expert)] = chosen;
        stamp_[static_cast<size_t>(chosen)] = ++clock_;
        out.slot = chosen;
        return out;
    }

  private:
    std::vector<int> slot_of_;       // expert -> slot, -1 when not cached
    std::vector<int> expert_of_;     // slot -> expert, -1 when free
    std::vector<uint64_t> stamp_;    // slot -> last use clock
    uint64_t clock_ = 0;
};

}  // namespace halo::models::mistral5
