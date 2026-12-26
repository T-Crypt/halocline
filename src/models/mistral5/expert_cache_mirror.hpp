// src/models/mistral5/expert_cache_mirror.hpp - a fixture's copy of one MoE layer's expert cache, for the grouped
// parity tests.
//
// The mirror holds the arrays the engine keeps (slot_expert_, expert_slot_, slot_stamp_, expert_heat_ and one clock:
// model.cpp:2176-2184) and replays both placement rules: the grouped path's LFU resident set with its evict-then-
// admit sweep and the per-row path's LFU victim selection with its free-slot scan.
// It is a copy for tests, not the production loop: the engine updates its own cache inside run_grouped_moe and
// prepare_experts, so a defect in those loops cannot fail a mirror test unless this copy is already wrong.  One
// mirror models one layer; slots, stamps and heat are per layer in the engine as well.
//
// The mirror holds no blob bytes.  Its caller owns the resident and scratch regions and answers the four region
// questions the table builders below ask: resident_blob(slot), scratch_blob(index), in_resident_region(ptr) and
// in_scratch_region(ptr).  A host fixture answers with byte arenas; a GPU fixture answers with device addresses.
#pragma once

#include "expert_group.hpp"

#include <cstdint>
#include <vector>

namespace halo::models::mistral5 {

// An expert that needs a blob copy into cache slot `slot`.
struct MirrorAdmission {
    int32_t expert;
    int32_t slot;
};

// What one block did to the cache.  ok is false only when the admit scan ran out of slots, which is the condition
// model.cpp:1621 refuses on.
struct MirrorCounts {
    bool ok = true;
    int admitted = 0;
    int evicted = 0;
    int reused = 0;
};

class ExpertCacheMirror {
  public:
    ExpertCacheMirror(int n_experts, int slots)
        : experts_(n_experts),
          slots_(slots),
          slot_expert_((size_t) slots, -1),
          expert_slot_((size_t) n_experts, -1),
          slot_stamp_((size_t) slots, 0),
          heat_((size_t) n_experts, 0) {}

    ExpertSchedule schedule(ExpertGroupPlan& plan, const std::vector<uint8_t>& resident,
                            const std::vector<MirrorAdmission>& admissions) const {
        auto cached = resident;
        for (const auto& a : admissions) cached[(size_t) a.expert] = 0;
        return schedule_experts(plan, cached.data(), resident.data(), heat_.data(), experts_, false);
    }

    int experts() const { return experts_; }
    int slots() const { return slots_; }
    int32_t slot_of(int32_t expert) const { return expert_slot_[(size_t) expert]; }
    int32_t expert_at(int32_t slot) const { return slot_expert_[(size_t) slot]; }

    int occupied_slots() const {
        int n = 0;
        for (int32_t e : slot_expert_)
            if (e >= 0) ++n;
        return n;
    }
    int cached_experts() const {
        int n = 0;
        for (int32_t s : expert_slot_)
            if (s >= 0) ++n;
        return n;
    }

    // One grouped block, in the engine's order: heat first, then the LFU resident set, then evict the cached experts
    // the block leaves out, then admit the missing residents by the free-slot scan and stamp every resident expert
    // (model.cpp:1591-1631).  resident is the block's resident mask; admissions lists the blob copies it needs.
    MirrorCounts grouped_block(const ExpertGroupPlan& plan, std::vector<uint8_t>& resident,
                               std::vector<MirrorAdmission>& admissions) {
        MirrorCounts c;
        admissions.clear();
        std::vector<uint8_t> cached((size_t) experts_, 0);
        for (int e = 0; e < experts_; ++e) cached[(size_t) e] = expert_slot_[(size_t) e] >= 0 ? 1 : 0;
        update_expert_history(plan, heat_.data(), experts_);
        resident = select_resident_experts(plan, cached.data(), heat_.data(), experts_, slots_);
        for (int e = 0; e < experts_; ++e) {
            if (!cached[(size_t) e] || resident[(size_t) e]) continue;
            const int32_t slot = expert_slot_[(size_t) e];
            if (slot < 0) continue;
            slot_expert_[(size_t) slot] = -1;
            expert_slot_[(size_t) e] = -1;
            ++c.evicted;
        }
        int next_free = 0;
        for (int e = 0; e < experts_; ++e) {
            if (!resident[(size_t) e]) continue;
            if (cached[(size_t) e]) ++c.reused;
            int32_t slot = expert_slot_[(size_t) e];
            if (slot < 0) {
                while (next_free < slots_ && slot_expert_[(size_t) next_free] >= 0) ++next_free;
                if (next_free >= slots_) {
                    c.ok = false;
                    return c;
                }
                slot = next_free;
                slot_expert_[(size_t) slot] = e;
                expert_slot_[(size_t) e] = slot;
                admissions.push_back({e, slot});
                ++c.admitted;
            }
        }
        for (int e : plan.group_expert) {
            const int slot = expert_slot_[(size_t) e];
            if (slot >= 0) slot_stamp_[(size_t) slot] = ++clock_;
        }
        return c;
    }

    // One row through the per-row rules: fill heat, then a cached expert only moves its stamp; otherwise the free-slot
    // scan admits it, and a full layer evicts the least-used slot, breaking heat ties by the oldest stamp.
    MirrorCounts per_row_block(const int32_t* ids, int topk, std::vector<MirrorAdmission>& admissions) {
        MirrorCounts c;
        admissions.clear();
        age_expert_heat(heat_.data(), experts_);
        for (int i = 0; i < topk; ++i) heat_[(size_t) ids[i]] += 1;
        for (int i = 0; i < topk; ++i) {
            const int32_t e = ids[(size_t) i];
            int32_t slot = expert_slot_[(size_t) e];
            if (slot >= 0) {
                slot_stamp_[(size_t) slot] = ++clock_;
                ++c.reused;
                continue;
            }
            int s = -1;
            for (int j = 0; j < slots_; ++j)
                if (slot_expert_[(size_t) j] < 0) {
                    s = j;
                    break;
                }
            if (s < 0) {
                uint64_t best_heat = UINT64_MAX, best_stamp = UINT64_MAX;
                for (int j = 0; j < slots_; ++j) {
                    const int32_t old = slot_expert_[(size_t) j];
                    if (old < 0) continue;
                    const uint64_t h = heat_[(size_t) old];
                    if (h < best_heat || (h == best_heat && slot_stamp_[(size_t) j] < best_stamp)) {
                        best_heat = h;
                        best_stamp = slot_stamp_[(size_t) j];
                        s = j;
                    }
                }
                if (s < 0) {
                    c.ok = false;
                    return c;
                }
                const int32_t old = slot_expert_[(size_t) s];
                if (old >= 0 && heat_[(size_t) e] < heat_[(size_t) old] + kPromoteMargin) continue;
                if (old >= 0) {
                    expert_slot_[(size_t) old] = -1;
                    ++c.evicted;
                }
            }
            slot_expert_[(size_t) s] = e;
            expert_slot_[(size_t) e] = s;
            slot_stamp_[(size_t) s] = ++clock_;
            admissions.push_back({e, s});
            ++c.admitted;
        }
        return c;
    }

    // I1: the two arrays name one mapping.  Every occupied slot names one expert whose slot is that slot, and every
    // cached expert names a slot that names it back.
    bool bijection_ok() const {
        for (int s = 0; s < slots_; ++s) {
            const int32_t e = slot_expert_[(size_t) s];
            if (e < 0) continue;  // a free slot names no expert
            if (e >= experts_) return false;
            if (expert_slot_[(size_t) e] != s) return false;
            for (int t = s + 1; t < slots_; ++t)
                if (slot_expert_[(size_t) t] == e) return false;
        }
        for (int e = 0; e < experts_; ++e) {
            const int32_t s = expert_slot_[(size_t) e];
            if (s < 0) continue;
            if (s >= slots_ || slot_expert_[(size_t) s] != e) return false;
        }
        return true;
    }

  private:
    int experts_, slots_;
    std::vector<int32_t> slot_expert_, expert_slot_;
    std::vector<uint64_t> slot_stamp_, heat_;
    uint64_t clock_ = 0;
};

// One chunk's per-entry blob table, built the way run_grouped_moe builds its host table (model.cpp:1655-1673): a
// resident expert names its own cache slot, and every other used expert takes the next scratch index on first use
// inside this chunk.  scratch_expert[i] is the expert bound to scratch index i, in first-use order.
struct MirrorChunkTable {
    std::vector<uint64_t> blob_ptrs;       // one address per entry in [start, start + count)
    std::vector<int32_t> scratch_expert;   // the expert bound to each scratch index of this chunk
};

template <class Regions>
MirrorChunkTable mirror_chunk_table(const ExpertCacheMirror& mirror, const ExpertGroupPlan& ordered,
                                    const uint8_t* resident, int start, int count, const Regions& regions) {
    MirrorChunkTable t;
    t.blob_ptrs.assign((size_t) count, 0);
    std::vector<int32_t> scratch_of((size_t) mirror.experts(), -1);
    for (int i = 0; i < count; ++i) {
        const int32_t e = ordered.uses[(size_t) (start + i)].expert;
        if (resident[(size_t) e]) {
            // A resident expert must own a slot.  When it does not, the entry keeps a null pointer and
            // mirror_provenance_violation below reports the entry.
            const int32_t slot = mirror.slot_of(e);
            if (slot >= 0) t.blob_ptrs[(size_t) i] = regions.resident_blob(slot);
            continue;
        }
        int32_t idx = scratch_of[(size_t) e];
        if (idx < 0) {
            idx = (int32_t) t.scratch_expert.size();
            scratch_of[(size_t) e] = idx;
            t.scratch_expert.push_back(e);
        }
        t.blob_ptrs[(size_t) i] = regions.scratch_blob((size_t) idx);
    }
    return t;
}

// I2: recompute the expected table from the ordered plan and the mirror's slot map, walking the plan's expert
// groups in order, and compare it with `got`.  A scratch index is allowed only where this chunk binds it to that
// entry's own expert.  Returns the index inside the chunk of the first entry whose pointer is not the expected one,
// or -1 when the whole chunk matches.  This checks the table against the plan and the cache state; it is not the
// engine's own table build.
template <class Regions>
int mirror_provenance_violation(const ExpertCacheMirror& mirror, const ExpertGroupPlan& ordered, const uint8_t* resident,
                                int start, int count, const MirrorChunkTable& got, const Regions& regions) {
    if (got.blob_ptrs.size() != (size_t) count) return 0;
    std::vector<uint64_t> expected((size_t) count, 0);
    std::vector<int32_t> scratch_of((size_t) mirror.experts(), -1);
    int next_scratch = 0;
    for (size_t g = 0; g < ordered.group_expert.size(); ++g) {
        const int off = ordered.group_offset[g], cnt = ordered.group_count[g];
        if (off >= start + count) break;
        if (off + cnt <= start) continue;
        const int32_t e = ordered.group_expert[g];
        uint64_t ptr;
        if (resident[(size_t) e]) {
            const int32_t slot = mirror.slot_of(e);
            if (slot < 0) return off < start ? 0 : off - start;   // a resident expert must own a slot (I1)
            ptr = regions.resident_blob(slot);
        } else {
            if (scratch_of[(size_t) e] < 0) scratch_of[(size_t) e] = next_scratch++;
            ptr = regions.scratch_blob((size_t) scratch_of[(size_t) e]);
        }
        for (int j = off < start ? start : off; j < off + cnt && j < start + count; ++j)
            expected[(size_t) (j - start)] = ptr;
    }
    for (int i = 0; i < count; ++i)
        if (got.blob_ptrs[(size_t) i] != expected[(size_t) i]) return i;
    return -1;
}

}  // namespace halo::models::mistral5
