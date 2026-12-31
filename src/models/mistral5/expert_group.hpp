// src/models/mistral5/expert_group.hpp - host-side grouping of MoE selections for prefill/verify blocks.
//
// A block of T rows selects `topk` experts per row.  The grouped path loads each unique expert blob once per
// layer per block and computes each (row, selection) contribution separately, then combines the contributions in
// the original top-k order.  This header is the deterministic plan: selections sorted by (expert, row, selection),
// so every expert's uses are contiguous and the combine order is still 0..topk-1.
//
// The cache helpers keep persistent (hot) experts resident and stream the rest through a small scratch area.
// Reordering groups and chunking never changes a use's (row, sel) entry index, so the combine kernel still adds
// each row's top-k contributions in selection order with the same bits.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace halo::models::mistral5 {

inline constexpr int kMoeLayers = 28;
inline constexpr int kGroupEntries = 2048;
inline constexpr int kGroupScratchBlobs = 32;
inline constexpr int32_t kPendingExpertSlot = -2;

using TargetCapacity = std::array<int, kMoeLayers>;

// Each target layer runs once. Admissions can claim its own or unowned slots, never a later layer's.
inline TargetCapacity target_capacity(const std::vector<int32_t>& layers, const std::vector<int32_t>& experts) {
    TargetCapacity counts{};
    for (size_t i = 0; i < experts.size(); ++i) {
        const auto layer = (unsigned) layers[i];
        if (layer < kMoeLayers && experts[i] != kPendingExpertSlot) ++counts[layer];
    }
    return counts;
}

struct AdaptCandidate {
    float usage;
    int32_t layer;
    int32_t expert;

    bool operator<(const AdaptCandidate& other) const {
        if (usage != other.usage) return usage < other.usage;
        if (layer != other.layer) return layer > other.layer;
        return expert > other.expert;
    }
};

struct AdaptVictim {
    float usage;
    uint64_t stamp;
    int32_t slot;
    int32_t layer;
    int32_t expert;

    bool operator<(const AdaptVictim& other) const {
        if (usage != other.usage) return usage > other.usage;
        if (stamp != other.stamp) return stamp > other.stamp;
        return slot > other.slot;
    }
};

// The first six Nano routers spread traffic across more experts. The drafter visits its layer repeatedly,
// so keep a larger hot set there and let the adaptive tier trade slots when traffic changes.
inline std::vector<int> expert_slot_offsets(int total, int experts, int topk, bool draft, int draft_quota = 64) {
    constexpr int broad = 6;
    const int layers = kMoeLayers + (draft ? 1 : 0);
    std::vector<int> offsets((size_t) layers + 1);
    if (total < layers * topk) return offsets;
    total = std::min(total, layers * experts);
    const int draft_slots = draft ? std::clamp(std::max(draft_quota, total - kMoeLayers * experts),
                                               std::min(topk, draft_quota),
                                               total - kMoeLayers * topk)
                                  : 0;
    int remaining = total - draft_slots;
    const int mean = remaining / kMoeLayers;
    const int bonus = std::min((mean - topk) * 3 / 5, experts - mean);
    for (int l = 0; l < kMoeLayers; ++l) {
        const int n = l < broad ? mean + bonus : remaining / (kMoeLayers - l);
        offsets[l + 1] = offsets[l] + n;
        remaining -= n;
    }
    offsets[layers] = total;
    return offsets;
}

struct ExpertUse {
    int32_t expert;
    int32_t row;
    int32_t sel;
};

struct ExpertGroupPlan {
    std::vector<ExpertUse> uses;      // sorted by expert, then row, then sel (or by the cache order helper)
    std::vector<int32_t> group_expert;
    std::vector<int32_t> group_offset;
    std::vector<int32_t> group_count;
    int32_t entries = 0;
};

struct ExpertGroupChunk {
    int32_t start;   // first entry index in the ordered plan's uses
    int32_t count;   // entries in this chunk
};

inline ExpertGroupPlan build_expert_group_plan(const int32_t* ids, int rows, int topk, int n_experts) {
    ExpertGroupPlan p;
    if (rows < 0 || topk <= 0 || n_experts <= 0) throw std::invalid_argument("expert_group: bad geometry");
    p.entries = rows * topk;
    std::vector<int> cursor((size_t) n_experts, 0);
    for (int i = 0; i < p.entries; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_experts) throw std::invalid_argument("expert_group: expert id outside range");
        ++cursor[(size_t) e];
    }
    const int limit = std::min(n_experts, p.entries);
    p.group_expert.reserve(limit);
    p.group_offset.reserve(limit);
    p.group_count.reserve(limit);
    int offset = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int count = cursor[(size_t) e];
        if (!count) continue;
        p.group_expert.push_back(e);
        p.group_offset.push_back(offset);
        p.group_count.push_back(count);
        cursor[(size_t) e] = offset;
        offset += count;
    }
    p.uses.resize((size_t) p.entries);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < topk; ++s) {
            const int e = ids[(size_t) r * topk + s];
            p.uses[(size_t) cursor[(size_t) e]++] = {e, r, s};
        }
    }
    return p;
}

// Adds this block's selection counts to each expert's heat (LFU counters).  plan is the original expert-sorted plan.
inline void add_expert_group_heat(const ExpertGroupPlan& plan, uint64_t* heat, int n_experts) {
    if (n_experts <= 0) throw std::invalid_argument("expert_group: bad expert count");
    for (size_t g = 0; g < plan.group_expert.size(); ++g) {
        const int32_t e = plan.group_expert[g];
        if (e < 0 || e >= n_experts) throw std::invalid_argument("expert_group: expert id outside range");
        heat[e] += (uint64_t) plan.group_count[g];
    }
}

constexpr uint64_t kPromoteMargin = 2;
constexpr float kAdaptCandidateMin = 1.5f;
constexpr float kAdaptMargin = 1.5f;

// Forget stale traffic gradually, keeping positive counts at least 1 so a previously used expert does not
// tie an unseen one after a few halvings. A new expert must beat a cached resident by kPromoteMargin to take its slot.
inline void age_expert_heat(uint64_t* heat, int n_experts) {
    for (int e = 0; e < n_experts; ++e)
        if (heat[e] > 1) heat[e] -= std::max<uint64_t>(1, heat[e] >> 3);
}

inline void update_expert_history(const ExpertGroupPlan& plan, uint64_t* heat, int n_experts) {
    age_expert_heat(heat, n_experts);
    add_expert_group_heat(plan, heat, n_experts);
}

inline void update_expert_row_history(const int32_t* ids, int topk, uint64_t* heat, int n_experts) {
    age_expert_heat(heat, n_experts);
    for (int i = 0; i < topk; ++i) heat[ids[i]] += 1;
}

inline void age_expert_usage(float* usage, int n_experts, float decay) {
    for (int e = 0; e < n_experts; ++e) usage[e] *= decay;
}

inline bool cross_layer_promote_eligible(float candidate_usage, float victim_usage) {
    return candidate_usage >= kAdaptCandidateMin && candidate_usage >= victim_usage + kAdaptMargin;
}

// Keep cached residents and fill free slots, then replace the coldest resident only when a requested
// missing expert beats it clearly. Ties keep the cached expert, so equal use does not churn slots.
inline std::vector<uint8_t> select_resident_experts(const ExpertGroupPlan& plan, const uint8_t* cached,
                                                    const uint64_t* heat, int n_experts, int slots) {
    if (n_experts <= 0 || slots < 0) throw std::invalid_argument("expert_group: bad cache geometry");
    std::vector<uint8_t> used((size_t) n_experts, 0);
    std::vector<uint8_t> resident((size_t) n_experts, 0);
    int cached_n = 0;
    for (int32_t e : plan.group_expert) {
        if (e < 0 || e >= n_experts) throw std::invalid_argument("expert_group: expert id outside range");
        used[(size_t) e] = 1;
    }
    for (int e = 0; e < n_experts; ++e) {
        if (!cached[e]) continue;
        resident[(size_t) e] = 1;
        if (cached_n < slots) ++cached_n;
        else resident[(size_t) e] = 0;
    }
    std::vector<int32_t> cand;
    cand.reserve(plan.group_expert.size());
    for (int32_t e : plan.group_expert) {
        if (!cached[(size_t) e]) cand.push_back(e);
    }
    std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        if (heat[a] != heat[b]) return heat[a] > heat[b];
        return a < b;
    });
    size_t ci = 0;
    while (ci < cand.size() && cached_n < slots) {
        resident[(size_t) cand[ci]] = 1;
        ++cached_n;
        ++ci;
    }
    while (ci < cand.size()) {
        int victim = -1;
        for (int e = 0; e < n_experts; ++e) {
            if (!resident[(size_t) e]) continue;
            if (victim < 0 || heat[e] < heat[victim] ||
                (heat[e] == heat[victim] && (used[(size_t) e] < used[(size_t) victim] ||
                                             (used[(size_t) e] == used[(size_t) victim] && e > victim))))
                victim = e;
        }
        const int32_t e = cand[ci];
        if (victim < 0 || heat[e] < heat[victim] + kPromoteMargin) break;
        resident[(size_t) victim] = 0;
        resident[(size_t) e] = 1;
        ++ci;
    }
    return resident;
}

// Frozen placement: retain cached residents and fill only free slots. Used when the adaptive tier is off.
inline std::vector<uint8_t> select_resident_experts_frozen(const ExpertGroupPlan& plan, const uint8_t* cached,
                                                           const uint64_t* heat, int n_experts, int slots) {
    if (n_experts <= 0 || slots < 0) throw std::invalid_argument("expert_group: bad cache geometry");
    std::vector<uint8_t> resident((size_t) n_experts, 0);
    int cached_n = 0;
    for (int e = 0; e < n_experts; ++e) {
        if (!cached[e]) continue;
        resident[(size_t) e] = 1;
        ++cached_n;
    }
    if (cached_n > slots) {
        std::vector<int32_t> kept;
        kept.reserve((size_t) cached_n);
        for (int e = 0; e < n_experts; ++e)
            if (cached[e]) kept.push_back(e);
        std::partial_sort(kept.begin(), kept.begin() + slots, kept.end(), [&](int32_t a, int32_t b) {
            if (heat[a] != heat[b]) return heat[a] > heat[b];
            return a < b;
        });
        std::fill(resident.begin(), resident.end(), 0);
        for (int i = 0; i < slots; ++i) resident[(size_t) kept[(size_t) i]] = 1;
        return resident;
    }
    if (cached_n == slots) return resident;
    if (plan.group_expert.size() <= (size_t) (slots - cached_n)) {
        for (int32_t e : plan.group_expert) resident[(size_t) e] = 1;
        return resident;
    }
    std::vector<int32_t> cand;
    cand.reserve(plan.group_expert.size());
    for (int32_t e : plan.group_expert)
        if (!cached[e]) cand.push_back(e);
    std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        if (heat[a] != heat[b]) return heat[a] > heat[b];
        return a < b;
    });
    for (int32_t e : cand) {
        if (cached_n >= slots) break;
        resident[(size_t) e] = 1;
        ++cached_n;
    }
    return resident;
}

// Orders the plan's expert groups for the cache: resident non-skipped experts first, then other
// non-skipped experts by descending heat, then skipped experts by descending heat, then expert id.
// Entry indices (row * topk + sel) inside the uses do not change.
inline ExpertGroupPlan reorder_expert_group_plan_for_cache(const ExpertGroupPlan& plan, const uint8_t* resident,
                                                           const uint64_t* heat, int n_experts,
                                                           const uint8_t* skip = nullptr) {
    const size_t ng = plan.group_expert.size();
    std::vector<int32_t> order(ng);
    for (size_t i = 0; i < ng; ++i) order[i] = (int32_t) i;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const int32_t ea = plan.group_expert[(size_t) a], eb = plan.group_expert[(size_t) b];
        if (ea < 0 || ea >= n_experts || eb < 0 || eb >= n_experts)
            throw std::invalid_argument("expert_group: expert id outside range");
        if (skip != nullptr && skip[ea] != skip[eb]) return skip[ea] < skip[eb];
        if (resident[ea] != resident[eb]) return resident[ea] > resident[eb];
        if (heat != nullptr && heat[ea] != heat[eb]) return heat[ea] > heat[eb];
        return ea < eb;
    });
    ExpertGroupPlan out;
    out.entries = plan.entries;
    out.uses.reserve(plan.uses.size());
    out.group_expert.reserve(ng);
    out.group_offset.reserve(ng);
    out.group_count.reserve(ng);
    for (int32_t g : order) {
        const int32_t off = plan.group_offset[(size_t) g], cnt = plan.group_count[(size_t) g];
        out.group_expert.push_back(plan.group_expert[(size_t) g]);
        out.group_offset.push_back((int32_t) out.uses.size());
        out.group_count.push_back(cnt);
        for (int32_t j = 0; j < cnt; ++j) out.uses.push_back(plan.uses[(size_t) (off + j)]);
    }
    return out;
}

// Splits an ordered plan into kernel chunks.  Each chunk holds at most max_entries uses and at most
// max_bypass_resident non-resident experts (their blobs stream through scratch slots); resident experts need no
// scratch slot.  A single expert's uses may span chunks; each fragment is contiguous and deterministic.
inline std::vector<ExpertGroupChunk> chunk_expert_group_plan(const ExpertGroupPlan& plan, const uint8_t* resident,
                                                             int n_experts, int max_entries,
                                                             int max_bypass_experts, const uint8_t* skip = nullptr) {
    if (max_entries <= 0 || max_bypass_experts <= 0 || n_experts <= 0)
        throw std::invalid_argument("expert_group: bad chunk geometry");
    std::vector<ExpertGroupChunk> chunks;
    int32_t cur_start = 0, cur_count = 0, cur_bypass = 0;
    auto flush = [&]() {
        if (cur_count > 0) {
            chunks.push_back({cur_start, cur_count});
            cur_start += cur_count;
            cur_count = 0;
            cur_bypass = 0;
        }
    };
    for (size_t g = 0; g < plan.group_expert.size(); ++g) {
        const int32_t e = plan.group_expert[g];
        if (e < 0 || e >= n_experts) throw std::invalid_argument("expert_group: expert id outside range");
        if (skip != nullptr && skip[(size_t) e]) {
            flush();
            cur_start = plan.group_offset[g] + plan.group_count[g];
            continue;
        }
        const bool res = resident[e] != 0;
        int32_t rem = plan.group_count[g];
        if (rem <= 0) continue;
        while (rem > 0) {
            if (cur_count == max_entries || (!res && cur_count > 0 && cur_bypass == max_bypass_experts)) flush();
            if (cur_count == 0) cur_bypass = res ? 0 : 1;
            else if (!res) ++cur_bypass;   // this group's expert is new to the chunk
            const int32_t take = std::min(rem, max_entries - cur_count);
            cur_count += take;
            rem -= take;
        }
    }
    flush();
    return chunks;
}

struct ExpertSchedule {
    std::vector<ExpertGroupChunk> chunks;
    int ready = 0;
};

inline ExpertSchedule schedule_experts(ExpertGroupPlan& plan, const uint8_t* cached, const uint8_t* resident,
                                       const uint64_t* heat, int n_experts, bool pipeline,
                                       const uint8_t* skip = nullptr, int max_bypass = kGroupScratchBlobs) {
    if (max_bypass <= 0) throw std::invalid_argument("expert_group: bad scratch capacity");
    // Two adjacent prompt chunks must fit together. Count new admissions against the upload limit too.
    // All CPU groups form one contiguous suffix. Their partials need one transfer regardless of task order.
    plan = reorder_expert_group_plan_for_cache(plan, cached, heat, n_experts, skip);
    if (pipeline) {
        return {chunk_expert_group_plan(plan, cached, n_experts, kGroupEntries, max_bypass / 2, skip), 0};
    }

    // Launch verification hits before staging any misses. Only retained residents are ready.
    int ready = 0;
    for (size_t g = 0; g < plan.group_expert.size(); ++g) {
        const int e = plan.group_expert[g];
        if (!cached[e] || (skip && skip[e])) break;
        ready += plan.group_count[g];
    }
    auto chunks = chunk_expert_group_plan(plan, resident, n_experts, kGroupEntries, max_bypass, skip);
    if (ready && ready < chunks.front().count) {
        chunks.front().start += ready;
        chunks.front().count -= ready;
        chunks.insert(chunks.begin(), {0, ready});
    }
    return {std::move(chunks), ready};
}

// The grouped path needs a VRAM expert cache and at least two rows; one-row decode keeps the old 10-blob call.
inline bool use_grouped_moe(int slots_per_layer, int rows) { return slots_per_layer > 0 && rows > 1; }

// Reference combine in the selection order the old w2 kernel used (e = 0..topk-1, fused multiply-add).
inline void combine_expert_partials_ref(const float* weights, const float* partials, int rows, int topk, int latent,
                                        float* out) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < latent; ++c) {
            float total = 0.f;
            for (int s = 0; s < topk; ++s) {
                const size_t e = (size_t) r * (size_t) topk + (size_t) s;
                total = __builtin_fmaf(weights[e], partials[e * (size_t) latent + (size_t) c], total);
            }
            out[(size_t) r * (size_t) latent + (size_t) c] = total;
        }
    }
}

}  // namespace halo::models::mistral5
