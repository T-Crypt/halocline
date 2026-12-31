// tests/models/mistral5/expert_slot_cache_test.cpp - the cross-chunk scratch slot policy
// (branches/halo-mistral/LAYERWISE-PREFILL.md). Host-only.
#include "models/mistral5/expert_slot_cache.hpp"
#include "models/mistral5/expert_group.hpp"

#include <cstdio>

using namespace halo::models::mistral5;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// A hit returns the bound slot and does not displace anything.
void hit_keeps_slot() {
    ExpertSlotCache cache(4, 2);
    const ExpertSlotCache::Bind first = cache.bind(1);
    check(first.slot == 0 && first.evicted == -1, "first bind takes a free slot");
    check(cache.find(1) == first.slot, "repeat use hits the same slot");
    check(cache.expert(first.slot) == 1, "hit leaves the binding in place");
}

// A full cache evicts the slot with the oldest use stamp, and only that one.
void evicts_oldest_stamp() {
    ExpertSlotCache cache(4, 2);
    const int s0 = cache.bind(0).slot;
    const int s1 = cache.bind(1).slot;
    check(cache.find(0) == s0, "refresh 0");
    const ExpertSlotCache::Bind b = cache.bind(2);
    check(b.evicted == 1, "evict the never-refreshed expert");
    check(b.slot == s1, "the evicted slot is reused");
    check(cache.find(0) == s0 && cache.find(2) == s1, "the refreshed and the new expert stay");
    check(cache.find(1) == -1, "the evicted expert is unmapped");
}

// After eviction a new expert binds through the cache again, and the binding is visible.
void remap_after_eviction() {
    ExpertSlotCache cache(4, 2);
    const ExpertSlotCache::Bind b0 = cache.bind(0);
    const ExpertSlotCache::Bind b1 = cache.bind(1);
    check(b0.evicted == -1 && b1.evicted == -1, "the first fills take free slots");
    const ExpertSlotCache::Bind b2 = cache.bind(2);
    check(b2.evicted == 0, "a third expert evicts the oldest");
    check(cache.expert(b0.slot) == 2 && cache.expert(b1.slot) == 1, "the mapping is visible after eviction");
    check(cache.find(2) == b0.slot && cache.find(3) == -1, "expert 3 is not mapped yet");
    const ExpertSlotCache::Bind b3 = cache.bind(3);
    check(b3.slot == b1.slot, "the new expert takes the oldest stamp, refreshed or not");
    check(b3.evicted == 1, "the full cache evicts through the same rule");
}

void fills_lower_slot_first() {
    ExpertSlotCache cache(3, 2);
    const int s0 = cache.bind(0).slot;
    const int s1 = cache.bind(1).slot;
    check(s0 < s1, "fills lower slots first");
    const ExpertSlotCache::Bind b = cache.bind(2);
    check(b.evicted == 0 && b.slot == s0, "first fill has the oldest stamp");
}

// Equal heat selects the lowest ids. Alternate two disjoint top-ten rows for the larger cases.
void grouped_step(int rows, int experts, int limit, int slots, int expected_chunks, int expected_control) {
    std::vector<int32_t> ids;
    const int topk = std::min(10, experts);
    const int hot = experts - topk + (experts == topk ? 1 : 0);
    for (int row = 0; row < rows; ++row)
        for (int e = topk - 1; e >= 0; --e) ids.push_back((row % (experts / topk)) * topk + e);
    const auto plan = build_expert_group_plan(ids.data(), rows, topk, experts);
    std::vector<uint64_t> heat(experts, 0);
    std::vector<uint8_t> cached(experts, 0);
    add_expert_group_heat(plan, heat.data(), experts);
    const auto resident = select_resident_experts(plan, cached.data(), heat.data(), experts, hot);
    for (int e = 0; e < experts; ++e)
        check(resident[e] == (e < hot), "expected resident membership");
    const auto ordered = reorder_expert_group_plan_for_cache(plan, resident.data(), heat.data(), experts);
    const auto chunks = chunk_expert_group_plan(ordered, resident.data(), experts, limit, slots);
    check(static_cast<int>(chunks.size()) == expected_chunks, "planner produced the expected boundaries");
    ExpertSlotCache cache(experts, slots);
    int uploads = 0, control = 0, rebinds = 0;
    for (const auto& chunk : chunks) {
        std::vector<int> assigned(experts, -1);
        for (int i = chunk.start; i < chunk.start + chunk.count; ++i) {
            const auto& use = ordered.uses[i];
            const int e = use.expert;
            check(ids[use.row * topk + use.sel] == e, "use retains the original selection");
            if (resident[e]) continue;
            if (assigned[e] < 0) ++control;
            int slot = cache.find(e);
            if (slot < 0) {
                const auto binding = cache.bind(e);
                slot = binding.slot;
                ++uploads;
                if (binding.evicted >= 0) ++rebinds;
            }
            check(assigned[e] < 0 || assigned[e] == slot, "all consumers use the same slot");
            assigned[e] = slot;
        }
        for (int e = 0; e < experts; ++e) {
            if (assigned[e] >= 0) check(cache.expert(assigned[e]) == e, "slot survives until kernel launch");
        }
    }
    check(control == expected_control, "per-chunk distinct scratch expert count");
    check(uploads == experts - hot, "only one upload per nonresident expert in the step");
    check(rebinds == std::max(0, experts - hot - slots), "first fills are not rebinds");
    check(cache.find(0) == -1, "resident bypasses scratch");
    ExpertSlotCache next(experts, slots);
    check(cache.find(experts - 1) >= 0 && next.find(experts - 1) == -1, "no reuse across steps");
}

}  // namespace

int main() {
    hit_keeps_slot();
    evicts_oldest_stamp();
    remap_after_eviction();
    fills_lower_slot_first();
    grouped_step(5, 5, 4, 2, 7, 8);
    grouped_step(5, 5, 25, 2, 2, 4);
    grouped_step(1024, 20, 2048, 32, 5, 10);
    grouped_step(1026, 20, 2048, 32, 6, 13);
    check(!use_grouped_moe(0, 1) && !use_grouped_moe(0, 5), "cache-off bypasses grouping");
    check(!use_grouped_moe(1, 1) && use_grouped_moe(1, 2), "one row bypasses grouping");
    if (failures != 0) {
        std::printf("expert_slot_cache_test: %d failures\n", failures);
        return 1;
    }
    std::printf("expert_slot_cache_test: ok\n");
    return 0;
}
