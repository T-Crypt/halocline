// tests/models/mistral5/expert_slot_cache_test.cpp - the cross-chunk scratch slot policy
// (branches/halo-mistral/LAYERWISE-PREFILL.md). Host-only.
#include "models/mistral5/expert_slot_cache.hpp"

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

// Ties in the use stamp keep the lower slot, so the sequence is deterministic.
void tie_keeps_lower_slot() {
    ExpertSlotCache cache(3, 2);
    const int s0 = cache.bind(0).slot;
    const int s1 = cache.bind(1).slot;
    check(s0 < s1, "fills lower slots first");
    const ExpertSlotCache::Bind b = cache.bind(2);
    check(b.evicted == 0 && b.slot == s0, "equal stamps evict the lower slot");
}

}  // namespace

int main() {
    hit_keeps_slot();
    evicts_oldest_stamp();
    remap_after_eviction();
    tie_keeps_lower_slot();
    if (failures != 0) {
        std::printf("expert_slot_cache_test: %d failures\n", failures);
        return 1;
    }
    std::printf("expert_slot_cache_test: ok\n");
    return 0;
}
