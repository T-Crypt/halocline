// tests/models/mistral5/expert_group_test.cpp - grouped MoE plan, fallback rule and combine order, host only.
#include "models/mistral5/expert_group.hpp"
#include "models/mistral5/expert_slot_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    {
        std::vector<AdaptCandidate> candidates;
        for (int l = 0; l <= kMoeLayers; ++l)
            for (int e = 0; e < 61; ++e) candidates.push_back({1.5f + (float) ((e + 7 * l) % 11), l, e});
        auto ref = candidates;
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            if (a.usage != b.usage) return a.usage > b.usage;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });
        std::make_heap(candidates.begin(), candidates.end());
        for (const auto& c : ref) {
            const auto& top = candidates.front();
            check(top.layer == c.layer && top.expert == c.expert, "candidate heap preserves usage and tie order");
            std::pop_heap(candidates.begin(), candidates.end());
            candidates.pop_back();
        }
    }
    {
        std::mt19937 rng(208);
        std::vector<int32_t> layers(7629), owners(layers.size());
        std::vector<AdaptVictim> victims;
        for (size_t s = 0; s < layers.size(); ++s) {
            layers[s] = (int) (rng() % (kMoeLayers + 2)) - 1;
            owners[s] = s % 7 == 0 ? kPendingExpertSlot : s % 3 == 0 ? -1 : (int) (rng() % 512);
            if (layers[s] >= 0 && owners[s] >= 0)
                victims.push_back({float(rng() % 7), rng() % 32, (int32_t) s, layers[s], owners[s]});
        }
        const auto capacity = target_capacity(layers, owners);
        for (int l = 0; l < kMoeLayers; ++l) {
            int expected = 0;
            for (size_t s = 0; s < layers.size(); ++s) {
                if (layers[s] == l && owners[s] != kPendingExpertSlot) ++expected;
                if (layers[s] == -1 && owners[s] == -1 && s % kMoeLayers == (size_t) l) layers[s] = l;
            }
            check(expected == capacity[l], "target capacity includes owned empty slots, not pending or unowned slots");
        }
        auto sorted = victims;
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            if (a.usage != b.usage) return a.usage < b.usage;
            if (a.stamp != b.stamp) return a.stamp < b.stamp;
            return a.slot < b.slot;
        });
        std::make_heap(victims.begin(), victims.end());
        for (const auto& v : sorted) {
            check(victims.front().slot == v.slot, "victim priority matches full ordering under usage and stamp ties");
            std::pop_heap(victims.begin(), victims.end());
            victims.pop_back();
        }
    }
    for (const bool draft : {false, true}) {
        const int layers = draft ? 29 : 28;
        const auto offsets = expert_slot_offsets(layers * 129, 512, 10, draft);
        const int last = offsets[28] - offsets[27];
        check(offsets[1] > last && offsets[6] - offsets[5] > last, "front routers receive more slots");
        if (draft) check(offsets[29] - offsets[28] == 64, "the draft layer keeps a larger hot quota");
        for (int budget = 0; budget <= layers * 512 + 1; ++budget) {
            const auto offsets = expert_slot_offsets(budget, 512, 10, draft);
            const int total = budget < layers * 10 ? 0 : std::min(budget, layers * 512);
            check(offsets.front() == 0 && offsets.back() == total, "all usable cache slots are assigned");
            for (int l = 0; l < layers; ++l) {
                const int count = offsets[l + 1] - offsets[l];
                check(total ? count >= 10 && count <= 512 : count == 0, "every layer can hold its top-k");
            }
        }
    }
    // fixed ties/duplicates across rows
    {
        const int rows = 4, topk = 10, E = 512;
        std::vector<int32_t> ids((size_t) rows * topk);
        for (int r = 0; r < rows; ++r)
            for (int s = 0; s < topk; ++s) ids[(size_t) r * topk + s] = (r * 3 + s * 7) % 11;
        const ExpertGroupPlan p = build_expert_group_plan(ids.data(), rows, topk, E);
        check(p.entries == rows * topk, "all selections present");
        std::vector<int> seen((size_t) rows * topk, 0);
        bool sorted = true, contiguous = true;
        for (int i = 0; i < p.entries; ++i) {
            const ExpertUse& u = p.uses[(size_t) i];
            seen[(size_t) u.row * topk + u.sel]++;
            if (u.expert != ids[(size_t) u.row * topk + u.sel]) sorted = false;
            if (i > 0) {
                const ExpertUse& prev = p.uses[(size_t) i - 1];
                if (u.expert < prev.expert) sorted = false;
                if (u.expert == prev.expert && (u.row < prev.row || (u.row == prev.row && u.sel <= prev.sel))) sorted = false;
            }
        }
        check(sorted, "uses sorted by expert, row, selection");
        for (int v : seen) check(v == 1, "each (row, selection) used exactly once");
        int sum = 0;
        for (size_t g = 0; g < p.group_expert.size(); ++g) {
            const int off = p.group_offset[g], cnt = p.group_count[g];
            check(off == sum, "group offsets are contiguous");
            for (int j = 0; j < cnt; ++j)
                if (p.uses[(size_t) (off + j)].expert != p.group_expert[g]) contiguous = false;
            sum += cnt;
        }
        check(contiguous && sum == p.entries, "groups cover every entry");
    }
    // random large block plan determinism
    {
        const int rows = 256, topk = 10, E = 512;
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dist(0, E - 1);
        std::vector<int32_t> ids((size_t) rows * topk);
        for (int32_t& v : ids) v = dist(rng);
        const ExpertGroupPlan a = build_expert_group_plan(ids.data(), rows, topk, E);
        const ExpertGroupPlan b = build_expert_group_plan(ids.data(), rows, topk, E);
        check(a.uses.size() == (size_t) rows * (size_t) topk, "random plan size");
        bool same = a.group_expert == b.group_expert && a.group_offset == b.group_offset && a.group_count == b.group_count;
        for (int i = 0; i < a.entries && same; ++i)
            same = a.uses[(size_t) i].expert == b.uses[(size_t) i].expert &&
                   a.uses[(size_t) i].row == b.uses[(size_t) i].row && a.uses[(size_t) i].sel == b.uses[(size_t) i].sel;
        check(same, "plan is deterministic");
        check(a.group_expert.size() <= (size_t) E, "unique experts bounded by vocabulary");
    }
    // grouped path selection
    check(!use_grouped_moe(0, 4), "no cache falls back");
    check(!use_grouped_moe(148, 1), "one row keeps the old path");
    check(use_grouped_moe(148, 2), "verify window uses grouping");
    check(use_grouped_moe(120, 256), "prefill block uses grouping");
    {
        const int32_t ids[] = {2, 2};
        const auto plan = build_expert_group_plan(ids, 2, 1, 3);
        uint64_t heat[] = {60, 10, 0};
        update_expert_history(plan, heat, 3);
        check(heat[0] == 53 && heat[1] == 9 && heat[2] == 2, "age before adding the window's selections");
        heat[2] = 5;
        heat[1] = 5;
        const uint8_t cached[] = {1, 1, 0};
        const auto hot = select_resident_experts(plan, cached, heat, 3, 2);
        check(hot[0] && hot[1] && !hot[2], "cached residents keep equal-heat ties");
    }
    {
        const int32_t ids[] = {2, 1};
        uint64_t heat[] = {8, 0, 0};
        update_expert_row_history(ids, 2, heat, 3);
        check(heat[0] == 7 && heat[1] == 1 && heat[2] == 1,
              "row history ages before adding the row's selections");
    }
    {
        float usage[] = {100.0f, 10.0f, 1.0f};
        age_expert_usage(usage, 3, 0.85f);
        check(std::fabs(usage[0] - 85.0f) < 1e-4f && std::fabs(usage[1] - 8.5f) < 1e-4f &&
                  std::fabs(usage[2] - 0.85f) < 1e-4f,
              "adaptive usage decays each round");
        check(cross_layer_promote_eligible(1.5f, 0.0f), "cross-layer candidate reaches the minimum usage");
        check(!cross_layer_promote_eligible(1.49f, 0.0f), "cross-layer candidate stays below the minimum usage");
        check(cross_layer_promote_eligible(3.0f, 1.5f), "cross-layer promotion keeps the hotness margin");
        check(!cross_layer_promote_eligible(2.99f, 1.5f), "cross-layer promotion refuses an equal hotness tie");
    }
    {
        const int32_t ids[] = {3, 2, 0, 1, 3, 2};
        auto plan = build_expert_group_plan(ids, 2, 3, 4);
        const uint8_t cached[] = {0, 0, 0, 1}, resident[] = {0, 0, 1, 1};
        const uint64_t heat[] = {1, 1, 2, 2};
        const auto s = schedule_experts(plan, cached, resident, heat, 4, false);
        check(s.ready == 2 && s.chunks.size() == 2 && s.chunks[0].count == 2 && s.chunks[1].start == 2 &&
                  s.chunks[1].count == 4 && plan.uses[0].expert == 3 && plan.uses[1].expert == 3,
              "only retained hits run before uploads, not new admissions");
    }
    {
        constexpr int experts = 100;
        std::vector<int32_t> ids;
        for (int e = 0; e < experts; ++e) ids.insert(ids.end(), e == 21 ? 2051 : 1, e);
        auto plan = build_expert_group_plan(ids.data(), (int) ids.size(), 1, experts);
        std::vector<uint8_t> cached(experts), resident(experts);
        resident[0] = 1;
        const auto s = schedule_experts(plan, cached.data(), resident.data(), nullptr, experts, true);
        check(s.chunks.front().count == kGroupScratchBlobs / 2, "new admissions consume prompt upload capacity");
        ExpertSlotCache ring(experts, kGroupScratchBlobs);
        std::set<int> previous;
        int copied = 0;
        for (const auto& c : s.chunks) {
            std::set<int> current;
            for (int i = c.start; i < c.start + c.count; ++i) {
                const int e = plan.uses[i].expert;
                if (resident[e]) continue;
                if (ring.find(e) < 0) {
                    const auto bound = ring.bind(e);
                    check(!previous.count(bound.evicted), "the previous chunk still owns its slots");
                    ++copied;
                }
                current.insert(e);
            }
            previous = std::move(current);
        }
        check(copied == experts - 1, "a group split across chunks uploads once");
    }
    {
        const int32_t ids[] = {0, 1, 2, 3, 4, 5};
        auto plan = build_expert_group_plan(ids, 6, 1, 6);
        const uint8_t cached[] = {0, 0, 0, 0, 0, 0};
        const uint8_t staged[] = {0, 0, 0, 0, 1, 1};
        const uint64_t heat[] = {1, 1, 1, 1, 1, 1};
        const auto s = schedule_experts(plan, cached, staged, heat, 6, false, nullptr, 2);
        int covered = 0;
        bool ok = !s.chunks.empty();
        for (const auto& c : s.chunks) {
            int bypass = 0;
            for (int i = c.start; i < c.start + c.count; ++i) {
                ++covered;
                if (!staged[plan.uses[i].expert]) ++bypass;
            }
            ok = ok && bypass <= 2;
        }
        check(ok && covered == 6, "staged PCIe experts do not consume the remaining scratch capacity");
    }
    for (bool pipeline : {false, true}) {
        const int32_t ids[] = {0, 1, 2, 3, 4, 1, 2, 5, 0, 5};
        const uint8_t cached[] = {1, 0, 0, 1, 0, 0};
        const uint8_t cpu[] = {0, 1, 0, 0, 1, 0};
        const uint64_t heat[] = {1, 10, 4, 3, 1, 2};
        auto plan = build_expert_group_plan(ids, 2, 5, 6);
        const auto s = schedule_experts(plan, cached, cached, heat, 6, pipeline, cpu);
        int gpu = 0;
        for (const auto& ch : s.chunks) {
            check(ch.start == gpu && ch.count > 0, "GPU ranges have no gaps or empty launches");
            gpu += ch.count;
        }
        check(gpu == 7, "CPU suffix leaves seven GPU entries");
        for (int i = 0; i < plan.entries; ++i) {
            const auto& use = plan.uses[i];
            check(cpu[use.expert] == (i >= gpu), "CPU partials form a single contiguous suffix");
            check(ids[use.row * 5 + use.sel] == use.expert, "reordered group retains its selection index");
        }
        const uint8_t all_misses[] = {0, 1, 1, 0, 1, 1};
        auto only = build_expert_group_plan(ids, 2, 5, 6);
        const auto ready = schedule_experts(only, cached, cached, heat, 6, pipeline, all_misses);
        check(ready.chunks.size() == 1 && ready.chunks.front().count == 3, "no empty chunk after ready hits");
    }
    // combine order: top-k order, fused multiply-add
    {
        const int rows = 3, topk = 10, latent = 5;
        std::vector<float> w((size_t) rows * topk), part((size_t) rows * topk * latent), out((size_t) rows * latent);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-2.f, 2.f);
        for (float& v : w) v = dist(rng);
        for (float& v : part) v = dist(rng);
        combine_expert_partials_ref(w.data(), part.data(), rows, topk, latent, out.data());
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < latent; ++c) {
                float t = 0.f;
                for (int s = 0; s < topk; ++s)
                    t = std::fma(w[(size_t) r * topk + s], part[((size_t) r * topk + s) * latent + c], t);
                const float got = out[(size_t) r * latent + c];
                ok = ok && std::memcmp(&t, &got, sizeof(float)) == 0;
            }
        }
        check(ok, "combine follows selection order with fma");
        // reordering top-k changes the low bits for values chosen here
        std::vector<float> swapped = part;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < latent; ++c) std::swap(swapped[((size_t) r * topk) * latent + c], swapped[((size_t) r * topk + 1) * latent + c]);
        std::vector<float> out2((size_t) rows * latent);
        combine_expert_partials_ref(w.data(), swapped.data(), rows, topk, latent, out2.data());
        bool differs = false;
        for (size_t i = 0; i < out.size(); ++i)
            if (std::memcmp(&out[i], &out2[i], sizeof(float)) != 0) differs = true;
        check(differs, "order matters for the synthetic combine values");
    }
    // cache-aware planning: LFU heat accumulates, hot cached experts stay resident, cold misses do not evict them
    {
        const int rows = 3, topk = 2, E = 12;
        const int32_t ids[] = {5, 8, 5, 9, 8, 9};
        const ExpertGroupPlan p = build_expert_group_plan(ids, rows, topk, E);
        std::vector<uint64_t> heat((size_t) E, 0);
        heat[5] = 50; heat[6] = 40; heat[7] = 5;
        add_expert_group_heat(p, heat.data(), E);
        check(heat[5] == 52 && heat[8] == 2 && heat[9] == 2, "heat adds each group's selection count");
        std::vector<uint8_t> cached((size_t) E, 0);
        cached[5] = cached[6] = cached[7] = 1;
        const std::vector<uint8_t> resident = select_resident_experts(p, cached.data(), heat.data(), E, 3);
        check(resident[5] && resident[6] && resident[7], "hot cached experts stay resident");
        check(!resident[8] && !resident[9], "cold used experts stream instead of evicting hot cache entries");
        // ties prefer an already-cached expert, then the lower id
        const int32_t tie_ids[] = {1, 2};
        const ExpertGroupPlan tp = build_expert_group_plan(tie_ids, 1, 2, 4);
        std::vector<uint64_t> th((size_t) 4, 0);
        th[2] = 1;
        add_expert_group_heat(tp, th.data(), 4);
        std::vector<uint8_t> tc((size_t) 4, 0);
        tc[2] = 1;
        const std::vector<uint8_t> tr = select_resident_experts(tp, tc.data(), th.data(), 4, 1);
        check(tr[2] && !tr[1], "resident tie prefers cached expert");
        const std::vector<uint8_t> all = select_resident_experts(p, cached.data(), heat.data(), E, E);
        check(all[5] && all[6] && all[7] && all[8] && all[9], "slots covering all candidates keep every used expert");
    }
    // cache-aware order and chunking preserve every use's original (row, selection) entry
    {
        const int rows = 128, topk = 10, E = 64;
        std::mt19937 rng(99);
        std::uniform_int_distribution<int> dist(0, E - 1);
        std::vector<int32_t> ids((size_t) rows * topk);
        for (int32_t& v : ids) v = dist(rng);
        const ExpertGroupPlan p = build_expert_group_plan(ids.data(), rows, topk, E);
        std::vector<uint64_t> heat((size_t) E, 0);
        std::vector<uint8_t> cached((size_t) E, 0);
        for (int e = 0; e < E; ++e) {
            heat[(size_t) e] = (uint64_t) ((e * 37) % 23);
            cached[(size_t) e] = (e % 7 == 0) ? 1 : 0;
        }
        add_expert_group_heat(p, heat.data(), E);
        const std::vector<uint8_t> resident = select_resident_experts(p, cached.data(), heat.data(), E, 12);
        const ExpertGroupPlan q = reorder_expert_group_plan_for_cache(p, resident.data(), heat.data(), E);
        check(q.entries == p.entries && q.uses.size() == p.uses.size(), "reorder keeps the entry count");
        bool first_nonresident = false, order_ok = true, map_ok = true;
        std::vector<int> seen((size_t) rows * topk, 0);
        for (int i = 0; i < q.entries; ++i) {
            const ExpertUse& u = q.uses[(size_t) i];
            if (u.expert != ids[(size_t) u.row * topk + u.sel]) map_ok = false;
            seen[(size_t) u.row * topk + u.sel]++;
            if (!resident[(size_t) u.expert]) first_nonresident = true;
            else if (first_nonresident) order_ok = false;
        }
        check(map_ok, "reordered uses keep their original entry mapping");
        for (int i = 0; i < q.entries; ++i) check(seen[(size_t) i] == 1, "reorder keeps every (row, sel) once");
        check(order_ok, "resident experts come before non-resident experts");
        int sum = 0;
        for (size_t g = 0; g < q.group_expert.size(); ++g) {
            check(q.group_offset[g] == sum, "reordered group offsets stay contiguous");
            for (int j = 0; j < q.group_count[g]; ++j)
                check(q.uses[(size_t) (sum + j)].expert == q.group_expert[g], "reordered group stays contiguous");
            sum += q.group_count[g];
        }
        check(sum == q.entries, "reordered groups cover every entry");
        const ExpertGroupPlan q2 = reorder_expert_group_plan_for_cache(p, resident.data(), heat.data(), E);
        bool det = q2.group_expert == q.group_expert;
        for (int i = 0; i < q.entries && det; ++i)
            det = q2.uses[(size_t) i].expert == q.uses[(size_t) i].expert &&
                  q2.uses[(size_t) i].row == q.uses[(size_t) i].row &&
                  q2.uses[(size_t) i].sel == q.uses[(size_t) i].sel;
        check(det, "reorder is deterministic");

        const std::vector<ExpertGroupChunk> chunks = chunk_expert_group_plan(q, resident.data(), E, 97, 3);
        int cursor = 0;
        std::vector<int> covered((size_t) rows * topk, 0);
        for (const ExpertGroupChunk& ch : chunks) {
            check(ch.count > 0 && ch.count <= 97, "chunk entry count is bounded");
            check(ch.start == cursor, "chunks are contiguous");
            std::set<int32_t> bypass;
            for (int i = ch.start; i < ch.start + ch.count; ++i) {
                const ExpertUse& u = q.uses[(size_t) i];
                covered[(size_t) u.row * topk + u.sel]++;
                if (!resident[(size_t) u.expert]) bypass.insert(u.expert);
            }
            check((int) bypass.size() <= 3, "chunk bypass expert count is bounded");
            cursor += ch.count;
        }
        check(cursor == q.entries, "chunks cover every entry");
        for (int i = 0; i < q.entries; ++i) check(covered[(size_t) i] == 1, "chunks cover each (row, sel) once");
        // a single large group splits across chunks; a resident expert needs no bypass slot
        const int32_t single[] = {3, 3, 3, 3, 3, 3, 3, 3, 3};
        const ExpertGroupPlan sp = build_expert_group_plan(single, 9, 1, 8);
        std::vector<uint8_t> cold((size_t) 8, 0), hot((size_t) 8, 0);
        hot[3] = 1;
        const auto cold_chunks = chunk_expert_group_plan(sp, cold.data(), 8, 4, 1);
        check(cold_chunks.size() == 3 && cold_chunks[0].count == 4 && cold_chunks[1].count == 4 &&
                  cold_chunks[2].count == 1,
              "one non-resident group splits by max entries");
        const auto hot_chunks = chunk_expert_group_plan(sp, hot.data(), 8, 4, 1);
        check(hot_chunks.size() == 3 && hot_chunks[0].count == 4 && hot_chunks[2].count == 1,
              "one resident group splits by max entries");
    }
    if (failures != 0) return 1;
    std::printf("all expert group tests passed\n");
    return 0;
}
