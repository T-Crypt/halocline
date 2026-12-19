// tests/models/mistral5/expert_group_test.cpp - grouped MoE plan, fallback rule and combine order, host only.
#include "models/mistral5/expert_group.hpp"
#include "models/mistral5/prefetch_hint.hpp"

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
    // the read-ahead hint set one grouped block asks for with --prefetch-misses (host only): the plan's non-resident
    // blobs, once each, bounded.  The OS call itself is platform::advise_willneed, which model.cpp reaches with these.
    {
        const int rows = 64, topk = 10, E = 48;
        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> dist(0, E - 1);
        std::vector<int32_t> ids((size_t) rows * topk);
        for (int32_t& v : ids) v = dist(rng);
        const ExpertGroupPlan p = build_expert_group_plan(ids.data(), rows, topk, E);
        check(p.group_expert.size() > (size_t) 5, "the random block uses enough experts to reach a bound");
        std::vector<uint8_t> resident((size_t) E, 0);
        for (int e = 0; e < E; e += 4) resident[(size_t) e] = 1;   // a fixed mix of cache-held and streamed
        std::vector<uint8_t> seen((size_t) E, 0);
        std::vector<int32_t> hints;
        std::vector<int32_t> want;
        for (const int32_t e : p.group_expert)
            if (!resident[(size_t) e]) want.push_back(e);
        check(!want.empty() && want.size() < (size_t) kPrefetchHintBlobs, "this fixture stays inside the bound");

        plan_grouped_prefetch(hints, p, resident.data(), seen.data(), E, kPrefetchHintBlobs);
        check(hints == want, "hints are the block's non-resident required experts, in the plan's group order");
        std::vector<int32_t> again;
        plan_grouped_prefetch(again, p, resident.data(), seen.data(), E, kPrefetchHintBlobs);
        check(hints == again, "the hint set is deterministic");
        int dup = 0;
        for (size_t i = 0; i < hints.size(); ++i)
            for (size_t j = i + 1; j < hints.size(); ++j)
                if (hints[i] == hints[j]) ++dup;
        check(dup == 0, "no blob is named twice in one block, however many rows pick it");

        // the bound keeps the leading blobs of that same order; 0 asks for nothing
        std::vector<int32_t> capped;
        for (const int32_t e : want) {
            if ((int) capped.size() == 5) break;
            capped.push_back(e);
        }
        plan_grouped_prefetch(hints, p, resident.data(), seen.data(), E, 5);
        check(hints == capped, "a bound keeps the first blobs of the same order");
        check((int) hints.size() <= 5, "the hint count never passes its bound");
        plan_grouped_prefetch(hints, p, resident.data(), seen.data(), E, 0);
        check(hints.empty(), "a bound of 0 names nothing");

        // one blob every row picks is named once; the cache holding it names it never
        std::vector<int32_t> solo((size_t) rows * topk, 7);
        const ExpertGroupPlan sp = build_expert_group_plan(solo.data(), rows, topk, E);
        std::vector<uint8_t> streamed((size_t) E, 0), held((size_t) E, 0);
        held[7] = 1;
        plan_grouped_prefetch(hints, sp, streamed.data(), seen.data(), E, kPrefetchHintBlobs);
        check(hints.size() == 1 && hints[0] == 7, "one blob all 640 selections use is named once");
        plan_grouped_prefetch(hints, sp, held.data(), seen.data(), E, kPrefetchHintBlobs);
        check(hints.empty(), "a blob the expert cache holds is never named");

        // the scratch is the helper's: marks the caller left there never hide a blob
        std::fill(seen.begin(), seen.end(), (uint8_t) 1);
        plan_grouped_prefetch(hints, p, resident.data(), seen.data(), E, kPrefetchHintBlobs);
        check(hints == want, "the helper clears its scratch, so a caller's old marks hide nothing");

        // nothing the block computes with moves: the plan and the resident table come back as they went in
        const ExpertGroupPlan before = p;
        const std::vector<uint8_t> resident_before = resident;
        plan_grouped_prefetch(hints, p, resident.data(), seen.data(), E, kPrefetchHintBlobs);
        bool untouched = p.entries == before.entries && p.uses.size() == before.uses.size() &&
                         p.group_expert == before.group_expert && p.group_offset == before.group_offset &&
                         p.group_count == before.group_count && resident == resident_before;
        for (size_t i = 0; i < p.uses.size() && untouched; ++i)
            untouched = p.uses[i].expert == before.uses[i].expert && p.uses[i].row == before.uses[i].row &&
                        p.uses[i].sel == before.uses[i].sel;
        check(untouched, "the plan and the resident table are left exactly as they were");

        // a bad geometry or an id outside the vocabulary is a named refusal, never a read past the expert array
        bool threw = false;
        try { plan_grouped_prefetch(hints, p, resident.data(), seen.data(), 0, kPrefetchHintBlobs); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a bad expert count is refused");
        threw = false;
        try { plan_grouped_prefetch(hints, p, nullptr, seen.data(), E, kPrefetchHintBlobs); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a missing resident table is refused");
        threw = false;
        try { plan_grouped_prefetch(hints, p, resident.data(), nullptr, E, kPrefetchHintBlobs); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a missing scratch table is refused");
        threw = false;
        try { plan_grouped_prefetch(hints, p, resident.data(), seen.data(), E, -1); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a negative bound is refused");
        ExpertGroupPlan bad = p;
        bad.group_expert[0] = E;
        threw = false;
        try { plan_grouped_prefetch(hints, bad, resident.data(), seen.data(), E, kPrefetchHintBlobs); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "an expert id outside the range is refused");
    }
    if (failures != 0) return 1;
    std::printf("all expert group tests passed\n");
    return 0;
}
