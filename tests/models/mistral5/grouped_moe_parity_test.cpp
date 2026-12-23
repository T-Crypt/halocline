// tests/models/mistral5/grouped_moe_parity_test.cpp - host parity for the grouped routed-MoE path on verify windows:
// the pure plan helpers, the cache bookkeeping mirror's invariants, the cache-policy arms and the window arms.
// branches/halo-mistral/VERIFY-DISPATCH.md is the design.  The grouped kernels against mxfp4_expert_ffn are
// tests/models/mistral5/grouped_moe_parity_gpu_test.cpp.  This program needs no GPU.
//
// The mirror is a fixture copy of the engine's cache bookkeeping, not the production loop: see
// src/models/mistral5/expert_cache_mirror.hpp.  A fixture blob is a few bytes of expert identity, so a pointer to
// the wrong blob or to the wrong base reads different bytes and the combined rows change.  That makes the pointer
// table, the chunk split and the combine order observable.  It says nothing about the MXFP4 arithmetic, which the
// GPU arms check.
#include "models/mistral5/expert_cache_mirror.hpp"
#include "models/mistral5/expert_group.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using halo::models::mistral5::ExpertCacheMirror;
using halo::models::mistral5::ExpertGroupChunk;
using halo::models::mistral5::ExpertGroupPlan;
using halo::models::mistral5::ExpertUse;
using halo::models::mistral5::MirrorAdmission;
using halo::models::mistral5::MirrorChunkTable;
using halo::models::mistral5::MirrorCounts;
using halo::models::mistral5::add_expert_group_heat;
using halo::models::mistral5::build_expert_group_plan;
using halo::models::mistral5::chunk_expert_group_plan;
using halo::models::mistral5::combine_expert_partials_ref;
using halo::models::mistral5::kGroupEntries;
using halo::models::mistral5::kGroupScratchBlobs;
using halo::models::mistral5::mirror_chunk_table;
using halo::models::mistral5::mirror_provenance_violation;
using halo::models::mistral5::reorder_expert_group_plan_for_cache;
using halo::models::mistral5::select_resident_experts;
using halo::models::mistral5::use_grouped_moe;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
void check(bool ok, const std::string& what) { check(ok, what.c_str()); }

// same_bits compares the IEEE bits, as tests/models/mistral5/prefill_parity_test.cpp:29-34 does.
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
bool same_rows(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!same_bits(a[i], b[i])) return false;
    return true;
}

// kExperts, kTopK and kMaxWindow are model.cpp:76, 77 and 70.  The chunk limits come from the mirror header
// (model.cpp:68-69).  kSlots is a layer with room for some, but not all, of one verify window's experts.
constexpr int kExperts = 512, kTopk = 10, kMaxWindow = 4, kSlots = 16;
constexpr int kPayloadBytes = 32, kLatent = 8, kGapBytes = 16;
constexpr uint8_t kPoison = 0xa5;

std::vector<uint8_t> expert_bytes(int expert) {
    std::vector<uint8_t> b(kPayloadBytes);
    for (int i = 0; i < kPayloadBytes; ++i) b[(size_t) i] = (uint8_t) ((expert * 37 + i * 11 + 3) & 0xff);
    return b;
}

// The fixture's expert kernel: the unweighted contribution of one (blob bytes, row) pair.  Both paths compute it
// from the same bytes, so only the route to those bytes differs.
void expert_partial(const uint8_t* bytes, int row, float* out) {
    for (int c = 0; c < kLatent; ++c)
        out[c] = (float) bytes[(size_t) ((row * 5 + c * 3) % kPayloadBytes)] / 255.f + (float) row;
}

// T * topk distinct expert ids from base.  T = 1 gives one row, the per-row path's shape.
std::vector<int32_t> window_ids(int base, int T) {
    std::vector<int32_t> ids((size_t) T * kTopk);
    for (int i = 0; i < (int) ids.size(); ++i) ids[(size_t) i] = (int32_t) (base + i);
    return ids;
}

// n selections that cycle over `distinct` ids from base: the shape of a block whose rows repeat a small expert set.
std::vector<int32_t> cycled_ids(int base, int distinct, int n) {
    std::vector<int32_t> ids((size_t) n);
    for (int i = 0; i < n; ++i) ids[(size_t) i] = (int32_t) (base + i % distinct);
    return ids;
}

std::vector<float> window_weights(int T, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.05f, 1.0f);
    std::vector<float> w((size_t) T * kTopk);
    for (float& v : w) v = dist(rng);
    return w;
}

// The resident and scratch blobs of one layer, in separate allocations with a poison gap after every blob (I5).
class HostRegions {
  public:
    HostRegions(int slots, int scratch) : resident_(arena(slots)), scratch_(arena(scratch)) {}

    uint64_t resident_blob(int32_t slot) const { return (uint64_t) blob_at(resident_, (size_t) slot); }
    uint64_t scratch_blob(size_t index) const { return (uint64_t) blob_at(scratch_, index); }
    bool in_resident_region(uint64_t p) const { return inside(resident_, p); }
    bool in_scratch_region(uint64_t p) const { return inside(scratch_, p); }

    void write_resident(int32_t slot, const std::vector<uint8_t>& bytes) { copy_at(resident_, (size_t) slot, bytes); }
    void write_scratch(size_t index, const std::vector<uint8_t>& bytes) { copy_at(scratch_, index, bytes); }

    // I5: every byte outside a blob area still holds the poison pattern.
    bool guards_intact() const { return arena_ok(resident_) && arena_ok(scratch_); }

  private:
    std::vector<uint8_t> resident_, scratch_;

    static size_t offset(size_t index) { return (size_t) kGapBytes * (index + 1) + (size_t) kPayloadBytes * index; }
    static std::vector<uint8_t> arena(int n) { return std::vector<uint8_t>(offset((size_t) n), kPoison); }
    static const uint8_t* blob_at(const std::vector<uint8_t>& a, size_t index) { return a.data() + offset(index); }
    static uint8_t* blob_at(std::vector<uint8_t>& a, size_t index) { return a.data() + offset(index); }
    static bool inside(const std::vector<uint8_t>& a, uint64_t p) {
        const uint64_t begin = (uint64_t) a.data();
        return p >= begin && p < begin + a.size();
    }
    static void copy_at(std::vector<uint8_t>& a, size_t index, const std::vector<uint8_t>& bytes) {
        std::memcpy(blob_at(a, index), bytes.data(), (size_t) kPayloadBytes);
    }
    static bool arena_ok(const std::vector<uint8_t>& a) {
        size_t blobs = 0;
        while (offset(blobs) + (size_t) kPayloadBytes <= a.size()) ++blobs;
        size_t next = 0;
        for (size_t i = 0; i < blobs; ++i) {
            const size_t begin = offset(i);
            for (size_t j = next; j < begin; ++j)
                if (a[j] != kPoison) return false;
            next = begin + (size_t) kPayloadBytes;
        }
        for (size_t j = next; j < a.size(); ++j)
            if (a[j] != kPoison) return false;
        return true;
    }
};

// Stage one chunk's streamed blobs, then read every entry's bytes through that chunk's table into the partial array.
// This is the chunk loop's order (model.cpp:1651-1682): a chunk's blobs are copied, its entries are computed, and
// only then does the next chunk reuse the scratch area.  Returns the entries whose bytes were not their own expert's.
int stage_chunk(const ExpertGroupPlan& ordered, int start, int count, const MirrorChunkTable& table,
                HostRegions& regions, std::vector<float>& partials) {
    for (size_t i = 0; i < table.scratch_expert.size(); ++i)
        regions.write_scratch(i, expert_bytes(table.scratch_expert[i]));
    int wrong = 0;
    std::vector<float> part(kLatent);
    for (int i = 0; i < count; ++i) {
        const ExpertUse& u = ordered.uses[(size_t) (start + i)];
        const std::vector<uint8_t> own = expert_bytes(u.expert);
        const uint8_t* read = reinterpret_cast<const uint8_t*>(table.blob_ptrs[(size_t) i]);
        if (std::memcmp(read, own.data(), (size_t) kPayloadBytes) != 0) ++wrong;
        expert_partial(read, u.row, part.data());
        const size_t entry = (size_t) u.row * kTopk + (size_t) u.sel;
        for (int k = 0; k < kLatent; ++k) partials[entry * (size_t) kLatent + (size_t) k] = part[k];
    }
    return wrong;
}

std::vector<float> combine_partials(const std::vector<float>& partials, const std::vector<float>& weights, int T) {
    std::vector<float> out((size_t) T * kLatent);
    combine_expert_partials_ref(weights.data(), partials.data(), T, kTopk, kLatent, out.data());
    return out;
}

// One grouped block: the mirror's placement, the per-chunk pointer tables, and the combined rows.
struct BlockRun {
    std::vector<float> out, partials;
    ExpertGroupPlan plan, ordered;
    std::vector<uint8_t> resident;
    std::vector<MirrorChunkTable> tables;
    std::vector<int> starts, counts, bypass, scratch_used;
    MirrorCounts mirror_counts;
    int bad_bytes = 0;  // entries that did not read their own expert's blob
    std::vector<int32_t> placement;  // the cache slot of each input id, or -1 when that expert streamed
};

// Replay the chunk loop with the given tables, staging every chunk before computing it.  The controls pass tables
// with one pointer changed and keep the rest of the block identical.
struct Replay {
    std::vector<float> out;
    int wrong_entries = 0;
};

Replay replay_chunks(const BlockRun& run, const std::vector<MirrorChunkTable>& tables, const std::vector<float>& weights,
                     int T, HostRegions& regions) {
    Replay r;
    r.out.assign((size_t) T * kLatent, 0.f);
    std::vector<float> partials((size_t) T * kTopk * kLatent, 0.f);
    for (size_t c = 0; c < run.starts.size(); ++c) {
        r.wrong_entries += stage_chunk(run.ordered, run.starts[c], run.counts[c], tables[c], regions, partials);
    }
    r.out = combine_partials(partials, weights, T);
    return r;
}

// The per-row reference with no cache: each selection reads its own expert's bytes, then the same combine.
std::vector<float> reference_rows(const std::vector<int32_t>& ids, const std::vector<float>& weights, int T) {
    std::vector<float> partials((size_t) T * kTopk * kLatent, 0.f), part(kLatent);
    for (size_t e = 0; e < ids.size(); ++e) {
        const std::vector<uint8_t> bytes = expert_bytes(ids[e]);
        expert_partial(bytes.data(), (int) (e / (size_t) kTopk), part.data());
        for (int k = 0; k < kLatent; ++k) partials[e * (size_t) kLatent + (size_t) k] = part[k];
    }
    return combine_partials(partials, weights, T);
}

BlockRun run_grouped_block(ExpertCacheMirror& mirror, HostRegions& regions, const std::vector<int32_t>& ids, int T,
                           const std::vector<float>& weights) {
    BlockRun r;
    r.plan = build_expert_group_plan(ids.data(), T, kTopk, mirror.experts());
    std::vector<MirrorAdmission> admissions;
    r.mirror_counts = mirror.grouped_block(r.plan, r.resident, admissions);
    for (const MirrorAdmission& a : admissions) regions.write_resident(a.slot, expert_bytes(a.expert));
    r.ordered = r.plan;
    const auto schedule = mirror.schedule(r.ordered, r.resident, admissions);
    r.partials.assign((size_t) T * kTopk * kLatent, 0.f);
    for (const ExpertGroupChunk& ch : schedule.chunks) {
        MirrorChunkTable t = mirror_chunk_table(mirror, r.ordered, r.resident.data(), ch.start, ch.count, regions);
        int distinct = 0;
        std::vector<uint8_t> seen((size_t) mirror.experts(), 0);
        for (int i = ch.start; i < ch.start + ch.count; ++i) {
            const int32_t e = r.ordered.uses[(size_t) i].expert;
            if (r.resident[(size_t) e] || seen[(size_t) e]) continue;
            seen[(size_t) e] = 1;
            ++distinct;
        }
        r.bypass.push_back(distinct);
        r.scratch_used.push_back((int) t.scratch_expert.size());
        r.starts.push_back(ch.start);
        r.counts.push_back(ch.count);
        r.bad_bytes += stage_chunk(r.ordered, ch.start, ch.count, t, regions, r.partials);
        r.tables.push_back(std::move(t));
    }
    r.out = combine_partials(r.partials, weights, T);
    r.placement.assign(ids.size(), -1);
    for (size_t i = 0; i < ids.size(); ++i) r.placement[i] = mirror.slot_of(ids[i]);
    return r;
}

void check_invariants(const ExpertCacheMirror& mirror, const HostRegions& regions, const BlockRun& run,
                      const std::string& arm) {
    check(mirror.occupied_slots() <= mirror.slots(), arm + ": occupied slots stay inside slots_per_layer");
    check(mirror.occupied_slots() == mirror.cached_experts(), arm + ": I1 both arrays count the same cached experts");
    check(mirror.bijection_ok(), arm + ": I1 each expert names one slot and each slot one expert");
    check(run.mirror_counts.ok, arm + ": the grouped admit scan found a free slot");
    check((int) run.placement.size() == run.plan.entries, arm + ": the plan holds every window selection");
    check(run.bad_bytes == 0, arm + ": I4 every entry read its own expert's blob (" + std::to_string(run.bad_bytes) +
                                   " entries did not)");
    for (size_t c = 0; c < run.tables.size(); ++c) {
        const int bad = mirror_provenance_violation(mirror, run.ordered, run.resident.data(), run.starts[c],
                                                    run.counts[c], run.tables[c], regions);
        check(bad == -1, arm + ": I2 chunk " + std::to_string(c) + " reports pointer " + std::to_string(bad));
        check(run.counts[c] <= kGroupEntries,
              arm + ": chunk " + std::to_string(c) + " holds " + std::to_string(run.counts[c]) + " entries");
        check(run.bypass[c] <= kGroupScratchBlobs,
              arm + ": chunk " + std::to_string(c) + " streams " + std::to_string(run.bypass[c]) + " experts");
        check(run.bypass[c] == run.scratch_used[c], arm + ": one scratch blob per streamed expert");
        int outside = 0;
        for (uint64_t p : run.tables[c].blob_ptrs)
            if (regions.in_resident_region(p) == regions.in_scratch_region(p)) ++outside;
        check(outside == 0, arm + ": I5 chunk " + std::to_string(c) + " names one region per pointer");
    }
    check(regions.guards_intact(), arm + ": I5 no byte in a guard gap changed");
}

bool placement_differs(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return true;
    return false;
}

}  // namespace

int main() {
    // ---- 1. the pure host helpers on a verify window -------------------------------------------------------
    for (int T = 2; T <= kMaxWindow; ++T) {
        // ids repeat, so one expert's uses land on several rows
        std::vector<int32_t> ids((size_t) T * kTopk);
        for (int r = 0; r < T; ++r)
            for (int s = 0; s < kTopk; ++s) ids[(size_t) r * kTopk + s] = (int32_t) ((r * 3 + s * 7) % 11);
        const ExpertGroupPlan p = build_expert_group_plan(ids.data(), T, kTopk, kExperts);
        check(p.entries == T * kTopk, "the window plan holds every selection");
        bool sorted = true, mapped = true, contiguous = true;
        std::vector<int> seen((size_t) T * kTopk, 0);
        for (int i = 0; i < p.entries; ++i) {
            const ExpertUse& u = p.uses[(size_t) i];
            seen[(size_t) u.row * kTopk + u.sel]++;
            if (u.expert != ids[(size_t) u.row * kTopk + u.sel]) mapped = false;
            if (i > 0) {
                const ExpertUse& prev = p.uses[(size_t) (i - 1)];
                if (u.expert < prev.expert) sorted = false;
                if (u.expert == prev.expert && (u.row < prev.row || (u.row == prev.row && u.sel <= prev.sel)))
                    sorted = false;
            }
        }
        for (int v : seen)
            if (v != 1) mapped = false;
        int sum = 0;
        for (size_t g = 0; g < p.group_expert.size(); ++g) {
            if (p.group_offset[g] != sum) contiguous = false;
            for (int j = 0; j < p.group_count[g]; ++j)
                if (p.uses[(size_t) (sum + j)].expert != p.group_expert[g]) contiguous = false;
            sum += p.group_count[g];
        }
        check(sorted, "the window plan is sorted by expert, then row, then selection");
        check(mapped, "each window (row, selection) appears once with its own expert");
        check(contiguous && sum == p.entries, "the window groups stay contiguous and cover every entry");
        check(use_grouped_moe(kSlots, T), "a window of 2..4 rows takes the grouped path");

        std::vector<uint8_t> all_resident(kExperts, 0);
        for (int32_t e : p.group_expert) all_resident[(size_t) e] = 1;  // a layer with room for the whole window
        const auto chunks =
            chunk_expert_group_plan(p, all_resident.data(), kExperts, kGroupEntries, kGroupScratchBlobs);
        check(chunks.size() == 1 && chunks[0].start == 0 && chunks[0].count == p.entries,
              "one window fits in a single chunk at the production limits");
    }
    check(!use_grouped_moe(kSlots, 1), "a one-row decode keeps the per-row path");
    check(!use_grouped_moe(0, kMaxWindow), "with no cache the window falls back to the per-row path");

    // heat, the resident choice and the cache order, on a small layer where each rule is visible on its own
    {
        const int rows = 2, topk = 3, E = 12, slots = 2;
        const int32_t ids[] = {9, 8, 10, 9, 10, 8};
        const ExpertGroupPlan p = build_expert_group_plan(ids, rows, topk, E);
        std::vector<uint64_t> heat((size_t) E, 0);
        add_expert_group_heat(p, heat.data(), E);
        check(heat[8] == 2 && heat[9] == 2 && heat[10] == 2, "heat adds each group's selection count");
        std::vector<uint8_t> cached((size_t) E, 0);
        cached[10] = 1;
        const std::vector<uint8_t> resident = select_resident_experts(p, cached.data(), heat.data(), E, slots);
        check(resident[10] && resident[8] && !resident[9], "equal heat keeps the cached expert, then the lower id");
        const std::vector<uint8_t> one = select_resident_experts(p, cached.data(), heat.data(), E, 1);
        check(one[10] && !one[8] && !one[9], "one slot keeps the cached expert");
        std::vector<uint64_t> hotter((size_t) E, 0);
        hotter[8] = 100;
        hotter[9] = 90;
        const std::vector<uint8_t> frozen = select_resident_experts_frozen(p, cached.data(), hotter.data(), E, slots);
        check(frozen[10] && frozen[8] && !frozen[9], "frozen placement fills free slots without evicting a resident");
        const std::vector<uint8_t> frozen_one =
            select_resident_experts_frozen(p, cached.data(), hotter.data(), E, 1);
        check(frozen_one[10] && !frozen_one[8] && !frozen_one[9], "frozen placement keeps a full cache unchanged");
        const ExpertGroupPlan q = reorder_expert_group_plan_for_cache(p, resident.data(), heat.data(), E);
        check(q.group_expert == std::vector<int32_t>({8, 10, 9}), "reorder puts residents first, then heat, then id");
        bool mapped = true, streamed_last = false;
        std::vector<int> seen((size_t) rows * topk, 0);
        for (int i = 0; i < q.entries; ++i) {
            const ExpertUse& u = q.uses[(size_t) i];
            if (u.expert != ids[(size_t) u.row * topk + u.sel]) mapped = false;
            seen[(size_t) u.row * topk + u.sel]++;
            if (u.expert == 9) streamed_last = true;
            else if (u.expert == 9 && !streamed_last) streamed_last = false;
        }
        for (int v : seen)
            if (v != 1) mapped = false;
        check(mapped, "the reordered window entries keep their (row, selection) mapping, each once");
        check(streamed_last, "a streamed expert comes after every resident expert");
    }

    // the combine order the grouped path must reproduce: selection order, fused multiply-add
    {
        const int rows = 3;
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> dist(-2.f, 2.f);
        std::vector<float> w((size_t) rows * kTopk), part((size_t) rows * kTopk * kLatent), out((size_t) rows * kLatent);
        for (float& v : w) v = dist(rng);
        for (float& v : part) v = dist(rng);
        combine_expert_partials_ref(w.data(), part.data(), rows, kTopk, kLatent, out.data());
        bool order_ok = true;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < kLatent; ++c) {
                float t = 0.f;
                for (int s = 0; s < kTopk; ++s)
                    t = std::fma(w[(size_t) r * kTopk + s], part[((size_t) r * kTopk + s) * kLatent + c], t);
                order_ok = order_ok && same_bits(t, out[(size_t) r * kLatent + c]);
            }
        check(order_ok, "combine adds the top-k partials in selection order with fused multiply-add");
        std::vector<float> swapped = part;
        for (int c = 0; c < kLatent; ++c) std::swap(swapped[(size_t) c], swapped[(size_t) kLatent + c]);  // row 0, sel 0 and 1
        std::vector<float> out2(out.size());
        combine_expert_partials_ref(w.data(), swapped.data(), rows, kTopk, kLatent, out2.data());
        bool differs = false;
        for (size_t i = 0; i < out.size(); ++i)
            if (!same_bits(out[i], out2[i])) differs = true;
        check(differs, "a permuted selection order gives different bits");
    }

    // the chunker at the production pair (2048 entries, 32 scratch blobs).  256 rows is not a verify window: it is
    // the block a full prefill has. This tests the entry bound, not kernel parity at 256 rows.
    // prefill_parity_test compares grouped MXFP4 at four rows.
    {
        const int rows = 256;
        std::mt19937 rng(2024);
        std::uniform_int_distribution<int> dist(0, kExperts - 1);
        std::vector<int32_t> ids((size_t) rows * kTopk);
        for (int32_t& v : ids) v = (int32_t) dist(rng);
        const ExpertGroupPlan p = build_expert_group_plan(ids.data(), rows, kTopk, kExperts);
        std::vector<uint64_t> heat((size_t) kExperts, 0);
        std::vector<uint8_t> none((size_t) kExperts, 0);
        const std::vector<uint8_t> all = select_resident_experts(p, none.data(), heat.data(), kExperts, kExperts);
        const ExpertGroupPlan q = reorder_expert_group_plan_for_cache(p, all.data(), heat.data(), kExperts);
        const auto resident_chunks =
            chunk_expert_group_plan(q, all.data(), kExperts, kGroupEntries, kGroupScratchBlobs);
        check(resident_chunks.size() == 2 && resident_chunks[0].count == kGroupEntries &&
                  resident_chunks[1].count == rows * kTopk - kGroupEntries,
              "the 2048-entry bound splits a 2560-entry block into 2048 and 512");
        int cursor = 0, over = 0;
        std::vector<int> covered((size_t) rows * kTopk, 0);
        for (const ExpertGroupChunk& ch : resident_chunks) {
            if (ch.start != cursor || ch.count <= 0 || ch.count > kGroupEntries) ++over;
            for (int i = ch.start; i < ch.start + ch.count; ++i)
                covered[(size_t) q.uses[(size_t) i].row * kTopk + q.uses[(size_t) i].sel]++;
            cursor += ch.count;
        }
        check(over == 0 && cursor == p.entries, "the chunks are contiguous and never pass the entry bound");
        bool once = true;
        for (int v : covered)
            if (v != 1) once = false;
        check(once, "the chunks cover every entry once");
        // with nothing resident, the 32-blob limit splits the same block long before 2048 entries
        const auto bypass_chunks = chunk_expert_group_plan(q, none.data(), kExperts, kGroupEntries, kGroupScratchBlobs);
        int max_bypass = 0, widest = 0;
        for (const ExpertGroupChunk& ch : bypass_chunks) {
            std::vector<int32_t> seen((size_t) kExperts, -1);
            int distinct = 0;
            for (int i = ch.start; i < ch.start + ch.count; ++i) {
                const int32_t e = q.uses[(size_t) i].expert;
                if (seen[(size_t) e] >= 0) continue;
                seen[(size_t) e] = 1;
                ++distinct;
            }
            max_bypass = max_bypass > distinct ? max_bypass : distinct;
            widest = widest > ch.count ? widest : ch.count;
        }
        check(max_bypass == kGroupScratchBlobs,
              "a fully streamed block splits at exactly " + std::to_string(kGroupScratchBlobs) + " experts");
        check(widest < kGroupEntries,
              "the blob limit, not the entry bound, splits a fully streamed block (widest chunk " +
                  std::to_string(widest) + ")");
    }

    // ---- 2. the cache-policy arms (design section 3) and the window arms W1 to W4 ---------------------------
    // One bitwise answer across arms.  Only the cache history and the placement of the same blobs change.
    for (int T = 2; T <= kMaxWindow; ++T) {
        const std::string name = "T=" + std::to_string(T);
        const std::vector<float> w = window_weights(T, 777u + (uint32_t) T);
        const std::vector<int32_t> ids = window_ids(100, T);
        const std::vector<float> ref = reference_rows(ids, w, T);

        // A / W1 cold: an empty mirror, and the measured block at once.
        ExpertCacheMirror a(kExperts, kSlots);
        HostRegions ra(kSlots, kGroupScratchBlobs);
        const BlockRun cold = run_grouped_block(a, ra, ids, T, w);
        check_invariants(a, ra, cold, "arm A " + name);
        check(cold.mirror_counts.admitted == std::min(kSlots, T * kTopk), name + ": arm A admitted its own residents");
        check(same_rows(cold.out, ref), name + ": W1 the grouped block is bitwise the per-row answer");

        // B / W2 warm per-row: per-row blocks over the same ids first, so the layer the LRU rule filled is what the
        // grouped block finds, and its slot numbers differ from the cold block's.
        ExpertCacheMirror b(kExperts, kSlots);
        HostRegions rb(kSlots, kGroupScratchBlobs);
        std::vector<MirrorAdmission> warm;
        for (int row = 0; row < 2; ++row) {
            const std::vector<int32_t> one_row = window_ids(100 + row * kTopk, 1);
            b.per_row_block(one_row.data(), kTopk, warm);
            for (const MirrorAdmission& ad : warm) rb.write_resident(ad.slot, expert_bytes(ad.expert));
            check(b.bijection_ok(), "arm B " + name + ": I1 the per-row rule keeps the bijection");
        }
        const int cached_before = b.cached_experts();
        const BlockRun warm_row = run_grouped_block(b, rb, ids, T, w);
        check_invariants(b, rb, warm_row, "arm B " + name);
        check(cached_before == kSlots, name + ": W2 the per-row blocks filled the layer");
        check(warm_row.mirror_counts.reused == kSlots,
              name + ": W2 the block found all " + std::to_string(warm_row.mirror_counts.reused) +
                  " residents already placed by the per-row rule");
        check(same_rows(warm_row.out, ref), name + ": W2 per-row blocks first change no output bit");

        // C / W3 warm grouped: grouped blocks over other ids first, so heat has grown across blocks and holds the layer.
        ExpertCacheMirror c(kExperts, kSlots);
        HostRegions rc(kSlots, kGroupScratchBlobs);
        const std::vector<float> w4 = window_weights(kMaxWindow, 4242);
        const std::vector<int32_t> hot_ids = window_ids(200, kMaxWindow);
        const BlockRun pre1 = run_grouped_block(c, rc, hot_ids, kMaxWindow, w4);
        check(pre1.mirror_counts.admitted == kSlots && pre1.mirror_counts.reused == 0,
              "arm C " + name + ": the first grouped block admitted a full layer");
        const BlockRun pre2 = run_grouped_block(c, rc, hot_ids, kMaxWindow, w4);
        check(pre2.mirror_counts.admitted == 0 && pre2.mirror_counts.reused == kSlots,
              "arm C " + name + ": the second grouped block reused every resident expert");
        const BlockRun warm_grouped = run_grouped_block(c, rc, ids, T, w);
        check_invariants(c, rc, warm_grouped, "arm C " + name);
        check(warm_grouped.mirror_counts.admitted == 0 && warm_grouped.mirror_counts.evicted == 0,
              name + ": W3 the hotter residents held the layer while the block streamed");
        check(placement_differs(cold.placement, warm_grouped.placement),
              name + ": W3 every expert of the block streamed instead of sitting in a slot");
        check(same_rows(warm_grouped.out, ref), name + ": W3 grouped blocks first change no output bit");

        // D / W4 churn: two tiers at different selection rates, so the resident set crosses over and slots move.
        // The resident selector prefers an already-cached expert at equal heat, so sets of equal rate never evict:
        // the run changes rates to force two crossings.
        ExpertCacheMirror d(kExperts, 12);
        HostRegions rd(12, kGroupScratchBlobs);
        const std::vector<float> w2 = window_weights(2, 5150);
        const std::vector<int32_t> anchor = cycled_ids(200, 10, 2 * kTopk);  // 10 ids, two rows: +2 heat each
        const std::vector<int32_t> contender = cycled_ids(210, 10, kMaxWindow * kTopk);  // 10 ids, four rows: +4
        int churn_admitted = 0, churn_evicted = 0, evicting_blocks = 0;
        const int churn[] = {0, 1, 1, 0, 0, 0, 0};  // 0 = anchor (2 rows), 1 = contender (4 rows)
        for (int step : churn) {
            const bool cont = step == 1;
            const BlockRun r = run_grouped_block(d, rd, cont ? contender : anchor, cont ? kMaxWindow : 2,
                                                 cont ? w4 : w2);
            check_invariants(d, rd, r, "arm D " + name);
            churn_admitted += r.mirror_counts.admitted;
            churn_evicted += r.mirror_counts.evicted;
            if (r.mirror_counts.evicted > 0) ++evicting_blocks;
        }
        check(churn_admitted == 28 && churn_evicted == 16 && evicting_blocks == 2,
              name + ": W4 the churn run admitted " + std::to_string(churn_admitted) + " experts, evicted " +
                  std::to_string(churn_evicted) + ", over " + std::to_string(evicting_blocks) + " evicting blocks");
        const BlockRun churned = run_grouped_block(d, rd, ids, T, w);
        check_invariants(d, rd, churned, "arm D " + name + " measured");
        check(placement_differs(cold.placement, churned.placement),
              name + ": W4 the measured block really sits elsewhere");
        check(same_rows(churned.out, ref), name + ": W4 cache churn changes no output bit");
    }

    // ---- 3. W4b: 40 distinct experts on a 10-slot layer, and the arms that follow from it --------------------
    // slots_per_layer = kTopK = 10 is reachable: the loader keeps a cache only when slots per layer reach kTopK
    // (model.cpp:1088-1092).
    {
        const int T = 4, slots = 10;
        const std::vector<float> w = window_weights(T, 9091);
        const std::vector<int32_t> ids = window_ids(100, T);
        const std::vector<float> ref = reference_rows(ids, w, T);

        // Cold mirror: select_resident_experts keeps the 10 hottest of the 40 used experts, so 30 stream and one
        // chunk covers the block.  This is not the two-chunk case.
        ExpertCacheMirror cold_m(kExperts, slots);
        HostRegions rcold(slots, kGroupScratchBlobs);
        const BlockRun one_chunk = run_grouped_block(cold_m, rcold, ids, T, w);
        check_invariants(cold_m, rcold, one_chunk, "W4b cold");
        check(one_chunk.starts.size() == 1,
              "W4b cold: one chunk, not two (" + std::to_string(one_chunk.starts.size()) + ")");
        if (one_chunk.starts.size() != 1) return 1;
        check(one_chunk.counts[0] == 40 && one_chunk.bypass[0] == 30 && one_chunk.scratch_used[0] == 30,
              "W4b cold: 40 entries stream " + std::to_string(one_chunk.bypass[0]) + " experts with " +
                  std::to_string(one_chunk.scratch_used[0]) + " blobs");
        int cold_resident = 0;
        for (uint8_t r : one_chunk.resident)
            if (r) ++cold_resident;
        check(cold_resident == 10, "W4b cold: 10 of the 40 used experts became resident");
        check(same_rows(one_chunk.out, ref), "W4b cold: the single chunk is bitwise the per-row answer");

        // An all-zero resident mask on the same ordered plan: the chunker's own bound, not a production arm.  The
        // resident selector never hands the chunker a mask with no resident expert while the layer has slots.
        std::vector<uint8_t> none(kExperts, 0);
        const auto probe =
            chunk_expert_group_plan(one_chunk.ordered, none.data(), kExperts, kGroupEntries, kGroupScratchBlobs);
        check(probe.size() == 2 && probe[0].count == 32 && probe[1].count == 8,
              "W4b probe: 40 streamed experts split 32 and 8 at the blob limit");

        // The two-chunk premise done right: 10 cached experts with more heat than the block's 40 new ones, and the
        // block does not select them.  They stay resident, all 40 stream, and the chunker splits 32 and 8.
        ExpertCacheMirror hot(kExperts, slots);
        HostRegions rhot(slots, kGroupScratchBlobs);
        const std::vector<int32_t> tier = cycled_ids(0, 10, T * kTopk);
        const BlockRun warm1 = run_grouped_block(hot, rhot, tier, T, w);
        const BlockRun warm2 = run_grouped_block(hot, rhot, tier, T, w);
        check(warm1.mirror_counts.admitted == 10 && warm2.mirror_counts.admitted == 0,
              "W4b warm-up: two blocks over ten ids fill the layer and then reuse it");
        const BlockRun two = run_grouped_block(hot, rhot, ids, T, w);
        check_invariants(hot, rhot, two, "W4b two-chunk");
        if (two.starts.size() != 2) {
            check(false, "W4b: expected two chunks, got " + std::to_string(two.starts.size()));
            return 1;
        }
        const int second_count = two.counts[1];
        check(two.counts[0] == 32 && second_count == 8, "W4b: two chunks of 32 and 8 entries");
        check(two.bypass[0] == 32 && two.bypass[1] == 8, "W4b: bypass experts 32 and 8");
        check(two.scratch_used[0] == 32 && two.scratch_used[1] == 8,
              "W4b: 32 and 8 scratch blobs bound, so the copy guard at model.cpp:1663 never refuses");
        if (failures != 0) return 1;
        int hot_resident = 0;
        bool cached_only = true;
        for (int e = 0; e < kExperts; ++e) {
            if (!two.resident[(size_t) e]) continue;
            ++hot_resident;
            if (e >= 40) cached_only = false;
        }
        check(hot_resident == 10 && cached_only,
              "W4b: the 10 hotter cached experts held every slot (" + std::to_string(hot_resident) + " resident)");
        check(same_rows(two.out, ref), "W4b: the two-chunk block is bitwise the per-row answer");

        // W5: the scratch index resets between chunks, so chunk 2 binds index 0 to a different expert and its blob
        // copy replaces what chunk 1 left there.
        check(two.tables[0].scratch_expert[0] != two.tables[1].scratch_expert[0],
              "W5: chunk 2 binds scratch index 0 to expert " + std::to_string(two.tables[1].scratch_expert[0]) +
                  ", chunk 1 bound it to " + std::to_string(two.tables[0].scratch_expert[0]));
        std::vector<MirrorChunkTable> stale = two.tables;
        stale[1].scratch_expert = stale[0].scratch_expert;  // what a skipped blob copy for chunk 2 leaves in scratch
        const Replay stale_run = replay_chunks(two, stale, w, T, rhot);
        check(stale_run.wrong_entries == second_count,
              "W5: stale scratch content is caught on all " + std::to_string(stale_run.wrong_entries) + " entries");
        check(!same_rows(stale_run.out, two.out), "W5: stale scratch content also changes the answer");
        check(same_rows(replay_chunks(two, two.tables, w, T, rhot).out, two.out),
              "W5: replaying the same tables is deterministic");

        // W6: the same bytes at a second base give the same bits; a valid pointer to another expert's blob does not.
        const int32_t probe_expert = two.ordered.uses[(size_t) (two.starts[1] + 1)].expert;
        const int32_t spare_slot = 0;  // holds one of the 10 cached tier experts, which this block never selects
        const uint64_t second_base = rhot.resident_blob(spare_slot);
        rhot.write_resident(spare_slot, expert_bytes(probe_expert));
        std::vector<MirrorChunkTable> moved = two.tables;
        moved[1].blob_ptrs[1] = second_base;
        const Replay moved_run = replay_chunks(two, moved, w, T, rhot);
        check(moved_run.wrong_entries == 0 && same_rows(moved_run.out, two.out),
              "W6: the same expert blob at a second base gives the same bits");
        std::vector<MirrorChunkTable> wrong = two.tables;
        wrong[1].blob_ptrs[1] = two.tables[1].blob_ptrs[0];  // another expert's blob, a valid scratch address
        const Replay wrong_run = replay_chunks(two, wrong, w, T, rhot);
        check(wrong_run.wrong_entries > 0 && !same_rows(wrong_run.out, two.out),
              "W6: a valid pointer to another expert's blob changes the answer, and the suite sees it");
        check(rhot.guards_intact(), "W6: no byte in a guard gap changed");
    }

    // ---- 4. the negative control for I2: two experts sharing one scratch blob --------------------------------
    {
        const int T = 4;
        const std::vector<float> w = window_weights(T, 313);
        const std::vector<int32_t> ids = window_ids(100, T);
        ExpertCacheMirror mirror(kExperts, kSlots);
        HostRegions regions(kSlots, kGroupScratchBlobs);
        const BlockRun run = run_grouped_block(mirror, regions, ids, T, w);
        check_invariants(mirror, regions, run, "I2 control");
        // two entries of one chunk that stream different experts
        int chunk = -1, first = -1, second = -1;
        for (size_t c = 0; c < run.tables.size() && second < 0; ++c) {
            for (int i = 0; i < run.counts[c] && second < 0; ++i) {
                const int32_t e = run.ordered.uses[(size_t) (run.starts[c] + i)].expert;
                if (run.resident[(size_t) e]) continue;
                if (first < 0) {
                    first = i;
                    continue;
                }
                if (e != run.ordered.uses[(size_t) (run.starts[c] + first)].expert) {
                    chunk = (int) c;
                    second = i;
                }
            }
        }
        check(chunk >= 0 && second >= 0, "I2 control: the block streams two different experts in one chunk");
        std::vector<MirrorChunkTable> aliased = run.tables;
        aliased[(size_t) chunk].blob_ptrs[(size_t) second] = run.tables[(size_t) chunk].blob_ptrs[(size_t) first];
        const int clean = mirror_provenance_violation(mirror, run.ordered, run.resident.data(),
                                                      run.starts[(size_t) chunk], run.counts[(size_t) chunk],
                                                      run.tables[(size_t) chunk], regions);
        const int caught = mirror_provenance_violation(mirror, run.ordered, run.resident.data(),
                                                       run.starts[(size_t) chunk], run.counts[(size_t) chunk],
                                                       aliased[(size_t) chunk], regions);
        check(clean == -1, "I2 control: a correct table reports no violation");
        check(caught == second, "I2 control: the aliased entry is reported at index " + std::to_string(caught));
        const Replay aliased_run = replay_chunks(run, aliased, w, T, regions);
        check(aliased_run.wrong_entries > 0 && !same_rows(aliased_run.out, run.out),
              "I2 control: the aliased blob also changes the answer");
    }

    if (failures != 0) return 1;
    std::printf("all grouped MoE parity tests passed\n");
    return 0;
}
