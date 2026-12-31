// tests/models/mistral5/grouped_moe_parity_gpu_test.cpp - grouped MoE verify-window parity on the card:
// mxfp4_expert_w1_group, mxfp4_expert_w2_group and mxfp4_expert_combine against the per-row mxfp4_expert_ffn, bitwise,
// on windows of 2, 3 and 4 rows, from cold and warm cache state, under churn, and across the production chunk split.
// The host side of the same design (the plan helpers, the cache bookkeeping invariants and the cache-policy arms) is
// tests/models/mistral5/grouped_moe_parity_test.cpp.  branches/halo-mistral/VERIFY-DISPATCH.md states the command and
// the free-card condition.  This program needs a card: it is registered as a halo_gpu_test.
//
// The cache placement comes from ExpertCacheMirror, a fixture copy of the engine's bookkeeping, not from the
// production loop in run_grouped_moe.  What this program puts on the card is the placement the mirror chose: each
// blob copy lands in the resident slot or the scratch index the mirror named, and the grouped kernels read them
// through the pointer table the mirror built.
#include "halo/models/mistral5/kernels.hpp"
#include "models/mistral5/expert_cache_mirror.hpp"
#include "models/mistral5/expert_group.hpp"

#include <cuda_runtime.h>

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
using halo::models::mistral5::MirrorAdmission;
using halo::models::mistral5::MirrorChunkTable;
using halo::models::mistral5::build_expert_group_plan;
using halo::models::mistral5::kGroupEntries;
using halo::models::mistral5::kGroupScratchBlobs;
using halo::models::mistral5::mirror_chunk_table;
using halo::models::mistral5::mirror_provenance_violation;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
void check(bool ok, const std::string& what) { check(ok, what.c_str()); }
void fold(cudaError_t& seen, cudaError_t e) {
    if (seen == cudaSuccess) seen = e;
}

bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

constexpr int kBlob = 3342336, kTopk = 10, kLatent = 768, kHidden = 4096, kExperts = 512, kMaxWindow = 4;
// Independent mirrors can reuse the same warm tier. Keep it disjoint from every measured window.
constexpr int kWarmBase = kMaxWindow * kTopk, kFixExperts = 2 * kWarmBase, kMaxSlots = 16;
constexpr int kGap = 4096;  // poisoned bytes after every blob of the resident and scratch arenas
constexpr uint8_t kPoison = 0xa5;

// The two blob regions of one layer, on the device, with a poison gap after every blob (design I5).  The last
// scratch index stays spare: the chunker never binds more than kGroupScratchBlobs blobs inside one chunk, so a
// test can place one more blob without colliding with a chunk.
class DeviceRegions {
  public:
    DeviceRegions(int slots, int scratch)
        : slots_(slots),
          scratch_(scratch),
          resident_bytes_(region_bytes(slots)),
          scratch_bytes_(region_bytes(scratch)),
          resident_(alloc(region_bytes(slots))),
          scratch_base_(alloc(region_bytes(scratch))) {}

    uint64_t resident_blob(int32_t slot) const { return (uint64_t) (resident_ + region_offset((size_t) slot)); }
    uint64_t scratch_blob(size_t index) const { return (uint64_t) (scratch_base_ + region_offset(index)); }
    bool in_resident_region(uint64_t p) const { return inside(resident_, resident_bytes_, p); }
    bool in_scratch_region(uint64_t p) const { return inside(scratch_base_, scratch_bytes_, p); }

    // One blob copy on the default stream, as the engine does on stream_ (model.cpp:1625-1626, 1667-1668).
    cudaError_t copy_in(uint64_t dst, const uint8_t* src) const {
        return cudaMemcpyAsync((void*) dst, src, (size_t) kBlob, cudaMemcpyDeviceToDevice, nullptr);
    }

    bool allocated() const { return resident_ != nullptr && scratch_base_ != nullptr; }

    bool guards_intact() const {
        std::vector<uint8_t> buf((size_t) kGap);
        return gaps_ok(resident_, slots_, buf) && gaps_ok(scratch_base_, scratch_, buf);
    }

  private:
    int slots_, scratch_;
    size_t resident_bytes_, scratch_bytes_;
    uint8_t* resident_ = nullptr;
    uint8_t* scratch_base_ = nullptr;

    static size_t region_offset(size_t index) { return (size_t) kGap * (index + 1) + (size_t) kBlob * index; }
    static size_t region_bytes(int n) { return (size_t) kGap * (n + 1) + (size_t) kBlob * (size_t) n; }
    static uint8_t* alloc(size_t bytes) {
        uint8_t* p = nullptr;
        if (cudaMalloc((void**) &p, bytes) != cudaSuccess) return nullptr;
        cudaMemset(p, kPoison, bytes);
        return p;
    }
    static bool inside(const uint8_t* base, size_t bytes, uint64_t p) {
        const uint64_t begin = (uint64_t) base;
        return base != nullptr && p >= begin && p < begin + bytes;
    }
    static bool gaps_ok(const uint8_t* arena, int n, std::vector<uint8_t>& buf) {
        if (arena == nullptr) return false;
        for (int i = 0; i <= n; ++i) {  // the gap before blob i, and the trailing gap after the last blob
            const size_t off = (size_t) kGap * (size_t) i + (size_t) kBlob * (size_t) i;
            if (cudaMemcpy(buf.data(), arena + off, (size_t) kGap, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (uint8_t b : buf)
                if (b != kPoison) return false;
        }
        return true;
    }
};

// The block's arithmetic inputs and the grouped kernels' working buffers, all on the device.
struct Fixture {
    DeviceRegions regions{kMaxSlots, kGroupScratchBlobs + 1};
    uint8_t* blobs = nullptr;  // one fixture blob per fixture expert
    float *x = nullptr, *w = nullptr, *h_group = nullptr, *partials = nullptr, *h_scratch = nullptr;
    float *out_ref = nullptr, *out_group = nullptr;
    uint64_t* row_ptrs = nullptr;
    int32_t *rows = nullptr, *entries = nullptr;
    uint64_t* blob_ptrs = nullptr;
};

bool alloc_fixture(Fixture& f) {
    bool ok = cudaMalloc((void**) &f.blobs, (size_t) kFixExperts * kBlob) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.x, (size_t) kMaxWindow * kLatent * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.w, (size_t) kMaxWindow * kTopk * 4) == cudaSuccess;
    // the engine's group_h_ sizing: kGroupEntries * kMoeHidden floats (model.cpp:1043)
    ok = ok && cudaMalloc((void**) &f.h_group, (size_t) kGroupEntries * kHidden * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.partials, (size_t) kMaxWindow * kTopk * kLatent * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.h_scratch, (size_t) kTopk * kHidden * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.out_ref, (size_t) kMaxWindow * kLatent * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.out_group, (size_t) kMaxWindow * kLatent * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.row_ptrs, (size_t) kTopk * 8) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.rows, (size_t) kMaxWindow * kTopk * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.entries, (size_t) kMaxWindow * kTopk * 4) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &f.blob_ptrs, (size_t) kMaxWindow * kTopk * 8) == cudaSuccess;
    return ok && f.regions.allocated();
}

// A block the mirror has placed: the ordered plan, the chunk split and one pointer table per chunk.  Resident blob
// copies go out here, before any kernel of the block, as the engine queues them (model.cpp:1613-1631).
struct PlannedBlock {
    bool ok = false;
    int admitted = 0, evicted = 0;
    ExpertGroupPlan ordered;
    std::vector<uint8_t> resident;
    std::vector<int> starts, counts, bypass, scratch_used;
    std::vector<MirrorChunkTable> tables;
};

PlannedBlock plan_block(Fixture& f, ExpertCacheMirror& mirror, const std::vector<int32_t>& ids, int T) {
    PlannedBlock p;
    const ExpertGroupPlan plan = build_expert_group_plan(ids.data(), T, kTopk, mirror.experts());
    std::vector<MirrorAdmission> admissions;
    const auto counts = mirror.grouped_block(plan, p.resident, admissions);
    p.ok = counts.ok;
    p.admitted = counts.admitted;
    p.evicted = counts.evicted;
    cudaError_t seen = cudaSuccess;
    for (const MirrorAdmission& a : admissions)
        fold(seen, f.regions.copy_in(f.regions.resident_blob(a.slot), f.blobs + (size_t) a.expert * kBlob));
    p.ordered = plan;
    const auto schedule = mirror.schedule(p.ordered, p.resident, admissions);
    std::vector<int32_t> hr((size_t) p.ordered.entries), he((size_t) p.ordered.entries);
    for (int i = 0; i < p.ordered.entries; ++i) {
        hr[(size_t) i] = p.ordered.uses[(size_t) i].row;
        he[(size_t) i] = p.ordered.uses[(size_t) i].row * kTopk + p.ordered.uses[(size_t) i].sel;
    }
    fold(seen, cudaMemcpyAsync(f.rows, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice, nullptr));
    fold(seen, cudaMemcpyAsync(f.entries, he.data(), he.size() * 4, cudaMemcpyHostToDevice, nullptr));
    for (const ExpertGroupChunk& ch : schedule.chunks) {
        MirrorChunkTable t = mirror_chunk_table(mirror, p.ordered, p.resident.data(), ch.start, ch.count, f.regions);
        int distinct = 0;
        std::vector<uint8_t> seen_experts((size_t) mirror.experts(), 0);
        for (int i = ch.start; i < ch.start + ch.count; ++i) {
            const int32_t e = p.ordered.uses[(size_t) i].expert;
            if (p.resident[(size_t) e] || seen_experts[(size_t) e]) continue;
            seen_experts[(size_t) e] = 1;
            ++distinct;
        }
        p.bypass.push_back(distinct);
        p.scratch_used.push_back((int) t.scratch_expert.size());
        p.starts.push_back(ch.start);
        p.counts.push_back(ch.count);
        p.tables.push_back(std::move(t));
    }
    check(seen == cudaSuccess, "the block's cache copies queued");
    return p;
}

// The chunk loop, over the tables given: copy this chunk's streamed blobs, upload this chunk's table slice, run w1
// and w2 over it, then combine once.  This is model.cpp:1651-1683 with the mirror's tables.
void run_chunks(Fixture& f, const PlannedBlock& p, const std::vector<MirrorChunkTable>& tables, int T,
                const std::vector<float>& weights) {
    using namespace halo::models::mistral5::kernels;
    cudaError_t seen = cudaSuccess;
    fold(seen, cudaMemcpyAsync(f.w, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice, nullptr));
    for (size_t c = 0; c < p.starts.size(); ++c) {
        const int start = p.starts[c], count = p.counts[c];
        const MirrorChunkTable& t = tables[c];
        std::vector<uint64_t> host_ptrs((size_t) start + (size_t) count, 0);
        for (int i = 0; i < count; ++i) host_ptrs[(size_t) (start + i)] = t.blob_ptrs[(size_t) i];
        for (size_t i = 0; i < t.scratch_expert.size(); ++i)
            fold(seen, f.regions.copy_in(f.regions.scratch_blob(i), f.blobs + (size_t) t.scratch_expert[i] * kBlob));
        fold(seen, cudaMemcpyAsync(f.blob_ptrs + start, host_ptrs.data() + start, (size_t) count * 8,
                                   cudaMemcpyHostToDevice, nullptr));
        mxfp4_expert_w1_group(f.blob_ptrs, f.rows, start, count, f.x, f.h_group, kLatent, kHidden, nullptr);
        mxfp4_expert_w2_group(f.blob_ptrs, f.entries, start, count, f.h_group, f.partials, kLatent, kHidden, nullptr);
    }
    mxfp4_expert_combine(nullptr, f.w, f.partials, T, kTopk, kLatent, f.out_group, nullptr);
    check(seen == cudaSuccess, "the chunk loop's copies queued");
}

// I1, I2, I4 and I5 for one planned block, on the mirror state and the tables the kernels are about to read.
void check_block(Fixture& f, ExpertCacheMirror& mirror, const PlannedBlock& p, const std::string& arm) {
    check(p.ok, arm + ": the grouped admit scan found a free slot");
    check(mirror.bijection_ok(), arm + ": I1 each expert names one slot and each slot one expert");
    check(mirror.occupied_slots() == mirror.cached_experts(), arm + ": I1 both arrays count the same cached experts");
    int bad = 0, outside = 0, over_entries = 0, over_blobs = 0;
    for (size_t c = 0; c < p.tables.size(); ++c) {
        if (mirror_provenance_violation(mirror, p.ordered, p.resident.data(), p.starts[c], p.counts[c], p.tables[c],
                                        f.regions) >= 0)
            ++bad;
        for (uint64_t ptr : p.tables[c].blob_ptrs)
            if (f.regions.in_resident_region(ptr) == f.regions.in_scratch_region(ptr)) ++outside;
        if (p.counts[c] > kGroupEntries) ++over_entries;
        if (p.bypass[c] > kGroupScratchBlobs || p.scratch_used[c] > kGroupScratchBlobs) ++over_blobs;
    }
    check(bad == 0, arm + ": I2 every pointer names its own expert's blob");
    check(outside == 0, arm + ": I5 every pointer lies in exactly one region");
    check(over_entries == 0, arm + ": no chunk passes the 2048-entry bound");
    check(over_blobs == 0, arm + ": no chunk passes the 32-blob bound");
    check(f.regions.guards_intact(), arm + ": I5 no byte in a guard gap changed");
}

// The reference: the per-row path over the source blobs, as prefill_parity_test.cpp's grouped block does.
void per_row_reference(Fixture& f, const std::vector<int32_t>& ids, int T, const std::vector<float>& weights) {
    using namespace halo::models::mistral5::kernels;
    cudaMemcpyAsync(f.w, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice, nullptr);
    std::vector<uint64_t> rowptr((size_t) kTopk);
    for (int r = 0; r < T; ++r) {
        for (int s = 0; s < kTopk; ++s)
            rowptr[(size_t) s] = (uint64_t) (f.blobs + (size_t) ids[(size_t) r * kTopk + s] * kBlob);
        cudaMemcpyAsync(f.row_ptrs, rowptr.data(), (size_t) kTopk * 8, cudaMemcpyHostToDevice, nullptr);
        mxfp4_expert_ffn((const uint8_t* const*) f.row_ptrs, kTopk, f.x + (size_t) r * kLatent,
                         f.w + (size_t) r * kTopk, kLatent, kHidden, f.h_scratch, f.out_ref + (size_t) r * kLatent,
                         nullptr);
    }
}

// One row through the per-row path and the mirror's cache: the warm-up block W2 puts in front of the measured one.
// Its output is not compared; the cache state it leaves is.
void per_row_warm(Fixture& f, ExpertCacheMirror& mirror, const std::vector<int32_t>& row_ids) {
    using namespace halo::models::mistral5::kernels;
    std::vector<MirrorAdmission> admissions;
    mirror.per_row_block(row_ids.data(), kTopk, admissions);
    cudaError_t seen = cudaSuccess;
    for (const MirrorAdmission& a : admissions)
        fold(seen, f.regions.copy_in(f.regions.resident_blob(a.slot), f.blobs + (size_t) a.expert * kBlob));
    std::vector<uint64_t> rowptr((size_t) kTopk);
    bool placed = true;
    for (int s = 0; s < kTopk; ++s) {
        const int32_t slot = mirror.slot_of(row_ids[(size_t) s]);
        if (slot >= 0) {
            rowptr[(size_t) s] = f.regions.resident_blob(slot);
        } else {
            placed = false;
            rowptr[(size_t) s] = f.regions.scratch_blob(s);
            fold(seen, f.regions.copy_in(f.regions.scratch_blob(s), f.blobs + (size_t) row_ids[(size_t) s] * kBlob));
        }
    }
    (void) placed;
    cudaMemcpyAsync(f.row_ptrs, rowptr.data(), (size_t) kTopk * 8, cudaMemcpyHostToDevice, nullptr);
    mxfp4_expert_ffn((const uint8_t* const*) f.row_ptrs, kTopk, f.x, f.w, kLatent, kHidden, f.h_scratch, f.out_group,
                     nullptr);
    check(seen == cudaSuccess, "the per-row warm-up queued its copies");
}

enum class ReadbackResult { equal, different, error };

ReadbackResult compare_answers(Fixture& f, int T) {
    std::vector<float> ref((size_t) T * kLatent), got((size_t) T * kLatent);
    if (cudaDeviceSynchronize() != cudaSuccess) return ReadbackResult::error;
    if (cudaMemcpy(ref.data(), f.out_ref, ref.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return ReadbackResult::error;
    if (cudaMemcpy(got.data(), f.out_group, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return ReadbackResult::error;
    for (size_t i = 0; i < got.size(); ++i)
        if (!same_bits(ref[i], got[i])) return ReadbackResult::different;
    return ReadbackResult::equal;
}

std::vector<int32_t> window_ids(int base, int T) {
    std::vector<int32_t> ids((size_t) T * kTopk);
    for (int i = 0; i < (int) ids.size(); ++i) ids[(size_t) i] = (int32_t) (base + i);
    return ids;
}

std::vector<int32_t> cycled_ids(int base, int distinct, int n) {
    std::vector<int32_t> ids((size_t) n);
    for (int i = 0; i < n; ++i) ids[(size_t) i] = (int32_t) (base + i % distinct);
    return ids;
}

}  // namespace

int main() {
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // the fixture's expert blobs: random MXFP4 codes with valid UE8M0 scale exponents, as prefill_parity_test.cpp
    std::vector<uint8_t> blobs((size_t) kFixExperts * kBlob);
    for (uint8_t& v : blobs) v = (uint8_t) (rng() & 0xff);
    for (int e = 0; e < kFixExperts; ++e) {
        const size_t w1s = (size_t) e * kBlob + 4096 * 384;
        for (size_t i = 0; i < 4096 * 24; ++i) blobs[w1s + i] = (uint8_t) (125 + (rng() % 6));
        const size_t w2s = (size_t) e * kBlob + 4096 * 384 + 4096 * 24 + 768 * 2048;
        for (size_t i = 0; i < 768 * 128; ++i) blobs[w2s + i] = (uint8_t) (125 + (rng() % 6));
    }
    Fixture f;
    if (!alloc_fixture(f)) {
        std::printf("FAIL grouped MoE device allocation: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    check(f.regions.in_resident_region(f.regions.resident_blob(0)) &&
              !f.regions.in_scratch_region(f.regions.resident_blob(0)),
          "I5 the resident and scratch blobs live in separate allocations");
    check(f.regions.guards_intact(), "I5 both arenas start poisoned");
    check(cudaMemcpy(f.blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice) == cudaSuccess, "upload expert blobs");

    std::vector<float> x((size_t) kMaxWindow * kLatent);
    for (float& v : x) v = dist(rng) * 0.1f;
    check(cudaMemcpy(f.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload expert inputs");
    if (failures) return 1;
    std::vector<float> all_weights((size_t) kMaxWindow * kTopk);
    for (float& v : all_weights) v = std::fabs(dist(rng));

    // ---- W1 cold, W2 warm per-row, W3 warm grouped, W4 churn, on every window width -------------------------
    for (int T = 2; T <= kMaxWindow; ++T) {
        const std::string name = "T=" + std::to_string(T);
        const std::vector<float> w(all_weights.begin(), all_weights.begin() + (size_t) T * kTopk);
        const std::vector<int32_t> ids = window_ids(0, T);

        ExpertCacheMirror cold(kExperts, kMaxSlots);
        const PlannedBlock c = plan_block(f, cold, ids, T);
        check_block(f, cold, c, name + " W1");
        per_row_reference(f, ids, T, w);
        run_chunks(f, c, c.tables, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal,
              name + ": W1 the grouped window is bitwise the per-row answer");

        ExpertCacheMirror row_mirror(kExperts, kMaxSlots);
        for (int row = 0; row < 2; ++row) {
            per_row_warm(f, row_mirror, window_ids(row * kTopk, 1));
            check(row_mirror.bijection_ok(), name + ": W2 I1 the per-row rule keeps the bijection");
        }
        const PlannedBlock rw = plan_block(f, row_mirror, ids, T);
        check_block(f, row_mirror, rw, name + " W2");  // I6: a grouped block straight after per-row rows
        per_row_reference(f, ids, T, w);
        run_chunks(f, rw, rw.tables, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal, name + ": W2 per-row blocks first change no output bit");

        ExpertCacheMirror hot(kExperts, kMaxSlots);
        const std::vector<int32_t> tier = window_ids(kWarmBase, kMaxWindow);
        const PlannedBlock pre1 = plan_block(f, hot, tier, kMaxWindow);
        run_chunks(f, pre1, pre1.tables, kMaxWindow, all_weights);
        const PlannedBlock pre2 = plan_block(f, hot, tier, kMaxWindow);
        run_chunks(f, pre2, pre2.tables, kMaxWindow, all_weights);
        check(pre1.admitted == kMaxSlots && pre2.admitted == 0 && pre2.evicted == 0,
              name + ": W3 the second grouped block reused the whole layer");
        const PlannedBlock gw = plan_block(f, hot, ids, T);
        check_block(f, hot, gw, name + " W3");
        check(gw.admitted == 0 && gw.evicted == 0, name + ": W3 the hotter residents held every slot");
        per_row_reference(f, ids, T, w);
        run_chunks(f, gw, gw.tables, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal, name + ": W3 grouped blocks first change no output bit");

        ExpertCacheMirror churn(kExperts, 12);
        const std::vector<int32_t> anchor = cycled_ids(kWarmBase, kTopk, 2 * kTopk);
        const std::vector<int32_t> contender = cycled_ids(kWarmBase + kTopk, kTopk, kMaxWindow * kTopk);
        int admitted = 0, evicted = 0, evicting_blocks = 0;
        const int steps[] = {0, 1, 1, 0, 0, 0, 0};  // 0 = anchor (2 rows), 1 = contender (4 rows)
        for (int step : steps) {
            const bool cont = step == 1;
            const PlannedBlock r = plan_block(f, churn, cont ? contender : anchor, cont ? kMaxWindow : 2);
            check_block(f, churn, r, name + " W4");
            run_chunks(f, r, r.tables, cont ? kMaxWindow : 2, cont ? all_weights : w);
            admitted += r.admitted;
            evicted += r.evicted;
            if (r.evicted > 0) ++evicting_blocks;
        }
        check(admitted == 28 && evicted == 16 && evicting_blocks == 2,
              name + ": W4 the churn run admitted " + std::to_string(admitted) + " experts, evicted " +
                  std::to_string(evicted) + ", over " + std::to_string(evicting_blocks) + " evicting blocks");
        const PlannedBlock cw = plan_block(f, churn, ids, T);
        check_block(f, churn, cw, name + " W4 measured");
        per_row_reference(f, ids, T, w);
        run_chunks(f, cw, cw.tables, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal, name + ": W4 cache churn changes no output bit");
    }

    // ---- W4b and W5: the production chunk split on a 10-slot layer, and W6: placement -------------------------
    {
        const int T = 4, slots = 10;
        const std::vector<float> w(all_weights.begin(), all_weights.begin() + (size_t) T * kTopk);
        const std::vector<int32_t> ids = window_ids(0, T);
        ExpertCacheMirror mirror(kExperts, slots);
        const std::vector<int32_t> tier = cycled_ids(kWarmBase, slots, T * kTopk);
        const PlannedBlock warm1 = plan_block(f, mirror, tier, T);
        run_chunks(f, warm1, warm1.tables, T, w);
        const PlannedBlock warm2 = plan_block(f, mirror, tier, T);
        run_chunks(f, warm2, warm2.tables, T, w);
        check(warm1.admitted == 10 && warm2.admitted == 0,
              "W4b two blocks over ten ids fill the layer, then reuse it");
        const PlannedBlock two = plan_block(f, mirror, ids, T);
        check_block(f, mirror, two, "W4b");
        // W5 and W6 index both tables and their scratch entries.
        if (two.starts.size() != 2) {
            check(false, "W4b: expected two chunks, got " + std::to_string(two.starts.size()));
            return 1;
        }
        check(two.counts[0] == 32 && two.counts[1] == 8, "W4b: two chunks of 32 and 8 entries");
        check(two.bypass[0] == 32 && two.bypass[1] == 8, "W4b: bypass experts 32 and 8");
        check(two.scratch_used[0] == 32 && two.scratch_used[1] == 8,
              "W4b 32 and 8 scratch blobs bound, so the copy guard at model.cpp:1663 never refuses");
        if (failures != 0) return 1;
        per_row_reference(f, ids, T, w);
        run_chunks(f, two, two.tables, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal, "W4b the two-chunk window is bitwise the per-row answer");
        // W5: the scratch index resets between chunks, so chunk 2 binds index 0 to a different expert and its blob
        // copy replaces what chunk 1 left there.  A stale hb[i] would show up as a bit mismatch above.
        check(two.tables[0].scratch_expert[0] != two.tables[1].scratch_expert[0],
              "W5 chunk 2 binds scratch index 0 to expert " + std::to_string(two.tables[1].scratch_expert[0]) +
                  ", chunk 1 bound it to " + std::to_string(two.tables[0].scratch_expert[0]));

        // W6: the same blob read at a second base gives the same bits.
        const int32_t probe_expert = two.ordered.uses[(size_t) (two.starts[1] + 1)].expert;
        const uint64_t spare = f.regions.scratch_blob((size_t) kGroupScratchBlobs);
        check(probe_expert == two.tables[1].scratch_expert[1], "W6 chunk 2 entry 1 streams the probe expert");
        check(f.regions.copy_in(spare, f.blobs + (size_t) probe_expert * kBlob) == cudaSuccess,
              "W6 the second base holds the same blob");
        std::vector<MirrorChunkTable> moved = two.tables;
        moved[1].blob_ptrs[1] = spare;
        per_row_reference(f, ids, T, w);
        run_chunks(f, two, moved, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal,
              "W6 the same expert blob at a second base gives the same bits");
    }

    // ---- the negative control, part B: two entries of different experts share one blob -----------------------
    {
        const int T = 3;
        const std::vector<float> w(all_weights.begin(), all_weights.begin() + (size_t) T * kTopk);
        const std::vector<int32_t> ids = window_ids(0, T);
        ExpertCacheMirror mirror(kExperts, kMaxSlots);
        const PlannedBlock clean = plan_block(f, mirror, ids, T);
        check_block(f, mirror, clean, "alias control");
        check(clean.starts.size() == 1 && clean.bypass[0] > 1,
              "alias control: the window streams several experts in one chunk (" +
                  std::to_string(clean.bypass[0]) + ")");
        per_row_reference(f, ids, T, w);
        run_chunks(f, clean, clean.tables, T, w);
        check(compare_answers(f, T) == ReadbackResult::equal,
              "alias control: the clean run matches before the alias is introduced");
        // the same plan, but entry 1 of the chunk reads entry 0's blob: two different experts share one blob
        std::vector<MirrorChunkTable> aliased = clean.tables;
        aliased[0].blob_ptrs[1] = aliased[0].blob_ptrs[0];
        run_chunks(f, clean, aliased, T, w);
        check(compare_answers(f, T) == ReadbackResult::different,
              "alias control: the suite detects two experts sharing one blob");
    }

    if (failures != 0) return 1;
    std::printf("all grouped MoE GPU parity tests passed\n");
    return 0;
}
