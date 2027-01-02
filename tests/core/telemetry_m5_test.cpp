// tests/core/telemetry_m5_test.cpp - host test: Mistral 5 glass-box snapshot packing, in-flight list, MTP layer,
// RAM-resident cells, zeroed fields with no Mistral 5 meaning, and the shared TelemWriter gate/lifecycle.
#include "models/mistral5/telemetry_view.hpp"

#include "halo/core/telemetry_writer.hpp"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace halo::core;
using namespace halo::models::mistral5;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

static void test_mistralpad_snapshot_pack() {
    std::vector<uint8_t> raw(sizeof(HaloTelemShm), 0);
    HaloTelemShm& page = *reinterpret_cast<HaloTelemShm*>(raw.data());
    TelemSnapshot sn;
    sn.res.fill(-1);
    sn.at_start.fill(-1);
    sn.usage.fill(0.0f);
    sn.ram.fill(0);
    sn.n_layers = 29;
    sn.n_experts = kTelemExperts;
    sn.n_routed = 10;
    sn.mtp_layer = 28;
    sn.slots_live = 300;
    sn.slots_full = 512;
    sn.slots_inflight = 2;
    sn.inflight_count = 2;
    sn.inflight[0] = (uint16_t) (3 * 512 + 7);
    sn.inflight[1] = (uint16_t) (28 * 512 + 511);
    sn.arena_reserved_bytes = 12ll << 30;
    sn.arena_mapped_bytes = 10ll << 30;
    sn.arena_full_bytes = 12ll << 30;
    sn.arena_head_bytes = 8ll << 30;
    sn.arena_elastic_bytes = 2ll << 30;
    sn.arena_tail_expert_bytes = 2ll << 30;
    sn.ram_pinned_bytes = 6ll << 30;
    sn.guard_reserve_bytes = 700ll << 20;

    // layer 3 expert 7: VRAM adapted (not at start); layer 28 expert 511: VRAM prior; layer 0 expert 1: RAM only;
    // layer 0 expert 2: neither; hottest usage at layer 1 expert 5
    sn.res[3 * 512 + 7] = 42;
    sn.res[28 * 512 + 511] = 100;
    sn.at_start[28 * 512 + 511] = 1;
    sn.ram[0 * 512 + 1] = 1;
    sn.usage[3 * 512 + 7] = 5.0f;
    sn.usage[1 * 512 + 5] = 100.0f;
    sn.usage[28 * 512 + 511] = 2.0f;

    TelemRuntime rt;
    std::strcpy(rt.stage, "reading the prompt");
    rt.stage_detail = 4;
    rt.stage_chunk = 256;
    rt.stage_ticks = 9;
    rt.stage_beats = 12;
    rt.stage_age_ms = 50;
    rt.vram_total_bytes = 24ll << 30;
    rt.vram_used_bytes = 20ll << 30;

    telem_pack_snapshot(page, sn, rt);
    CHECK(telem_seq_load(page.header) == 2);
    CHECK(page.header.magic == kHaloTelemMagic);
    CHECK(page.header.flags == kHaloTelemFlagMistral5);
    CHECK(page.header.n_layers == 29 && page.header.n_experts == 512 && page.header.n_routed == 10);
    CHECK(page.header.mtp_layer == 28);
    CHECK(page.header.slots_live == 300 && page.header.slots_full == 512 && page.header.slots_inflight == 2);
    CHECK(page.header.inflight_count == 2);
    CHECK(page.header.inflight_cell[0] == 3 * 512 + 7 && page.header.inflight_cell[1] == 28 * 512 + 511);

    // Cells: layer 3 expert 7 is adapted VRAM; layer 28 expert 511 is prior VRAM; layer 0 expert 1 is pinned RAM;
    // layer 0 expert 2 is not resident.
    CHECK((page.cells[3 * 512 + 7] >> 6) == 3);
    CHECK((page.cells[28 * 512 + 511] >> 6) == 2);
    CHECK((page.cells[0 * 512 + 1] >> 6) == 1);
    CHECK((page.cells[0 * 512 + 2] >> 6) == 0);
    CHECK((page.cells[1 * 512 + 5] & 63) == 63);
    CHECK((page.cells[3 * 512 + 7] & 63) < (page.cells[1 * 512 + 5] & 63));
    // MTP layer appears in the per-layer counters and prior bits.
    CHECK(page.header.vram_per_layer[28] == 1);
    CHECK(page.header.vram_per_layer[3] == 1);
    CHECK((page.prior_bits[(28 * 512 + 511) >> 3] >> ((28 * 512 + 511) & 7)) & 1);
    CHECK(((page.prior_bits[(3 * 512 + 7) >> 3] >> ((3 * 512 + 7) & 7)) & 1) == 0);

    // Fields with no Mistral 5 meaning stay zero / absent.
    CHECK(page.header.loaned_bytes == 0);
    CHECK(page.header.kv_cells == 0 && page.header.kv_ceiling_cells == 0);
    CHECK(page.header.ssd_spill_bytes == 0 && page.header.ssd_spill_experts == 0);
    CHECK(page.header.xq_swapped == 0 && page.header.xq_noplace == 0 && page.header.xq_saturated == 0);
    CHECK(page.header.xq_stage == 0 && page.header.xq_now == 0);
    CHECK(page.header.qsa_interval == 0 && page.header.qsa_layers == 0);
    CHECK(page.header.spec_S == 0 && page.header.spec_S_mtp == 0 && page.header.suffix_draft == 0);
    CHECK(page.header.draft_policy == 0 && page.header.mtp_max_t == 0);
    for (int i = 0; i < (int) kHaloTelemDraftCosts; ++i) CHECK(page.header.draft_cost_us[i] == 0);
    // Meaningful arena and RAM figures are exported.
    CHECK(page.header.arena_mapped_bytes == (10ll << 30));
    CHECK(page.header.ram_pinned_bytes == (6ll << 30));
    CHECK(page.header.vram_total_bytes == (24ll << 30));
    CHECK(std::strcmp(page.header.stage, "reading the prompt") == 0);
    CHECK(page.header.stage_detail == 4 && page.header.stage_chunk == 256);

    // No MTP layer when the drafter is off: geometry stays at 28 layers and mtp_layer is the sentinel.
    sn.n_layers = 28;
    sn.mtp_layer = kTelemNoMtpLayer;
    telem_pack_snapshot(page, sn, rt);
    CHECK(page.header.n_layers == 28);
    CHECK(page.header.mtp_layer == 0xffffu);
    CHECK(page.header.inflight_count == 2);
    CHECK(telem_seq_load(page.header) == 4);
}

static void test_inflight_clamped_to_header_capacity() {
    std::vector<uint8_t> raw(sizeof(HaloTelemShm), 0);
    HaloTelemShm& page = *reinterpret_cast<HaloTelemShm*>(raw.data());
    TelemSnapshot sn;
    sn.res.fill(-1);
    sn.at_start.fill(-1);
    sn.usage.fill(0.0f);
    sn.ram.fill(0);
    sn.n_layers = 29;
    sn.inflight_count = kHaloTelemInflightMax + 10;
    sn.inflight[0] = 1;
    sn.inflight[kHaloTelemInflightMax - 1] = 2;
    TelemRuntime rt;
    telem_pack_snapshot(page, sn, rt);
    CHECK(page.header.inflight_count == kHaloTelemInflightMax);
    CHECK(page.header.inflight_cell[0] == 1);
    CHECK(page.header.inflight_cell[kHaloTelemInflightMax - 1] == 2);
}

static int test_port_offset() {
    uint64_t salt = 0;
    salt = (uint64_t) reinterpret_cast<uintptr_t>(&salt) ^
           (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    return (int) (salt % 5000);
}

static void test_slot_guard_and_old_inflight() {
    TelemSnapshot sn;
    sn.res.fill(-1);
    sn.at_start.fill(-1);
    sn.usage.fill(0.0f);
    sn.ram.fill(0);
    sn.inflight.fill(0);
    sn.inflight_count = 0;
    sn.n_layers = 29;
    sn.n_experts = kTelemExperts;
    CHECK(!telem_record_slot(sn, 3, 7, 42, 43));
    CHECK(sn.res[3 * kTelemExperts + 7] == -1);
    CHECK(telem_record_slot(sn, 3, 7, 42, 42));
    CHECK(sn.res[3 * kTelemExperts + 7] == 42);
    CHECK(!telem_record_slot(sn, 29, 7, 42, 42));
    CHECK(!telem_record_slot(sn, 3, 512, 42, 42));
    telem_add_swap_inflight(sn, 3, 7, 4, 9, true);
    CHECK(sn.inflight_count == 2);
    CHECK(sn.inflight[0] == 3 * kTelemExperts + 7 && sn.inflight[1] == 4 * kTelemExperts + 9);
    sn.inflight.fill(0);
    sn.inflight_count = 0;
    telem_add_swap_inflight(sn, 3, 7, 4, 9, false);
    CHECK(sn.inflight_count == 1 && sn.inflight[0] == 3 * kTelemExperts + 7);
    telem_add_inflight(sn, -1, 2);
    telem_add_inflight(sn, 28, 511);
    CHECK(sn.inflight_count == 2 && sn.inflight[1] == 28 * kTelemExperts + 511);
}

static void test_writer_gate_and_lifecycle() {
    const int port = 52000 + test_port_offset();
    const std::string path = telem_path(port);
    std::remove(path.c_str());
    ::unsetenv("HALO_TELEM_PORT");
    {
        TelemWriter w;
        CHECK(!w.open());
        CHECK(!w.active());
    }
    const std::string port_text = std::to_string(port);
    ::setenv("HALO_TELEM_PORT", port_text.c_str(), 1);
    TelemWriter w;
    CHECK(w.open());
    CHECK(w.active());
    CHECK(w.page() != nullptr);
    CHECK(w.page()->header.magic == kHaloTelemMagic);
    uint64_t now = 0;
    CHECK(!w.begin_pack(now));   // viewer_ns == 0: nobody watches
    __atomic_store_n(&w.page()->header.viewer_ns, telem_now_ns(), __ATOMIC_RELAXED);
    CHECK(w.begin_pack(now));
    CHECK(!w.begin_pack(now));   // busy while a pack is in flight
    w.end_pack(now);
    CHECK(!w.begin_pack(now));   // 10 Hz rate limit
    // stale viewer is refused
    __atomic_store_n(&w.page()->header.viewer_ns, telem_now_ns() - kHaloTelemViewerMaxAgeNs - 1000000ull,
                     __ATOMIC_RELAXED);
    {
        std::atomic<int> polls{0};
        w.start([&] { polls.fetch_add(1); });
        for (int i = 0; i < 200 && polls.load() == 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(polls.load() >= 1);
    }
    w.close();
    CHECK(!w.active());
    w.close();                  // idempotent
    std::remove(path.c_str());
    ::unsetenv("HALO_TELEM_PORT");
}

static void test_writer_two_threads() {
    const int port = 57000 + test_port_offset();
    const std::string path = telem_path(port);
    std::remove(path.c_str());
    const std::string port_text = std::to_string(port);
    ::setenv("HALO_TELEM_PORT", port_text.c_str(), 1);
    TelemWriter w;
    CHECK(w.open());
    HaloTelemShm* page = w.page();
    CHECK(page != nullptr);
    __atomic_store_n(&page->header.viewer_ns, telem_now_ns(), __ATOMIC_RELAXED);
    std::atomic<int> packs{0};
    w.start([&] {
        HaloTelemShm* p = w.page();
        if (p == nullptr) return;
        uint64_t now = 0;
        if (!w.begin_pack(now)) return;
        HaloTelemScalars s{};
        s.n_layers = 2;
        s.n_experts = 2;
        s.n_routed = 1;
        s.slots_live = 4;
        s.slots_full = 4;
        int32_t res[4] = {0, -1, 1, -1};
        int32_t start[4] = {0, -1, 1, -1};
        float usage[4] = {1.0f, 0.0f, 2.0f, 0.0f};
        uint8_t ram[4] = {1, 1, 0, 1};
        HaloTelemArrays a{};
        a.host_res = res;
        a.res_at_start = start;
        a.usage = usage;
        a.ram_resident = ram;
        a.n_cells = 4;
        telem_write(*p, s, a);
        w.end_pack(now);
        packs.fetch_add(1, std::memory_order_relaxed);
    });
    for (int i = 0; i < 300 && packs.load(std::memory_order_relaxed) == 0; ++i) {
        HaloTelemShm* p = w.page();
        if (p != nullptr) __atomic_store_n(&p->header.viewer_ns, telem_now_ns(), __ATOMIC_RELAXED);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(packs.load(std::memory_order_relaxed) >= 1);
    w.close();
    CHECK(!w.active());
    std::remove(path.c_str());
    ::unsetenv("HALO_TELEM_PORT");
}


static void telem_capture_into(TelemSnapshot& sn, int state, const std::vector<float>& usage,
                               const std::vector<uint8_t>& ram, const std::vector<int32_t>& res) {
    sn.res.fill(-1);
    sn.at_start.fill(-1);
    sn.usage.fill(0.0f);
    sn.ram.fill(0);
    sn.inflight.fill(0);
    sn.inflight_count = 0;
    sn.n_layers = state == 0 ? 28 : 29;
    sn.n_experts = kTelemExperts;
    sn.n_routed = 10;
    sn.mtp_layer = state == 0 ? kTelemNoMtpLayer : 28;
    const size_t cells = (size_t) sn.n_layers * kTelemExperts;
    for (size_t i = 0; i < cells; ++i) {
        sn.res[i] = res[i];
        sn.usage[i] = usage[i];
        sn.ram[i] = ram[i];
        sn.at_start[i] = res[i] >= 0 ? 1 : -1;
    }
}

static void test_idle_viewer_sees_current_state() {
    const int port = 59000 + test_port_offset();
    const std::string path = telem_path(port);
    std::remove(path.c_str());
    const std::string port_text = std::to_string(port);
    ::setenv("HALO_TELEM_PORT", port_text.c_str(), 1);
    const size_t cells = (size_t) kTelemCells;
    std::vector<float> usage(cells, 0.0f);
    std::vector<uint8_t> ram(cells, 0);
    std::vector<int32_t> res(cells, -1);
    res[0] = 0;
    ram[1] = 1;
    usage[1] = 3.0f;

    // A stand-in for Model: run_mu serializes state changes, snap_mu guards the finished snapshot, and the
    // sampler takes run_mu with try_lock exactly as Model::telem_init does.
    std::mutex run_mu;
    std::mutex snap_mu;
    TelemSnapshot snap;
    TelemSnapshot read;
    int state = 0;

    TelemWriter w;
    CHECK(w.open());
    HaloTelemShm* page = w.page();
    CHECK(page != nullptr);
    std::atomic<int> live_captures{0};
    // Assumes run_mu is held, like Model::telem_capture_snapshot under its callers.
    const auto capture = [&](bool force) {
        if (!force) {
            const uint64_t v = __atomic_load_n(&page->header.viewer_ns, __ATOMIC_RELAXED);
            if (v == 0) return;   // no viewer: the one relaxed load
            const uint64_t now = telem_now_ns();
            if (now < v || now - v > kHaloTelemViewerMaxAgeNs) return;
            live_captures.fetch_add(1, std::memory_order_relaxed);
        }
        std::unique_lock<std::mutex> slk(snap_mu, std::try_to_lock);
        if (!slk.owns_lock()) return;
        telem_capture_into(snap, state, usage, ram, res);
    };

    // Startup snapshot (state 0), before any viewer; force capture like telem_init under run_mu.
    {
        std::lock_guard<std::mutex> lk(run_mu);
        capture(true);
    }
    {
        std::lock_guard<std::mutex> lk(snap_mu);
        read = snap;
    }
    TelemRuntime rt;
    rt.stage_age_ms = -1;
    telem_pack_snapshot(*page, read, rt);
    std::atomic<int> published_layers{0};
    const auto poll = [&] {
        HaloTelemShm* p = w.page();
        if (p == nullptr) return;
        uint64_t now = 0;
        if (!w.begin_pack(now)) return;
        {
            std::lock_guard<std::mutex> lk(snap_mu);
            read = snap;
        }
        telem_pack_snapshot(*p, read, rt);
        w.end_pack(now);
        published_layers.store(read.n_layers, std::memory_order_relaxed);
    };
    w.start([&] {
        {
            std::unique_lock<std::mutex> lk(run_mu, std::try_to_lock);
            if (lk.owns_lock()) capture(false);
        }
        poll();
    });

    // Requests run with no viewer: state moves to layer count 29, but no capture happens.
    {
        std::lock_guard<std::mutex> lk(run_mu);
        state = 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(live_captures.load(std::memory_order_relaxed) == 0);
    CHECK(published_layers.load(std::memory_order_relaxed) == 0);

    // A viewer opens while the engine is idle: the sampler captures the current state under run_mu try_lock.
    for (int i = 0; i < 600 && published_layers.load(std::memory_order_relaxed) != 29; ++i) {
        __atomic_store_n(&page->header.viewer_ns, telem_now_ns(), __ATOMIC_RELAXED);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(live_captures.load(std::memory_order_relaxed) >= 1);
    CHECK(published_layers.load(std::memory_order_relaxed) == 29);
    w.close();
    // Map the finished page once more and check what it holds.
    int fd = -1;
    HaloTelemShm* final_page = telem_map(path.c_str(), fd, false);
    CHECK(final_page != nullptr);
    if (final_page != nullptr) {
        CHECK(final_page->header.n_layers == 29);
        CHECK(final_page->header.mtp_layer == 28);
        CHECK((final_page->header.flags & kHaloTelemFlagMistral5) != 0);
        telem_unmap(final_page, fd);
    }
    std::remove(path.c_str());
    ::unsetenv("HALO_TELEM_PORT");
}

static bool bench_has_resident(const uint8_t* table, size_t cells, int layer, int expert) {
    const size_t i = (size_t) layer * kTelemExperts + (size_t) expert;
    return i < cells && table[i] != 0;
}

static bool bench_slot_backed(const uint8_t* backed, size_t slots, int32_t slot) {
    return slot >= 0 && (size_t) slot < slots && backed[slot] != 0;
}

static void test_capture_cost_full_size() {
    // Worst-case CPU cost of one capture with the full Mistral 5 arrays: 29 x 512 cells and 14848 slots,
    // calling the per-cell and per-slot checks through volatile function pointers so they are not inlined.
    const size_t cells = (size_t) kTelemCells;
    std::vector<float> usage(cells, 1.5f);
    std::vector<uint8_t> has_resident(cells, 1);
    std::vector<int32_t> slot_expert(cells, 7);
    std::vector<int32_t> slot_layer(cells, 28);
    std::vector<uint8_t> slot_backed(cells, 1);
    bool (*const ram_fn)(const uint8_t*, size_t, int, int) = &bench_has_resident;
    bool (*const backed_fn)(const uint8_t*, size_t, int32_t) = &bench_slot_backed;
    volatile bool sink = false;
    TelemSnapshot snap;
    std::vector<double> us;
    us.reserve(201);
    for (int it = 0; it < 201; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        snap.res.fill(-1);
        snap.at_start.fill(-1);
        snap.usage.fill(0.0f);
        snap.ram.fill(0);
        snap.inflight.fill(0);
        for (size_t s = 0; s < slot_expert.size(); ++s) {
            const int32_t l = slot_layer[s], e = slot_expert[s];
            if (!backed_fn(slot_backed.data(), slot_backed.size(), (int32_t) s)) continue;
            if (l >= 0 && l < 29 && e >= 0 && e < 512) snap.res[(size_t) l * 512 + (size_t) e] = (int32_t) s;
        }
        for (int l = 0; l < 29; ++l) {
            for (int e = 0; e < 512; ++e) {
                const size_t i = (size_t) l * 512 + (size_t) e;
                snap.usage[i] = usage[i];
                const bool r = ram_fn(has_resident.data(), has_resident.size(), l, e);
                snap.ram[i] = r ? 1 : 0;
                snap.at_start[i] = r ? 1 : -1;
                sink = sink ^ r;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (it > 0) us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    const double median = us[us.size() / 2], p99 = us[us.size() * 99 / 100], max = us.back();
    std::printf("capture cost: median %.0f us, p99 %.0f us, max %.0f us (29x512, %zu slots)\n", median, p99, max,
                slot_expert.size());
    (void) sink;
}

int main() {
    test_mistralpad_snapshot_pack();
    test_inflight_clamped_to_header_capacity();
    test_slot_guard_and_old_inflight();
    test_writer_gate_and_lifecycle();
    test_writer_two_threads();
    test_idle_viewer_sees_current_state();
    test_capture_cost_full_size();
    if (failures) {
        std::fprintf(stderr, "telemetry_m5_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("telemetry_m5_test: ok\n");
    return 0;
}
