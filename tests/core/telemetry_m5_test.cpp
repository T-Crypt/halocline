// tests/core/telemetry_m5_test.cpp - host test: Mistral 5 glass-box snapshot packing, in-flight list, MTP layer,
// RAM-resident cells, zeroed fields with no Mistral 5 meaning, and the shared TelemWriter gate/lifecycle.
#include "models/mistral5/telemetry_view.hpp"

#include "halo/core/telemetry_writer.hpp"

#include <atomic>
#include <chrono>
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

int main() {
    test_mistralpad_snapshot_pack();
    test_inflight_clamped_to_header_capacity();
    test_writer_gate_and_lifecycle();
    test_writer_two_threads();
    if (failures) {
        std::fprintf(stderr, "telemetry_m5_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("telemetry_m5_test: ok\n");
    return 0;
}
