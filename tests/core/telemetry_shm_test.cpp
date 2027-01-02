// tests/core/telemetry_shm_test.cpp - CPU test: the glass-box telemetry page layout, seqlock round trip and viewer gate.
#include "halo/core/telemetry_shm.hpp"
#include "halo/platform/file.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace halo::core;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

static void test_layout() {
    CHECK(sizeof(HaloTelemShm) == 32768);
    CHECK(sizeof(HaloTelemHeader) == 1024);
    CHECK(offsetof(HaloTelemShm, cells) == 1024);
    CHECK(offsetof(HaloTelemShm, prior_bits) == 1024 + 28672);
    CHECK(kHaloTelemPriorBytes * 8 >= 48 * 512);
    CHECK(offsetof(HaloTelemHeader, mtp_layer) == 0x200);
    CHECK(offsetof(HaloTelemHeader, inflight_cell) == 0x208);
    CHECK(kHaloTelemInflightMax == 252);
}

static void test_pack_and_seqlock() {
    std::vector<uint8_t> raw(sizeof(HaloTelemShm), 0);
    HaloTelemShm& page = *reinterpret_cast<HaloTelemShm*>(raw.data());
    const int n_layers = 4, n_experts = 8, n = n_layers * n_experts;
    std::vector<int32_t> host_res(n, -1), res_at_start(n, -1);
    std::vector<uint8_t> ram(n, 0);
    std::vector<float> usage(n, 0.0f);
    // layer 0: slots 0..2 at start, 3 adapted; layer 1: slot 0 adapted; layer 2: none; layer 3: all 8
    host_res[0] = 0; host_res[1] = 1; host_res[2] = 2; host_res[3] = 3;
    res_at_start[0] = 0; res_at_start[1] = 1; res_at_start[2] = 2;
    host_res[8] = 4;
    for (int e = 0; e < n_experts; ++e) host_res[3 * n_experts + e] = e;
    for (int i = 0; i < n; ++i) {
        if (host_res[i] < 0 && (i % 3 == 0)) ram[i] = 1;
        usage[i] = (float) (i % 7);
    }
    usage[5] = 100.0f;   // hottest cell

    HaloTelemScalars s{};
    std::strncpy(s.stage, "verify window: layer", sizeof s.stage - 1);
    s.stage_detail = 2; s.stage_chunk = 4096;
    s.stage_ticks = 17; s.stage_beats = 9; s.stage_age_ms = 1234;
    s.vram_total_bytes = 24ll << 30; s.vram_used_bytes = 20ll << 30;
    s.arena_reserved_bytes = 20ll << 30; s.arena_mapped_bytes = 16ll << 30;
    s.arena_full_bytes = 20ll << 30; s.arena_head_bytes = 12ll << 30;
    s.arena_elastic_bytes = 4ll << 30; s.arena_tail_expert_bytes = 4ll << 30;
    s.loaned_bytes = 512ll << 20; s.kv_cells = 1024; s.kv_ceiling_cells = 8192;
    s.ram_pinned_bytes = 8ll << 30; s.ssd_spill_bytes = 1ll << 30; s.ssd_spill_experts = 128;
    s.guard_reserve_bytes = 700ll << 20; s.xq_swapped = 42; s.xq_noplace = 3;
    s.xq_saturated = 1; s.xq_stage = 2; s.xq_now = 0;
    s.n_layers = n_layers; s.n_experts = n_experts; s.n_routed = 10;
    s.qsa_interval = 4; s.qsa_layers = 1; s.slots_live = 12; s.slots_full = 16;
    s.spec_S = 8; s.spec_S_mtp = 6; s.suffix_draft = 3; s.draft_policy = 2; s.mtp_max_t = 6;
    s.draft_cost_us[1] = 1200; s.draft_cost_us[2] = 1800;

    HaloTelemArrays a{};
    a.host_res = host_res.data(); a.res_at_start = res_at_start.data();
    a.usage = usage.data(); a.ram_resident = ram.data(); a.n_cells = n;

    CHECK(telem_seq_load(page.header) == 0);
    telem_write(page, s, a);
    CHECK((telem_seq_load(page.header) & 1u) == 0);
    CHECK(telem_seq_load(page.header) == 2);
    CHECK(page.header.magic == kHaloTelemMagic);
    CHECK(page.header.version == kHaloTelemVersion);
    CHECK(page.header.flags == 0);           // qwen4exp leaves the extended fields at zero/sentinel
    CHECK(page.header.mtp_layer == 0xffffu);
    CHECK(page.header.slots_inflight == 0 && page.header.inflight_count == 0);
    CHECK(std::strcmp(page.header.stage, "verify window: layer") == 0);
    CHECK(page.header.stage_detail == 2 && page.header.stage_chunk == 4096);
    CHECK(page.header.stage_ticks == 17 && page.header.stage_beats == 9 && page.header.stage_age_ms == 1234);
    CHECK(page.header.vram_total_bytes == (24ll << 30));
    CHECK(page.header.arena_elastic_bytes == (4ll << 30));
    CHECK(page.header.xq_swapped == 42 && page.header.xq_noplace == 3 && page.header.xq_saturated == 1);
    CHECK(page.header.draft_cost_us[1] == 1200 && page.header.draft_cost_us[2] == 1800);
    CHECK(page.header.vram_per_layer[0] == 4);   // 3 prior + 1 adapted
    CHECK(page.header.vram_per_layer[1] == 1);
    CHECK(page.header.vram_per_layer[2] == 0);
    CHECK(page.header.vram_per_layer[3] == 8);

    // cell tiers and heat: hottest cell has heat 63; tier bits encode residency
    CHECK((page.cells[0] >> 6) == 2);    // VRAM prior
    CHECK((page.cells[3] >> 6) == 3);    // VRAM adapted
    CHECK((page.cells[8] >> 6) == 3);    // adapted in layer 1
    CHECK((page.cells[6] >> 6) == 1);    // pinned RAM (host_res < 0, i % 3 == 0)
    CHECK((page.cells[4] >> 6) == 0);    // SSD spill
    CHECK((page.cells[5] & 63) == 63);
    CHECK((page.cells[0] & 63) < (page.cells[5] & 63));
    // prior bitset: bits 0,1,2 set; bit 3 clear
    CHECK((page.prior_bits[0] & 0x07) == 0x07);
    CHECK((page.prior_bits[0] & 0x08) == 0);

    // consistent read sees both seq ends equal and even
    uint64_t seq = 0;
    CHECK(telem_begin_read(page, seq));
    CHECK(telem_end_read(page, seq));
    // odd seq (writer in flight) is refused
    __atomic_store_n(&page.header.seq, 5u, __ATOMIC_RELEASE);
    CHECK(!telem_begin_read(page, seq));
    // a second write advances seq by 2 and packs new values
    s.xq_swapped = 43;
    telem_write(page, s, a);
    CHECK(telem_seq_load(page.header) == 6);
    CHECK(page.header.xq_swapped == 43);
    CHECK(telem_begin_read(page, seq) && telem_end_read(page, seq));
}

static void test_viewer_gate() {
    std::vector<uint8_t> raw(sizeof(HaloTelemShm), 0);
    HaloTelemShm& page = *reinterpret_cast<HaloTelemShm*>(raw.data());
    __atomic_store_n(&page.header.viewer_ns, 0ull, __ATOMIC_RELAXED);
    CHECK(!telem_viewer_fresh(page, 1000000000000ull));
    const uint64_t t = 1000000000000ull;
    __atomic_store_n(&page.header.viewer_ns, t, __ATOMIC_RELAXED);
    CHECK(telem_viewer_fresh(page, t));
    CHECK(telem_viewer_fresh(page, t + 1999999999ull));
    CHECK(!telem_viewer_fresh(page, t + 2000000001ull));
    CHECK(!telem_viewer_fresh(page, t - 1));
}

static void test_map_round_trip() {
    const auto dir = halo::platform::temp_dir() + "/halo-telem-" + std::to_string(telem_now_ns());
    const bool owner = std::filesystem::create_directory(dir);
    CHECK(owner);
    if (!owner) return;
    const auto file = dir + "/page";
    const char* path = file.c_str();
    CHECK(telem_map(path, false) == nullptr);
    uint64_t bytes = 0;
    CHECK(!halo::platform::file_size(file, bytes));
    auto* short_file = halo::platform::open_file_utf8(file, "wb");
    CHECK(short_file != nullptr);
    if (short_file) {
        CHECK(std::fputc(1, short_file) == 1);
        CHECK(std::fclose(short_file) == 0);
    }
    CHECK(telem_map(path, false) == nullptr);
    const auto link = dir + "/link";
    std::filesystem::create_symlink(file, link);
    CHECK(telem_map(link.c_str(), true) == nullptr);
    CHECK(halo::platform::remove_file(link));
    CHECK(halo::platform::file_size(file, bytes) && bytes == 1);
    bool created = false;
    HaloTelemShm* page = telem_map(path, true, &created);
    CHECK(page != nullptr);
    CHECK(created);
    CHECK(halo::platform::file_size(file, bytes) && bytes == sizeof(HaloTelemShm));
    if (page != nullptr) {
        CHECK(page->header.magic == kHaloTelemMagic);
        HaloTelemScalars s{};
        s.n_layers = 1; s.n_experts = 2; s.stage_age_ms = -1;
        int32_t res[2] = {0, -1};
        HaloTelemArrays a{};
        a.host_res = res; a.n_cells = 2;
        __atomic_store_n(&page->header.viewer_ns, 777ull, __ATOMIC_RELAXED);
        telem_write(*page, s, a);
        uint64_t seq = 0;
        CHECK(telem_begin_read(*page, seq) && telem_end_read(*page, seq));
        CHECK(page->header.vram_per_layer[0] == 1);
        HaloTelemShm* viewer = telem_map(path, false);
        CHECK(viewer != nullptr);
        if (viewer) {
            CHECK(telem_seq_load(viewer->header) == 2);
            __atomic_store_n(&viewer->header.viewer_ns, 888ull, __ATOMIC_RELAXED);
            telem_unmap(viewer);
            CHECK(telem_viewer_load(page->header) == 888ull);
        }
        telem_unmap(page);
        page = telem_map(path, false, &created);
        CHECK(page != nullptr && !created);
        if (page != nullptr) {
            CHECK(telem_viewer_load(page->header) == 888ull);
            CHECK(telem_seq_load(page->header) == 2);
            ++page->header.version;
            viewer = telem_map(path, false);
            CHECK(viewer == nullptr);
            telem_unmap(viewer);
            CHECK(page->header.version == kHaloTelemVersion + 1 && telem_viewer_load(page->header) == 888ull);
            telem_unmap(page);
        }
    }
    page = telem_map(path, true, &created);
    CHECK(page != nullptr && created);
    if (page) {
        CHECK(page->header.version == kHaloTelemVersion && telem_seq_load(page->header) == 0);
        CHECK(telem_viewer_load(page->header) == 0);
        telem_unmap(page);
    }
    CHECK(halo::platform::remove_file(file));
    CHECK(std::filesystem::remove(dir));
}

int main() {
    test_layout();
    test_pack_and_seqlock();
    test_viewer_gate();
    test_map_round_trip();
    if (failures) {
        std::fprintf(stderr, "telemetry_shm_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("telemetry_shm_test: ok\n");
    return 0;
}
