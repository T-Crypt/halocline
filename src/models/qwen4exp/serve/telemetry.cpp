// src/models/qwen4exp/serve/telemetry.cpp - the Console's glass-box telemetry page for Flash-Next serving.
//
// Packs host-side state (residency table, usage heat, adapt counters, KV/arena figures, progress heartbeat) into one
// 32 KiB /dev/shm page under a seqlock.  The cost with no viewer is one relaxed u64 load in the progress hook and one
// relaxed load per second in the idle sampler thread; both return before touching any other state.
#include "halo/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"
#include "halo/core/telemetry_shm.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace halo::models::qwen4exp::serve {

static QfnRuntime* g_telem_runtime = nullptr;

void telem_progress_hook() {
    if (g_telem_runtime != nullptr) g_telem_runtime->telem_poll();
}

QfnRuntime::~QfnRuntime() { telem_close(); }

void QfnRuntime::telem_init() {
#if defined(__linux__)
    if (telem_page_ != nullptr) return;
    const char* env = std::getenv("HALO_TELEM_PORT");
    if (env == nullptr || *env == '\0') return;
    const int port = std::atoi(env);
    if (port <= 0 || port > 65535) return;
    const std::string path = halo::core::telem_path(port);
    bool created = false;
    int fd = -1;
    halo::core::HaloTelemShm* page = halo::core::telem_map(path.c_str(), fd, true, &created);
    if (page == nullptr) return;
    (void) created;
    telem_page_ = page;
    telem_fd_ = fd;
    telem_hook_ = true;
    g_telem_runtime = this;
    halo::core::progress_hook_fn().store(&telem_progress_hook, std::memory_order_release);
    telem_stop_.store(false, std::memory_order_relaxed);
    telem_thread_ = std::thread([this] {
        for (;;) {
            if (telem_stop_.load(std::memory_order_relaxed)) return;
            telem_poll();
            const bool fresh = telem_page_ != nullptr &&
                               halo::core::telem_viewer_fresh(*telem_page_, halo::core::telem_now_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(fresh ? 100 : 1000));
        }
    });
#endif
}

void QfnRuntime::telem_close() {
#if defined(__linux__)
    if (telem_page_ == nullptr) return;
    telem_stop_.store(true, std::memory_order_relaxed);
    if (telem_thread_.joinable()) telem_thread_.join();
    if (telem_hook_) {
        halo::core::progress_hook_fn().store(nullptr, std::memory_order_release);
        if (g_telem_runtime == this) g_telem_runtime = nullptr;
        telem_hook_ = false;
    }
    halo::core::telem_unmap(telem_page_, telem_fd_);
    telem_page_ = nullptr;
    telem_fd_ = -1;
#endif
}

void QfnRuntime::telem_poll() {
    halo::core::HaloTelemShm* page = telem_page_;
    if (page == nullptr) return;
    const uint64_t v = halo::core::telem_viewer_load(page->header);
    if (v == 0) return;
    if (v == telem_stale_v_.load(std::memory_order_relaxed)) return;
    const uint64_t now = halo::core::telem_now_ns();
    if (now < v || now - v > halo::core::kHaloTelemViewerMaxAgeNs) {
        telem_stale_v_.store(v, std::memory_order_relaxed);
        return;
    }
    telem_stale_v_.store(0, std::memory_order_relaxed);
    const uint64_t last = telem_last_pack_ns_.load(std::memory_order_relaxed);
    if (last != 0 && now - last < 100000000ull) return;   // at most 10 Hz, while watched
    if (telem_busy_.test_and_set(std::memory_order_acquire)) return;

    halo::core::HaloTelemScalars s{};
    const halo::core::Progress& pr = halo::core::progress();
    const char* where = pr.where.load(std::memory_order_relaxed);
    if (where != nullptr) std::strncpy(s.stage, where, sizeof(s.stage) - 1);
    s.stage_detail = pr.detail.load(std::memory_order_relaxed);
    s.stage_chunk = pr.chunk.load(std::memory_order_relaxed);
    s.stage_ticks = pr.ticks.load(std::memory_order_relaxed);
    s.stage_beats = pr.beats.load(std::memory_order_relaxed);
    const int64_t since_ms = pr.since_ms.load(std::memory_order_relaxed);
    s.stage_age_ms = since_ms > 0 ? std::max<int64_t>(0, halo::core::progress_now_ms() - since_ms) : -1;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        s.vram_total_bytes = (int64_t) total_b;
        s.vram_used_bytes = (int64_t) (total_b - free_b);
    }

    const int64_t mapped = xcache.mapped_bytes();
    const int64_t full = xcache.full_bytes();
    const bool segmented = xcache.segmented();
    const int64_t head = segmented ? xcache.head_end_bytes() : mapped;
    s.arena_reserved_bytes = xcache.reserved_bytes();
    s.arena_mapped_bytes = mapped;
    s.arena_full_bytes = full;
    s.arena_head_bytes = head;
    s.arena_elastic_bytes = xcache.elastic_bytes();
    s.arena_tail_expert_bytes = segmented ? std::max<int64_t>(0, mapped - head) : 0;

    int64_t loaned = 0;
    const auto& lay = halo::kernels::cpu::expert_layout();
    for (const PfPart& p : pf_parts) {
        for (const auto& [i, slot] : p.lent) {
            (void) slot;
            const int64_t layer = (int64_t) i / g.n_expert;
            if (layer >= 0 && layer < g.n_layers) loaned += lay.blob_bytes(layer);
        }
    }
    s.loaned_bytes = loaned;

    if (g.n_qsa_layers() > 0 && ss.qsa_states != nullptr) {
        const auto& qs = ss.qsa_states[ss.qsa_primary()];
        s.kv_cells = qs.kv_mode == 1 ? (int64_t) qs.n_slots * 4 : 0;
    }
    s.kv_ceiling_cells = kv_ceiling_sent >= 0 ? kv_ceiling_sent : 0;
    s.ram_pinned_bytes = (int64_t) src.resident_bytes();
    s.ssd_spill_bytes = (int64_t) tier_spill.bytes;
    s.ssd_spill_experts = tier_spill.experts;
    s.guard_reserve_bytes = std::max<int64_t>(0, (int64_t) o.vram_reserve_mib) << 20;

    s.xq_swapped = __atomic_load_n(&xq_swapped, __ATOMIC_RELAXED);
    s.xq_noplace = __atomic_load_n(&xq_noplace, __ATOMIC_RELAXED);
    s.xq_saturated = __atomic_load_n(&xq_saturated, __ATOMIC_RELAXED) ? 1u : 0u;
    s.xq_stage = (uint32_t) std::max(0, __atomic_load_n(&xq_stage, __ATOMIC_RELAXED));
    s.xq_now = 0;

    s.n_layers = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, g.n_layers), 65535);
    s.n_experts = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, g.n_expert), 65535);
    s.n_routed = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, g.n_expert_used), 65535);
    s.qsa_interval = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, g.qsa_interval), 65535);
    s.qsa_layers = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, g.n_qsa_layers()), 65535);
    s.slots_live = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, xcache.slots()), 65535);
    s.slots_full = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, xcache.full_slots()), 65535);
    s.spec_S = (uint16_t) std::max(0, S);
    s.spec_S_mtp = (uint16_t) std::max(0, S_mtp);
    s.suffix_draft = o.suffix_draft > 0 ? (uint16_t) std::min(o.suffix_draft, 65535) : 0;
    s.draft_policy = o.draft_costs == "fixed" ? 2u : 0u;   // qwen4exp uses SparseFixed when fixed
    s.mtp_max_t = (uint16_t) std::max(0, o.mtp_max_t);
    if (policy.has_value()) {
        for (int t = 1; t < (int) halo::core::kHaloTelemDraftCosts; ++t) {
            const double ms = policy->cost_ms(t);
            if (ms > 0.0 && std::isfinite(ms))
                s.draft_cost_us[t] = (uint32_t) std::min<double>(ms * 1000.0, 4294967295.0);
        }
    }

    const size_t n_full = (size_t) std::max<int64_t>(0, g.n_layers) * (size_t) std::max<int64_t>(0, g.n_expert);
    const size_t n = std::min({n_full, (size_t) host_res.size(), halo::core::kHaloTelemCells});
    const bool have_usage = !drive.d.usage.empty() && drive.d.usage.size() == n_full;
    for (size_t i = 0; i < n; ++i) {
        telem_res_snap_[i] = __atomic_load_n(&host_res[i], __ATOMIC_RELAXED);
        telem_use_snap_[i] = have_usage
                                  ? std::bit_cast<float>(__atomic_load_n(
                                        reinterpret_cast<const uint32_t*>(&drive.d.usage[i]), __ATOMIC_RELAXED))
                                  : 0.0f;
        const int64_t layer = (int64_t) (i / (size_t) std::max<int64_t>(1, g.n_expert));
        const int64_t ex = (int64_t) (i % (size_t) std::max<int64_t>(1, g.n_expert));
        telem_ram_[i] = src.has_resident(layer, ex) ? 1 : 0;
    }
    halo::core::HaloTelemArrays a{};
    a.host_res = telem_res_snap_.data();
    a.res_at_start = res_at_start.size() == n_full ? res_at_start.data() : nullptr;
    a.usage = n > 0 ? telem_use_snap_.data() : nullptr;
    a.heat = nullptr;
    a.ram_resident = telem_ram_.data();
    a.n_cells = n;
    halo::core::telem_write(*page, s, a);
    telem_last_pack_ns_.store(now, std::memory_order_relaxed);
    telem_busy_.clear(std::memory_order_release);
}

}  // namespace halo::models::qwen4exp::serve
