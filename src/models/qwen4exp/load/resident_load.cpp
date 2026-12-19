#include "halo/core/start_refusal.hpp"
#include "halo/models/qwen4exp/shared_names.hpp"
#include "context.hpp"

namespace halo::models::qwen4exp::generate {

int resident_load(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& ss = *context.ss;
    auto& src = *context.src;
    auto& srcp = *context.srcp;
    auto& auto_resident_bytes = *context.auto_resident_bytes;
    auto& xcache = *context.xcache;
    auto& kv_tail_slots = *context.kv_tail_slots;
    auto& cache_fill_bytes = *context.cache_fill_bytes;
    auto& measure_pinned_share = context.measure_pinned_share;
    auto& lend_pct_for_share = context.lend_pct_for_share;
    auto& auto_lend_pct = *context.auto_lend_pct;
    auto& kMaxAutoChunk = *context.kMaxAutoChunk;
    auto& auto_ceiling = *context.auto_ceiling;
    auto& adapt_fast_on = *context.adapt_fast_on;
    auto& lend_from = *context.lend_from;

    // ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): the experts the GPU cache does not
    // hold are copied from the experts section into RAM once, so no decode or prompt step reads the file (the plain mmap
    // mode reads them through the OS file cache, which a small-RAM PC keeps giving back to the SSD).  Built here,
    // after the prompt path's lend plan is known: the slots it may lend (the cache's last ones) have their experts
    // streamed during a prompt and copied back after it, so those are kept in RAM too as far as RAM allows.  The
    // bytes are the file's bytes and the placement is the same, so the answers are the plain mmap mode's; the
    // share-of-pinned figure above (which sizes the prompt path) is left as the mmap mode's for the same reason.
    if (o.resident_cpu_experts) {
        // the RAM copy is sized from the available RAM: without a reading the experts would silently stay in the file
        if (halo::platform::HostMemory hm; !halo::platform::host_available_memory(hm))
            return fatal_start_error(
                "cannot determine the available RAM (no MemAvailable in /proc/meminfo, or a malformed cgroup memory "
                "limit or memory.stat), which the resident RAM mode (--resident-experts) sizes its copy of the "
                "experts from");
        if (adapt_fast_on) src.set_spares(o.adapt_swaps * kSatBoost);
        // the copy leaves the reserve free (or the legacy headroom, when larger), and the driver's tracking of the
        // buffers whose RAM is held for them
        const uint64_t reserve = halo::core::plan_reserve(halo::platform::ram_reserve());
        uint64_t resident_headroom =
            std::max(o.resident_headroom, reserve) + halo::core::pin_tracking_bytes(halo::core::host_plan_bytes());
        // the adaptive swaps' exchange buffers, before the copy reads the free memory
        if (o.adapt_every > 0 && o.adapt_swaps > 0 && !adapt_fast_on &&
            !src.reserve_exchanges(std::min<int64_t>(o.adapt_swaps, 96), err)) {
            halo::log::error("halo", "CPU expert residency: %s", err.c_str());
            return 1;
        }
        // The experts no GPU tier holds, and the RAM there is for them: when the copy cannot hold them all, the rest
        // are read from the file through the OS file cache, which keeps its floor free beside the reserve.  Every
        // host buffer the engine takes later is allocated or held by now, so the copy takes what is above that, less
        // the driver's tracking of its own pages.
        src.set_file_cache(*context.file_cache);
        {
            const uint64_t gpu_held = std::min(expert_total_bytes, cache_fill_bytes);
            const uint64_t complement = expert_total_bytes - gpu_held;
            halo::platform::HostMemory hm;
            const uint64_t avail = halo::platform::host_available_memory(hm) ? hm.available : 0;
            const uint64_t cache_keep =
                halo::core::file_cache_keep(avail, resident_headroom, o.resident_pin, complement, *context.file_cache);
            resident_headroom += cache_keep;
            const uint64_t room = halo::core::ram_tier_room(avail, resident_headroom, o.resident_pin);
            const uint64_t copy =
                std::min({o.resident_budget > 0 ? o.resident_budget : auto_resident_bytes, complement, room});
            const uint64_t file_bytes = complement - copy;
            if (avail > 0 && file_bytes > 0) {
                constexpr double kGiB = 1073741824.0;
                if (o.resident_budget > 0 && o.resident_budget > room) {
                    return fatal_start_error(halo::core::refuse_settings(
                        "--resident-budget-gib " + gib_text(o.resident_budget) + " too high: " + gib_text(avail) +
                        " GiB free, " + gib_text(resident_headroom) + " GiB reserve, file cache and the driver's page "
                        "tracking; max " +
                        gib_text(room)));
                }
                halo::log::info("halo generate", "RAM floor %.1f GiB (%.1f file cache) of %.1f GiB free, %.1f GiB "
                                     "experts on SSD, RAM copy <= %.1f GiB", (double) (avail - room) / kGiB,
                                  (double) cache_keep / kGiB, (double) avail / kGiB, (double) file_bytes / kGiB,
                                  (double) (o.resident_budget > 0 ? std::min(o.resident_budget, room) : room) / kGiB);
            }
        }
        const std::vector<std::pair<int32_t, int32_t>> gpu_only;
        bool resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, gpu_only, lend_from, resident_headroom,
                                                    o.resident_budget, &profile);
        std::string whole_err;
        if (!resident_ok && o.resident_soft) {
            // the whole complement does not fit - keep what does, the hottest by the profile, through the budget
            // path (sized by the RAM alone) instead of none: the misses outside it read the same file bytes the mmap
            // fallback reads, so the answers are unchanged.  Nothing pinned: the fallback below.
            whole_err = err;
            resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, gpu_only, -1, resident_headroom,
                                                   halo::core::FileExpertSource::kResidentWhatFits, &profile);
            if (resident_ok) {
                halo::log::warn("halo generate", "the whole complement does not fit in RAM (%s); the hottest %.2f GiB "
                                     "are kept in RAM", whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
            }
            else
                err = whole_err + "; " + err;
        }
        if (resident_ok && o.prefill_auto_fit && lend_from >= 0) {
            // A lent slot whose expert the complement holds is refilled from RAM; the others are read from the file.
            // Allow the backed slots plus a fixed amount of file reading per prompt.  Those reads are evictable page
            // cache that the refill passes through once, so two chunks' worth are funded; the read-time cap
            // (kMaxAutoChunk) bounds the chunk, so the ceiling stops there too.
            const int64_t allow = std::max<int64_t>(0, src.resident_lent_slots() - kv_tail_slots) +
                                  (int64_t) (2 * halo::platform::kPromptFileReadBytes / std::max<uint64_t>(1, halo::kernels::cpu::expert_layout().max_blob));
            auto_ceiling = std::max<int64_t>(8192, engine_local::biggest_chunk(std::min<int64_t>(auto_ceiling, kMaxAutoChunk),
                                                                 [&](int64_t t) { return serve_loans::lend_slots(xcache, g, ss, t) <= allow; }));
        }
        if (resident_ok) {
            if (o.serve) halo::platform::watch_resident_ram(true, src.resident_bytes());
            halo::log::info("halo generate", "resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                                 "cache; adaptive swaps %s",
                         (double) src.resident_bytes() / 1073741824.0,
                         src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                         (long long) xcache.resident(),
                         o.adapt_every > 0 && o.adapt_swaps > 0 ? "exchange them with the GPU cache (no file reads)"
                                                                : "off");
            measure_pinned_share();   // the loans sized from here on see the pinned complement
            auto_lend_pct = lend_pct_for_share();
            if (o.prefill_auto)
                halo::log::info("halo generate", "prompt path lends at most %lld%% of the cache (%.0f%% of the expert "
                                     "bytes pinned)", (long long) auto_lend_pct,
                             100.0 * halo::prefill::Prefill::pinned_share());
        } else if (o.resident_soft) {
            halo::log::warn("halo generate", "the resident RAM mode does not fit (%s)", err.c_str());
        } else if (o.resident_budget > 0) {
            // a RAM budget that cannot be kept is not a reason to stop - the experts it would have held are read from
            // the files like the ones outside it (pin_cache_complement leaves nothing half-built)
            halo::log::warn("halo generate", "the RAM budget (--resident-budget-gib) cannot be kept (%s)",
                         err.c_str());
        } else {
            halo::log::error("halo generate", "%s", halo::core::refuse_settings("CPU expert residency: " + err).c_str());
            return 1;
        }
    }
    // experts no RAM tier holds (none was asked for, or the RAM is short) are read from the file when needed
    if (srcp == &src && !src.complement_ready() && expert_total_bytes > cache_fill_bytes) {
        halo::core::LoadProgress::skipped(expert_total_bytes - cache_fill_bytes);
        halo::core::LoadProgress::plan("ram", 0);
    }
    // the largest chunk a read alone takes now (the loan's chunk follows the slots left: see relend)
    auto read_cap = [&]() -> int64_t {
        return o.prefill_auto_fit ? std::min<int64_t>(o.prefill_chunk, kMaxAutoChunk) : o.prefill_chunk;
    };
    context.read_cap = read_cap;
    return dispatch(context);
}

}
