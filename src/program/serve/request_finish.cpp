// src/program/serve/request_finish.cpp - request complete operations.
#include "prompt_parts.hpp"
#include "request.hpp"

namespace halo::program::serve {

// the VRAM share of the experts looked up while decoding; experts a bus copy or another GPU served are in neither
// count, so that share is said beside it
void Request::report_expert_counts(const DoneCounts& dc) const {
    if (dc.lookups <= 0) return;
    char off[160] = "";
    if (dc.offloaded > 0)
        std::snprintf(off, sizeof off, "; %lld more read by the GPU over PCIe or from another GPU (%.1f%% of "
                      "all %lld routed)", (long long) dc.offloaded,
                      100.0 * (double) dc.offloaded / (double) (dc.lookups + dc.offloaded),
                      (long long) (dc.lookups + dc.offloaded));
    halo::log::info("halo serve", "decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)%s",
                      100.0 * (double) dc.hits / (double) dc.lookups, (long long) dc.hits, (long long) dc.lookups, off);
}

void Request::start_slot(BSlot& sl) {
    slot_set_sampling(runtime_.admit_slot);
    const bool pending_stop = sl.stop;
    sl = BSlot{};
    sl.active = true;
    sl.stop = pending_stop;
    sl.pen_n = req_sp.penalty_last_n;
    sl.max_new = runtime_.admit_max_new;
    slot_init(sl);
    sl.x = x;
    sl.p = p;
    sl.produced = produced_n;
    sl.t0 = Clock::now();
    sl.cvec = runtime_.cvec_cached;
    sl.lp_top = req_logprobs;
    sl.guard = std::move(gguard);
}

Flow Request::queue_prompt() {
    const int b = runtime_.admit_slot;
    BSlot& sl = runtime_.bs[(size_t) b];
    if (in_slot) slot_state_back(b);
    if (!slot_draft_keep(b, read_from)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    p = n - 1;
    x = ids32.back();
    ids32.pop_back();
    runtime_.live = std::move(ids32);
    runtime_.live_ok = false;
    start_slot(sl);
    sl.ids = std::move(runtime_.live);
    sl.checks = std::move(runtime_.checks);
    sl.read_at = read_from;
    sl.read_root = root_at;
    sl.read_tail = tail_at;
    sl.read_turn = turn_at;
    sl.read_check = runtime_.o.prompt_cache > 0 ? runtime_.pp_next_check : 0;
    if (!leave_view()) return Flow::error;
    runtime_.admit_slot = -1;
    std::printf("BADM %d 2 %lld %lld\n", b, (long long) n, (long long) resume);
    std::fflush(stdout);
    return Flow::next;
}

Flow Request::complete() {
    decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (const Flow flow = complete_begin(); flow != Flow::proceed) return flow;
    if (req_score) {
        // teacher-forced scoring never publishes its prompt or continuation to the conversation cache
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        runtime_.live_ok = false;
    } else if (!cancelled) {
        // a prompt stopped halfway leaves the session somewhere between two chunks: nothing to continue from
        // (the checkpoints taken while reading it are still good)
        runtime_.live.swap(consumed);
        runtime_.live_imgs = runtime_.imgs_below(runtime_.req_imgs, (int64_t) runtime_.live.size());
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
    }
    runtime_.ckd_finish();
    // A stopped read still owns the cells before its completed checkpoints. Rewind its running state before its
    // slot keeps them, rather than holding those checkpoints with an invalid live conversation (which no park moves out).
    if (cancelled && yielded_at < 0 && runtime_.o.prompt_cache > 0) {
        if (const ConvCheckpoint* c = stopped_prompt_checkpoint(runtime_.checks)) {
            if (!checkpoint_mount(*c)) {
                halo::log::warn("halo serve", "restoring a stopped prompt checkpoint failed (%s); the slot's prefix is dropped",
                                  runtime_.err.c_str());
                runtime_.err.clear();
                runtime_.live.clear();
                runtime_.live_imgs.clear();
                runtime_.live_ok = false;
                runtime_.checks.clear();
            } else {
                runtime_.live = c->ids;
                runtime_.live_imgs = c->imgs;
                runtime_.live_ok = true;
            }
        }
    }
    const DoneCounts dc = done_counts();
    // the prompt tokens this request read - all the fresh ones, or as far as the prompt pass got when a cancel
    // stopped it part-way
    fresh = n - resume;
    read_n = cancelled ? std::clamp<int64_t>(runtime_.pp_reached - resume, 0, fresh) : fresh;
    // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> [hits] [lookups]
    //      [RAM blobs] [file blobs] [file MB]   (file tiers; appended, so an older server reads the rest)
    //      [prompt tokens read]   (fewer than <prompt> - <reused> when a cancel stopped the read)
    //      [offloaded]   (the decode's routed experts the GPU read over PCIe or another GPU computed;
    //                    not in [lookups])
    ram_out = runtime_.ram_stop.load() || !kv_stop.empty();
    if (!kv_stop.empty()) {
        halo::log::warn("halo serve", "request stopped after %lld tokens: %s", (long long) produced_n,
                          kv_stop.c_str());
        std::printf("ERR %s\n", kv_stop.c_str());
    } else if (ram_out) {
        // the client gets the reason as the request's error; the engine stays up for the next request
        uint64_t avail = 0, floor = 0;
        halo::platform::MemoryStalls stalls;
        (void) halo::platform::ram_guard_level(&avail, &floor, &stalls);
        // what the engine grew by since it was ready, and what the rest of the drop in free RAM went to
        const uint64_t rss = (uint64_t) halo::platform::process_memory().rss_mib << 20;
        const uint64_t own = rss > runtime_.ready_rss ? rss - runtime_.ready_rss : 0;
        const uint64_t drop = runtime_.ready_avail > avail ? runtime_.ready_avail - avail : 0;
        const std::string msg = halo::platform::ram_stop_message(avail, floor, halo::platform::kRamHardFloor,
                                                                   stalls, drop > own ? drop - own : 0, own);
        halo::log::error("halo", "%s", msg.c_str());
        std::printf("ERR %s\n", msg.c_str());
    }
    if (!ram_out && yielded_at >= 0) std::printf("YIELDED %d %lld\n", yielded_slot, (long long) yielded_at);
    if (!ram_out) std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld\n",
                (long long) produced_n,
                (long long) n, prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                (long long) resume, (long long) dc.hits, (long long) dc.lookups,
                (long long) dc.ram_blobs, (long long) dc.file_blobs, dc.file_mb, (long long) read_n,
                (long long) dc.offloaded);
    std::fflush(stdout);
    // no swap stays in flight between requests: the last round's copies land once the reply is out
    if (!tiers_settle()) {
        std::printf("ERR an adaptive refill failed\n");
        return Flow::error;
    }
    if (runtime_.admit_slot >= 0) {   // --batch: BADM <slot> <1 = continues in the batch windows | 0 = done>
        BSlot& sl = runtime_.bs[(size_t) runtime_.admit_slot];
        bool cont = ram_out ? false : in_slot ? !cancelled && (int64_t) runtime_.live.size() == p
                            : !cancelled && produced_n == 1 && runtime_.admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                              (int64_t) runtime_.live.size() == p;
        const auto tc0 = Clock::now();
        // the draft layer's cell for the prompt's last token (it pairs with the first generated one), then its K/V
        if (cont && !in_slot && !admit_draft()) {
            halo::log::error("halo serve", "batch admission failed: %s", runtime_.err.c_str());
            cont = false;
        }
        if (cont && in_slot) {   // the slot holds the prompt already; only its draft K/V is staged
            slot_state_back(runtime_.admit_slot);
            if (!slot_draft_keep(runtime_.admit_slot, (int64_t) runtime_.live.size())) {
                halo::log::error("halo serve", "batch admission failed: %s", runtime_.err.c_str());
                cont = false;
            }
        } else if (cont && !runtime_.copy_to_slot(runtime_.admit_slot, runtime_.live, runtime_.err)) {
            halo::log::error("halo serve", "batch admission failed: %s", runtime_.err.c_str());
            sl.cached = false;   // its sessions may be half written
            cont = false;
        }
        if (cont) {
            if (runtime_.slot0_solo() && runtime_.admit_slot == 0) runtime_.live_ok = false;   // the batch windows move the state on
            start_slot(sl);
            const size_t taken_tokens = runtime_.live.size();
            // An in-place session keeps the entire validated chain, including the short-tail anchor.
            if (short_read_limit() > 0 && runtime_.o.prompt_cache >= 3) sl.checks.swap(runtime_.checks);
            // For copied sessions, transfer only the longest and shortest valid checkpoints.
            const size_t none = runtime_.checks.size();
            size_t best_i = none, root_i = none;
            for (size_t i = 0; i < runtime_.checks.size(); ++i) {
                const ConvCheckpoint& c = runtime_.checks[i];
                // A slot that starts decoding in the batch still holds exactly the prompt checkpoint.
                if (c.ids.size() <= taken_tokens &&
                    halo::core::conversation_ids_equal(c.ids.data(), c.ids.size(), runtime_.live.data())) {
                    if (best_i == none || c.ids.size() > runtime_.checks[best_i].ids.size()) best_i = i;
                    if (root_i == none || c.ids.size() < runtime_.checks[root_i].ids.size()) root_i = i;
                }
            }
            const bool move_root = root_i != none && root_i != best_i;
            const bool move_best = best_i != none;
            if (move_root) sl.checks.push_back(std::move(runtime_.checks[root_i]));
            if (move_best) sl.checks.push_back(std::move(runtime_.checks[best_i]));
            if (move_root || move_best) {
                const size_t removed = (move_root ? 1 : 0) + (move_best ? 1 : 0);
                std::vector<ConvCheckpoint> rest;
                rest.reserve(runtime_.checks.size() - removed);
                for (size_t i = 0; i < runtime_.checks.size(); ++i)
                    if (!((move_root && i == root_i) || (move_best && i == best_i)))
                        rest.push_back(std::move(runtime_.checks[i]));
                runtime_.checks = std::move(rest);
            }
            if (in_slot) {
                sl.ids = std::move(runtime_.live);
                sl.imgs = std::move(runtime_.live_imgs);
            } else {
                sl.ids = runtime_.live;
                sl.imgs = runtime_.live_imgs;
            }
            halo::log::info("halo batch", "slot %d takes %lld tokens (copied in %.1f ms)", runtime_.admit_slot,
                         (long long) taken_tokens, std::chrono::duration<double, std::milli>(Clock::now() - tc0).count());
        } else if (!sl.partial) {
            sl.stop = false;
        }
        if (!ram_out)   // (after ERR the server reads no BADM)
            std::printf("BADM %d %d\n", runtime_.admit_slot, cont ? (in_slot ? 2 : 1) : 0);   // 2: no token yet
        std::fflush(stdout);
        runtime_.admit_slot = -1;
    }
    if (solo_req) {   // the conversation stays in the slot it ran in
        slot_state_back(slot_b);
        if (yielded_at < 0) {   // (a read that gave way was parked in the slot already)
            BSlot& sb = runtime_.bs[(size_t) slot_b];
            sb = BSlot{};
            sb.ids = runtime_.live;
            sb.cvec = runtime_.cvec_cached;
            sb.imgs = runtime_.live_imgs;
            sb.cached = runtime_.live_ok && runtime_.o.prompt_cache > 0;
            sb.idle_busy = runtime_.busy_now();
            if (sb.cached) sb.checks = std::move(runtime_.checks);
            if (sb.cached && !slot_draft_keep(slot_b, (int64_t) runtime_.live.size())) {
                runtime_.err.clear();
                sb.cached = false;
            }
        }
    }
    if (!leave_view()) return Flow::error;
    if (cancelled)
        std::snprintf(read_txt, sizeof(read_txt), "%lld of %lld", (long long) read_n, (long long) fresh);
    else
        std::snprintf(read_txt, sizeof(read_txt), "%lld", (long long) fresh);
    halo::log::info("halo serve", "prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), "
                         "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                 (long long) n, (long long) resume, read_txt, prompt_ms,
                 prompt_ms > 0 ? 1000.0 * read_n / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                 decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0, (long long) draft_accepted,
                 (long long) draft_offered, runtime_.checks.size(), cancelled ? " (cancelled)" : "");
    report_request(dc);

    return Flow::next;
}

bool Request::leave_view() {
    if (!in_slot) {
        runtime_.solo_idle_busy = runtime_.busy_now();
        return true;
    }
    if (!slot_leave()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return false;
    }
    runtime_.solo_out = nullptr;
    runtime_.live = std::move(solo_book.live);
    runtime_.live_imgs = std::move(solo_book.live_imgs);
    runtime_.live_ok = solo_book.live_ok;
    runtime_.cvec_cached = solo_book.cvec;
    runtime_.checks = std::move(solo_book.checks);
    if (solo_moved) {
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.live_ok = false;
        runtime_.checks.clear();
    }
    runtime_.solo_draft_back(!solo_moved);
    return true;
}

}  // namespace halo::program::serve
