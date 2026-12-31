#pragma once

#include "state.hpp"
#include "halo/protocol.hpp"

namespace halo::program::serve {

struct PromptBatch {
    std::vector<Runtime::PromptSlice> reads;
    bool prefill_first = false;    ///< drain scheduled reads before decode windows
    bool prefill_pending = false;  ///< the last step left scheduled reads to drain

    template<class Engine>
    bool step(Engine& engine) {
        Runtime& rt = engine;
        auto& slots = rt.bs;
        prefill_pending = false;
        if (std::none_of(slots.begin(), slots.end(), [](const auto& sl) { return sl.read_at >= 0; })) return true;
        const auto start = Clock::now();
        const bool critical = halo::platform::ram_guard_level() == halo::platform::RamLevel::Critical;
        bool decoding = false, starting = false, yield = false;
        // Keep the mapped workspace with its current lead even when a lower slot joins.
        const int first = reads.empty() ? 0 : reads.front().slot;
        reads.clear();
        for (int i = 0; i < (int) slots.size(); ++i) {
            const int b = (first + i) % (int) slots.size();
            auto& sl = slots[(size_t) b];
            if (!sl.active) continue;
            if (sl.decoding()) {
                decoding = true;
                starting |= sl.produced < 64;
                yield |= start < sl.read_after;
            } else if (sl.stop || critical || rt.stdin_lost.load()) {
                engine.end_prompt(b);
                sl = Runtime::BSlot{};
                halo::protocol::emit("BDONE %d 0 %s 0 0 0\n", b, critical ? "ram" : "cancel");
            } else {
                int64_t end = sl.p;
                for (int64_t mark : {sl.read_root, sl.read_tail, sl.read_turn, sl.read_check})
                    if (mark > sl.read_at) end = std::min(end, mark);
                reads.push_back({b, (int) (end - sl.read_at)});
            }
        }
        if (reads.empty() || (yield && !prefill_first)) return true;
        int left = (int) reads.size();
        int budget = engine.prompt_batch_rows();
        if (budget < left) { rt.err = "insufficient prompt rows for the active slots"; return false; }
        // Give unused rows to longer reads regardless of which slot owns the next checkpoint.
        const int lead = reads.front().slot;
        std::sort(reads.begin(), reads.end(), [](const auto& a, const auto& b) { return a.rows < b.rows; });
        int total = 0;
        for (auto& part : reads) {
            part.rows = std::min(part.rows, (budget - total) / left--);
            total += part.rows;
        }
        const auto owner = std::find_if(reads.begin(), reads.end(), [lead](const auto& p) { return p.slot == lead; });
        std::iter_swap(reads.begin(), owner);
        if (!engine.read_prompts(reads)) return false;
        const auto now = Clock::now();
        if (decoding && !prefill_first) {
            const auto after = now + (now - start) / Runtime::decode_divisor(reads.size(), starting);
            for (auto& sl : slots) if (sl.decoding()) sl.read_after = after;
        }
        for (const auto& part : reads) {
            auto& sl = slots[(size_t) part.slot];
            sl.read_at += part.rows;
            const bool root = sl.read_at == sl.read_root;
            const bool tail = sl.read_at == sl.read_tail, turn = sl.read_at == sl.read_turn;
            const bool periodic = sl.read_at == sl.read_check;
            if (root || tail || turn || (periodic && sl.read_at < sl.p)) {
                ConvCheckpoint ck;
                ck.ids.assign(sl.ids.begin(), sl.ids.begin() + sl.read_at);
                ck.source = root ? ConvCheckpoint::kRoot : tail ? ConvCheckpoint::kTail :
                            turn ? ConvCheckpoint::kTurnEnd : ConvCheckpoint::kPeriodic;
                if (!engine.save_prompt(part.slot, ck)) return false;
                rt.ckd_finish();
                rt.checks.swap(sl.checks);
                rt.keep_check(std::move(ck));
                rt.checks.swap(sl.checks);
            }
            if (tail) sl.read_check = 0;
            else if (periodic) sl.read_check += rt.o.prompt_cache_every;
            halo::protocol::emit("BR %d %lld %.1f\n", part.slot, (long long) sl.read_at,
                                 std::chrono::duration<double, std::milli>(now - sl.t0).count());
            if (sl.read_at == sl.p) {
                engine.end_prompt(part.slot);
                sl.read_at = -1;
                sl.t0 = Clock::now();
            }
        }
        if (reads.size() > 1) halo::log::info("halo batch", "prefill %zu slots, %d rows", reads.size(), total);
        halo::core::progress_beat();
        if (prefill_first)
            prefill_pending = std::any_of(slots.begin(), slots.end(), [](const auto& sl) {
                return sl.active && sl.read_at >= 0;
            });
        return true;
    }
};

}  // namespace halo::program::serve
