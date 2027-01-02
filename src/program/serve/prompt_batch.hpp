#pragma once

#include "state.hpp"
#include "halo/protocol.hpp"

namespace halo::program::serve {

struct PromptBatch {
    // A bounded prefill schedule: while at least one slot is decoding (an active decoder), a prefill read takes
    // at most kPrefillRowCap rows, and the decoders earn a decode slice after that read equal to 12.5% of the
    // read's elapsed time. With no active decoder the full prompt-batch budget applies.
    static constexpr int kPrefillRowCap = 6144;
    static constexpr int kDecodeSlicePermille = 125;   // 12.5% of the prefill read time

    static constexpr int prefill_rows(int budget, bool active_decoders) {
        return active_decoders ? std::min(budget, kPrefillRowCap) : budget;
    }
    static constexpr Clock::duration decode_slice(Clock::duration prefill_elapsed) {
        return prefill_elapsed * kDecodeSlicePermille / 1000;
    }

    std::vector<Runtime::PromptSlice> reads;
    bool prefill_first = false;  ///< schedule prompt reads one step at a time beside decode windows

    struct Incumbent { size_t slot; Clock::time_point started; };
    std::vector<Incumbent> incumbents;
    Clock::duration remaining{};

    void decoded(Clock::duration elapsed) {
        if (remaining > Clock::duration{}) remaining -= elapsed;
    }

    template<class Engine>
    bool step(Engine& engine) {
        Runtime& rt = engine;
        auto& slots = rt.bs;
        if (std::none_of(slots.begin(), slots.end(), [](const auto& sl) { return sl.read_at >= 0; })) {
            incumbents.clear();
            return true;
        }
        const auto start = Clock::now();
        const auto stop_read = [&](int b, const char* reason) {
            engine.end_prompt(b);
            slots[(size_t) b] = Runtime::BSlot{};
            halo::protocol::emit("BDONE %d 0 %s 0 0 0\n", b, reason);
        };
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
                if (prefill_first && (sl.stop || critical || rt.stdin_lost.load())) {
                    rt.finish_slot(b, critical ? "ram" : "cancel");
                    continue;
                }
                decoding = true;
                starting |= sl.produced < 64;
                yield |= start < sl.read_after;
            } else if (sl.stop || critical || rt.stdin_lost.load()) {
                stop_read(b, critical ? "ram" : "cancel");
            } else {
                int64_t end = sl.p;
                for (int64_t mark : {sl.read_root, sl.read_tail, sl.read_turn, sl.read_check})
                    if (mark > sl.read_at) end = std::min(end, mark);
                reads.push_back({b, (int) (end - sl.read_at)});
            }
        }
        if (reads.empty()) { incumbents.clear(); return true; }
        if (yield && !prefill_first) return true;
        if (prefill_first && remaining > Clock::duration{}) {
            // An incumbent decoder that waited through the last prefill keeps its decode slice.
            for (const auto& old : incumbents) {
                if (old.slot >= slots.size()) continue;
                const auto& sl = slots[old.slot];
                if (sl.decoding() && sl.t0 == old.started) return true;
            }
        }
        int left = (int) reads.size();
        int budget = prefill_rows(engine.prompt_batch_rows(), prefill_first && decoding);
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
        const auto before = Clock::now();
        const auto result = engine.read_prompts(reads);
        if (!result.ok()) {
            if (!result.ram_limit(reads.size())) {
                rt.err = result.message;
                return false;
            }
            // No input in this pass advanced. Keep peers at their own read positions.
            const int b = reads[(size_t) result.batch_index].slot;
            halo::log::warn("halo batch", "slot %d prompt refused: %s", b, result.message.c_str());
            stop_read(b, "ram");
            return true;
        }
        const auto now = Clock::now();
        incumbents.clear();
        if (prefill_first && decoding) {
            // Only a stream that waited through the read earns a decode slice.
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].decoding()) incumbents.push_back({i, slots[i].t0});
            remaining = decode_slice(now - before);
        } else if (decoding && !prefill_first) {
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
        const bool pending = std::any_of(slots.begin(), slots.end(), [](const auto& sl) { return sl.active && sl.read_at >= 0; });
        if (!pending) incumbents.clear();
        return true;
    }
};

}  // namespace halo::program::serve
