// tests/models/mistral5/graph_plan_test.cpp - the capture/replay/skip state machine and key composition for the
// single-token GDP graph replay (branches/halo-mistral/GDP-GRAPH.md). Host only.
#include "models/mistral5/graph_plan.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;

    // The first capturable decode row captures, the next replays.
    check(graph_plan_decision(true, 1, true, false, false, false, false, false) == GraphPlan::kCapture,
          "the first single-row decode call captures");
    check(graph_plan_decision(true, 1, true, false, false, false, true, false) == GraphPlan::kReplay,
          "a later single-row decode call replays");

    // Single-row calls that are not decode-window forwards never touch the graph (review point 1): prefill's
    // last chunk and prefill_embeddings run one row with is_decode false.
    check(graph_plan_decision(false, 1, true, false, false, false, true, false) == GraphPlan::kSkip,
          "a one-row prefill call skips the graph even with a capture stored");
    check(graph_plan_decision(true, 1, false, false, false, false, true, false) == GraphPlan::kSkip,
          "a decode call without logits skips");
    check(graph_plan_decision(true, 2, true, false, false, false, true, false) == GraphPlan::kSkip,
          "a multi-row window skips");
    check(graph_plan_decision(true, 1, true, true, false, false, true, false) == GraphPlan::kSkip,
          "a profiling run skips (the experiment excludes profiling)");
    check(graph_plan_decision(true, 1, true, false, true, false, true, false) == GraphPlan::kReplay,
          "a hidden-state request replays: no caller reads hidden outside the graph");
    check(graph_plan_decision(true, 1, true, false, false, true, true, false) == GraphPlan::kSkip,
          "a row-checkpoint call skips");

    // A poisoned session disables graphs entirely; the direct path keeps running.
    check(graph_plan_decision(true, 1, true, false, false, false, true, true) == GraphPlan::kSkip,
          "a capture failure disables graphs for the session");

    // The key covers every baked dimension: layer, KV format and the tensor-core flag.
    check(graph_plan_key(0, false, false) != graph_plan_key(1, false, false), "distinct layers get distinct keys");
    check(graph_plan_key(3, false, false) != graph_plan_key(3, true, false), "the KV format changes the key");
    check(graph_plan_key(3, false, false) != graph_plan_key(3, false, true), "bf16_tc_on() changes the key");
    check(graph_plan_key(41, true, true) == graph_plan_key(41, true, true), "equal dimensions give equal keys");

    // Exhaustive key distinctness: a key that dropped the layer index or either flag, or whose bit fields
    // overlapped, would collide somewhere in this loop over every GDP layer (kGdpLayers = 32, model.cpp) and
    // both flags.
    {
        uint64_t keys[128];
        int n = 0;
        for (int layer = 0; layer < 32; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int tc = 0; tc < 2; ++tc) keys[n++] = graph_plan_key(layer, kv != 0, tc != 0);
        bool distinct = true;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                if (keys[i] == keys[j]) distinct = false;
        check(n == 128, "the key sweep covers all 32 GDP layers and both flags");
        check(distinct, "all 128 layer and flag keys are distinct");
    }

    // The bit layout through the public constants: each flag owns one bit and the layer bits stay below
    // the first flag bit.
    {
        check(graph_plan_key(0, true, false) == (uint64_t(1) << kGraphKvFp8Bit),
              "graph_plan_key(0, true, false) sets exactly the KV bit");
        check(graph_plan_key(0, false, true) == (uint64_t(1) << kGraphTcBit),
              "graph_plan_key(0, false, true) sets exactly the TC bit");
        check((graph_plan_key((1 << kGraphKvFp8Bit) - 1, false, false) >> kGraphKvFp8Bit) == 0,
              "layer bits stay below the KV bit");
    }

    // The decision state machine: only a single-row decode-window call with logits capture or replay.
    {
        using GraphPlan::kCapture;
        using GraphPlan::kReplay;
        using GraphPlan::kSkip;
        auto decide = [](bool is_decode, int T, bool logits, bool profiling, bool hidden, bool save,
                         bool seen, bool poisoned) {
            return graph_plan_decision(is_decode, T, logits, profiling, hidden, save, seen, poisoned) ==
                   kReplay
                       ? 2
                       : (graph_plan_decision(is_decode, T, logits, profiling, hidden, save, seen, poisoned) ==
                                  kCapture
                              ? 1
                              : 0);
        };
        check(decide(true, 1, true, false, false, false, false, false) == 1,
              "first single-row decode row with logits captures");
        check(decide(true, 1, true, false, false, false, true, false) == 2, "a seen key replays");
        check(decide(false, 1, true, false, false, false, true, false) == 0,
              "control: prefill's single-row call never replays (is_decode gate)");
        check(decide(true, 4, true, false, false, false, true, false) == 0,
              "control: a multi-row call never replays");
        check(decide(true, 1, false, false, false, false, true, false) == 0,
              "control: no-logits row never replays");
        check(decide(true, 1, true, true, false, false, true, false) == 0,
              "control: profiling runs never replay");
        check(decide(true, 1, true, false, true, false, true, false) == 2,
              "need_hidden runs replay");
        check(decide(true, 1, true, false, false, true, true, false) == 0,
              "control: save_state rows never replay");
        check(decide(true, 1, true, false, false, false, true, true) == 0,
              "control: a poisoned session never replays again");
    }

    if (failures) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
