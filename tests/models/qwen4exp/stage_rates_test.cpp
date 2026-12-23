// tests/models/qwen4exp/stage_rates_test.cpp - the batch window's staged-share count from the measured rates.
#include "halo/core/expert_stage.hpp"

#include <cstdint>
#include <cstdio>

using halo::core::kStageMinLinkGbps;
using halo::core::staged_experts_for;

int main() {
    constexpr int64_t blob = 2720104;   // the reference machine's mean missed expert
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++bad;
        }
    };

    check(staged_experts_for(0, 74.0, 24.0, blob, 16) == 0, "no misses stages none");
    check(staged_experts_for(50, 74.0, 6.8, blob, 16) == 0, "a 6.8 GB/s link stages none");
    check(staged_experts_for(50, 74.0, kStageMinLinkGbps - 0.1, blob, 16) == 0, "a link below the floor stages none");
    check(staged_experts_for(50, 74.0, kStageMinLinkGbps, blob, 16) > 0, "the floor itself is allowed");

    const int fast = staged_experts_for(50, 74.0, 24.0, blob, 16);
    const int slow = staged_experts_for(50, 74.0, 12.0, blob, 16);
    check(fast > 0, "a fast link stages some of 50 misses");
    check(fast <= 16, "the slot cap holds");
    check(slow <= fast, "a slower link never stages more");
    check(staged_experts_for(50, 74.0, 24.0, blob, 4) <= 4, "a small slot table caps the count");
    check(staged_experts_for(50, 20.0, 24.0, blob, 16) >= fast, "a slower pool stages at least as many");

    if (bad == 0) std::printf("stage_rates_test: ok\n");
    return bad == 0 ? 0 : 1;
}
