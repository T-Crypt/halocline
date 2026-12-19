// tests/models/mistral5/prefill_rows_test.cpp - the prefill block choice rule (PREFILL-BUDGET.md). Host-only.
#include "models/mistral5/prefill_budget.hpp"

#include <cstdio>
#include <cstddef>

using namespace halo::models::mistral5;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

constexpr size_t kMiB = 1ull << 20;
constexpr size_t kRow = 64 * kMiB;
constexpr size_t kFixed = 1024 * kMiB;
constexpr size_t kReserve = 700 * kMiB;
constexpr size_t kBlob = 3342336;
constexpr int kLayers = 46;
constexpr int kCap = 512;
constexpr size_t kMinCache = 96ull * kLayers * kBlob;

size_t free_fits(int rows, size_t extra) { return kFixed + (size_t) rows * kRow + kReserve + kMinCache + extra; }

int pick(size_t free_at_start, bool bias) {
    return pick_prefill_rows(free_at_start, kFixed, kRow, kReserve, kMinCache, kBlob, kLayers, kCap, 256, 2048, bias);
}

}  // namespace

int main() {
    // The control ladder takes the largest block that fits, at both sides of the fit boundary.
    check(pick(free_fits(2048, 0), false) == 2048, "the control takes 2048 when it fits exactly");
    check(pick(free_fits(2048, 0) - 1, false) == 1024, "one byte under the fit drops the control to 1024");

    // No block fits the floor: the fallback is the smallest block, like the current code.
    check(pick(0, false) == 256, "no fit falls back to the smallest block");
    check(pick(0, true) == 256, "the fallback is the same for the cache-biased policy");

    // The cache-biased policy takes a smaller block only when it predicts strictly more slots per layer.
    // With 900 MiB spare above 2048 rows, 2048 predicts 96..512-ish slots; smaller blocks predict the cap.
    const size_t spare = 900 * kMiB;
    check(predicted_slots_per_layer(free_fits(2048, spare), kFixed, kRow, 2048, kReserve, kBlob, kLayers, kCap) <
              predicted_slots_per_layer(free_fits(2048, spare), kFixed, kRow, 1024, kReserve, kBlob, kLayers, kCap),
          "the smaller block predicts more slots per layer");
    check(pick(free_fits(2048, spare), true) == 1024,
          "the biased choice keeps the largest block that reaches the best slot count (the cap)");
    check(pick(free_fits(2048, spare), false) == 2048, "the control ignores slots entirely");

    // A tie keeps the larger block: equal predicted slots must not cost prefill speed.
    const size_t big_blob = 1ull << 37;  // larger than any free-after here: every prediction ties at 0 slots
    const size_t tie_free = kFixed + 2048 * kRow + kReserve + kMinCache;
    check(pick_prefill_rows(tie_free, kFixed, 1 * kMiB, kReserve, kMinCache, big_blob, kLayers, kCap, 256, 2048,
                            true) == 2048,
          "a slot tie keeps the larger block under the biased policy");

    // The prediction caps at the expert count and survives the zero-layer guard.
    check(predicted_slots_per_layer(1ull << 40, 0, 0, 0, 0, kBlob, kLayers, kCap) == (uint64_t) kCap,
          "predictions cap at the expert count");
    check(predicted_slots_per_layer(1ull << 40, 0, 0, 0, 0, kBlob, 0, kCap) == 0, "zero layers predicts zero slots");

    if (failures) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
