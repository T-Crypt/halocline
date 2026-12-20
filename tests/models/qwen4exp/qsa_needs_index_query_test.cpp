// tests/models/qwen4exp/qsa_needs_index_query_test.cpp - the host step table: a query is needed when a step's cache is
// wider than the selection it returns.
#include "halo/models/qwen4exp/kernels/qsa_dec_fused.hpp"

#include <cstdint>
#include <cstdio>

using halo::kernels::kStepCount;
using halo::kernels::kStepNKv;
using halo::kernels::kStepWidth;
using halo::kernels::qsa_needs_index_query;

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++bad;
        }
    };
    int32_t steps[8 * kStepCount] = {};
    check(qsa_needs_index_query(steps, 0) == 0, "no rows: no index query");
    auto set = [&](int row, int32_t n_kv, int32_t width) {
        steps[row * kStepCount + kStepNKv] = n_kv;
        steps[row * kStepCount + kStepWidth] = width;
    };
    set(0, 2048, 2048);
    check(qsa_needs_index_query(steps, 1) == 0, "n_kv == width: all cells selected, no query");
    set(0, 2047, 2048);
    check(qsa_needs_index_query(steps, 1) == 0, "n_kv < width: no query");
    set(0, 2049, 2048);
    check(qsa_needs_index_query(steps, 1) == 1, "n_kv > width: selection is needed");
    for (int i = 0; i < 8; ++i) set(i, 100, 100);
    check(qsa_needs_index_query(steps, 8) == 0, "all rows fit: no query");
    set(5, 101, 100);
    check(qsa_needs_index_query(steps, 8) == 1, "one row past the width: query");
    set(5, 100, 100);
    check(qsa_needs_index_query(steps, 6) == 0, "rows past n are ignored");
    set(6, 300, 100);
    check(qsa_needs_index_query(steps, 6) == 0, "row 6 ignored for n = 6");
    check(qsa_needs_index_query(steps, 7) == 1, "row 6 counts for n = 7");
    if (bad == 0) std::printf("qsa_needs_index_query_test: ok\n");
    return bad == 0 ? 0 : 1;
}
