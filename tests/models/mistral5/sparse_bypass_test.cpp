// tests/models/mistral5/sparse_bypass_test.cpp - the short-prefix sparse-bypass predicate and the
// The --diag-sparse-force parsing, host only. The threshold argument is the top-k row count the engine passes
// (kSparseTopK); 64 keeps the review rows small.
#include "models/mistral5/sparse_bypass.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
void check_skip(int64_t p, int n, int threshold, bool want, const char* what) {
    const bool got = halo::models::mistral5::skip_sparse_selection(p, n, threshold);
    if (got != want) {
        std::printf("FAIL %s (pos=%lld n=%d threshold=%d): got %s, want %s\n", what, (long long) p, n, threshold,
                    got ? "true" : "false", want ? "true" : "false");
        ++failures;
    }
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;

    check(parse_sparse_force(nullptr) == SparseForceMode::Auto, "null value parses as Auto");
    check(parse_sparse_force("") == SparseForceMode::Auto, "empty value parses as Auto");
    check(parse_sparse_force("full") == SparseForceMode::Full, "full parses as Full");
    check(parse_sparse_force("bypass") == SparseForceMode::Bypass, "bypass parses as Bypass");
    check(parse_sparse_force("Full") == SparseForceMode::Invalid, "wrong case parses as Invalid");
    check(parse_sparse_force("off") == SparseForceMode::Invalid, "any other value parses as Invalid");

    // Window rows from the review, threshold 64. A window [pos, pos+n) has its largest causal context at
    // pos+n; the selection picks every position while that length stays at or below the top-k count, so the
    // boundary row (context == threshold) skips and the row one past does not.
    check_skip(10, 1, 64, true, "p=10 n=1");
    check_skip(63, 1, 64, true, "p=63 n=1, context 64, at the threshold");
    check_skip(64, 1, 64, false, "p=64 n=1, context 65, above the threshold");
    check_skip(61, 2, 64, true, "p=61 n=2, p+n=63");
    check_skip(62, 2, 64, true, "p=62 n=2, p+n=64, at the threshold");
    check_skip(63, 2, 64, false, "p=63 n=2, p+n=65, above the threshold");
    check_skip(0, 1, 64, true, "p=0 n=1, the first row");

    // The engine's real threshold, kSparseTopK = 2048 (model.cpp): the same rows one window away from the cap.
    check_skip(2046, 1, 2048, true, "context 2047");
    check_skip(2046, 2, 2048, true, "p=2046 n=2, p+n=2048, at kSparseTopK");
    check_skip(2047, 1, 2048, true, "p=2047 n=1, context 2048, at kSparseTopK");
    check_skip(2047, 2, 2048, false, "rank both rows when the second crosses the cap");
    check_skip(2039, 9, 2048, true, "nine rows end at the cap");
    check_skip(2040, 9, 2048, false, "rank the whole nine-row prefill window");
    check_skip(2048, 1, 2048, false, "p=2048 n=1, context 2049, one past kSparseTopK");

    if (failures != 0) return 1;
    std::printf("all sparse bypass predicate tests passed\n");
    return 0;
}
