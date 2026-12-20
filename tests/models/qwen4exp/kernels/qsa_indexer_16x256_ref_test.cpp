// tests/models/qwen4exp/kernels/qsa_indexer_16x256_ref_test.cpp - CPU checks of the double reference used for the
// 16 x 256 indexer: per-head relu, the full 256 dims, the tail bias and the cell selection rule.
#include "qsa_indexer_ref.hpp"
#include "halo/models/qwen4exp/plan/plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    std::printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void expect_near(double got, double want, double tol, const char* what) {
    const bool ok = std::fabs(got - want) <= tol * std::max(1.0, std::fabs(want));
    std::printf("%-58s %.9g vs %.9g %s\n", what, got, want, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int H = 16, D = 256, R = 4;
    std::vector<float> key((size_t) D, 1.0f), q((size_t) H * D, 0.0f);
    // Heads 0..7: dot -1 (relu 0).  Heads 8..15: dot 0.5 at dim 0 plus 0.25 at dim 255 (the last dim).
    for (int h = 0; h < H; ++h) {
        if (h < 8) q[(size_t) h * D] = -1.0f;
        else {
            q[(size_t) h * D] = 0.5f;
            q[(size_t) h * D + 255] = 0.25f;
        }
    }
    const double score = qsa_ref::block_score(key.data(), q.data(), H, D);
    expect_near(score, 8.0 * 0.75, 1e-12, "per-head relu and dim 255 included");

    std::vector<float> zero((size_t) H * D, 0.0f);
    expect_near(qsa_ref::block_score(key.data(), zero.data(), H, D), 0.0, 1e-12,
                "relu(sum of negative head dots) is not the sum of relus");

    // Tail bias: n_kv 10 leaves 2 cells in block 2; n_kv 12 completes it.
    std::vector<float> pooled((size_t) 3 * D, 0.0f), dead((size_t) D, 0.0f);
    dead[0] = 2.0f;
    std::vector<float> q1((size_t) H * D, 0.0f);
    for (int h = 0; h < H; ++h) q1[(size_t) h * D] = 1.0f;   // each head contributes dead[0] = 2
    double bs[3] = {};
    qsa_ref::block_scores(pooled.data(), dead.data(), q1.data(), H, D, R, 10, 2, bs);
    expect_near(bs[2], 16.0 * 2.0 + 1e9, 1e-12, "incomplete tail block gets +1e9");
    qsa_ref::block_scores(pooled.data(), dead.data(), q1.data(), H, D, R, 12, 2, bs);
    expect_near(bs[2], 16.0 * 2.0, 1e-12, "completed block gets no tail bias");

    // Selection: all equal -> the first width cells, ascending.
    std::vector<double> equal(21, 3.0);
    auto ids = qsa_ref::select_cells(equal.data(), 82, 20, R, 16);   // width = 16 + 4 - 1 = 19
    bool ok = ids.size() == 19;
    for (size_t i = 0; i < ids.size() && ok; ++i) ok = ids[i] == (int32_t) i;
    expect(ok, "equal scores select cells 0..width-1");

    // Identity when n_kv <= width.
    auto ident = qsa_ref::select_cells(equal.data(), 19, 4, R, 16);
    ok = ident.size() == 19;
    for (size_t i = 0; i < ident.size() && ok; ++i) ok = ident[i] == (int32_t) i;
    expect(ok, "n_kv <= width is the identity");
    expect(qsa_ref::select_cells(equal.data(), 10, 2, 4, 2048).size() == 10,
           "realistic top_k 2048 identity at 10 cells");

    // Ties at the threshold take the lowest cell indices; a higher block wins inside its weight.
    std::vector<double> tied = {1.0, 5.0, 5.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    // cells: b0 {0..3}=1, b1 {4..7}=5, b2 {8..11}=5, b3 {12..15}=2; n_bid 2, n_kv 16 -> all full
    auto tsel = qsa_ref::select_cells(tied.data(), 16, 3, R, 4);   // width = 7
    // scores: 4..7 and 8..11 are 5 (8 cells), 0..3 are 1, 12..15 are 2; top 7 = cells 4..10 ascending
    const std::vector<int32_t> want = {4, 5, 6, 7, 8, 9, 10};
    expect(tsel == want, "ties at the threshold take the lowest cell indices");

    // Partial tail block: only the cells the tail holds enter the cells ordered.
    std::vector<double> tail(4, 0.0);
    tail[0] = 1.0;   // 4 cells
    tail[1] = 9.0;   // 4 cells
    tail[2] = 5.0;   // n_kv = 10 -> 2 cells (8, 9)
    auto psel = qsa_ref::select_cells(tail.data(), 10, 2, 4, 4);   // width = 4 + 4 - 1 = 7
    const std::vector<int32_t> pwant = {0, 4, 5, 6, 7, 8, 9};     // block 1 (4 cells) and the 2 tail cells beat block 0
    expect(psel == pwant, "partial tail block contributes only its cells");

    // The standalone planner caches one shared key per block: 256 wide costs twice the 128-wide term.
    halo::plan::Geometry pg;
    const uint64_t bytes4 = halo::plan::kv_bytes_per_token(pg);
    pg.indexer_q_heads = 16;
    pg.indexer_key_dim = 256;
    const uint64_t bytes16 = halo::plan::kv_bytes_per_token(pg);
    expect(bytes4 == 13056, "planner 4 x 128 indexer cache is 13,056 B per token");
    expect(bytes16 == 13440, "planner 16 x 256 indexer cache is 13,440 B per token");
    expect(bytes16 - bytes4 == 12ull * 32, "planner adds 384 B per token for 12 QSA layers");

    std::printf("qsa_indexer_16x256_ref_test: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
