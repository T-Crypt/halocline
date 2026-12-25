// tests/spec/draft_draw_test.cpp - the drawn draft's proposal and draw (draft_draw.hpp), on the CPU.
//
//   1. q's entries are the kDraftQ best listed rows (score down, then the lower row), skipping negative rows, rows the
//      map drops and scores that are not finite, with the softmax of their scores at the temperature, normalized over
//      them;
//   2. enumeration of the draw over the uniform's constant pieces: the draft is entry j with probability
//      q_p[j] / sum(q_p), the denominator speculative_pick divides by, to the uniform's grid (2^-24: a piece narrower
//      than that cannot be hit at its own width by a float uniform);
//   3. drafts drawn by this rule and verified by speculative_pick: the row's token has the target's law p exactly
//      (exact enumeration, targets over 32 tokens that put mass inside and outside q's entries);
//   4. a higher temperature flattens q; no qualifying entry returns -1;
//   5. DraftDrawIndex: over 20000 rounds of random chain lengths (up to the span each round reserves) no draw index is
//      used twice, and a new request starts over.
#include "halo/kernels/draft_draw.hpp"
#include "halo/kernels/speculative_pick.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <unordered_set>
#include <random>
#include <vector>

using halo::kernels::draft_q_draw;
using halo::kernels::kDraftQ;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int kVocab = 32;

struct List {
    std::vector<int32_t> rows;
    std::vector<float> scores;
    std::vector<int32_t> map;   // row -> token id, one to one; -1 drops the row
};

List random_list(std::mt19937& rng, int n) {
    List l;
    const int n_rows = 64;
    std::vector<int32_t> ids(kVocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    l.map.assign(n_rows, -1);
    for (int r = 0; r < n_rows && r < kVocab; ++r)
        if (rng() % 8 != 0) l.map[(size_t) r] = ids[(size_t) r];
    std::vector<int32_t> rows(n_rows);
    std::iota(rows.begin(), rows.end(), 0);
    std::shuffle(rows.begin(), rows.end(), rng);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (int i = 0; i < n; ++i) {
        l.rows.push_back(rng() % 10 == 0 ? -1 : rows[(size_t) i]);
        float v = std::round(nd(rng) * 4.0f) / 4.0f;   // quarter steps: ties happen
        if (rng() % 16 == 0) v = -INFINITY;
        l.scores.push_back(v);
    }
    return l;
}

int draw(const List& l, float t, float u, int32_t* qi, float* qp) {
    return draft_q_draw((int) l.rows.size(), l.rows.data(), [&](int i) { return l.scores[(size_t) i]; }, l.map.data(), t,
                        u, qi, qp);
}

// the expected entries: valid rows sorted by (score down, row up), the first kDraftQ
std::vector<int> want_order(const List& l) {
    std::vector<int> idx;
    for (int i = 0; i < (int) l.rows.size(); ++i) {
        const int r = l.rows[(size_t) i];
        if (r < 0 || l.map[(size_t) r] < 0 || !std::isfinite(l.scores[(size_t) i])) continue;
        idx.push_back(i);
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        const float va = l.scores[(size_t) a], vb = l.scores[(size_t) b];
        return va > vb || (va == vb && l.rows[(size_t) a] < l.rows[(size_t) b]);
    });
    if ((int) idx.size() > kDraftQ) idx.resize(kDraftQ);
    return idx;
}

std::vector<double> cut_points(std::vector<double> c) {
    c.push_back(0.0);
    c.push_back(1.0);
    for (double& x : c) x = std::clamp(x, 0.0, 1.0);
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    return c;
}

// The verify row: p over kVocab tokens, its kept ids in order; the law of speculative_pick for draft d and q (exact,
// over the constant pieces of its two uniforms).
std::vector<double> row_law(const std::vector<double>& p, int d, const int32_t* qi, const float* qp) {
    std::vector<int> ids;
    std::vector<double> prob;
    for (int v = 0; v < kVocab; ++v)
        if (p[(size_t) v] > 0) { ids.push_back(v); prob.push_back(p[(size_t) v]); }
    double qm = 0;
    for (int j = 0; j < kDraftQ; ++j) qm += (double) qp[j];
    auto q_of = [&](int v) {
        for (int j = 0; j < kDraftQ; ++j)
            if (qi[j] == v) return (double) qp[j] / qm;
        return 0.0;
    };
    std::vector<double> kc, dc;
    const double pd = p[(size_t) d], qd = q_of(d);
    if (qd > 0 && pd < qd) kc.push_back(pd / qd);
    double mass = 0, cum = 0, pc = 0;
    for (size_t i = 0; i < ids.size(); ++i) mass += std::max(prob[i] - q_of(ids[i]), 0.0);
    for (size_t i = 0; i < ids.size(); ++i) {
        pc += prob[i];
        dc.push_back(pc);
        const double r = std::max(prob[i] - q_of(ids[i]), 0.0);
        if (r <= 0 || mass <= 0) continue;
        cum += r;
        dc.push_back(cum / mass);
    }
    kc = cut_points(kc);
    dc = cut_points(dc);
    std::vector<double> law(kVocab, 0.0);
    for (size_t a = 0; a + 1 < kc.size(); ++a)
        for (size_t b = 0; b + 1 < dc.size(); ++b) {
            const double w = (kc[a + 1] - kc[a]) * (dc[b + 1] - dc[b]);
            if (w <= 0) continue;
            const float uk = (float) (0.5 * (kc[a] + kc[a + 1])), ud = (float) (0.5 * (dc[b] + dc[b + 1]));
            double c2 = 0;
            int plain = ids.back();
            for (size_t i = 0; i < ids.size(); ++i) {
                c2 += prob[i];
                if ((double) ud < c2) { plain = ids[i]; break; }
            }
            const int x = halo::kernels::speculative_pick(ids.data(), [&](int i) { return prob[(size_t) i]; },
                                                          (int) ids.size(), d, qi, qp, kDraftQ, [&] { return uk; },
                                                          [&] { return ud; }, plain);
            law[(size_t) x] += w;
        }
    return law;
}

}  // namespace

int main() {
    std::printf("draft_draw_test\n");
    std::mt19937 rng(20261218);
    int order_bad = 0, q_bad = 0, lists = 0;
    double law_err = 0, verify_err = 0, mass_off = 0;
    for (int c = 0; c < 400; ++c) {
        const List l = random_list(rng, 1 + (int) (rng() % 64));
        const float t = 0.3f + 1.2f * (float) (rng() % 100) / 100.0f;
        int32_t qi[kDraftQ];
        float qp[kDraftQ];
        const int id0 = draw(l, t, 0.5f, qi, qp);
        const std::vector<int> want = want_order(l);
        if (want.empty()) { order_bad += id0 != -1; continue; }
        ++lists;
        // 1. the entries and their weights
        double sum = 0;
        for (int i : want) sum += std::exp(((double) l.scores[(size_t) i] - (double) l.scores[(size_t) want[0]]) / (double) t);
        for (int j = 0; j < kDraftQ; ++j) {
            if (j < (int) want.size()) {
                const int i = want[(size_t) j];
                order_bad += qi[j] != l.map[(size_t) l.rows[(size_t) i]];
                const float w = (float) (std::exp(((double) l.scores[(size_t) i] - (double) l.scores[(size_t) want[0]]) / (double) t) / sum);
                q_bad += qp[j] != w;
            } else {
                order_bad += qi[j] != -1;
                q_bad += qp[j] != 0.0f;
            }
        }
        double mass = 0;
        for (int j = 0; j < kDraftQ; ++j) mass += (double) qp[j];
        mass_off = std::max(mass_off, std::fabs(mass - 1.0));
        // 2. the draw's law over the uniform's pieces
        std::vector<double> cuts;
        double cum = 0;
        for (int j = 0; j < kDraftQ; ++j) { cum += (double) qp[j]; cuts.push_back(cum / mass); }
        cuts = cut_points(cuts);
        std::vector<double> got(kVocab, 0.0);
        for (size_t a = 0; a + 1 < cuts.size(); ++a) {
            const double w = cuts[a + 1] - cuts[a];
            if (w <= 0) continue;
            int32_t qi2[kDraftQ];
            float qp2[kDraftQ];
            got[(size_t) draw(l, t, (float) (0.5 * (cuts[a] + cuts[a + 1])), qi2, qp2)] += w;
        }
        for (int j = 0; j < kDraftQ && qi[j] >= 0; ++j)
            law_err = std::max(law_err, std::fabs(got[(size_t) qi[j]] - (double) qp[j] / mass));
        // 3. drafts by this rule, verified by speculative_pick, against a target over all kVocab tokens
        std::vector<double> p(kVocab);
        double ps = 0;
        for (double& x : p) { x = rng() % 5 == 0 ? 0.0 : 0.02 + std::pow((double) (rng() % 1000) / 1000.0, 2.0); ps += x; }
        if (ps <= 0) { p[0] = 1; ps = 1; }
        for (double& x : p) x /= ps;
        std::vector<double> total(kVocab, 0.0);
        for (int j = 0; j < kDraftQ && qi[j] >= 0; ++j) {
            const std::vector<double> rl = row_law(p, qi[j], qi, qp);
            for (int v = 0; v < kVocab; ++v) total[(size_t) v] += (double) qp[j] / mass * rl[(size_t) v];
        }
        for (int v = 0; v < kVocab; ++v) verify_err = std::max(verify_err, std::fabs(total[(size_t) v] - p[(size_t) v]));
    }
    std::printf("  %d lists: %d entries out of order, %d weights off; |sum q - 1| up to %.2g; draw law error %.3g; "
                "verified law error %.3g\n",
                lists, order_bad, q_bad, mass_off, law_err, verify_err);
    check(order_bad == 0, "q's entries: the kDraftQ best valid rows, score down then the lower row");
    check(q_bad == 0, "q's weights: the softmax at the temperature over those entries");
    check(law_err < 2.0 / 16777216.0, "the draft is entry j with probability q_p[j] / sum(q_p), to the uniform's grid");
    check(verify_err < 1e-12, "drawn by this rule, verified by speculative_pick: the target's law p");
    {
        List l;
        l.rows = {0, 1, 2};
        l.scores = {2.0f, 1.0f, 0.0f};
        l.map = {5, 6, 7};
        int32_t qi[kDraftQ];
        float cold[kDraftQ], hot[kDraftQ];
        draw(l, 0.5f, 0.0f, qi, cold);
        draw(l, 2.0f, 0.0f, qi, hot);
        check(hot[0] < cold[0] && hot[2] > cold[2], "a higher temperature flattens q");
        List none = l;
        none.map = {-1, -1, -1};
        check(draw(none, 1.0f, 0.3f, qi, cold) == -1 && qi[0] == -1 && cold[0] == 0.0f, "no qualifying entry: -1");
    }
    {
        constexpr int kSpan = 16;   // the drafter's kMtpChainMax
        halo::kernels::DraftDrawIndex idx;
        std::unordered_set<uint64_t> seen;
        long drawn = 0, repeats = 0;
        for (int r = 0; r < 20000; ++r) {
            const int len = (int) (rng() % (kSpan + 1));   // the steps the round's chain ran
            const uint64_t base = idx.round(kSpan);
            for (int j = 0; j < len; ++j) {
                ++drawn;
                repeats += !seen.insert(base + (uint64_t) j).second;
            }
        }
        std::printf("  draw indices: %ld drawn over 20000 rounds, %ld used twice\n", drawn, repeats);
        check(repeats == 0, "no draw index is used twice within a request");
        halo::kernels::DraftDrawIndex fresh;
        check(fresh.round(kSpan) == 0 && fresh.round(kSpan) == (uint64_t) kSpan, "a new request starts over");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
