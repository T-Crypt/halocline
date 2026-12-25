// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
// Drawn drafts (window(..., drawn), 2026-12-18): whether draft j is in reads chance[0..j] only.
//  14. at costs with a step at the second row, the best window over every size keeps draft 0 or not by chance[1]; the
//      drawn rule does not;
//  15. for random chances, fresh and measured policies: whether draft j is in does not change with chance[j+1..];
//  16. argmax drafts (drawn off): the window is the best over every size, as before the drawn rule existed;
//  17. against a lookup proposal: the lookup choice does not change with chance[1..], and a losing lookup leaves the
//      drawn window.
#include "halo/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

using halo::spec::DraftCosts;
using halo::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
struct TestRng {
    unsigned long long s;
    unsigned next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (unsigned) (s >> 16); }
    float unit() { return (float) (next() & 0xffffffu) / (float) (1u << 24); }
};
struct ChoiceDiffs { int choose = 0, window = 0, choose_window = 0; };
// Feed two policies the same tokens and observation events for `rounds`, with very different round times: one grows
// with width, the other falls and is much larger.  Fixed costs must ignore them; measured costs learn from them.
ChoiceDiffs compare_rounds(DraftPolicy& a, DraftPolicy& b, int rounds) {
    ChoiceDiffs d;
    TestRng rng{0x123456789abcdefull};
    for (int i = 0; i < rounds; ++i) {
        const int n = 1 + (int) (rng.next() % 8);
        float ch[8];
        for (int j = 0; j < 8; ++j) ch[j] = 0.2f + 0.78f * rng.unit();
        const int t_mtp = 1 + (int) (rng.next() % 8);
        const int lookup_k = (int) (rng.next() % 10);
        const int match = (int) (rng.next() % 40);
        const int t_obs = 1 + (int) (rng.next() % 8);
        const int acc = (int) (rng.next() % (unsigned) t_obs);
        const bool lookup = (rng.next() & 1u) != 0;
        const int obs_match = (int) (rng.next() % 40);
        const double ms_a = 10.0 + 2.0 * (double) t_obs;
        const double ms_b = 400.0 + 20.0 * (double) (9 - t_obs);
        const DraftPolicy::Pick ca = a.choose(t_mtp, lookup_k, match), cb = b.choose(t_mtp, lookup_k, match);
        if (ca.t != cb.t || ca.lookup != cb.lookup) ++d.choose;
        if (a.window(ch, n) != b.window(ch, n)) ++d.window;
        const DraftPolicy::Pick wa = a.choose_window(ch, n, lookup_k, match);
        const DraftPolicy::Pick wb = b.choose_window(ch, n, lookup_k, match);
        if (wa.t != wb.t || wa.lookup != wb.lookup) ++d.choose_window;
        if (lookup) {
            a.observe(true, t_obs, acc, obs_match, ms_a);
            b.observe(true, t_obs, acc, obs_match, ms_b);
        } else {
            a.observe_window(ch, t_obs, acc, ms_a);
            b.observe_window(ch, t_obs, acc, ms_b);
        }
    }
    return d;
}
// The measured mode's choices for a scripted run, hashed: the digest of the default before --draft-costs existed.
unsigned long long measured_digest() {
    DraftPolicy p(8);
    TestRng rng{0x123456789abcdefull};
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&](int v) { h ^= (unsigned) v; h *= 1099511628211ull; };
    for (int i = 0; i < 10000; ++i) {
        const int n = 1 + (int) (rng.next() % 8);
        float ch[8];
        for (int j = 0; j < 8; ++j) ch[j] = 0.2f + 0.78f * rng.unit();
        const int t_mtp = 1 + (int) (rng.next() % 8);
        const int lookup_k = (int) (rng.next() % 10);
        const int match = (int) (rng.next() % 40);
        const int t_obs = 1 + (int) (rng.next() % 8);
        const int acc = (int) (rng.next() % (unsigned) t_obs);
        const bool lookup = (rng.next() & 1u) != 0;
        const int obs_match = (int) (rng.next() % 40);
        const double ms = 12.0 + 1.5 * (double) t_obs;
        const DraftPolicy::Pick a = p.choose(t_mtp, lookup_k, match);
        const int w = p.window(ch, n);
        const DraftPolicy::Pick b = p.choose_window(ch, n, lookup_k, match);
        mix(a.t); mix(a.lookup ? 1 : 0); mix(w); mix(b.t); mix(b.lookup ? 1 : 0);
        if (lookup) p.observe(true, t_obs, acc, obs_match, ms);
        else p.observe_window(ch, t_obs, acc, ms);
    }
    return h;
}
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        for (const DraftCosts table : {DraftCosts::DenseFixed, DraftCosts::SparseFixed}) {
            DraftPolicy a(8, 0.03, table), b(8, 0.03, table);
            const ChoiceDiffs d = compare_rounds(a, b, 10000);
            check(d.choose == 0 && d.window == 0 && d.choose_window == 0,
                  table == DraftCosts::DenseFixed ? "fixed dense: same windows across 10000 rounds and round times"
                                                  : "fixed sparse: same windows across 10000 rounds and round times");
            std::printf("  fixed %s diffs: choose %d, window %d, choose_window %d\n",
                        table == DraftCosts::DenseFixed ? "dense" : "sparse", d.choose, d.window, d.choose_window);
        }
        DraftPolicy a(8), b(8);
        const ChoiceDiffs d = compare_rounds(a, b, 10000);
        check(d.choose > 0 && d.window > 0 && d.choose_window > 0,
              "measured costs: different round times change all three choices");
        std::printf("  measured diffs: choose %d, window %d, choose_window %d\n", d.choose, d.window, d.choose_window);
        check(measured_digest() == 0x4ad3e10e6dc700ddull,
              "measured default: choices match the build before --draft-costs");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        DraftPolicy p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {
        // costs with a step at the second row: 10, 15, 16, 17 ms
        DraftPolicy p(4);
        const double step[5] = {0.0, 10.0, 15.0, 16.0, 17.0};
        for (int r = 0; r < 15; ++r)
            for (int t = 1; t <= 4; ++t) p.observe(false, t, t - 1, 0, step[t]);
        const float good_next[3] = {0.4f, 0.95f, 0.95f}, bad_next[3] = {0.4f, 0.1f, 0.1f};
        std::printf("  step costs: best window %d / %d by chance[1]; drawn %d / %d\n", p.window(good_next, 3),
                    p.window(bad_next, 3), p.window(good_next, 3, true), p.window(bad_next, 3, true));
        check(p.window(good_next, 3) >= 2 && p.window(bad_next, 3) == 1,
              "best window over every size: draft 0 is in or out by chance[1]");
        check(p.window(good_next, 3, true) == p.window(bad_next, 3, true), "drawn: draft 0 does not read chance[1]");
        // 16: drawn off is the best E/cost over every size (every size is measured here, so no probe)
        std::mt19937 rng(16);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        int same = 0;
        for (int i = 0; i < 2000; ++i) {
            float c[3];
            for (float& x : c) x = u(rng);
            double e = 1.0, all = 1.0, best = 1.0 / p.cost_ms(1);
            int want = 1;
            for (int t = 2; t <= 4; ++t) {
                all *= p.chance_rate(c[t - 2]);
                e += all;
                if (e / p.cost_ms(t) > best) { best = e / p.cost_ms(t); want = t; }
            }
            same += p.window(c, 3) == want;
        }
        std::printf("  drawn off: %d of 2000 windows the best over every size\n", same);
        check(same == 2000, "argmax drafts: the best window over every size, as before");
    }
    {
        // 15 and 17: fresh (every size unmeasured: the probe) and measured policies
        DraftPolicy fresh(8), measured(8);
        run(measured, 0.8f, 0.7f, 300, ds_cost);
        for (int i = 0; i < 40; ++i) measured.observe(true, 5, 2, 10, ds_cost(5));
        std::mt19937 rng(15);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        long tried = 0, moved = 0, lookups = 0, lookup_moved = 0, window_kept = 0, losses = 0;
        for (const DraftPolicy* p : {&fresh, &measured})
            for (int i = 0; i < 3000; ++i) {
                float c[7];
                for (float& x : c) x = 0.3f + 0.7f * u(rng);
                const int T = p->window(c, 7, true);
                for (int j = 0; j < 7; ++j) {
                    float c2[7];
                    std::copy(c, c + 7, c2);
                    for (int k = j + 1; k < 7; ++k) c2[k] = u(rng);
                    ++tried;
                    moved += (p->window(c2, 7, true) >= j + 2) != (T >= j + 2);
                }
                const DraftPolicy::Pick pk = p->choose_window(c, 7, 6, 10, true);
                lookups += pk.lookup;
                if (!pk.lookup) { ++losses; window_kept += pk.t == T; }
                float c3[7];
                std::copy(c, c + 7, c3);
                for (int k = 1; k < 7; ++k) c3[k] = u(rng);
                lookup_moved += p->choose_window(c3, 7, 6, 10, true).lookup != pk.lookup;
            }
        std::printf("  drawn: %ld of %ld drafts moved by the chances after them; lookup taken %ld of 6000, moved by "
                    "chance[1..] %ld times; %ld of %ld lost lookups keep the drawn window\n",
                    moved, tried, lookups, lookup_moved, window_kept, losses);
        check(moved == 0, "drawn: draft j is in or out by chance[0..j] only");
        check(lookup_moved == 0, "drawn vs lookup: the lookup choice reads chance[0] only");
        check(lookups > 0 && losses > 0, "drawn vs lookup: the lookup wins some and loses some");
        check(window_kept == losses, "drawn vs lookup: a lost lookup leaves the drawn window");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
