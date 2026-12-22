// tests/spec/mtp_drawn_law_test.cpp - the sparse loop's window and lookup choice for drawn MTP drafts (E2).
//
// When the MTP drafter draws its drafts from its own distribution q (a sampled request without its own seed), the
// verifier keeps them by speculative sampling (speculative_pick.hpp).  Every row's token then has the target's law
// only if whether draft j is verified reads nothing that draft j moved.  The sparse loop (qfn_decode.cpp) sizes the
// window by the cumulative rule (draft_keep over each draft's stated chance) and may replace the drafts by a lookup
// proposal (DraftPolicy::choose).
//
// A toy model (vocabulary 4, three tokens, up to three drafts a window; the drafter represents three ids, normalized
// over them) checks, by exact enumeration and by a seeded chi-square:
//   1. the chance stated as the top share of the distribution a draft is drawn from (known before the draw) keeps the
//      target's law under the cumulative rule; the drawn token's own probability does not;
//   2. a lookup proposal taken only when its first token is draft 0, weighed against the MTP's whole window (the old
//      glue), misses the law; without the first-token test and with choose(..., drawn) it keeps it;
//   3. argmax drafts under the old glue keep it (their chances are a function of the context);
//   4. choose(..., drawn) reads the MTP window only as min(t, 2), and a lost lookup leaves the MTP window;
//   5. each request's draw state is its own: another request's (disabled or enabled) setup and rounds leave this
//      request's mode, seed and draw indices unchanged.
#include "halo/core/draft_cum.hpp"
#include "halo/kernels/draft_draw.hpp"
#include "halo/kernels/speculative_pick.hpp"
#include "halo/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <vector>

using halo::spec::DraftPolicy;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int kV = 4, kL = 3, kS = 4;   // vocabulary, tokens in a sequence, widest window (three drafts)
constexpr int kMatch = 8;
constexpr int kCells = kV * kV * kV;

uint32_t key_of(const std::vector<int>& s) {
    uint32_t k = 1;
    for (int v : s) k = k * 7u + (uint32_t) v + 1u;
    return k;
}

const std::vector<double>& target(const std::vector<int>& s) {
    static std::map<uint32_t, std::vector<double>> memo;
    const uint32_t k = key_of(s);
    if (auto it = memo.find(k); it != memo.end()) return it->second;
    std::mt19937 rng(1000u + k);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> p(kV);
    double sum = 0;
    for (double& x : p) { x = 0.03 + std::pow(u01(rng), 3.0); sum += x; }
    for (double& x : p) x /= sum;
    return memo.emplace(k, p).first->second;
}

// The drafter's q: the target with noise over its three likeliest ids, normalized over them (the represented mass).
const std::vector<double>& drafter(const std::vector<int>& s) {
    static std::map<uint32_t, std::vector<double>> memo;
    const uint32_t k = key_of(s);
    if (auto it = memo.find(k); it != memo.end()) return it->second;
    std::mt19937 rng(5000u + k);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const std::vector<double>& p = target(s);
    std::vector<int> ids = {0, 1, 2, 3};
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    // in 64ths, so the floats the verifier holds are exact and sum to 1
    double w[3], sum = 0;
    for (int j = 0; j < 3; ++j) { w[j] = p[(size_t) ids[(size_t) j]] * (0.4 + 1.2 * u01(rng)); sum += w[j]; }
    int n64[3], used = 0, top = 0;
    for (int j = 0; j < 3; ++j) {
        n64[j] = std::max(1, (int) (64.0 * w[j] / sum));
        used += n64[j];
        if (w[j] > w[top]) top = j;
    }
    n64[top] += 64 - used;
    std::vector<double> q(kV, 0.0);
    for (int j = 0; j < 3; ++j) q[(size_t) ids[(size_t) j]] = n64[j] / 64.0;
    return memo.emplace(k, q).first->second;
}

int argmax_of(const std::vector<double>& q) { return (int) (std::max_element(q.begin(), q.end()) - q.begin()); }
float top_share(const std::vector<double>& q) { return (float) *std::max_element(q.begin(), q.end()); }

// the lookup proposal after s: the target's likeliest continuation, a function of the context
std::vector<int> lookup_of(std::vector<int> s) {
    std::vector<int> out;
    for (int j = 0; j < kS - 1; ++j) {
        out.push_back(argmax_of(target(s)));
        s.push_back(out.back());
    }
    return out;
}

// the row rule (speculative_pick) on a row of the toy model
struct RowArgs {
    std::vector<int> ids, qids;
    std::vector<double> prob;
    std::vector<float> qp;
};
RowArgs row_args(const std::vector<double>& p, const std::vector<double>& q) {
    RowArgs r;
    for (int x = 0; x < kV; ++x) {
        if (p[(size_t) x] > 0) { r.ids.push_back(x); r.prob.push_back(p[(size_t) x]); }
        if (q[(size_t) x] > 0) { r.qids.push_back(x); r.qp.push_back((float) q[(size_t) x]); }
    }
    return r;
}
int plain_pick(const RowArgs& r, double u) {
    double cum = 0;
    for (size_t i = 0; i < r.ids.size(); ++i) {
        cum += r.prob[i];
        if (u < cum) return r.ids[i];
    }
    return r.ids.back();
}
int row_pick(const RowArgs& r, int d, float uk, float ud) {
    return halo::kernels::speculative_pick(r.ids.data(), [&](int i) { return r.prob[(size_t) i]; }, (int) r.ids.size(),
                                           d, r.qids.data(), r.qp.data(), (int) r.qids.size(), [&] { return uk; },
                                           [&] { return ud; }, plain_pick(r, ud));
}
// the same rule's law in closed form, for the enumeration (q as the verifier holds it: floats)
std::vector<double> drawn_row(const std::vector<double>& p, const std::vector<double>& q, int d) {
    std::vector<double> qf(kV);
    for (int x = 0; x < kV; ++x) qf[(size_t) x] = (double) (float) q[(size_t) x];
    const double keep = qf[(size_t) d] <= p[(size_t) d] ? 1.0 : p[(size_t) d] / qf[(size_t) d];
    double mass = 0;
    for (int x = 0; x < kV; ++x) mass += std::max(p[(size_t) x] - qf[(size_t) x], 0.0);
    std::vector<double> law(kV, 0.0);
    law[(size_t) d] += keep;
    if (mass > 0)
        for (int x = 0; x < kV; ++x) law[(size_t) x] += (1.0 - keep) * std::max(p[(size_t) x] - qf[(size_t) x], 0.0) / mass;
    return law;
}

DraftPolicy measured_policy() {
    DraftPolicy pol(kS);
    for (int i = 0; i < 6; ++i) pol.observe(true, kS, 1, kMatch, 0.0);   // copies kept about half the time
    const double cost[kS + 1] = {0.0, 10.0, 13.0, 16.0, 19.0};
    for (int r = 0; r < 15; ++r)
        for (int t = 1; t <= kS; ++t) pol.observe(false, t, (t - 1) / 2, 0, cost[t]);
    return pol;
}

enum class Rule { TopShare, OwnProb, OldLookup, DrawnLookup };

struct Window {
    bool lookup = false;
    int T = 1;
};

// The sparse loop's choice (qfn_decode draft_window, lookup_window) for drafts d after context s.
Window choose(const DraftPolicy& pol, Rule rule, bool drawn, const std::vector<int>& s, const std::vector<int>& d,
              float th) {
    float c[kS - 1];
    std::vector<int> ctx = s;
    for (int j = 0; j < kS - 1; ++j) {
        const std::vector<double>& q = drafter(ctx);
        c[j] = rule == Rule::OwnProb ? (float) q[(size_t) d[(size_t) j]] : top_share(q);
        ctx.push_back(d[(size_t) j]);
    }
    Window w;
    while (w.T < kS && halo::core::draft_keep(c, w.T - 1, th)) ++w.T;
    if (rule != Rule::OldLookup && rule != Rule::DrawnLookup) return w;
    const std::vector<int> sb = lookup_of(s);
    const bool new_glue = rule == Rule::DrawnLookup;
    if (!new_glue && sb[0] != d[0]) return w;
    const DraftPolicy::Pick pk = pol.choose(w.T, kS - 1, kMatch, new_glue && drawn);
    if (pk.lookup) { w.lookup = true; w.T = pk.t; }
    return w;
}

int seq_index(const std::vector<int>& s) { return (s[0] * kV + s[1]) * kV + s[2]; }

std::vector<double> exact_target() {
    std::vector<double> law(kCells, 0.0);
    for (int a = 0; a < kV; ++a)
        for (int b = 0; b < kV; ++b)
            for (int c = 0; c < kV; ++c)
                law[(size_t) seq_index({a, b, c})] =
                    target({})[(size_t) a] * target({a})[(size_t) b] * target({a, b})[(size_t) c];
    return law;
}

std::vector<double> exact_law(const DraftPolicy& pol, Rule rule, bool drawn, float th) {
    std::vector<double> law(kCells, 0.0);
    std::function<void(const std::vector<int>&, double)> window;
    std::function<void(const std::vector<int>&, const std::vector<int>&, const Window&, bool, int, double)> rows =
        [&](const std::vector<int>& s, const std::vector<int>& d, const Window& w, bool spec, int t, double wgt) {
            if ((int) s.size() == kL) { law[(size_t) seq_index(s)] += wgt; return; }
            const std::vector<double>& p = target(s);
            std::vector<double> rl = p;   // the last row, or a draft compared with the row's own draw
            if (t < w.T - 1 && spec) rl = drawn_row(p, drafter(s), d[(size_t) t]);
            for (int x = 0; x < kV; ++x) {
                if (rl[(size_t) x] <= 0) continue;
                std::vector<int> n = s;
                n.push_back(x);
                if (t < w.T - 1 && x == d[(size_t) t]) rows(n, d, w, spec, t + 1, wgt * rl[(size_t) x]);
                else window(n, wgt * rl[(size_t) x]);
            }
        };
    window = [&](const std::vector<int>& s, double wgt) {
        if ((int) s.size() == kL) { law[(size_t) seq_index(s)] += wgt; return; }
        std::function<void(std::vector<int>, std::vector<int>, double)> draft = [&](std::vector<int> d,
                                                                                    std::vector<int> ctx, double cw) {
            if ((int) d.size() == kS - 1) {
                const Window w = choose(pol, rule, drawn, s, d, th);
                if (w.lookup) rows(s, lookup_of(s), w, false, 0, wgt * cw);
                else rows(s, d, w, drawn, 0, wgt * cw);
                return;
            }
            const std::vector<double>& q = drafter(ctx);
            for (int x = 0; x < kV; ++x) {
                const double px = drawn ? q[(size_t) x] : (x == argmax_of(q) ? 1.0 : 0.0);
                if (px <= 0) continue;
                std::vector<int> nd = d, nc = ctx;
                nd.push_back(x);
                nc.push_back(x);
                draft(nd, nc, cw * px);
            }
        };
        draft({}, s, 1.0);
    };
    window({}, 1.0);
    return law;
}

int draw_from(const std::vector<double>& w, double u) {
    double cum = 0;
    for (int x = 0; x < kV; ++x) {
        cum += w[(size_t) x];
        if (u < cum) return x;
    }
    for (int x = kV - 1; x >= 0; --x)
        if (w[(size_t) x] > 0) return x;
    return 0;
}

// A seeded run: drafts drawn from q on their own stream, the threshold carried over the rounds (DraftCumAdapt, observed
// after each window as draft_next does), the rows by speculative_pick.
std::vector<double> seeded_counts(const DraftPolicy& pol, Rule rule, int n_seq, uint64_t seed) {
    std::vector<double> count(kCells, 0.0);
    std::mt19937_64 rng_draft(seed), rng_row(seed + 1);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    halo::core::DraftCumAdapt adapt;
    for (int n = 0; n < n_seq; ++n) {
        std::vector<int> s;
        while ((int) s.size() < kL) {
            std::vector<int> d, ctx = s;
            float c[kS - 1];
            for (int j = 0; j < kS - 1; ++j) {
                const std::vector<double>& q = drafter(ctx);
                c[j] = top_share(q);
                d.push_back(draw_from(q, u01(rng_draft)));
                ctx.push_back(d.back());
            }
            const Window w = choose(pol, rule, true, s, d, adapt.th());
            const std::vector<int> dr = w.lookup ? lookup_of(s) : d;
            int a = 0;
            ctx = s;
            for (int t = 0; t < w.T && (int) s.size() < kL; ++t) {
                const std::vector<double>& p = target(ctx);
                const RowArgs r = row_args(p, drafter(ctx));
                const float uk = (float) u01(rng_row), ud = (float) u01(rng_row);
                const int x = t < w.T - 1 && !w.lookup ? row_pick(r, dr[(size_t) t], uk, ud) : plain_pick(r, ud);
                s.push_back(x);
                ctx.push_back(x);
                if (t == w.T - 1 || x != dr[(size_t) t]) break;
                ++a;
            }
            if (!w.lookup) adapt.observe(c, w.T - 1, a);
        }
        count[(size_t) seq_index(s)] += 1.0;
    }
    return count;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

double chi_square(const std::vector<double>& count, const std::vector<double>& p, double n) {
    double x = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = n * p[i];
        x += (count[i] - e) * (count[i] - e) / e;
    }
    return x;
}

double chi_square_at(int df, double z) {   // Wilson-Hilferty
    const double k = df, h = 2.0 / (9.0 * k);
    return k * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

}  // namespace

int main() {
    std::printf("mtp_drawn_law_test\n");
    const DraftPolicy pol = measured_policy();
    const float th = halo::core::kDraftCumBase0;
    std::printf("  costs (ms) %.2f %.2f %.2f %.2f; lookup rate %.3f; threshold %.2f\n", pol.cost_ms(1), pol.cost_ms(2),
                pol.cost_ms(3), pol.cost_ms(4), pol.lookup_rate(kMatch), (double) th);
    const std::vector<double> want = exact_target();
    struct Case {
        Rule rule;
        const char* name;
        bool exact;
    };
    const Case cases[] = {{Rule::TopShare, "chance: top share before the draw", true},
                          {Rule::OwnProb, "chance: the drawn token's own q", false},
                          {Rule::OldLookup, "lookup: first-token test, whole window", false},
                          {Rule::DrawnLookup, "lookup: choose(..., drawn)", true}};
    std::printf("exact enumeration, drawn drafts\n");
    for (const Case& c : cases) {
        const double e = max_diff(exact_law(pol, c.rule, true, th), want);
        std::printf("  %-42s max |law - target| %.3g\n", c.name, e);
        char what[160];
        std::snprintf(what, sizeof what, "%s: %s", c.name, c.exact ? "the target's law" : "not the target's law");
        check(c.exact ? e < 1e-12 : e > 1e-4, what);
    }
    std::printf("exact enumeration, argmax drafts\n");
    {
        const double e = max_diff(exact_law(pol, Rule::OldLookup, false, th), want);
        std::printf("  %-42s max |law - target| %.3g\n", "old glue", e);
        check(e < 1e-12, "argmax drafts under the old glue: the target's law");
    }
    const int n = 200000, df = kCells - 1;
    const double lim4 = chi_square_at(df, 3.719), lim6 = chi_square_at(df, 4.753);
    std::printf("seeded runs, %d sequences each (df %d; p = 1e-4 at %.1f, p = 1e-6 at %.1f)\n", n, df, lim4, lim6);
    for (const Case& c : cases) {
        const double x = chi_square(seeded_counts(pol, c.rule, n, 20261218), want, n);
        std::printf("  %-42s chi-square %.1f\n", c.name, x);
        char what[160];
        std::snprintf(what, sizeof what, "%s: %s", c.name, c.exact ? "passes the chi-square" : "fails the chi-square");
        check(c.exact ? x < lim4 : x > lim6, what);
    }
    std::printf("choose(..., drawn)\n");
    {
        // a strong MTP (every draft kept) beside short copies that keep failing: those lookups lose
        DraftPolicy weak = measured_policy();
        for (int i = 0; i < 30; ++i) weak.observe(true, kS, 0, 2, 0.0);
        const double cost[kS + 1] = {0.0, 10.0, 13.0, 16.0, 19.0};
        for (int r = 0; r < 15; ++r)
            for (int t = 1; t <= kS; ++t) weak.observe(false, t, t - 1, 0, cost[t]);
        int moved = 0, kept = 0, lost = 0, won = 0;
        for (const DraftPolicy* pp : {(const DraftPolicy*) &pol, (const DraftPolicy*) &weak})
        for (int k = 1; k <= kS - 1; ++k)
            for (int m : {2, 5, 8, 16, 30}) {
                const DraftPolicy::Pick p2 = pp->choose(2, k, m, true);
                for (int t = 2; t <= kS; ++t) {
                    const DraftPolicy::Pick pt = pp->choose(t, k, m, true);
                    moved += pt.lookup != p2.lookup || (pt.lookup && pt.t != p2.t);
                    if (!pt.lookup) { ++lost; kept += pt.t == t; }
                    else ++won;
                }
            }
        std::printf("  over windows 2..%d: the lookup choice moved %d times; %d won, %d of %d lost lookups keep t\n", kS,
                    moved, won, kept, lost);
        check(moved == 0, "the lookup choice reads the MTP window only as min(t, 2)");
        check(won > 0 && lost > 0 && kept == lost, "a lost lookup leaves the MTP window");
        check(pol.choose(3, 3, kMatch).t == pol.choose(3, 3, kMatch, false).t, "drawn off: the old choice");
    }
    std::printf("verifier drawn gate\n");
    {
        using halo::kernels::drawn_window_on;
        check(drawn_window_on(true, 0, false, false), "drawn request, all-draft window: drawn verification on");
        check(!drawn_window_on(false, 0, false, false), "argmax or in-slot request: old verification path");
        check(!drawn_window_on(true, 1, false, false), "prompt rows folded in: old verification path");
        check(!drawn_window_on(true, 0, true, false), "quality gate: old verification path");
        check(!drawn_window_on(true, 0, false, true), "relaxed acceptance: old verification path");
    }
    std::printf("per-request draw state\n");
    {
        halo::kernels::DraftDrawState solo, slot;
        halo::kernels::DraftDrawParams a{}, b{};
        check(!solo.next_round(a, 16), "a request starts with drawing off");
        solo.begin(true, 0.7f, 1234);
        check(solo.next_round(a, 16) && a.seed == 1234 && a.counter == 0 && a.temperature == 0.7f,
              "a request's first round: its seed, temperature and index 0");
        slot.begin(false, 1.3f, 99);   // another request (an in-slot prompt): its setup must not touch the first
        check(!slot.next_round(b, 16), "another request disabled: no round parameters and no index taken");
        check(solo.next_round(a, 16) && a.seed == 1234 && a.counter == 16 && a.temperature == 0.7f,
              "another request's setup and rounds leave this request's draw stream");
        halo::kernels::DraftDrawState other;
        other.begin(true, 0.7f, 1234);
        check(other.next_round(b, 16) && b.seed == 1234 && b.counter == 0,
              "a second request starts its own draw indices from 0");
        check(solo.next_round(a, 16) && a.counter == 32,
              "the first request's indices do not move with the second's");
        slot.begin(true, 0.5f, 7);
        check(slot.next_round(b, 16) && b.seed == 7 && b.counter == 0 && b.temperature == 0.5f,
              "enabling the other request runs from its seed and index 0");
        check(solo.next_round(a, 16) && a.seed == 1234 && a.counter == 48,
              "the other request's new draw state does not reset or disable the first");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
