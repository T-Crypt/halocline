// tests/spec/draft_window_law_test.cpp - the dense path's window choice keeps the target's law for drawn drafts.
//
// A block drafter that draws its drafts from its own distribution q (a sampled request without its own seed) has them
// kept by speculative sampling: row t keeps draft d with probability min(1, p(d) / q(d)), else draws max(p - q, 0)
// (sampler.cu drawn_pick, here in closed form).  Each row's token then has the target's law p, provided whether draft j
// is verified reads nothing draft j moved.  The drafter states c_j, the top share of the distribution draft j is drawn
// from (dense_ops candidate_path: conf), which depends on the drafts before j and not on draft j.
//
// A toy model (vocabulary 4, three tokens, three drafts a window) and a DraftPolicy measured at costs with a step at the
// second row (10, 15, 16, 17 ms):
//   1. exact enumeration of the three tokens' law:
//      - the best window over every size (DraftPolicy::window as it was, and still for argmax drafts) misses the
//        target's law;
//      - the drawn rule (window(..., drawn)) keeps it;
//      - with a lookup proposal: the engine's old glue (lookup only when its first token is draft 0, weighed against
//        the drafter's best window) misses it; the drawn glue (no first-token test, choose_window(..., drawn)) keeps it;
//   2. a seeded run of 200000 sequences per rule: the chi-square against the exact law fails the old rules and passes
//      the drawn ones;
//   3. argmax drafts keep the law under the old rule (their chances are a function of the context);
//   4. the drawn gate matches the session's actual drawing (the dense block drafter on a narrow list, not an MTP
//      drafter or a wide list), and the solo/batch window and lookup helpers keep the argmax glue when it is off.
#include "halo/kernels/sampler.hpp"
#include "halo/spec/draft_policy.hpp"
#include "program/serve/draw_window.hpp"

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

constexpr int kV = 4, kL = 3, kN = 3;   // vocabulary, tokens in a sequence, drafts a window
constexpr int kMatch = 8;               // the lookup proposal's match length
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

// The drafter: the target with noise, over the target's three likeliest ids (the fourth gets 0).
const std::vector<double>& drafter(const std::vector<int>& s) {
    static std::map<uint32_t, std::vector<double>> memo;
    const uint32_t k = key_of(s);
    if (auto it = memo.find(k); it != memo.end()) return it->second;
    std::mt19937 rng(5000u + k);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const std::vector<double>& p = target(s);
    std::vector<int> ids = {0, 1, 2, 3};
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    std::vector<double> q(kV, 0.0);
    double sum = 0;
    for (int j = 0; j < 3; ++j) {
        const double v = p[(size_t) ids[(size_t) j]];
        q[(size_t) ids[(size_t) j]] = v * (0.4 + 1.2 * u01(rng));
        sum += q[(size_t) ids[(size_t) j]];
    }
    for (double& x : q) x /= sum;
    return memo.emplace(k, q).first->second;
}

int argmax_of(const std::vector<double>& q) { return (int) (std::max_element(q.begin(), q.end()) - q.begin()); }
float top_share(const std::vector<double>& q) { return (float) *std::max_element(q.begin(), q.end()); }

// The lookup proposal after s: the target's likeliest continuation (a good copy), a function of the context.
std::vector<int> lookup_of(std::vector<int> s) {
    std::vector<int> out;
    for (int j = 0; j < kN; ++j) {
        out.push_back(argmax_of(target(s)));
        s.push_back(out.back());
    }
    return out;
}

// The row's law with draft d drawn from q: kept with probability min(1, p(d) / q(d)), else the residual.
std::vector<double> drawn_row(const std::vector<double>& p, const std::vector<double>& q, int d) {
    const double keep = std::min(1.0, p[(size_t) d] / q[(size_t) d]);
    double mass = 0;
    for (int x = 0; x < kV; ++x) mass += std::max(p[(size_t) x] - q[(size_t) x], 0.0);
    std::vector<double> law(kV, 0.0);
    law[(size_t) d] += keep;
    if (mass > 0)
        for (int x = 0; x < kV; ++x) law[(size_t) x] += (1.0 - keep) * std::max(p[(size_t) x] - q[(size_t) x], 0.0) / mass;
    return law;
}

DraftPolicy measured_policy() {
    DraftPolicy pol(kN + 1);
    for (int i = 0; i < 6; ++i) pol.observe(true, kN + 1, 1, kMatch, 0.0);   // copies are kept about half the time
    const double cost[kN + 2] = {0.0, 10.0, 15.0, 16.0, 17.0};
    for (int r = 0; r < 15; ++r)
        for (int t = 1; t <= kN + 1; ++t) pol.observe(false, t, t - 1, 0, cost[t]);
    return pol;
}

enum class Rule { Old, Drawn, OldLookup, DrawnLookup };
bool is_drawn(Rule r) { return r == Rule::Drawn || r == Rule::DrawnLookup; }
bool has_lookup(Rule r) { return r == Rule::OldLookup || r == Rule::DrawnLookup; }

struct Window {
    bool lookup = false;
    int T = 1;
};

// The engine's choice (session_engine.cpp draft_window, lookup_window) for a window whose drafts are `d` with chances
// `c`, after context s.
Window choose(const DraftPolicy& pol, Rule rule, const std::vector<int>& s, const std::vector<int>& d, const float* c) {
    Window w;
    w.T = pol.window(c, kN, is_drawn(rule));
    if (!has_lookup(rule)) return w;
    const std::vector<int> sb = lookup_of(s);
    if (!is_drawn(rule) && sb[0] != d[0]) return w;   // the old glue's first-token test
    const DraftPolicy::Pick pk = pol.choose_window(c, kN, kN, kMatch, is_drawn(rule));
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

// The exact law of the three tokens the engine emits under `rule`, drafts drawn (or argmax with `drawn_drafts` off).
std::vector<double> exact_law(const DraftPolicy& pol, Rule rule, bool drawn_drafts) {
    std::vector<double> law(kCells, 0.0);
    std::function<void(const std::vector<int>&, double)> window;
    // rows from row t on, context s (the window's start plus the drafts kept so far)
    std::function<void(const std::vector<int>&, const std::vector<int>&, const Window&, bool, int, double)> rows =
        [&](const std::vector<int>& s, const std::vector<int>& d, const Window& w, bool drawn, int t, double wgt) {
            if ((int) s.size() == kL) { law[(size_t) seq_index(s)] += wgt; return; }
            const std::vector<double>& p = target(s);
            std::vector<double> rl = p;   // the last row, or a draft compared with the row's own draw
            if (t < w.T - 1 && drawn) rl = drawn_row(p, drafter(s), d[(size_t) t]);
            for (int x = 0; x < kV; ++x) {
                if (rl[(size_t) x] <= 0) continue;
                std::vector<int> n = s;
                n.push_back(x);
                if (t < w.T - 1 && x == d[(size_t) t]) rows(n, d, w, drawn, t + 1, wgt * rl[(size_t) x]);
                else window(n, wgt * rl[(size_t) x]);
            }
        };
    window = [&](const std::vector<int>& s, double wgt) {
        if ((int) s.size() == kL) { law[(size_t) seq_index(s)] += wgt; return; }
        // every chain of drafts with its probability
        std::function<void(std::vector<int>, std::vector<float>, std::vector<int>, double)> draft =
            [&](std::vector<int> d, std::vector<float> c, std::vector<int> ctx, double cw) {
                if ((int) d.size() == kN) {
                    const Window w = choose(pol, rule, s, d, c.data());
                    if (w.lookup) rows(s, lookup_of(s), w, false, 0, wgt * cw);
                    else rows(s, d, w, drawn_drafts, 0, wgt * cw);
                    return;
                }
                const std::vector<double>& q = drafter(ctx);
                c.push_back(top_share(q));
                for (int x = 0; x < kV; ++x) {
                    const double px = drawn_drafts ? q[(size_t) x] : (x == argmax_of(q) ? 1.0 : 0.0);
                    if (px <= 0) continue;
                    std::vector<int> nd = d, nc = ctx;
                    nd.push_back(x);
                    nc.push_back(x);
                    draft(nd, c, nc, cw * px);
                }
            };
        draft({}, {}, s, 1.0);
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

// The seeded run: drafts drawn from q, the rows' keep tests and draws on their own uniforms.
std::vector<double> seeded_counts(const DraftPolicy& pol, Rule rule, int n_seq, uint64_t seed) {
    std::vector<double> count(kCells, 0.0);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int n = 0; n < n_seq; ++n) {
        std::vector<int> s;
        while ((int) s.size() < kL) {
            std::vector<int> d, ctx = s;
            std::vector<float> c;
            for (int j = 0; j < kN; ++j) {
                const std::vector<double>& q = drafter(ctx);
                c.push_back(top_share(q));
                d.push_back(draw_from(q, u01(rng)));
                ctx.push_back(d.back());
            }
            const Window w = choose(pol, rule, s, d, c.data());
            const std::vector<int> dr = w.lookup ? lookup_of(s) : d;
            ctx = s;
            for (int t = 0; t < w.T && (int) s.size() < kL; ++t) {
                const std::vector<double>& p = target(ctx);
                int x;
                if (t < w.T - 1 && !w.lookup) {
                    const std::vector<double>& q = drafter(ctx);
                    const int dt = dr[(size_t) t];
                    const double uk = u01(rng), ud = u01(rng);
                    if (uk < std::min(1.0, p[(size_t) dt] / q[(size_t) dt])) x = dt;
                    else {
                        std::vector<double> res(kV);
                        double m = 0;
                        for (int v = 0; v < kV; ++v) m += (res[(size_t) v] = std::max(p[(size_t) v] - q[(size_t) v], 0.0));
                        for (double& r : res) r /= m;
                        x = draw_from(res, ud);
                    }
                } else {
                    x = draw_from(p, u01(rng));
                }
                s.push_back(x);
                ctx.push_back(x);
                if (t == w.T - 1 || x != dr[(size_t) t]) break;
            }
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

// the chi-square quantile at the normal deviate z (Wilson-Hilferty)
double chi_square_at(int df, double z) {
    const double k = df, h = 2.0 / (9.0 * k);
    return k * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

}  // namespace

int main() {
    std::printf("draft_window_law_test\n");
    const DraftPolicy pol = measured_policy();
    std::printf("  costs (ms) by size: %.2f %.2f %.2f %.2f; lookup rate at match %d: %.3f\n", pol.cost_ms(1),
                pol.cost_ms(2), pol.cost_ms(3), pol.cost_ms(4), kMatch, pol.lookup_rate(kMatch));
    const std::vector<double> want = exact_target();
    struct Case {
        Rule rule;
        const char* name;
        bool exact;
    };
    const Case cases[] = {{Rule::Old, "best window over every size", false},
                          {Rule::Drawn, "drawn rule", true},
                          {Rule::OldLookup, "old lookup glue", false},
                          {Rule::DrawnLookup, "drawn lookup glue", true}};
    std::printf("exact enumeration, drawn drafts\n");
    for (const Case& c : cases) {
        const double e = max_diff(exact_law(pol, c.rule, true), want);
        std::printf("  %-28s max |law - target| %.3g\n", c.name, e);
        char what[160];
        std::snprintf(what, sizeof what, "%s: %s", c.name, c.exact ? "the target's law" : "not the target's law");
        check(c.exact ? e < 1e-12 : e > 1e-4, what);
    }
    std::printf("exact enumeration, argmax drafts\n");
    {
        const double e = max_diff(exact_law(pol, Rule::OldLookup, false), want);
        std::printf("  old rule and glue            max |law - target| %.3g\n", e);
        check(e < 1e-12, "argmax drafts under the old rule and glue: the target's law");
    }
    const int n = 200000, df = kCells - 1;
    const double lim4 = chi_square_at(df, 3.719), lim6 = chi_square_at(df, 4.753);
    std::printf("seeded runs, %d sequences each (df %d; p = 1e-4 at %.1f, p = 1e-6 at %.1f)\n", n, df, lim4, lim6);
    for (const Case& c : cases) {
        const double x = chi_square(seeded_counts(pol, c.rule, n, 20261218), want, n);
        std::printf("  %-28s chi-square %.1f\n", c.name, x);
        char what[160];
        std::snprintf(what, sizeof what, "%s: %s", c.name, c.exact ? "passes the chi-square" : "fails the chi-square");
        check(c.exact ? x < lim4 : x > lim6, what);
    }
    std::printf("drawn gate and lookup wiring\n");
    {
        using halo::kernels::SamplerParams;
        auto sp = [](bool greedy, float temp, bool draw, int top_k) {
            SamplerParams p;
            p.greedy = greedy;
            p.temperature = temp;
            p.draw_drafts = draw;
            p.top_k = top_k;
            return p;
        };
        const int vocab = 248320;
        const SamplerParams narrow = sp(false, 0.8f, true, 20);
        check(halo::kernels::may_draw_drafts(narrow, true, vocab), "block drafter, narrow list, sampled unseeded: drawn");
        check(!halo::kernels::may_draw_drafts(narrow, false, vocab), "MTP drafter: drafts stay argmax, not drawn");
        check(!halo::kernels::may_draw_drafts(sp(true, 0.8f, true, 20), true, vocab), "greedy: not drawn");
        check(!halo::kernels::may_draw_drafts(sp(false, 0.0f, true, 20), true, vocab), "temperature 0: not drawn");
        check(!halo::kernels::may_draw_drafts(sp(false, 0.8f, false, 20), true, vocab), "seeded request: not drawn");
        check(halo::kernels::may_draw_drafts(sp(false, 0.8f, true, 64), true, vocab), "top_k 64: narrow list, drawn");
        check(!halo::kernels::may_draw_drafts(sp(false, 0.8f, true, 65), true, vocab), "top_k 65: wide list, not drawn");
        check(!halo::kernels::may_draw_drafts(sp(false, 0.8f, true, 0), true, vocab),
              "top_k 0 over 248320 tokens: wide list, not drawn");
        check(halo::kernels::may_draw_drafts(sp(false, 0.8f, true, 0), true, 64),
              "top_k 0 over a 64-token vocabulary: narrow, drawn");
        check(!halo::kernels::may_draw_drafts(sp(false, 0.8f, true, 300000), true, vocab),
              "top_k past the vocabulary: wide list, not drawn");

        float conf[kN] = {0.8f, 0.7f, 0.5f};
        const bool drawn = halo::kernels::may_draw_drafts(narrow, true, vocab);
        const bool wide = halo::kernels::may_draw_drafts(sp(false, 0.8f, true, 65), true, vocab);
        check(halo::program::serve::window_for_drafts(pol, conf, kN, drawn) == pol.window(conf, kN, true),
              "window: a drawn block window takes the drawn policy rule");
        check(halo::program::serve::window_for_drafts(pol, conf, kN, wide) == pol.window(conf, kN, false),
              "window: a wide list keeps the argmax policy rule");
        check(halo::program::serve::lookup_allowed(4, kN, drawn, 9, 8), "drawn: lookup skips the first-token test");
        check(!halo::program::serve::lookup_allowed(4, kN, wide, 9, 8), "wide list: lookup keeps the first-token test");
        check(halo::program::serve::lookup_allowed(4, kN, wide, 8, 8),
              "wide list: a matching first token allows the lookup");
        check(halo::program::serve::lookup_allowed(4, 0, wide, 9, 8),
              "no drafter draft: lookup allowed on the argmax rule");
        check(!halo::program::serve::lookup_allowed(0, kN, drawn, 9, 8), "no proposal: lookup not allowed");
        const auto allowed = halo::program::serve::lookup_choice(pol, conf, kN, 4, kMatch, drawn, 9, 8);
        const auto want = pol.choose_window(conf, kN, 4, kMatch, true);
        check(allowed.lookup == want.lookup && (!want.lookup || allowed.t == want.t),
              "lookup_choice: a drawn lookup runs choose_window(drawn)");
        check(!halo::program::serve::lookup_choice(pol, conf, kN, 4, kMatch, wide, 9, 8).lookup,
              "lookup_choice: a mismatched proposal is refused on the argmax rule");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
