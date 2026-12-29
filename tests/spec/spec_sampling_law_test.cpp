// tests/spec/spec_sampling_law_test.cpp - the output law of speculative sampling (E2), on the CPU.
//
// The sampler keeps a drawn draft d with probability min(1, p(d) / q(d)) and otherwise draws the residual
// max(p - q, 0) (speculative_pick.hpp, the source the sampler kernel runs).  Then every row's token has the target's law
// p, and a window's tokens have the target's joint law, provided that the window's width depends only on the context
// and on earlier rounds, and that q is the proposal the draft was drawn from, normalized over the ids it represents.
//
//   1. Exact enumeration of one row (vocabularies of 4, 6 and 8, the uniforms' constant pieces): accepted plus residual
//      is p, the draft comes out with probability sum min(p, q), and an argmax draft (a point mass) is kept with
//      probability p(d), the rate of the row's own draw landing on it.  The rule divides q by its represented mass
//      (2026-12-18): float weights that do not sum to 1 (drawn from as weights over their own sum) and a q handed over
//      at 3/4 of its mass keep the law; a q of another shape than the one the draft was drawn from breaks it.
//   2. Exact enumeration of three tokens over whole windows (vocabulary 4): argmax drafts with the sparse path's width
//      rule (draft_keep over the drafts' chances), drawn drafts with a context-only width and with a prefix rule over
//      the chain's chances keep the target's joint law.  A width that looks ahead at the chances after a drawn draft
//      (which depend on that draft) does not.
//   3. A seeded run of the serve loop's order (the width from draft_keep at DraftCumAdapt's threshold, the round, then
//      observe): a chi-square over the three-token sequences against the exact law passes, and the width read again
//      after the round's draws (before its observe) is the width the round ran.  A width that depends on the same
//      round's acceptance (a peek at row 0's keep test) fails the same chi-square.
#include "halo/core/draft_cum.hpp"
#include "halo/kernels/speculative_pick.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <vector>

namespace {

using halo::kernels::speculative_pick;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// A row's final distribution as the sampler leaves it: the kept ids, best first, and their probabilities.
struct Row {
    std::vector<int> ids;
    std::vector<double> prob;
};

// A proposal over the ids it represents: float weights, divided by their summed mass (the represented mass is the
// denominator, as the rule divides).
struct Proposal {
    std::vector<int> ids;
    std::vector<float> p;
    double mass() const {
        double m = 0.0;
        for (float x : p) m += (double) x;
        return m;
    }
    double of(int v) const {
        for (size_t j = 0; j < ids.size(); ++j)
            if (ids[j] == v) return (double) p[j] / mass();
        return 0.0;
    }
};

Row row_of(const std::vector<double>& p) {
    Row r;
    for (int v = 0; v < (int) p.size(); ++v)
        if (p[(size_t) v] > 0.0) r.ids.push_back(v);
    std::stable_sort(r.ids.begin(), r.ids.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    for (int v : r.ids) r.prob.push_back(p[(size_t) v]);
    return r;
}

double prob_of(const Row& r, int v) {
    for (size_t i = 0; i < r.ids.size(); ++i)
        if (r.ids[i] == v) return r.prob[i];
    return 0.0;
}

// The row's plain draw, as the sampler makes it before the drawn-draft rule: the first id whose cumulative probability
// passes the uniform.
int plain_pick(const Row& r, float u) {
    double cum = 0.0;
    for (size_t i = 0; i < r.ids.size(); ++i) {
        cum += r.prob[i];
        if ((double) u < cum) return r.ids[i];
    }
    return r.ids.back();
}

// One row with a drawn draft d: the sampler's rule on its two uniforms (keep stream, the row's own).
int row_pick(const Row& r, int d, const Proposal& q, float uk, float ud) {
    return speculative_pick(r.ids.data(), [&](int i) { return r.prob[(size_t) i]; }, (int) r.ids.size(), d,
                            q.ids.data(), q.p.data(), (int) q.ids.size(), [&] { return uk; }, [&] { return ud; },
                            plain_pick(r, ud));
}

std::vector<double> cut_points(std::vector<double> c) {
    c.push_back(0.0);
    c.push_back(1.0);
    for (double& x : c) x = std::clamp(x, 0.0, 1.0);
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    return c;
}

// The exact law of row_pick over its two uniforms: the rule is constant between the keep test's threshold p(d) / q(d)
// and between the residual's (and the plain draw's) cumulative bounds, so one call per piece, weighted by its area.
std::vector<double> row_law(const Row& r, int d, const Proposal& q, int V) {
    const double pd = prob_of(r, d), qd = q.of(d);
    std::vector<double> kc, dc;
    if (qd > 0.0 && pd < qd) kc.push_back(pd / qd);
    double mass = 0.0;
    for (size_t i = 0; i < r.ids.size(); ++i) mass += std::max(r.prob[i] - q.of(r.ids[i]), 0.0);
    double cum = 0.0, pc = 0.0;
    for (size_t i = 0; i < r.ids.size(); ++i) {
        pc += r.prob[i];
        dc.push_back(pc);
        const double res = std::max(r.prob[i] - q.of(r.ids[i]), 0.0);
        if (res <= 0.0 || mass <= 0.0) continue;
        cum += res;
        dc.push_back(cum / mass);
    }
    kc = cut_points(kc);
    dc = cut_points(dc);
    std::vector<double> law((size_t) V, 0.0);
    for (size_t a = 0; a + 1 < kc.size(); ++a)
        for (size_t b = 0; b + 1 < dc.size(); ++b) {
            const double w = (kc[a + 1] - kc[a]) * (dc[b + 1] - dc[b]);
            if (w <= 0.0) continue;
            const int x = row_pick(r, d, q, (float) (0.5 * (kc[a] + kc[a + 1])), (float) (0.5 * (dc[b] + dc[b + 1])));
            law[(size_t) x] += w;
        }
    return law;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// k positive integer weights summing to 64: a proposal whose floats are exact and sum to exactly 1
std::vector<float> dyadic(std::mt19937& rng, int k) {
    std::vector<int> w((size_t) k, 1);
    std::uniform_int_distribution<int> pick(0, k - 1);
    for (int left = 64 - k; left > 0; --left) ++w[(size_t) pick(rng)];
    std::vector<float> f;
    for (int x : w) f.push_back((float) x / 64.0f);
    return f;
}

// ---- 1. one row, exact
void row_tests() {
    std::printf("one row, exact enumeration\n");
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double err_point = 0, err_keep_point = 0, err_q = 0, err_keep_q = 0, err_shrunk = 0, err_float = 0, err_shape = 0;
    int cases = 0;
    for (const int V : {4, 6, 8})
        for (int c = 0; c < 300; ++c, ++cases) {
            std::vector<double> p((size_t) V);
            double s = 0;
            // ids the row does not keep (p = 0), and no probability so small that the float uniforms cannot reach it
            for (double& x : p) { x = u01(rng) < 0.25 ? 0.0 : 0.01 + std::pow(u01(rng), 2.0); s += x; }
            if (c % 25 == 0) { std::fill(p.begin(), p.end(), 0.0); p[(size_t) (c % V)] = 1.0; s = 1.0; }
            if (s <= 0.0) { p[0] = 1.0; s = 1.0; }
            for (double& x : p) x /= s;
            const Row r = row_of(p);
            // an argmax draft: the point mass on d, every d (one the row does not keep included)
            for (int d = 0; d < V; ++d) {
                const std::vector<double> law = row_law(r, d, Proposal{{d}, {1.0f}}, V);
                err_point = std::max(err_point, max_diff(law, p));
                err_keep_point = std::max(err_keep_point, std::fabs(law[(size_t) d] - p[(size_t) d]));
            }
            // a drawn draft: q over a random subset of the vocabulary (ids the row does not keep included)
            std::vector<int> all((size_t) V);
            for (int v = 0; v < V; ++v) all[(size_t) v] = v;
            std::shuffle(all.begin(), all.end(), rng);
            const int k = 1 + (int) (rng() % (unsigned) V);
            Proposal q{std::vector<int>(all.begin(), all.begin() + k), dyadic(rng, k)};
            // the law of drafts drawn from `drawn` (weights over their own sum) and verified against `told`
            const auto mixed = [&](const Proposal& drawn, const Proposal& told, double* keep) {
                std::vector<double> total((size_t) V, 0.0);
                for (size_t j = 0; j < drawn.ids.size(); ++j) {
                    const int d = drawn.ids[j];
                    const double qd = drawn.of(d);
                    const std::vector<double> law = row_law(r, d, told, V);
                    for (int v = 0; v < V; ++v) total[(size_t) v] += qd * law[(size_t) v];
                    if (keep) *keep += qd * law[(size_t) d];
                }
                return total;
            };
            double keep = 0.0, want_keep = 0.0;
            for (int v = 0; v < V; ++v) want_keep += std::min(p[(size_t) v], q.of(v));
            err_q = std::max(err_q, max_diff(mixed(q, q, &keep), p));
            err_keep_q = std::max(err_keep_q, std::fabs(keep - want_keep));
            Proposal shrunk = q;   // the same q handed over at 3/4 of its represented mass
            for (float& x : shrunk.p) x *= 0.75f;
            err_shrunk = std::max(err_shrunk, max_diff(mixed(q, shrunk, nullptr), p));
            Proposal fl = q;   // float weights that do not sum to 1, as a drafter's softmax leaves them
            for (float& x : fl.p) x = (float) ((double) x * (1.0 + 0.01 * u01(rng)) / 3.0);
            err_float = std::max(err_float, max_diff(mixed(fl, fl, nullptr), p));
            if (k > 1) {   // the verifier told another shape than the drafts were drawn from
                Proposal other = q;
                std::reverse(other.p.begin(), other.p.end());
                bool differs = false;
                for (int j = 0; j < k; ++j) differs |= other.p[(size_t) j] != q.p[(size_t) j];
                if (differs) err_shape = std::max(err_shape, max_diff(mixed(q, other, nullptr), p));
            }
        }
    std::printf("  %d rows: point mass max |law - p| %.3g, keep - p(d) %.3g; drawn q max |law - p| %.3g, keep - sum "
                "min(p,q) %.3g; q at 3/4 mass %.3g, float weights off 1 %.3g, another shape %.3g\n",
                cases, err_point, err_keep_point, err_q, err_keep_q, err_shrunk, err_float, err_shape);
    check(err_point < 1e-12, "argmax draft: accepted plus residual is p");
    check(err_keep_point < 1e-12, "argmax draft: kept with probability p(d), as the row's own draw would land on it");
    check(err_q < 1e-12, "drawn draft over a represented subset: accepted plus residual is p");
    check(err_keep_q < 1e-12, "drawn draft: the draft comes out with probability sum min(p, q)");
    check(err_shrunk < 1e-12, "q handed over at 3/4 of its mass: divided by its represented mass, the law holds");
    check(err_float < 1e-12, "float weights that do not sum to 1, drawn over their own sum: the law holds");
    check(err_shape > 1e-2, "q of another shape than the drafts were drawn from: the law is not p");
}

// ---- the toy model: target and drafter distributions over V = 4 tokens, fixed functions of the prefix
constexpr int kV = 4, kL = 3, kS = 4;   // vocabulary, tokens in a sequence, widest window

uint32_t key_of(const std::vector<int>& prefix) {
    uint32_t k = 1;
    for (int v : prefix) k = k * 7u + (uint32_t) v + 1u;
    return k;
}

const std::vector<double>& target(const std::vector<int>& prefix) {
    static std::map<uint32_t, std::vector<double>> memo;
    const uint32_t k = key_of(prefix);
    auto it = memo.find(k);
    if (it != memo.end()) return it->second;
    std::mt19937 rng(1000u + k);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> p(kV);
    double s = 0;
    for (double& x : p) { x = 0.03 + std::pow(u01(rng), 3.0); s += x; }
    for (double& x : p) x /= s;
    return memo.emplace(k, p).first->second;
}

// The drafter: a different model, sharper than the target and with noise.  It covers the target's three likeliest ids
// (the fourth is not represented), in 64ths so its floats are exact and sum to 1.
const Proposal& drafter(const std::vector<int>& prefix) {
    static std::map<uint32_t, Proposal> memo;
    const uint32_t k = key_of(prefix);
    auto it = memo.find(k);
    if (it != memo.end()) return it->second;
    std::mt19937 rng(5000u + k);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const std::vector<double>& p = target(prefix);
    std::vector<int> ids = {0, 1, 2, 3};
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    ids.pop_back();
    double w[3], s = 0;
    for (int j = 0; j < 3; ++j) { w[j] = p[(size_t) ids[(size_t) j]] * p[(size_t) ids[(size_t) j]] * (0.4 + 1.2 * u01(rng)); s += w[j]; }
    int n64[3], used = 0, top = 0;
    for (int j = 0; j < 3; ++j) {
        n64[j] = std::max(1, (int) (64.0 * w[j] / s));
        used += n64[j];
        if (w[j] > w[top]) top = j;
    }
    n64[top] += 64 - used;
    std::vector<float> q;
    for (int j = 0; j < 3; ++j) q.push_back((float) n64[j] / 64.0f);
    return memo.emplace(k, Proposal{ids, q}).first->second;
}

int argmax_of(const Proposal& q) {
    size_t b = 0;
    for (size_t j = 1; j < q.ids.size(); ++j)
        if (q.p[j] > q.p[b] || (q.p[j] == q.p[b] && q.ids[j] < q.ids[b])) b = j;
    return q.ids[b];
}
float max_of(const Proposal& q) { return *std::max_element(q.p.begin(), q.p.end()); }

int seq_index(const std::vector<int>& s) {
    int i = 0;
    for (int k = 0; k < kL; ++k) i = i * kV + s[(size_t) k];
    return i;
}

std::vector<double> exact_seq_law() {
    std::vector<double> law((size_t) std::pow(kV, kL), 0.0);
    std::function<void(std::vector<int>, double)> go = [&](std::vector<int> s, double w) {
        if ((int) s.size() == kL) { law[(size_t) seq_index(s)] += w; return; }
        const std::vector<double>& p = target(s);
        for (int x = 0; x < kV; ++x) {
            std::vector<int> n = s;
            n.push_back(x);
            go(n, w * p[(size_t) x]);
        }
    };
    go({}, 1.0);
    return law;
}

// A window's drafts: the chain of up to kS - 1 drafts after `ctx` with each draft's proposal and its stated chance (the
// drafter's top probability at the step that drew it, as a drafter reports it).
struct Chain {
    std::vector<int> d;
    std::vector<Proposal> q;
    std::vector<float> chance;
};

enum class Width { SparseRule, ContextOnly, PrefixChances, LookAhead };

// The window: argmax drafts (`drawn` off) take the sparse path's rule over their chances; drawn drafts take one of the
// rules under test.  Every rule here sees the drafts' chances only, never a verify result.
int width_of(Width w, const std::vector<int>& ctx, const Chain& c, float th) {
    int T = 1;
    switch (w) {
        case Width::SparseRule:
        case Width::PrefixChances:
            // draft j stays while the joint chance of drafts 0..j stays at or above the threshold (qfn draft_window)
            while (T < kS && halo::core::draft_keep(c.chance.data(), T - 1, th)) ++T;
            return T;
        case Width::ContextOnly: {
            // the chances of the argmax chain after ctx: a function of the context alone
            std::vector<int> s = ctx;
            float ch[kS];
            for (int j = 0; j < kS - 1; ++j) {
                const Proposal& q = drafter(s);
                ch[j] = max_of(q);
                s.push_back(argmax_of(q));
            }
            while (T < kS && halo::core::draft_keep(ch, T - 1, th)) ++T;
            return T;
        }
        case Width::LookAhead: {
            // the window with the most expected tokens per unit cost over all sizes (DraftPolicy::window's shape), at
            // costs with a step at the second row: whether draft j is kept can turn on the chance after it, which
            // the drawn draft j moved
            constexpr double cost[kS + 1] = {0.0, 1.0, 1.5, 1.6, 1.7};
            double e = 1.0, all = 1.0, best = 1.0;
            for (int t = 2; t <= kS; ++t) {
                all *= halo::core::draft_cum_acc(c.chance[(size_t) t - 2]);
                e += all;
                const double r = e / cost[t];
                if (r > best) { best = r; T = t; }
            }
            return T;
        }
    }
    return T;
}

// ---- 2. whole windows, exact
std::vector<double> window_law(bool drawn, Width w) {
    std::vector<double> law((size_t) std::pow(kV, kL), 0.0);
    const float th = halo::core::kDraftCumBase0;
    std::function<void(const std::vector<int>&, double)> window;
    // the rows of a window with its drafts fixed: row t (context ctx + d_1..d_t) keeps or replaces draft t + 1
    std::function<void(const std::vector<int>&, const Chain&, int, int, double)> rows =
        [&](const std::vector<int>& s, const Chain& c, int T, int t, double wgt) {
            if ((int) s.size() == kL) { law[(size_t) seq_index(s)] += wgt; return; }
            const Row r = row_of(target(s));
            if (t == T - 1) {   // the last row: the plain draw
                for (int x = 0; x < kV; ++x) {
                    std::vector<int> n = s;
                    n.push_back(x);
                    window(n, wgt * target(s)[(size_t) x]);
                }
                return;
            }
            const int d = c.d[(size_t) t];
            const Proposal q = drawn ? c.q[(size_t) t] : Proposal{{d}, {1.0f}};
            const std::vector<double> rl = row_law(r, d, q, kV);
            for (int x = 0; x < kV; ++x) {
                if (rl[(size_t) x] <= 0.0) continue;
                std::vector<int> n = s;
                n.push_back(x);
                if (x == d) rows(n, c, T, t + 1, wgt * rl[(size_t) x]);
                else window(n, wgt * rl[(size_t) x]);
            }
        };
    // every chain of drafts with its probability, then the window its rule takes
    window = [&](const std::vector<int>& ctx, double wgt) {
        if ((int) ctx.size() == kL) { law[(size_t) seq_index(ctx)] += wgt; return; }
        std::function<void(Chain, std::vector<int>, double)> draft = [&](Chain c, std::vector<int> s, double cw) {
            if ((int) c.d.size() == kS - 1) {
                rows(ctx, c, width_of(drawn ? w : Width::SparseRule, ctx, c, th), 0, wgt * cw);
                return;
            }
            const Proposal& q = drafter(s);
            if (!drawn) {
                c.d.push_back(argmax_of(q));
                c.q.push_back(q);
                c.chance.push_back(max_of(q));
                s.push_back(c.d.back());
                draft(c, s, cw);
                return;
            }
            for (size_t j = 0; j < q.ids.size(); ++j) {
                Chain n = c;
                n.d.push_back(q.ids[j]);
                n.q.push_back(q);
                n.chance.push_back(max_of(q));
                std::vector<int> ns = s;
                ns.push_back(q.ids[j]);
                draft(n, ns, cw * (double) q.p[j]);
            }
        };
        draft(Chain{}, ctx, 1.0);
    };
    window({}, 1.0);
    return law;
}

void window_tests() {
    std::printf("three tokens over whole windows, exact enumeration\n");
    const std::vector<double> want = exact_seq_law();
    const double e_sparse = max_diff(window_law(false, Width::SparseRule), want);
    const double e_ctx = max_diff(window_law(true, Width::ContextOnly), want);
    const double e_prefix = max_diff(window_law(true, Width::PrefixChances), want);
    const double e_look = max_diff(window_law(true, Width::LookAhead), want);
    std::printf("  max |law - target| over %zu sequences: argmax drafts, sparse rule %.3g; drawn drafts: context width "
                "%.3g, prefix chances %.3g, look-ahead %.3g\n",
                want.size(), e_sparse, e_ctx, e_prefix, e_look);
    check(e_sparse < 1e-12, "argmax drafts, the sparse path's width rule: the target's joint law");
    check(e_ctx < 1e-12, "drawn drafts, a width from the context only: the target's joint law");
    check(e_prefix < 1e-12, "drawn drafts, a width from the chances up to each draft: the target's joint law");
    check(e_look > 1e-4, "drawn drafts, a width that reads the chances after a draft: not the target's law");
}

// ---- 3. a seeded run of the serve loop's order
float uniform(std::mt19937_64& rng) { return (float) (rng() >> 40) * (1.0f / 16777216.0f); }

struct RunResult {
    std::vector<double> count;
    long width_rereads_changed = 0;
    long windows = 0, drafts = 0, kept = 0;
};

// `peek`: the width reads row 0's keep test before the window runs (a narrow window when the draft would be refused,
// whose only row then takes its plain draw on the same uniform): the forbidden dependence, for the control.
RunResult seeded_run(bool peek, int n_seq, uint64_t seed) {
    RunResult res;
    res.count.assign((size_t) std::pow(kV, kL), 0.0);
    std::mt19937_64 rng(seed);
    halo::core::DraftCumAdapt adapt;   // the request's threshold, carried over every window of every sequence
    for (int n = 0; n < n_seq; ++n) {
        std::vector<int> s;
        while ((int) s.size() < kL) {
            Chain c;
            std::vector<int> ctx = s;
            for (int j = 0; j < kS - 1; ++j) {
                const Proposal& q = drafter(ctx);
                c.d.push_back(argmax_of(q));
                c.chance.push_back(max_of(q));
                ctx.push_back(c.d.back());
            }
            int T = width_of(Width::SparseRule, s, c, adapt.th());
            // the round's draws, two per row (the keep stream and the row's own), drawn after the width
            float uk[kS], ud[kS];
            for (int t = 0; t < kS; ++t) { uk[t] = uniform(rng); ud[t] = uniform(rng); }
            if (peek && T > 1) {
                const double p0 = prob_of(row_of(target(s)), c.d[0]);
                if (!((double) uk[0] < p0)) T = 1;
            }
            int out[kS];
            ctx = s;
            for (int t = 0; t < T; ++t) {
                const Row r = row_of(target(ctx));
                out[t] = t + 1 < T ? row_pick(r, c.d[(size_t) t], Proposal{{c.d[(size_t) t]}, {1.0f}}, uk[t], ud[t])
                                   : plain_pick(r, ud[t]);
                if (t + 1 < T) ctx.push_back(c.d[(size_t) t]);
            }
            int a = 0;   // accept_drafts: the drafts up to the first row whose token is not the next draft
            while (a < T - 1 && c.d[(size_t) a] == out[a]) ++a;
            // the width read again now, after the round's draws and before its observe
            if (!peek && width_of(Width::SparseRule, s, c, adapt.th()) != T) ++res.width_rereads_changed;
            for (int i = 0; i <= a && (int) s.size() < kL; ++i) s.push_back(out[i]);
            adapt.observe(c.chance.data(), T - 1, a);
            ++res.windows;
            res.drafts += T - 1;
            res.kept += a;
        }
        res.count[(size_t) seq_index(s)] += 1.0;
    }
    return res;
}

double chi_square(const std::vector<double>& count, const std::vector<double>& p, double n) {
    double x = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = n * p[i];
        x += (count[i] - e) * (count[i] - e) / e;
    }
    return x;
}

// the chi-square quantile at the normal deviate z (Wilson-Hilferty)
double chi_square_at(int df, double z) {
    const double k = (double) df, h = 2.0 / (9.0 * k);
    return k * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

void seeded_tests() {
    std::printf("seeded run of the serve loop's order\n");
    const std::vector<double> want = exact_seq_law();
    const int n = 200000, df = (int) want.size() - 1;
    const double lim4 = chi_square_at(df, 3.719), lim6 = chi_square_at(df, 4.753);   // p = 1e-4, 1e-6
    const RunResult ok = seeded_run(false, n, 20261218);
    const double x_ok = chi_square(ok.count, want, n);
    std::printf("  %d sequences, %ld windows, %ld of %ld drafts kept: chi-square %.1f (df %d, p = 1e-4 at %.1f)\n", n,
                ok.windows, ok.kept, ok.drafts, x_ok, df, lim4);
    check(x_ok < lim4, "the width from earlier rounds and the context: the target's law (chi-square)");
    check(ok.width_rereads_changed == 0, "the width read again after the round's draws is the width the round ran");
    check(ok.kept > 0 && ok.kept < ok.drafts, "the run keeps some drafts and refuses others");
    const RunResult bad = seeded_run(true, n, 20261218);
    const double x_bad = chi_square(bad.count, want, n);
    std::printf("  the peeking width: chi-square %.1f (p = 1e-6 at %.1f)\n", x_bad, lim6);
    check(x_bad > lim6, "a width that reads the same round's keep test: rejected by the chi-square");
}

}  // namespace

int main() {
    std::printf("spec_sampling_law_test\n");
    row_tests();
    window_tests();
    seeded_tests();
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
