// include/halo/kernels/speculative_pick.hpp - one row's token under a drawn draft (speculative sampling).
//
// The sampler's drawn rows (`SamplerParams::n_drawn`, `sampler.cu` drawn_pick) run this on the device, and the CPU
// tests (`tests/spec/spec_sampling_law_test.cpp`) run the same source on the host, so the output law they prove is the
// law of the kernel's rule.
//
// Row t's final distribution p is prob(i) over ids[0 .. n), n > 0.  The draft d was drawn from the proposal q, given as
// q_p[j] over q_ids[j], j < q_n: the ids the drafter represents (an id outside them has q = 0), divided here by their
// summed mass (E2: denominators come from the represented q mass).  A drafter that draws from its float weights
// normalized by their own sum is then matched exactly, though the floats need not sum to 1.  The row keeps d with probability min(1, p(d) / q(d)) on `keep_u`, else draws
// from the residual max(p - q, 0) with `draw_u`, the residual's denominator being its own summed mass over the row's
// ids.  Then the token has the law p exactly, and is d with probability sum min(p, q).  A point mass (q_n = 1, q_p = 1:
// an argmax draft) keeps d with probability p(d) and otherwise draws p without d.
//
// `pick`, the row's plain draw, stands when the residual has no mass (only by rounding: an empty residual means
// p <= q everywhere, which keeps the draft).  The uniforms are callables so the device draws each Philox value only
// where the rule reads it.
#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define SPEC_PICK_HD __host__ __device__
#else
#define SPEC_PICK_HD
#endif

namespace halo::kernels {

template <class Prob, class KeepU, class DrawU>
SPEC_PICK_HD inline int speculative_pick(const int* ids, Prob prob, int n, int d, const int* qi, const float* qp,
                                         int q_n, KeepU keep_u, DrawU draw_u, int pick) {
    double q_mass = 0.0;
    for (int j = 0; j < q_n; ++j) q_mass += (double) qp[j];
    const auto q_of = [&](int v) {
        for (int j = 0; j < q_n; ++j)
            if (qi[j] == v) return q_mass > 0.0 ? (double) qp[j] / q_mass : 0.0;
        return 0.0;
    };
    double pd = 0.0;
    for (int i = 0; i < n; ++i)
        if (ids[i] == d) { pd = prob(i); break; }
    const double qd = q_of(d);
    const float keep = keep_u();
    if (qd > 0.0 && (pd >= qd || (double) keep * qd < pd)) return d;
    double mass = 0.0;
    for (int i = 0; i < n; ++i) mass += fmax(prob(i) - q_of(ids[i]), 0.0);
    if (!(mass > 0.0)) return pick;
    const double thr = (double) draw_u() * mass;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        const double r = fmax(prob(i) - q_of(ids[i]), 0.0);
        if (r <= 0.0) continue;
        cum += r;
        last = i;
        if (thr < cum) return ids[i];
    }
    return last >= 0 ? ids[last] : pick;
}

}  // namespace halo::kernels
