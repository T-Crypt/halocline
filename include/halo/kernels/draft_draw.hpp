// include/halo/kernels/draft_draw.hpp - a drafter's draft drawn from its own proposal q, for speculative sampling.
//
// The drafter's head leaves a short list of candidate rows with exact scores (the sparse MTP head: the rows its 2-bit
// proxy rescored).  draft_q_draw takes the kDraftQ best of them (score, then the lower row), makes q the softmax of their
// scores at the request's temperature, normalized over those entries alone (the represented mass: an id outside them has
// q = 0), and draws the draft from q.  q goes to the verifier as float weights; the draw uses the same floats over
// their own sum, which is the denominator speculative_pick divides by, so the verifier holds exactly the q the draft was
// drawn from.  The device kernel (draft_draw.cu) and the CPU tests (tests/spec/draft_draw_test.cpp) run this source.
//
// The map from rows to token ids must be one to one on the listed rows: the verifier looks a token up by id.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define DRAFT_DRAW_HD __host__ __device__
#else
#define DRAFT_DRAW_HD
#endif

namespace halo::kernels {

/// Entries of a drawn draft's q.
constexpr int kDraftQ = 20;

/// What a drawn draft reads at launch time, in device memory: a captured graph replays its kernels' arguments, so the
/// request's values live here.  Step j of a round draws Philox (seed, counter + j) on the draft stream.
struct DraftDrawParams {
    uint64_t seed = 0;
    uint64_t counter = 0;      ///< the round's first draw index; the host never reuses an index within a request
    float temperature = 1.0f;  ///< the request's
    int pad = 0;
};

/// The draw indices of one request's rounds: a round reserves `span` indices and its chain step j draws base + j (j <
/// span), so no index repeats within the request whatever the rounds' lengths.  A rejected round's unused draws are
/// never drawn again: a later round's draft cannot share a uniform with a draft whose chance an earlier round's state
/// already read.  A new request (a new seed) starts over.
struct DraftDrawIndex {
    uint64_t next = 0;
    uint64_t round(int span) {
        const uint64_t base = next;
        next += (uint64_t) (span > 0 ? span : 0);
        return base;
    }
};

/// One request's drawn-draft state: the switch, temperature, seed and next draw index.  A request owns its own and
/// threads it through its draft calls; another request's setup or rounds never change this request's draw stream.
struct DraftDrawState {
    bool enabled = false;
    float temperature = 1.0f;
    uint64_t seed = 0;
    DraftDrawIndex index{};
    /// A request's setup: `on` arms drawing at `temp` with `seed`, and the draw indices start over.
    void begin(bool on, float temp, uint64_t seed_) {
        enabled = on;
        temperature = temp;
        seed = seed_;
        index = {};
    }
    /// The draw parameters of one round of `span` indices; false while disabled (no index is consumed).
    bool next_round(DraftDrawParams& out, int span) {
        if (!enabled) return false;
        out.seed = seed;
        out.counter = index.round(span);
        out.temperature = temperature;
        out.pad = 0;
        return true;
    }
};

/// Whether the sparse verifier's drawn rule applies to a window: only a request that lets the MTP draw its drafts
/// (`mtp_drawn`), a window of drafts after the last kept token (`e0 == 0`), and neither the quality gate nor relaxed
/// acceptance.  A seeded, greedy, batch-slot or other argmax request sets false and keeps the old path.
inline bool drawn_window_on(bool mtp_drawn, int e0, bool quality_gate, bool relaxed) {
    return mtp_drawn && e0 == 0 && !quality_gate && !relaxed;
}

/// One thread: from the n listed entries (rows[i], score(i); a negative row, a row whose map entry is negative and a
/// score that is not finite are skipped) the draft's q into q_ids / q_p (kDraftQ slots, unused ones -1 and 0) and the
/// draft drawn on the uniform u in [0, 1).  Returns the draft's token id, or -1 when no entry qualifies.
template <class Score>
DRAFT_DRAW_HD inline int draft_q_draw(int n, const int32_t* rows, Score score, const int32_t* map, float temperature,
                                      float u, int32_t* q_ids, float* q_p) {
    int sel[kDraftQ];
    float s[kDraftQ];
    int k = 0;
    for (int it = 0; it < kDraftQ; ++it) {
        // the best entry strictly after the last one taken, in the order (score down, row up)
        int bi = -1, br = 0;
        float bv = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int r = rows[i];
            if (r < 0 || (map != nullptr && map[r] < 0)) continue;
            const float v = score(i);
            if (!(v > -INFINITY && v < INFINITY)) continue;
            if (k > 0 && !(v < s[k - 1] || (v == s[k - 1] && r > rows[sel[k - 1]]))) continue;
            if (bi < 0 || v > bv || (v == bv && r < br)) { bi = i; bv = v; br = r; }
        }
        if (bi < 0) break;
        sel[k] = bi;
        s[k] = bv;
        ++k;
    }
    for (int j = 0; j < kDraftQ; ++j) { q_ids[j] = -1; q_p[j] = 0.0f; }
    if (k == 0) return -1;
    const double inv_t = 1.0 / (double) temperature;
    double e[kDraftQ], sum = 0.0;
    for (int j = 0; j < k; ++j) {
        e[j] = exp(((double) s[j] - (double) s[0]) * inv_t);
        sum += e[j];
    }
    double mass = 0.0;   // the floats' own sum, in slot order: speculative_pick's denominator
    for (int j = 0; j < k; ++j) {
        const int r = rows[sel[j]];
        q_ids[j] = map != nullptr ? map[r] : r;
        q_p[j] = (float) (e[j] / sum);
        mass += (double) q_p[j];
    }
    const double thr = (double) u * mass;
    double cum = 0.0;
    for (int j = 0; j < k; ++j) {
        cum += (double) q_p[j];
        if (thr < cum) return q_ids[j];
    }
    return q_ids[0];   // not reached: u < 1 puts thr below the last cumulative sum, which is `mass`
}

/// The device launch: one thread runs draft_q_draw on the list a head left (rows, scores, the count at *n_rows) with
/// Philox (params->seed, params->counter + step) on the draft stream and the request's temperature.  The draft goes to
/// *out_id (the chain's next input) and q to q_ids / q_p; with no entry, *out_id stays and q is the point mass on it.
/// `u_out` (optional): the uniform it drew, for the parity test.
struct DraftDrawArgs {
    const int32_t* rows = nullptr;
    const float* scores = nullptr;
    const int32_t* n_rows = nullptr;
    const int32_t* map = nullptr;
    const DraftDrawParams* params = nullptr;
    int step = 0;
    int32_t* out_id = nullptr;
    int32_t* q_ids = nullptr;
    float* q_p = nullptr;
    float* u_out = nullptr;
};
void draft_draw(const DraftDrawArgs& a, void* stream);

}  // namespace halo::kernels
