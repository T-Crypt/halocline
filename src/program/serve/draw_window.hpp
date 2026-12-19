// src/program/serve/draw_window.hpp - the drawn-draft policy rule shared by the session engine's solo and batch windows.
#pragma once

#include "halo/spec/draft_policy.hpp"

#include <cstdint>

namespace halo::program::serve {

/// The policy's window for a request's drafts; `drawn` comes from kernels::may_draw_drafts with the session's block
/// drafter and the vocabulary width, so a session whose drafts stay argmax keeps the argmax rule.
inline int window_for_drafts(const halo::spec::DraftPolicy& policy, const float* conf, int n_draft, bool drawn) {
    return policy.window(conf, n_draft, drawn);
}

/// Whether a lookup proposal (k > 0) may replace the drafter's window: always when there is no drafter draft or the
/// drafts are drawn (the first-token test would read draft 0's own value), otherwise only when its first token is draft
/// 0's.
inline bool lookup_allowed(int k, int n_draft, bool drawn, int32_t proposal0, int32_t draft0) {
    return k > 0 && (n_draft == 0 || drawn || proposal0 == draft0);
}

/// The policy's lookup choice for a window, with the first-token rule above; its Pick has lookup false when the
/// proposal is not allowed (the caller keeps the window it already chose).
inline halo::spec::DraftPolicy::Pick lookup_choice(const halo::spec::DraftPolicy& policy, const float* conf, int n_draft,
                                                   int k, int match, bool drawn, int32_t proposal0, int32_t draft0) {
    if (!lookup_allowed(k, n_draft, drawn, proposal0, draft0)) return {};
    return policy.choose_window(conf, n_draft, k, match, drawn);
}

}  // namespace halo::program::serve
