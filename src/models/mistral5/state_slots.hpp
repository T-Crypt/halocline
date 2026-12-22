// src/models/mistral5/state_slots.hpp - which saved recurrent-state slot a verify window commits.
//
// A decode window of T rows saves slot 0 before row 0 and slot t + 1 after row t (for t < T - 1). The primary
// state is left after row T - 1. If the engine accepts `kept` rows (0..T), the committed state is slot `kept`,
// or the primary state when kept == T.
#pragma once

namespace halo::models::mistral5 {

inline int state_restore_slot(int kept_rows, int window_rows) {
    return kept_rows >= window_rows ? -1 : kept_rows;
}

}  // namespace halo::models::mistral5
