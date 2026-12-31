// src/models/mistral5/state_slots.hpp - which saved recurrent-state slot a verify window commits.
//
// A decode window of T rows saves slot t + 1 after row t for t < T - 1 (slots 1..T - 1). The primary state is left
// after row T - 1. No slot is saved before row 0, so a window cannot roll back to zero kept rows. If the engine
// accepts `kept` rows (1..T), the committed state is slot `kept`, or the primary state when kept == T.
#pragma once

namespace halo::models::mistral5 {

inline int state_restore_slot(int kept_rows, int window_rows) {
    if (kept_rows <= 0 || kept_rows >= window_rows) return -1;
    return kept_rows;
}

}  // namespace halo::models::mistral5
