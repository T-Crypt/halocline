# Replay accepted GDP updates after draft rejection

Design only. [llama.cpp #35025](https://github.com/ggml-org/llama.cpp/pull/35025) proposes recurrent replay for NemoChonk. Its Metal results do not predict Ada performance. Halocline already supports partial rollback. The opportunity is to reduce intermediate snapshots, not to add rollback support.

### Implementation plan

- Keep the pre-window GDP and convolution snapshot in `Session::decode_window`. Leave single-row decode unchanged.
- In `forward_rows`, retain the raw convolution inputs, decay and beta per layer and verification row. Bound this journal by the verification width. Do not reuse scratch that another layer overwrites.
- In `settle`, derive the retained row count from `pos - pend_pos_`. Keep the live state on full acceptance. Restore the initial snapshot on complete rejection. Clear the pending replay records after every `settle`: full acceptance, complete rejection and each partial prefix alike. A settled window leaves no journal entry that a later `settle` could read.
- For a partial prefix, restore that snapshot and replay only retained rows. Apply convolution and all three GDP updates in their original order. Do not rerun expert routing or advance MTP history twice.
- Invalidate pending records on reset or external state restoration. Add the journal bytes to `session_fixed_vram_bytes` (`src/models/mistral5/model.cpp:130-142`), which sizes `gdp_slots_` and `conv_slots_` with `kMaxWindow`, and shrink those two buffers to one slot each as part of the design.

### Checks

Compare every prefix against the current slot implementation. Check recurrent state, convolution history, logits and the next draft. Measure snapshot traffic and replay cost across acceptance rates. Reject the change if frequent rejection erases the savings.

### State

Design only. No code on this branch implements the replay: the first attempt (`96f766d`) is withdrawn, and the engine keeps the per-row snapshot schedule in `state_slots.hpp`.

What that attempt got wrong, so the next one starts from facts:

- It shrank `gdp_slots_` and `conv_slots_` to one slot while `settle` still called `state_restore_slot`, which returns the accepted row count. A partial acceptance therefore restored from a slot index above the allocation. One GDP slot is `kGdpLayers * kGdpHeads * kGdpV * kGdpK` = 6,291,456 floats (24 MiB) and one convolution slot is 1,622,016 floats (6.19 MiB), so `kept` = 3 started a device copy 48 MiB past the end of the 24 MiB buffer.
- It journaled inputs that nothing read. `journal_T_` was only ever assigned zero, and no path copied out of `journal_qraw_`, `journal_kraw_`, `journal_vraw_`, `journal_decay_` or `journal_beta_`. Five device-to-device copies per row per GDP layer bought nothing.
- Its own constants disagreed. `journal.hpp` set `kJournalLayers = 20` with the comment `// kGdpLayers`, while the engine's `kGdpLayers` is 32 (`model.cpp:59`), and the write used `t * kJournalLayers + b.gdp_index`. With 32 layers that stride makes consecutive rows overlap, and the estimate sized the buffer for a layout the writes did not use.

The budget that makes the idea worth building: the window keeps at most `kMaxWindow - 1` = 3 journaled rows, 32 layers and 16,992 floats per row and layer, which is 6.22 MiB. Replacing the three extra snapshot slots costs nothing to store and saves three copies of 30.19 MiB per window. The first attempt asked for 20.7 MiB because it sized 16 rows of 20 layers.

A correct attempt needs, in this order: a journal laid out by the engine's own `kGdpLayers`; a replay that restores the pre-window snapshot and re-runs convolution and the three GDP updates for the retained rows in their original order without repeating expert routing or MTP history; the same journal read on every partial branch of `settle`; and the prefix comparison in Checks on the card, because a journal that is written but never read passes every host test.

### Budget correction and replay checks (2026-12-20)

The journal needs storage. Only a four-row window avoids three intermediate snapshots. These calculations use `src/models/mistral5/model.cpp` at `79d392a`, not performance measurements.

- One GDP and convolution snapshot pair occupies 30.1875 MiB (`model.cpp:58-82,130-141`). The size in bytes is `32 × (24 × 64 × 128 + 3 × 16896) × 4`.
- Each layer needs `3072 + 9216 + 4608 + 24 + 72` floats per journal row (`model.cpp:1910-1924`). Reserve `3 × 32 × 16992 × 4` bytes (6.22 MiB).
- For `draft && spec >= 2`, replace four snapshot pairs with one pair and the journal (`model.cpp:1025-1029`). Apply the same change to `session_fixed_vram_bytes`. The fixed payload decreases by 84.34 MiB after rounding.

For width `T > 1`, keep slot zero and journal only rows `0` through `T - 2` (`model.cpp:1137-1150,1927-1938`). Journal writes replace `T - 1` intermediate snapshots. Full acceptance uses the live state, so the final row needs no record.

- Check that width one bypasses capture. For widths two, three and four, expect one, two and three journal rows respectively.
- Check that `row * kGdpLayers + layer` gives each record a distinct index within the allocation.
- Compare every retained prefix on the card against the slot schedule in `tests/models/mistral5/verify_state_test.cpp`. Check recurrent state, convolution history, next-step logits and the next draft.
- To prove replay reads the journal, keep two rows from a four-row window. Change one raw Q value in journal row one before replay. Require that value in the newest history entry (`src/models/mistral5/kernels/ops.cu:142-145`). Repeat from the original inputs with only row two changed. Require identical history to the unmodified run.
- After each acceptance outcome, call `settle` again. Require no further journal reads. Check the same invariant after reset and external state restoration.
