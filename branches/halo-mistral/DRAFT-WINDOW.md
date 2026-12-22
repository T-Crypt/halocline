# Compare one MTP draft with longer windows

The [fixed-width study](evals/2026-12-19/draft-window/) compares four caps with the existing policy.
The [Metal result](https://github.com/ggml-org/llama.cpp/pull/35025) motivated the comparison. It does not predict Ada performance.
No fixed width won on every prompt. Keep the default policy.

## Policy and controls

`--spec 4` sets a ceiling. The width includes the anchor.
`DraftPolicy::window` in `src/spec/draft_policy.cpp` uses observed costs and acceptance probabilities to estimate tokens per millisecond.
It also probes widths with stale or missing measurements.
In `src/program/serve/session_engine.cpp`, `drafts_ahead` normally requests two or three drafts at this ceiling.
The policy can verify fewer proposals than the drafter supplied. Prompt lookup can replace the proposals.

`--draft-window N` accepts integers from 0 through 4. Zero keeps the policy.
A positive value caps each solo window at N and requests N minus one proposals.
The window also respects the model limit, remaining context and number of available drafts.
The override disables solo prompt lookup. It does not force batch slots.
The policy still observes the rounds. Use a separate process for each arm.

Width one keeps MTP memory but requests no drafts. `--spec 0` removes the MTP layer.
In `src/models/mistral5/model.cpp`, `cache_layers_` counts 29 layers with MTP and 28 without it.
Check actual slots per layer before comparing times.

## Restore diagnostics

`--draft-log FILE` enables CUDA events for the Mistral session. Start with a new file.
Native generation and serving write the same records; both honor `--draft-window`.
Each solo request starts with an `R` record. Each window has this format:

```text
W T a from_sfx lead window tail draft n_requested n_drawn decode_restore_ms draft_restore_ms c0..
```

`T` counts verified rows. The `window` column measures elapsed time, not width.
The draft span and counts describe the MTP proposals available to this window.
For `from_sfx=1`, the engine uses lookup tokens instead. It omits the MTP confidence values on those lines.
The two restore fields describe work in the current round:

- `decode_restore_ms` measures a rollback in `decode_window` before verification. It can restore state from the previous window.
- `draft_restore_ms` measures a rollback in `draft_begin` before the next draft. It can restore state from the current window.

`settle` records events around `slot_to_state` on the session stream.
They bracket the GDP and convolution copies, not history updates or all of `settle`.
The session reads the events after the existing stream synchronization in `decode_window` or `draft_end`.
A call without a restore reports zero. The fields overlap the host spans. Do not add them to the round time.
Logging adds event and file I/O overhead. The bench reader still uses the first six fields.

## Correctness replay

Use the same prompt and placement for the policy and forced runs.
The checker expects one greedy generation with `--spec 4` and no prompt lookup.
It checks draft-side attribution and allows the output limit to truncate the last window.

```sh
python3 branches/halo-mistral/evals/2026-12-19/draft-window/check.py CONTROL.out FORCED.out FORCED.log WIDTH
```

`mistral5_draft_restore_test` rejects rows before each caller.
It checks both restore times and checks for zero after full acceptance or prior settlement.
See [the replay record](evals/2026-12-19/draft-window/run-record.txt) for rejection and end-of-context checks.
