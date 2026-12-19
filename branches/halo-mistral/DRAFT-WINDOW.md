# Compare one MTP draft with longer windows

[llama.cpp #35025](https://github.com/ggml-org/llama.cpp/pull/35025) reports a workload where one draft beat three on Metal. That result does not predict Ada performance.

## What the engine does today

The engine already sizes each draft window per round. `halo::spec::DraftPolicy` (src/spec/draft_policy.cpp) learns two things as a session runs: the round time of each window size, and the chance that each of the drafter's positions is accepted. `DraftPolicy::window` takes the width whose expected tokens per millisecond is the largest (src/spec/draft_policy.cpp:154-169), and the request loop applies it at `draft_window()` (src/program/serve/session_engine.cpp:429-432). `--spec 4` is a cap on that width, not a fixed window, so running `--spec 0/2/4` does not compare fixed widths.

Halocline counts the anchor in the window. A window of N rows carries the anchor plus up to N-1 drafts, and `drafts_ahead` caps what a round asks the drafter for at `max_window()-1`, at least 2 (src/program/serve/session_engine.cpp:31). With the Mistral 5 4-row cap, a round requests 2 or 3 drafts and keeps the third as spare. The policy picks among 1, 2, 3 and 4; a 4-row window is reachable, and its extra row is paid for before it is tested.

A rejected window does not restore at the round that rejected it. `settle` rolls the rejected rows' state back at the start of the next window's `decode_window` (src/models/mistral5/model.cpp:1143, 1456-1479), so the round timer charges that work to the next window. The settle is not timed on its own: it runs inside the model's `decode_window`, and the engine sees only the whole verify launch. Read the restore's cost from paired lines instead. The restore charged to line i comes from line i-1, so compare line i-1's accepted count `a` with its own window `T` to mark the rejecting round, then compare a line at the same width that follows a full acceptance with one that follows a rejection. Report that gap with the width results.

## Measure

Two tools, both already wired:

- `--draft-window N` forces every solo draft window to N rows, clamped to the model's `max_window()` and to the context left in the request. `--draft-window` takes 0 (the policy chooses) or a width of 1 to 4; any other value fails at startup with the accepted values in the message. The policy still observes every round, so a forced run ends with the same policy state as the auto run paired with it. Prompt lookup is off while it is on. It applies to a solo request; a batched slot keeps its policy, because a slot's width comes from its own policy (`src/program/serve/session_engine.cpp:672`), not from `draft_window()`.
- `--draft-log FILE` writes one line per window: `W T a from_sfx lead window tail draft n_requested n_drawn c0..`. The `window` column opens with the settle that rolls the PREVIOUS window's rejected rows back, so a rejection's cost appears in the next line, not in the line of the round that caused it. `draft` is the previous round's draft-begin-to-draft-end span, and `n_requested` and `n_drawn` separate what a round asked the drafter for from what it got. `halo bench` reads the first six fields as before.

Compare the forced widths 1, 2, 3 and 4 against the same prompts, then compare them with the policy's own choices (`--draft-window` off). Compare total elapsed time per committed token, not acceptance alone; the log's `window` column is not the cost of one window unless the previous round's rejections are counted too. Separate prose, structured output and repetitive text. `n_requested` and `n_drawn` separate a drafter's limit from the policy's choice, so a drafter that draws 3 cannot be read as a width-4 win. Report cache placement with the timing: disabling drafting can release expert slots, and the counters at `done_counts` show the shift. State the model context, and state whether expert slots per layer stay pinned between the `--spec 0` and drafting arms: the cache is sized from `cache_layers_`, which is 29 layers with drafting on (`kExpertLayers`, the 28 MoE layers plus the MTP layer) and 28 with it off (`kMoeLayers`) at `src/models/mistral5/model.cpp:921`. A wider arm with one fewer cached layer must not be read as a pure width win.

## Change

If workloads favor different widths, prototype a request-local cap on the draft count. Use recent completed windows and require a sustained difference before switching. Keep explicit user limits and context bounds. Keep defaults unchanged until matched comparisons show a repeatable benefit.

## Acceptance checks

Check greedy identity through rejection and end-of-context cases. Check the log's counts against the engine's own draft counters, so a widened window cannot be recorded as a narrow one. Keep the batch slot path unforced and say so in the results, so a forced run is never read as a batched one.
