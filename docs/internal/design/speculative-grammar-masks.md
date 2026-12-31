# Precompute grammar masks along the speculative draft path

Date: 2026-12-29
Status: planned (written down, not built). No claim in this page is measured.

Sources checked: Halocline `origin/main` at `9017090a` (0.5.5); Hyperflare clone at `0ee7748`.

## 1 Claim and scope

Today the grammar guard checks a verify window after it runs. `Guard::scan`
(`include/halo/program/grammar/guard.hpp`) feeds the sampled tokens `out[0..rows)` on
the CPU in order. The first refused token triggers `Guard::mask_bias`, which calls
`GrammarState::fill_mask` (`include/halo/program/grammar/grammar.hpp`) to build one
float bias for the vocabulary. The request then calls `resample_row`
(`src/models/qwen4exp/decode/verify/sampling.cpp`): it uploads the bias row on `cs_`,
runs `sample_tokens` for one row, and calls `cudaStreamSynchronize`. `Guard::take`
feeds the new token. The `halo grammar` log line (`src/program/serve/decode_loop.hpp`)
counts windows checked, masked resamples, grammar ms and us per window. The batch slot
path repeats the scan and resample in `SessionRuntime::slot_window_accept`
(`src/program/serve/session_engine.cpp`) and `src/models/qwen4exp/serve/batch.cpp`.

The verify window has one request-level bias, not a per-row mask. `Verifier::set_logit_bias`
sets it from the request's `logit_bias`; the window sampler runs `sample_tokens_probe`
with `SamplerParams sp = sampling_` for all `T` rows.

The draft tokens are already on the host before the window launches: `decode_loop.hpp`
calls `b.fill_drafts(T, from_sfx)` and then `b.run_window(T, e0)`. The mask for each
row depends only on the guard state and the draft prefix that row assumes accepted.
Proposal: compute all `T` masks before the window from the guard state, upload the
rows with a per-row index, apply the mask in the verify sampler before top-k and
softmax, and keep the current `scan` and `resample_row` path as guard and fallback.
Scope: the shared serve loop and the batch slot path, all Halocline models. The
non-grammar path and every untouched kernel keep their source and SASS.

## 2 What Hyperflare does

`docs/mtp-design.md:99-159` ("Grammar enforcement, TMLv0 frame recovery, and host
stops") describes two mechanisms, selected from core metadata:

- Cores without `Execution.grammar_delivery` use synchronous host-uploaded masks and
  restrict speculative requests to width 1 with a step-level feedback barrier until
  host grammar state and uploaded masks are ready.
- Cores with `Execution.grammar_delivery` run constrained speculative requests at full
  width with two-frame pipelining and no host feedback barrier. The captured graph
  publishes active lanes, depth-1 committed tokens and draft proposals to a
  mapped-host mailbox. A host grammar worker advances each lane's `llguidance` parser
  over unapplied committed tokens while target layers run, builds conditional bitmasks
  for `[pending, d[0]..d[K-1]]`, aliases unreachable rows to the last reachable row's
  mask, fails a lane closed with an all-zero mask and `INVALID_DISTRIBUTION`, stages
  compact rows in pinned memory, copies active rows to device, and releases
  `ready_event`. Before logit masking, `PreparedGrammarWait` awaits the event, and the
  score kernels index `row_mask_index` into compact `masks` rows.
- Code: `ignition/components/grammar_delivery.py` and `helios/src/grammar_delivery.rs`;
  tests in `tests/preparation/test_grammar_delivery.py`.

The Hyperflare docs and code give no measured speed number for grammar delivery. They
state full speculative width and no host feedback barrier without a number.

## 3 Proposal

### 3.1 Build the masks on the host

Add a method on `Guard` that takes the draft tokens `window[1..T-1]` and returns `T`
masks. Row `t` covers `outv[t]` (`0 <= t < T`) and assumes rows `0..t-1` matched their
drafts.

- Row 0: `fill_mask` on the current guard state (`GrammarState::fill_mask`), with
  `Guard`'s own rules, not `GrammarState::accept` alone.
- Row `t > 0`: copy the state (`GrammarState::clone`) and advance the copy over the
  draft prefix `window[1..t]` with the rules `Guard::feed` uses: the `thinking_` flag,
  the `think_close` transition, end tokens, control tokens with empty bytes, and byte
  strings. Do not touch the live state.
- While a row's copy is still thinking, its mask allows every id. `Guard::scan` never
  misses while thinking, so plain `fill_mask` would over-constrain and must not run.
- If a draft prefix leaves the grammar, later rows are unreachable. Point those rows'
  index at the last reachable row's mask. The row that bans that draft takes a
  different target pick, ends the window, and the sampler never reads them.
- If a reachable row has no allowed id (dead grammar), fill that row with all bans.
  `Guard::take` already turns enforcement off on a refused masked draw.

### 3.2 Upload once per window

Pack each mask row as one bit per vocabulary id (about 19 KB at a 152K vocabulary),
write the `T` rows into a buffer allocated once per request or slot on `cs_`, and build
an `int32_t row_index[T]` that maps window rows to mask rows. Upload rows and index on
`cs_` before the sampler launch, async on the same stream, with no host sync. Pass a
null mask pointer when the guard is off, `T == 1` without drafts, `first_window` with
`e0 > 0`, or `ppl != nullptr`. The batch index maps each window row to its slot's mask
row; a slot without a guard gets index `-1` and resolves to no mask.

### 3.3 Apply the mask in the sampler

Add optional row-mask fields to `SamplerParams` (`include/halo/kernels/sampler.hpp`):
mask words, row index, bits per row. At every place `sampler.cu` adds
`p.logit_bias[v]` to `l[v]` (greedy argmax, narrow and wide top-k phases, block paths
and `sample_tokens_probe`), add the row's ban: a banned id gets `-inf`. The ban lands
where `logit_bias` lands today, before penalties, top-k, top-p, min-p and softmax.
A banned score must stay `-inf` through `apply_penalties`; test the penalty settings
the server accepts, including `penalty_repeat`. Greedy also masks, since
`temperature <= 0` does not bypass the guard today.

Keep the `nullptr` branch arithmetic identical: the non-grammar path keeps the same
compute and no extra read. Measure any new or changed `.cu` alone.

### 3.4 Keep the fallback

Keep `Guard::scan` over the picks after every window. It advances the live guard state
and catches any disagreement between mask and row. On a miss the current `mask_bias`,
`resample_row`, `take` fallback runs unchanged. This covers prefill windows, `ppl`,
skipped rows and any mask bug. The `halo grammar` line keeps its format. Resample
counts should fall; grammar ms stays for the scan and mask build.

## 4 Why it is lossless

The constrained target distribution does not change. Illegal ids already have
probability zero: today the mask enters through the post-window resample, after this
change through the verify sampler. Legal ids keep their exact scores; the mask only
adds `-inf`. The same state and rules (`Guard::feed`, `fill_mask`) decide legality.

Verification stays exact. A draft row's target pick uses the same `min(1, p/q)`
acceptance and residual on legal tokens only. Drafts are proposals; `q` does not
change. If a mask bans a draft token, the target pick differs, the window ends there,
and later row masks are never used. An accepted prefix equals non-speculative
constrained sampling under the same seed and settings.

No KLD gate is needed. Required instead: sampling-distribution tests under a
constrained schema (`tools/sampling_dist`) and greedy identity on grammar fixtures.

## 5 Measurement first, and when to stop

Run on the reference machine before code. Use the `halo grammar` log line for windows
checked, masked resamples, grammar ms and us per window, and `--profile` for window
stages. Record ms per resample as wall time from the failed scan to the synced token.
Workloads: the `struct` fixture (`data/bench/struct.ids`), the tool-call cases, a
thinking prompt, dense and sparse served profiles, solo and batch, cold runs with the
power limit recorded. Record resamples per 1000 windows, share of windows with a
resample, grammar ms per window, ms per resample including the sync, and accepted
drafts per grammar window.

Stop rule: if masked resamples are rare on the served profiles, or their cost sits
inside run-to-run noise, close the idea. The gain is unmeasured and no code merges.

## 6 Gates and risks

Gates from `CONTRIBUTING.md`:

- CPU grammar and mask tests: UTF-8 text, byte-fallback tokens, thinking triggers,
  lazy triggers (word, token and pattern), schema edge cases. Compare each row mask and
  the accepted prefix with sequential `Guard::scan` and `mask_bias` on the same picks.
- Kernel parity test for the mask path against `Guard::mask_bias`: random logits at the
  real geometry, equal greedy pick and legal-id softmax, banned probability zero,
  result independent of window width and row position.
- Microbench of the sampler with and without masks at `T = 1` and `T = 7`: us per call.
- `tools/sampling_dist` under a constrained schema; greedy identity on grammar
  fixtures; SASS record per function; reference smoke with tool call and `struct`;
  ABBA speed check for no decode cost with grammar off.

Risks:

- Mask and state mismatch at thinking triggers or token boundaries. `Guard` defers the
  grammar while thinking and consumes `think_close` without feeding the grammar; a
  draft that closes thinking changes later rows. Multi-byte UTF-8, byte-fallback and
  control tokens must go through `Guard`'s rules, token by token.
- Extra upload per grammar window: `T` mask rows on `cs_`. Allocate once, measure the
  copy, and skip it when the guard is off.
- Synchronization between host guard state and draft rows: the mask builder reads the
  same `window[]` the launch uses, and the batch path matches slot row order to slot
  guard and draft segment. Keep `scan` after the window as the check.
- Penalties on `-inf`: confirm accepted penalty ranges keep a banned score `-inf` (no
  `0 * inf` NaN), and test it.

## 7 Phases and open questions

Phases:

0. Measurement on the reference machine (section 5). Close if rare.
1. CPU mask builder on `Guard` plus tests. No GPU change.
2. Sampler row-mask path with parity, greedy and microbench tests.
3. Wire solo and batch, keep the fallback, run sampling_dist, greedy identity, SASS,
   reference smoke. Report numbers in `evals/<date>/<name>/`.

Open questions for the maintainer:

- Does a width-1 grammar request also take the mask path, which removes its resample
  too? The measurement should cover `T = 1`.
- One slot is the supported serving mode. Is the batch path in scope for the first
  change or a follow-up?
- Should the mask builder log its own ms on the `halo grammar` line?
- Keep request bias handling as today (solo `mask_bias(req_bias, ...)`, batch
  `mask_bias({}, ...)`). Confirm the mask stays a pure ban.
