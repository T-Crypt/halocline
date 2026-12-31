# Prompt scoring and explicit token-ID logprobs

**Date:** 2026-12-29
**Status:** planned (written down, not built). Nothing here is a measured claim for Halocline; numbers marked "theirs" describe Hyperflare, not this engine.
**Part A** is explicit token-ID logprobs on the generation routes (small, additive, no numerics change). **Part B** is prompt scoring during prefill
(larger, needs a memory plan first).

## 1. Halocline today

**Kernel.** `include/halo/kernels/logprobs.hpp` and `src/kernels/cuda/logprobs.cu` define `row_logprobs`. For row `t` and pick `picks[t]`, it writes
`kLogprobStride = 42` floats at `out + t * 42`: `[0]` the pick's log probability, `[1]` the row's logsumexp, then `kLogprobMaxTop = 20` pairs `[id
bits, logprob]` likeliest first. The head logits are raw (no temperature, penalty, bias, grammar mask, top-k or top-p). Chunk 2048 columns per block,
sum `exp(x - max)` in double, merge chunks in chunk order in one block per row, so a row's values do not depend on batch width or row position. Ties
go to the lower id (`better`, `after`). A masked or out-of-range pick writes `-inf`. Two launches, capturable. Scratch is `n_rows * chunks(n_vocab) *
(4 + 2 * kLogprobMaxTop)` floats; the merge's shared array covers `kMaxVocab = 1 << 20`.

**Request protocol.** `src/program/serve/request_parse.cpp` parses `logprobs=K` with `K` in `0..20`; `ppl=K` is the quality gate
(`src/program/serve/ppl_gate.hpp`), not a serving route. `src/program/serve/logprobs.hpp` formats `P <id> <lp> [<id>:<lp> ...]` (solo,
`decode_loop.hpp`) and `BP <slot> <id> <lp> [...]` (batch slots, `src/models/qwen4exp/serve/batch.cpp`, `session_engine.cpp`). Non-finite values print
as `-9999.0`; `top` is capped at 20 by `kMaxTopLogprobs`.

**Server.** `serve/api/logprobs.py` caps `top_logprobs` at `MAX_TOP = 20` and requires `logprobs: true`. It parses the `P`/`BP` line into a `Token`
with `lp = (logprob, [(id, logprob), ...])` and builds the OpenAI entry with token text and bytes. `serve/api/openai.py` attaches it to Chat
Completions; `serve/api/responses.py` attaches it when `include` names `message.output_text.logprobs` (cap 20); `serve/api/anthropic.py` carries
Halocline's own logprobs on Messages deltas (Messages has none native). There is no `logprob_token_ids` input and no prompt logprobs on any generation
route.

**The current way to score prompt tokens: `/v1/score`.** `serve/api/score.py` validates the request and `serve/handler.py` (`_score`) runs
`svc.score`. `serve/service.py` sends `GEN ... score=<prompt> score_top=<k>`: the engine reads the prompt as context and teacher-forces each
continuation token through the decode windows. It returns one `S <pos> <target> <lp> [id:lp ...]` line per continuation token, starting at `prompt_n -
1`. The route accepts `prompt` or `messages`, `apply_chat_template`, a non-empty `continuation`, and `top_k` in `0..256`, and refuses media.

What `/v1/score` gives: the log probability and up to 256 natural alternatives for each token of a chosen continuation, with ids and text. What it
does not give: scores for prompt tokens themselves (the client moves the token into `continuation` and resplits the prompt per position), a score for
position 0 (no token precedes it), an OpenAI route shape, `echo`, array prompts, or a prefill-only cost model (it pays a teacher-forced pass per
scored token). Draft PR #261 (`serve: add POST /v1/completions with echo and prompt logprobs`) builds on `/v1/score`: one token per scored position,
token 0 null, the rest equal to `/v1/score` with the same `top_k`.

## 2. What Hyperflare does (theirs)

Sources checked in `/var/tmp/hf-ref/repo` (commit `0ee7748`) and `/var/tmp/hf-ref/recipes-repo`: `docs/logprobs-design.md`,
`ignition/components/logprobs.py` (`PreparedLogprobs`, `_merge`), `ignition/components/completion.py` (`MAX_TOP_LOGPROBS = 20`, `MAX_LOGPROB_TOKEN_IDS
= 128`), `helios/proto/runtime_core.proto` (`SCORED_PREFILL = 12`, `PROMPT_TARGET_TOKEN = 39`), `hyperflare_recipes/components/prompt_logprobs.py`
(`BLOCK_ROWS = 64`, `PROMPT_FIELDS = 3 + 2 * 20 = 43`).

**Numerics (`docs/logprobs-design.md:10-30`).** Every logprob is `logits[t] - logsumexp(logits)`, accumulated in FP32 over the full vocabulary the
sampler received, before any sampling transform (penalties, grammar, temperature, top-k, top-p, min-p). Natural alternatives are `K = 20`, sorted by
decreasing FP32 logprob and increasing token id on ties. Speculative positions use raw target logits; forced tokens (such as `thinking_token_budget`
closes) have no entry. A request may pass 1 to 128 distinct `logprob_token_ids`; the reply reports them in caller order with the same full-vocabulary
normalization and no natural alternatives. The chosen token is stored separately, appended only when absent from the explicit list; unused ids are
`-1`. Reductions never alter sampling or Philox state.

**Buffers and cost (`docs/logprobs-design.md:32-99`, theirs).** For `C` slots and `T` tokens: `completion_logprobs` is `int32[2, C, T, 258]` (chosen
plus up to 128 pairs), with `logprob_requested`, `logprob_token_ids[C, 128]` and `logprob_token_id_counts`. One pitched D2H readback copies `T * C * 4
* (2 + 2 * W)` bytes, `W = max(20, max_explicit_count)`: 168 bytes per row at width 20, 1032 at width 128; frames with no requesting lane copy zero
bytes. The width-masked merge selects the prompt or decode frame per slot. On an NVIDIA GB10 (`sm_121`, they say), decode throughput and p50 ITL stay
within `±0.4%` between 42-field and 258-field layouts; explicit 128 ids ran at 136.4 tok/s (`c = 1`) and 480.6 tok/s (`c = 4`). Their merge microbench
is `1.26` to `1.65 µs` at `K = 128`; storage grows 89.1 KiB at `C = 16, T = 1` and 1.93 MiB at `C = 64, T = 6`.

**Prompt scoring (`docs/logprobs-design.md:164-208`, theirs).** `SCORED_PREFILL` (operation 12) and `PROMPT_TARGET_TOKEN` (value source 39) score
prompt rows in the prefill graph with no dedicated message fields. `--prompt-logprobs` defaults off (no scoring buffers or graphs); enabled capacities
start at 128 and grow 4x to the chunk limit. Buffers: `prompt_target_tokens: int32[N]` (target is prompt token `chunk_start + j + 1`, or `-1` at
prompt end and inside image spans) and `prompt_logprobs: int32[2, N, 43]` (actual token id, FP32 logprob bits, 1-based rank, 20 alt pairs). The
recipe-side scorer projects at most 64 rows at a time with a `[64, local_vocabulary]` logits buffer and compact per-row exchanges. Rank zero reads
each scored chunk into pinned storage and emits chunks before generated tokens. Position zero and image positions emit `null`. Scored requests bypass
GPU and host prefix lookup, share reservation, snapshot and publication, and cannot enter a mixed graph's prompt role. Uncached prefill with
non-deterministic routed-expert reduction order is not bit-repeatable across fresh runs, so their checks compare against fresh-run spread.

## 3. Part A: explicit token-ID logprobs

**Shape.** Additive and lossless. The existing `row_logprobs` signature, output stride (42 floats), chunk logic and SASS stay as they are. With no ids
requested, the engine launches the same two kernels with the same arguments and writes the same bytes.

**Kernel.** Add `row_logprobs_ids` in `src/kernels/cuda/logprobs.cu` (the file stays small). It takes the same `logits`, `n_rows`, `n_vocab`, `picks`,
`top` plus `const int32_t* ids`, `int n_ids`, and a second output buffer. It computes the row's logsumexp with the same chunk stage and double merge
as `row_logprobs`, then writes `(float)((double) logits[row * n_vocab + id] - lse)` per requested id in caller order, the same expression
`merge_stage` uses for the pick. A request with ids gets no natural alternatives, matching Hyperflare. `n_ids` is capped at 128; out-of-range ids fail
at parse time and write `-inf` in the kernel as a guard. `[0]` and `[1]` stay the chosen token's logprob and `lse`; explicit values go in the separate
buffer at `row * n_ids + j` (or stride `2 + n_ids` if one buffer is preferred). The 42-float arena path stays unchanged.

**Protocol.** Add a request key `logprob_ids=id,id,...` (distinct, 1 to 128), mutually exclusive with `logprobs=K`. Output uses a new line tag, for
example `E <tok> <lp> <id>:<lp> ...` (solo) and `BE <slot> ...` (batch), values in caller order; `P`/`BP` lines stay unchanged. The engine uploads one
id list per request, shared by every row of that request, as in Hyperflare.

**Server.** `serve/api/logprobs.py` validates `logprob_token_ids` (distinct ints, 1 to 128, checked against the vocabulary), rejects it with
`top_logprobs`, returns explicit values in caller order as `top_logprobs`, and adds the requested ids to the entry. Chat Completions keeps `MAX_TOP =
20` for natural alternatives; Responses and Messages reuse the same `Token` line.

**Tests and gates.** CPU tests in `serve/tests`: validation (cap, duplicates, out-of-range, mutual exclusion), `E`/`BE` parse and format, response
shape, natural path unchanged. GPU parity test: compare `row_logprobs_ids` with a CPU double reference over arbitrary id sets, including ids tied in
logit value, signed zero (`-0.0` vs `0.0`), padded vocabulary (n_vocab not a multiple of `kLogprobChunk`), a full vocabulary (ids 0 and `n_vocab -
1`), and bitwise equality with `row_logprobs` when an id equals the pick. Profile: microbench both kernels (µs per call, GB/s over the logits bytes),
plus `halocline-bench` decode windows with logprobs off, natural 20, and explicit 128. SASS: `chunk_kernel` and `merge_kernel` hashes stay identical;
only `row_logprobs_ids` is new. Quality: bitwise-neutral, greedy identity only.

## 4. Part B: prompt scoring design

**Goal.** Score prompt token `j + 1` from row `j` in the prefill head pass. Position 0 and image-span positions return `null`. Prompt rows get the
same reduction and normalization as decode: `logits[target] - logsumexp` over the full vocabulary in FP32, natural top-K (`K <= 20`), ties to the
lower id.

**Why the decode path's logits copy does not fit.** Decode keeps head logits for a small window of rows, `[rows, n_vocab]` FP32, because sampling
needs them. A prompt covers thousands of tokens: one prefill chunk of 2048 rows at Qwen4 vocabulary width needs `4 * n_vocab * 2048` bytes of FP32
logits if the rows are held together, and a full prompt needs far more. The design never holds a full prompt's logits on device. The head runs over
bounded blocks of prompt rows (start at 64 rows, `[64, n_vocab]`), each block reduces to compact per-row records on device, and only those records
cross to the host. The row-block buffer is the only full-vocabulary temporary.

**Memory plan (must be accepted before code).** Source: fixed device allocations from the engine's startup VRAM budget, taken from the same pool as KV
pages, so a scored profile reserves less KV capacity. Write the numbers and the new row into `docs/internal/VRAM_BUDGET_AUDIT.md` before any kernel
work: score records `[2, N, 43]` int32 (two frames; `N` starts at 128, grows 4x to the prefill chunk limit), row-block logits `[B, n_vocab]` FP32,
reduction scratch for `B` rows, and one pinned host buffer for the D2H copy of a block's records. Off by default (`--prompt-logprobs` or a protocol
opt-in, decided with the maintainer): no allocation, no scored graph, no scratch, byte-identical unscored paths.

**Schedule and readback.** A scored prompt runs prefill with a new scored-prefill step. Every prompt row runs the head in blocks of `B`. Each block's
reduction writes its records on device; rank zero copies the block's `B * 43 * 4` bytes to pinned host memory with one pitched D2H transfer, racing
the next block's compute. The chunk's records emit before any generated token; the final chunk may sample the next token with zero output budget. This
follows Hyperflare's shape (`SCORED_PREFILL`, `[2, N, 43]`, 64-row blocks) with Halocline's own kernels and budget numbers.

**Cache, snapshot and batches.** Scored prefill updates the same KV, continuation and snapshot state as ordinary prefill; a snapshot after scored
prefill equals the unscored snapshot. Cached rows cannot produce scores without stored score records, so version one bypasses prefix lookup (as
Hyperflare does) and runs all rows. Scored requests never alter sampling state, seeds or unscored requests. A scored request cannot share the prompt
role of a mixed prefill graph, because scoring needs every prompt row and the head over each block; version one runs it as its own prefill batch, and
unscored requests keep their paths and speed. Packing several scored prompts together is a later question.

**API surface.** OpenAI-compatible `echo: true` with prompt logprobs on `/v1/completions` (the shape PR
#261 defines), plus a native `prompt_logprobs` field (`0..20`, `null` at position 0 and image spans).
`/v1/score` stays as it is for arbitrary continuations and `top_k` up to 256. Generation-route natural and explicit logprobs from Part A stay
unchanged.

**Not a quality gate change.** `docs/precision/quality.md` states that Halocline scores the gate through the decode path in verify windows
(`--quality-t`, teacher-forced reference text). Keep that method. Prompt scoring is an API and eval feature; it does not replace or loosen the KLD
gate.

## 5. Measurement and stop conditions

Measure before and after, on an Ada card at a stated power limit with ABBA pairs: decode speed and p50 ITL with logprobs off, natural 20 and explicit
128 (ms per decode window, passes/s); prefill speed with prompt scoring off and on (tok/s, TTFT), and ordinary prefill speed next to a scored request;
D2H bytes per token (today 42 floats, 168 bytes per scored row; explicit 128 ids adds `4 * n_ids` bytes per row, 520 bytes at stride `2 + 128`; prompt
scoring adds `43 * 4 = 172` bytes per scored row per frame); reduction and merge kernel time (µs per call) against the bytes moved; greedy identity
with logprobs off and on, plus frozen SASS hashes of unchanged kernels; peak VRAM and reserved KV capacity with prompt scoring off and on.

Stop conditions: Part A merges only after the kernel parity test and the microbench pass. Part B starts code only after the maintainer accepts the
memory plan and the VRAM budget row. Any change to unscored decode, prefill or SASS bytes stops the work.

## 6. Gates, risks, phases, open questions

**Gates (CONTRIBUTING).** Parity test against the CPU double reference for every new kernel (random and real geometry, max absolute and relative
error, tie and padding cases). Profile: microbench line plus `halocline-bench` end-to-end. Quality: bitwise-neutral, so greedy identity against the
previous build with tiers pinned; no KLD gate and no `docs/precision/` number claim. SASS record under `gates/` with per-function hashes. Eval
directory only if a claim is made; the commit message carries the gate output.

**Risks.** The 42-float stride appears in arena sizing (`src/dense/model.cpp`, `src/dense/session.cpp`, `session_engine.cpp`); Part A leaves it alone
with a separate explicit buffer. New protocol tags need parser tests on both ends and a Responses/Messages pass through. Prompt scoring adds head
compute over every prompt row, which ordinary prefill skips for all but the last rows; prefill cost is the main unknown. Fixed scoring buffers cut KV
capacity, and 4x growth can jump the reservation. Prefix-cache bypass costs TTFT on repeated prompts; mixed-batch exclusion can serialize a scored
request beside decode traffic.

**Phases.** (1) Part A: kernel, protocol, server, tests, microbench, SASS. (2) Part B memory plan: numbers, VRAM budget row, flag name, accepted by
the maintainer. (3) Part B kernel and scored-prefill step behind the off-by-default flag, with parity and timing. (4) Part B API (`prompt_logprobs`,
echo on the PR #261 route). (5) Part B eval: prompt scores against `/v1/score` on the same tokens.

**Open questions for the maintainer.** Part A: cap at 128 ids? Refuse `logprob_token_ids` with `top_logprobs`, or return both? New `E`/`BE` tags or
extend `P`/`BP`? Chat Completions only, or Completions too? Part B: what flag enables prompt scoring, and on which route first (`/v1/completions` echo
or a native `prompt_logprobs` field)? Bypass prefix lookup, or store score records? `null` for the token after an image span, or score it? Natural
top-20 only, or explicit ids? Allow scored requests in mixed batches later?
