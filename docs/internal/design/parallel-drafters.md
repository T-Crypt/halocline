# Trained parallel drafters for the sparse Qwen4 path (planned)

> [!NOTE]
> Status 2026-12-29: **planned** (written down, not built). No measured claim on Ada. The numbers from Hyperflare below
> are theirs, on GB10 SM121 with their own NVFP4 checkpoints.

## 1. Claim and scope

A trained parallel drafter gives the sparse Qwen4 path a higher draft acceptance and a faster decode. The target
distribution and verification stay exact: the drafter changes the proposal distribution `q` only, and the verifier
keeps the target `p`. Scope: one sm_89 Ada card (RTX 4090, 350 W in `docs/internal/SPECS.md`), Qwen4 family only. The
dense 27B pack question is part 2.

What runs today:

- The sparse path runs the MTP layer as its only drafter. `docs/models/index.md` lists "MTP drafter" for
  Qwen3.8-Flash-Next and Qwen4-35B-A3B; the code is `src/models/qwen4exp/decode/mtp/` (`MtpDrafter`, conditional chains in
  `conditional.cpp`, rounds in `draft.cpp`). `docs/models/qwen4-a3b.md` says the same and lists an A3B drafter as open
  work.
- The dense path already carries the DFlash2 block-drafter engine: `BlockDrafter` in `include/halo/dense/model.hpp`,
  `block_draft` and `block_draft_batch` in `src/dense/forward.cpp`, the selector walk `candidate_path` in
  `src/kernels/cuda/dense_ops.cu`, and exact speculative sampling in `src/dense/session.cpp` with `drawn_pick` in
  `src/kernels/cuda/sampler.cu` (keep by `min(1, p/q)`, else draw the residual).
- The Unsloth GGUF packs carry only the GGUF MTP layer (`docs/models/index.md`). In `tools/convert/convert.py`,
  `--drafter` works only with a `qwen35 --checkpoint` (`checkpoint_qwen35.py` `Drafter`: needs a `DFlash2DraftModel`,
  non-causal sliding window). The `qwen35 --gguf` branch calls `gguf_qwen35.py`, copies tensors as stored, and never
  reads `a.drafter`; the guard's allowed list omits `--drafter`, but the guard does not test it, so `--drafter` with
  `--gguf` is silently ignored today. (Verified in `convert.py`; the review note said "rejects".)

PRs #162 and #170 (both draft, both read from the pushed refs and PR bodies):

- #162 (`feat/spec-exact-sampling`) adds exact drawn-draft speculative sampling on the sparse path: the drawn-draft
  rule moves to `include/halo/kernels/speculative_pick.hpp`, `sampler.cu` uses it, plus
  `tests/spec/spec_sampling_law_test.cpp` and `tools/sampling_dist --no-seed`. It does not raise acceptance yet: the
  sparse MTP drafter emits argmax drafts, so `q` is a point mass.
- #170 (`feat/mtp-drawn-drafts`, stacked on #162 and #165) makes the sparse MTP drafter draw from its own `q`:
  proxy-head top-20 rescoring (`q5k_head.cu`, `q6k_head.cu`, `q80_proxy.cu`), a new `kernels/draft_draw.cu`, a
  per-request draw index (`kPhiloxDraft`), `Verifier::set_draft_q`, and a separate captured graph set for drawn
  rounds. Greedy, seeded, relaxed, quality-gate and batch requests stay on the old argmax path.
- Neither PR adds a trained or block drafter. Both keep the MTP layer. Neither adds request policy filters (top-p,
  min-p, penalties, grammar) to `q`. Both need their GPU gates before merge.

## 2. What Hyperflare does

Sources: recipes clone `/var/tmp/hf-ref/recipes-repo` at `bb4896b4`. Paths below are relative to it. Hyperflare code
(components) sits in `hyperflare_recipes/components/` and recipe docs in `docs/models/qwen38.md`.

### DFlash2

Pinned drafts: `hyperflare_recipes/recipes/qwen38/draft_config.py` pins
`incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744` (Flash-Next) and `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b2` (A3B, causal
block attention, `is_causal=True`). `recipes/qwen38_dense/draft_config.py` pins
`incoai/Qwen3.8-27B-DFlash2@015e795`.

| Target | Layers | Block | Target taps | Window | Selector | Weight |
|---|--:|--:|---|---|--:|--:|
| Flash-Next | 5 (2560 wide, 32/8 heads, head 128) | 8 | 5/15/25/35/45 | 2048 | rank 256, top-k 16 | 1,258,560,000 B |
| Qwen4-35B-A3B | 5 (2048 wide, 16/2 heads, head 128) | 8 | 19/23/27/31/35 | 2048 | rank 256, top-k 16 | 800,803,328 B |
| Qwen3.8-27B | 5 (5120 wide, MLP 17408) | 8 | 5/19/33/47/61 | 2048 | rank 256, top-k 16 | 3,953,666,560 B |

Mechanism: the draft model reads the target's hidden states at the tapped layers and projects them into its context.
It runs a small block `[anchor, mask, ...]` in parallel through five sliding-window GQA layers with grouped dynamic
convolution and a selector (rank 256, top-k 16) that walks one candidate path. Each slot yields a bounded candidate
set and the exact proposal `q`; the target verifier keeps `p` and verification is unchanged. The 27B recipe shares
the target embedding and head unless a separate proposal head is prepared (`docs/models/qwen38.md`). Hyperflare
lists DFlash2 as an option for Flash-Next and A3B and as the 27B default.

### Tether

Pinned checkpoint: `Avifenesh/Qwen4-35B-A3B-Tether` at `c394ae25`, passed as a local directory
(`--draft-checkpoint`), per `docs/models/qwen38.md`. Its shape is read from the checkpoint config, not a Python
constant: `hyperflare_recipes/components/tether_geometry.py` requires 5 draft layers, 2048 wide, 4096 MLP, block
2 to 8 (default 8), selector rank a power of two (default 256), top-k 1 to 64 (default 16), `target_kv_layer_ids`
for 5 target QSA layers, optional `target_gdn_layer_ids`, and `kv_window_size` default 1024.

Mechanism: Tether reads target QSA attention pages within its KV window and indexed GDN state readouts at the
listed target layers (`tether.py` fused paged cross-attention and GDN readout kernels), keeps the last accepted
target residual per request, and runs causal block self-attention and a trilinear selector with **no draft KV
ring** (`PreparedTargetState`, "0 B draft KV"). `--tether-ple` adds a trained n-gram projection over the target
embedding table. Halocline's A3B KV formats are int8, K8V4 and q4_0, so a port needs format adapters for the
paged KV and GDN reads.

### Their numbers (theirs, not transferable)

- Flash-Next DFlash2 acceptance `424/557 = 76.1%` across B=1/2/4, `74.6 tok/s` at C=4 (`docs/TODO.txt`).
- Qwen4-35B-A3B DFlash2 acceptance `140/187 = 74.9%`, MTP `88/131 = 67.2%` (`docs/TODO.txt`).
- These come from `local-inference-lab/Qwen4-35B-A3B-NVFP4` on GB10 SM121 with Hyperflare's NVFP4 target cores.
  They do not transfer to a 4090 or to Unsloth GGUFs. No 27B DFlash2 acceptance number appears in the recipe doc.

## 3. Halocline fit and constraints

Sparse path:

- New kernels for `qwen4exp`: target hidden taps and feature projection, block attention with a sliding window
  (causal for A3B, non-causal as the pinned profiles declare), grouped dynamic convolution, selector and candidate
  walk, draft context ring. Tether instead needs paged QSA KV reads, GDN state readouts, last-residual storage and
  its block self-attention.
- New pack sections and converter work for drafter weights and metadata. The dense engine code (`BlockDrafter`,
  `block_draft`, `candidate_path`) lowers the later 27B cost.
- Memory on Flash-Next: the BF16 draft is 1.26 GB. Experts stream (18.2 GiB of experts in VRAM, 41.3 GiB
  page-locked in RAM at 8K with no drafter, `halocline-greedy-identity`), so every draft byte costs expert VRAM
  slots. On A3B UD-Q8_K_XL, the default, 56% of expert slots stay on the card at 262,144 tokens (`a3b-q8kxl`); the
  0.80 GB BF16 draft costs slots there. UD-IQ4_XS fits all experts at 262K and is the smaller tier.
- Tether's checkpoint licence and exact config values are not in the recipes clone. Read the Hub card and config
  before any pack work.

27B dense case: DFlash2 BF16 is about 3.95 GB. The served `--long-context` profile (UD-Q4_K_XL, rotated 4-bit K/V,
262,144 tokens, drafter's int8 ring over 32,768 cells) fits with 53 MiB spare (`docs/precision/qwen38-27b.md`), and
the DFlash2 draft rings add memory on top. Attaching the drafter needs a maintainer decision. Do not pick one:

1. Lower target quant: closed by standing order 7 and D1 (quality never traded for speed; UD-Q4_K_XL is the dense
   baseline).
2. Smaller context: breaks the 262,144-token hard requirement (standing order 8).
3. Host-streamed drafter: unmeasured; per-round PCIe reads may cost more than the drafts save.
4. Quantized drafter pack: changes acceptance only, not the target output, but it is a weight conversion that
   standing order 9 and D1 reserve to the maintainer. It also needs the drafter weight licence checked.

## 4. Measurement plan first (no kernels until it passes)

On the reference RTX 4090 at 350 W, ABBA against the current MTP build, expert tiers pinned the same in both arms,
cold first runs:

- Checkpoints to try: Flash-Next `incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744`; A3B
  `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b2` and `Avifenesh/Qwen4-35B-A3B-Tether@c394ae25`. Try 27B
  `incoai/Qwen3.8-27B-DFlash2@015e795` only after the memory decision.
- Measure: draft weight memory and expert-slot loss (VRAM slot count, ms per pass); acceptance; mean accepted
  tokens per window; ms per decode window; passes per second; tok/s on the conv, struct and prose fixtures; prefill
  unchanged (fixed depths).
- Quality: full 100-chunk KLD gate on the pack with target weights unchanged (paired interval against the previous
  build); greedy identity with the drafter on and off; `tools/sampling_dist` on both paths for the sparse models
  (exists, not yet run on the card per `docs/testing.md`); exact speculative-law tests across all-accept, all-reject
  and intermediate prefixes.
- Port cost: compare DFlash2 against Tether on new kernels, pack sections and KV/GDN readout adapters.
- Go/no-go: keep going only if acceptance raises decode at 262K without losing expert slots that cost more than the
  drafts save. Close the item if it does not beat MTP by a measured margin.

## 5. Gates and risks

Gates per `CONTRIBUTING.md`:

- CPU converter and pack-integrity tests for every new section and metadata field.
- GPU parity per new kernel against a double-precision CPU reference, with max absolute and relative error, plus
  position and window-width independence.
- A microbench line per kernel (µs per call, achieved GB/s or TFLOP/s) and an end-to-end `halocline-bench` line
  with ms per decode window and passes per second.
- Greedy identity; sampling distribution and exact speculative-law tests across all-accept, all-reject and
  intermediate prefixes; `tools/sampling_dist` on both paths.
- SASS record under `gates/` per object and per function; untouched functions stay byte-identical.
- No reference-configuration regression: ABBA decode and prefill at the protected profiles, paired KLD interval, and
  every existing pack, flag and profile still loads and serves as before.
- Licence of each new checkpoint checked before any weight lands in a pack.

Risks: high kernel cost on a new sparse drafter architecture; memory pressure against streamed experts and the 56%
A3B slot budget; Tether KV/GDN format adapters; drafter weight conversion needs the maintainer's decision; Hyperflare
numbers come from a different card, core format and target weights.

## 6. Phased plan

1. Measurement: verify checkpoint licences and shapes, memory fit at 262K, acceptance and timing on the 4090 at
   350 W for DFlash2 and Tether against MTP. No engine kernels.
2. Proposal decision: maintainer picks the sparse drafter (DFlash2, Tether, or both measured) and the 27B memory
   option. Record the decision with the measurement.
3. Build: converter and pack sections with CPU tests, then kernels and the sparse draft path with the full gate set,
   then the 27B pack only after its memory decision.

## Open questions for the maintainer

1. Which sparse drafter do we measure and build first: DFlash2 (reuses dense engine shapes), Tether (no draft KV
   ring, needs KV/GDN readouts), or both?
2. For the 27B dense pack at 262K with 53 MiB spare: host-streamed drafter, quantized drafter pack, or leave the 27B
   on MTP?
3. What drafter weight format and licence policy applies: Hub BF16 weights loaded directly, or a converted pack?
4. Does the drafter ship opt-in first, or replace MTP under the one-fast-path rule once a measured win exists?
5. Do we build on PR #170 after #162 and #170 merge, and add policy-matched `q` (top-p, min-p, penalties, grammar)
   as a later step?
6. Is a lower expert-slot count on A3B UD-Q8_K_XL acceptable if acceptance raises decode?
