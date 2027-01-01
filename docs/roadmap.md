# Roadmap and open work

The engine has two paths. The sparse path runs Qwen3.8-Flash-Next today. The dense path is for Qwen3.8-27B now and
Qwen4-27B later. Since 2026-11-17 it loads Unsloth's UD GGUFs losslessly and runs: at llama.cpp parity on KLD for the
same weights, above the NInfer prefill floor. Since 2026-11-18 it serves 262,144 tokens by default (`--long-context`,
D8).

The dense goal, set by the maintainer on 2026-11-17: **Qwen3.8-27B on Unsloth's v3.1 GGUF quants only, held to the same
gates as the sparse path, with lower KLD to BF16 and better output quality than NInfer and llama.cpp on the same card.**
Added the same day: **262,144 tokens of context is a hard requirement, with MTP and vision**, the highest-quality UD quant
that fits with it, and no loss of speed against NInfer anywhere. A 4-bit quant only for a measured reason.

## Standing orders (maintainer, 2026-11-17 evening)

These hold for every change until the maintainer replaces them.

1. **The dense baseline is being set now, on Qwen3.8-27B UD-Q4_K_XL.** It is the comparison arm for Qwen4-27B when its
   weights are public (the architecture diff is scoped then, P3). Q4_K_XL is the dense quant; IQ4_XS is not wanted.
   Slightly slower decode than the sparse path is acceptable; quality is not traded.
2. **Dense is measured against NInfer the way sparse was measured against Strata:** one card, one engine at a time,
   the same fixtures (decode conv/struct/prose `--seed 1`, prefill at fixed depths), power limit recorded, ABBA for
   speed, the 100-chunk KLD gate against the same BF16 base, depth KLD (P0 item 3), greedy identity across builds,
   sampling distribution, tool-call breadth. The goal is **large gains over NInfer**, reported with intervals. Where
   Halocline does not win, the README says so.
3. **Both paths keep their baselines.** A change that touches shared code (kernels, KV formats, planner, serve, the
   model file, the CLI) runs both paths' gates before it ships: the sparse gate (greedy identity 900/900 against the
   served release, KLD 0.08195 / top-1 90.45% at int8, decode 131.8 / 264.6 / 133.7 tok/s, prefill 6,053 / 6,019 at
   32K / 131K, `halocline-kv-kld`) and the dense gate (KLD 0.00582 / top-1 96.67% at int8, the D4/D5 fixtures).
   A sparse loss from dense work is a regression, not a trade.
4. **Levers come from research with citations.** A dense lever is proposed with its paper or measured source (arXiv,
   Hugging Face, the lab's research base), A/B'd on the gates above, and kept only on a measured win.
5. **Model targets stay open.** Qwen4-27B and a Qwen4 Flash are not public. Whether Qwen3.8-Flash-Next stays the
   Flash target or a new Flash ships is unknown: the sparse path keeps Flash-Next as its baseline until weights land.
6. **The bar for replacing NInfer (maintainer, 2026-11-18, raises the earlier "exceeds performance with on-par
   quality").** Quality is already past that bar (10x closer to BF16 than NInfer at 65K and 140K, D7), so the bar is
   now: **at a served 262,144-token context, Halocline matches or beats NInfer's client-seen decode rate on every
   workload, while keeping today's quality lead.** Measured as `vs_ninfer.py` measures it: the six ab.py workloads
   (short, 36K, 137K; prose and struct), greedy, streamed through llama-swap, ABBA, the same rate formula for both
   engines. One losing row means the bar is not met.
7. **Quality is never traded for speed (maintainer, 2026-11-18).** "Do NOT sacrifice quality lead for ninfers
   speed/decode, if we get higher quality, then focus on improving it lossless. Not converting or changing what we do
   now." Speed work is lossless: front end, scheduling, kernels that pass fp64 parity and the paired depth-KLD gate at
   +0.00000 against the served K8V4 reference. No weight conversion (D1 stands), no lower-precision KV or drafter
   format bought for speed. A quality gain is welcome; the speed work then continues on top of it, losslessly.
8. **The dense default is the 262K profile (maintainer, 2026-11-18).** "262K context stretched with only .0011 KLD mean
   higher than its acceptable, as compaction on context will hurt with only 175K, so we push 262K, and continue to
   refine, arVix paper research and test new methods. This is also subject to change when Qwen4-27B drops depending on
   the arch the model is presented to us in. For now this is the lever we use 262K native window on 4bit rotated KV."
   So `--long-context` (rotated q4_0 K and V, 262,144 tokens) is the documented default and the first example config;
   K8V4 at 175,616 is the lever for a run that wants the lower KLD. Order 7 still holds for speed work: it stays lossless
   on top of whichever cache a profile uses.
9. **Weights are Unsloth's or the quant-lab recipe's, as GGUF (maintainer, 2026-12-10; amends D1).** "Unsloth control
   or our quant-lab recipe." A served pack's weights are either Unsloth's GGUFs (the control series) or GGUFs that the
   quant-lab recipe built with `llama-quantize --tensor-type-file` (every tensor pinned to a GGUF type the kernels
   already read), from the model's own BF16. Both go through the same lossless converter, and every recipe pack ships a
   [preservation card](preservation-card.md). Still closed: an ad-hoc requantize (`--requant-dense-q6k`,
   `--compat-bf16` on a recipe pack, absmax requants, NVFP4 or FP8 conversions), EXL3 or trellis weights, and any
   weight type the kernels do not run today. Custom packs come only from the maintainer's Hugging Face collection under
   the Phrourios org ([`data/packs/sources.json`](../data/packs/sources.json)). Releases are fixed-bpw ladders (EXL3
   style, 3.0 / 3.5 / 4.0 / 4.5 body bpw to start); a best-pack-per-VRAM-tier view is a secondary listing drawn from
   the same cards.
   *2026-12-10, later:* custom packs come from the maintainer's Halo Packs collection under the `ttindall` account
   (`ttindall/halo-packs-6b1973f30a5086e07b27e046`), not the Phrourios org. Phrourios holds the maintainer's
   experimental models; they serve only on experimental branches (such as `halo-cyber`), never on `main`. EXL3 stays a
   measured reference line on the bpw charts and is never served.

Status:

| Area | State |
|---|---|
| Sparse path (Flash-Next) | runs, gated, served through llama-swap |
| Dense path (27B) | D2-D4 and D6 done on UD-IQ4_XS and UD-Q4_K_XL, vision packs built; 262,144 tokens served by default with rotated 4-bit K and V (`--long-context`, D8, 2026-11-18) |
| Dense vs llama.cpp | parity on KLD for the same GGUF; better than llama.cpp at the same 8-bit KV precision (D4) |
| Dense vs NInfer | about 10x closer to BF16 on target-token dNLL at 65K and 140K (D7; NInfer has no logits for KLD). Decode with thinking off on both: at K8V4/175,616, prose 9-10% under at short, 36K and 137K, JSON level at short and 8-9% over at depth (`evals/2026-11-18/halocline-vs-ninfer-nothink`); on the 262K profile (W22's kernel), at short / 36K / 137K: prose 81.5 / 74.0 / 63.5 against NInfer's 92.8 / 85.5 / 70.7 t/s, JSON 152 / 147 / 129 against 154.9 / 137.0 / 116.3, from a separate session (`evals/2026-11-18/halocline-w22`). The switch bar (order 6) is not met |
| Qwen4-Flash / Qwen4-27B | target only; weights are not public |
| Task-level eval | not started |
| Sampling distribution | harness exists (`tools/sampling_dist/`, 28277c91), not yet run on the card |
| Tool-call breadth | harness exists (`tools/tool_calls/`, d4823f8a), not yet run on the card |
| Long-context KLD | measured at 65,536 and 140,288 for int8, K8V4 and rotated 4-bit, and at 174,080 for K8V4 and rotated 4-bit (D8 item 3, 2026-11-18); 200K and beyond not measured |
| Strata KLD | retired with Strata 0.2.10 on 2026-11-18; no longer planned |

## P1: the dense path (Qwen3.8-27B), the priority

The model is a dense hybrid: 64 layers, hidden size 5,120, three Gated DeltaNet layers to one gated attention layer,
SwiGLU FFN in each, 248,320 vocabulary, 262,144 native context. No experts, no router, no expert tiering. That is why
it is the quality path: there is less machinery between the weights and the logits than the sparse model has.

What exists: `src/models/qwen35/adapter.cpp` (registers the architecture, reads the pack, builds sessions),
the shared dense stack in `src/dense/`, `tools/convert/checkpoint_qwen35.py` (an NVFP4 checkpoint to a pack), and
`qwen35_checkpoint_round_trip` and `qwen35_linear_types_test`, which skip without a 27B pack.

### D1 (decided): Unsloth v3.1 GGUFs only

The dense path builds from Unsloth's Unsloth Dynamic GGUFs at the revision on disk (`4af51b35`): UD-IQ4_XS (14.35 GB)
and UD-Q4_K_XL (17.66 GB). No NVFP4 checkpoint, no QUASAR or NVIDIA requantization, no plain absmax requant that throws
away Unsloth's imatrix allocation. The NVFP4 converter stays in the tree as a tool and is not the path for any claim.

This closes BUILD_SPEC §11.1 in the direction the spec already chose: repack, do not requantize. The work it implied was
the qwen35 branch of the GGUF converter, which landed on 2026-11-17 (`tools/convert/gguf_qwen35.py`).

**Amended 2026-12-10 (standing order 9).** "Unsloth only" becomes "Unsloth (the control) or a GGUF built by the
quant-lab recipe, never an ad-hoc requantize". D1's guarantee holds: the converter copies the published GGUF's
bytes and rounds nothing. The amendment widens who may write that GGUF. A recipe GGUF ships with a
[preservation card](preservation-card.md): exact per-tensor types, bpw recomputed from the pack, KLD
against the parent's BF16 base in the base's batch shape, and the paired difference against the Unsloth pack at the
nearest size. The text above stays as the 2026-11-17 decision.

### Measured state (2026-11-17)

Evidence: `evals/2026-11-17/halocline-dense-load` and `evals/2026-11-17/halocline-dense-quality`. Base PPL 6.7411.

| Arm | Weights | KV | Mean KLD | Top-1 | Prefill 36K |
|---|---|---|---|---|---|
| Halocline | UD-Q4_K_XL | int8 | 0.00582 | 96.67% | 3,234 t/s |
| llama.cpp `2cbe0ec` | UD-Q4_K_XL | f16 | 0.00573 ± 0.00023 | 96.54% | |
| Halocline | UD-IQ4_XS | int8 | 0.01618 | 94.31% | 3,383 t/s |
| llama.cpp `2cbe0ec` | UD-IQ4_XS | q8_0 / f16 | 0.01638 / 0.01614 | 94.35% / 94.34% | |

UD-Q4_K_XL is 2.8 times better than UD-IQ4_XS on mean KLD. Decode with MTP (`--spec 8`, sampled fixtures): IQ4_XS conv
113, prose 98 tok/s on native mmvq (96 / 77 on MMQ alone). mmvq costs +0.00015 mean KLD [+0.00005, +0.00025]
(fp16 activation scales); closing that gap is item Q2 below.

### D2: build and prove both packs (done 2026-11-17)

Write the qwen35 GGUF path, then convert both quants. Accept: every tensor's dequantized values match the GGUF bit for
bit (the converter's manifest hash per tensor), the load prints no warnings, and the pack fits with the chosen KV.

### D3: first load (done 2026-11-17, both quants; embedding kept in its GGUF type, 0.51 / 0.67 GiB)

Serve it with one prompt. Accept: all layers on the card, the token embedding in page-locked RAM (2.4 GiB), coherent
output, no CUDA error.

### D4: the BF16 gate

`halocline-bench --quality 100 --kld-base qwen38-27b-bf16-base.kld` (base PPL 6.7437, made from Unsloth's BF16 GGUF with
llama.cpp, sha256 `9ffb3bd9…`). Report mean, median, p99, top-1, PPL and the paired per-chunk interval for each quant and
each KV format that fits. Accept: the dense gate row exists, and the KV choice is made by whole-system KLD at depth,
then speed.

### D5: speed

Same fixtures and protocol as the sparse path, one repetition per arm, power limit recorded. Floors from the P0 run:
112 tok/s short decode, 118 at 36K, 93 at 137K; prompt 3,215 at 36K. Accept: the dense profile passes the floors with
the KV choice from D4.

**Speed levers against NInfer (2026-11-17 lever map, ranked; each needs the like-for-like run first).** Before any
lever: run the P0 floor fixture (`lsw.py smoke --long`) through both engines on the same tokens, and add a per-stage
profile to the dense window (the sparse path has one, `src/models/qwen4exp/decode/verify/profile.cpp`). Our prose
(86.5 tok/s at 36K) already equals NInfer's own published prose at 64K (85.9), so the gap may sit mostly on structured
output; struct is 153.8 tok/s at 351 GB/s.

- **Tried and dropped 2026-11-18: KV-head-major prompt block order** (after llama.cpp #32407, which rotates K/V tile
  reads under stream-K; Halocline has no stream-K, so the analog was the prompt kernel's block order, branch
  `prompt-l2` 9770a55f, opt-in and bit-identical by test). ABBA on UD-Q4_K_XL, int8 and K8V4, 16K to 131K: it wins
  nowhere (-0.01% to -0.24%, run spread about 0.05%). Not merged (`evals/2026-11-17/halocline-prompt-l2`).
- **S1, token-tiled decode attention.** `decode_mma_kernel` holds 16 (row, head) pairs a block, so with 6 query heads a
  KV head it reads the window's KV `ceil(6T/16)` times (2x at T=4, 4x at T=9). NInfer's small-T kernel keeps all of a
  KV head's window rows in one CTA (`TokenTile * GroupSize <= 48`) and reads each cell once. The only lever whose value
  grows with depth (one redundant KV read is about 6 ms of a 30 ms window at 137K). Gate: bitwise against the current
  kernel at T = 1..9, then 36K / 137K / the format's maximum.

  *Built 2026-11-18 (W14, branch `s1-decode-attn`):* `decode_mma_window_kernel` puts every row of a
  window for one KV head in one block, R = ceil(M / 16) 16-row m16 groups a block (R <= 3, so T <= 8 at 6 query heads a
  KV head), and decodes each 32-cell K/V chunk into shared memory once for all of a block's groups, so a window reads
  its cells once per split instead of `ceil(6T/16)` times. Shared bytes a block: 46,080 at R = 1, 58,368 at R = 2,
  70,656 at R = 3 (two blocks an SM at R = 1, one from R = 2), registers 96 / 128 / 168 with no spills. A row runs the
  tiled kernel's statements inside the tiled kernel's 16-row group, so its output is bitwise that kernel's (the parity
  tests hold T = 1..9 against the tiled launch on fp16, int8, K8V4, the far cache, a ring and a batch window's
  segments). Windows past 48 rows (M > 48) keep the tiled launch. The GPU A/B at 36K and 137K found it slower than the
  tiled launch, because it was latency-bound, so it did not ship (S1's shipped entry below).

  *Built 2026-11-18 (W17, branch `s1c-decode-kernel`):* `decode_k8v4_kernel` takes the served K8V4 cache
  at M <= 48 rows. One block still holds every row of a window for one KV head (R = ceil(M / 16) m16 groups), but it now
  has 8 warps at R <= 2 and 12 at R = 3 (four a group), stages each chunk's raw K/V bytes (13,056 B: K's codes and
  per-64 scales, V's q4 blocks) into shared memory with `cp.async` a chunk ahead of the dequant that reads them, and runs
  the phases in parallel across groups: a group's four 8-cell n-tiles for S = Q K^T, a row a warp for the online softmax,
  a dim slice of its group's O for P V. Shared bytes a block are 59,136 at R = 1, 71,424 at R = 2 and 83,712 at R = 3
  (one block an SM at every R), registers 80 / 124 / 158 with no spills. Every per-row statement is the tiled kernel's
  inside the tiled kernel's 16-row group and every fp16 K and V value is `dec_load_kv`'s, so a row's bits should be the
  tiled kernel's: the K8V4 parity test compares the new kernel's rows against the tiled launch and the window kernel
  (printing whether they are bitwise, gating at 5e-6), while the fp16 and int8 window-vs-tile checks stay bitwise. The
  engine selects it for a K8V4 cache with M <= 48; fp16 and int8 decode at M <= 48 are the tiled launch again, as they
  were before W14, and both older decode kernels are reachable from `tests/kernels/gqa_decode_ref.hpp` and
  `gqa_decode_bench` only. The GPU A/B at 36K and 137K followed and the kernel shipped; its layer times are in S1's
  shipped entry below.
- **S2, one weight pass for the whole verify window at GEMV rate.** `kMmvqMaxRows = 5` (`src/dense/forward.cpp:59`):
  wider windows drop to MMQ, so struct (mean 7.5 rows) streams 351 GB/s against 758 GB/s for a T=1 window. Port
  llama.cpp #31533 (few-row MMQ, see Q4) first, then measure MMVQ with fp32 activation scales to 8 rows (also Q2).
  (2026-12-31: the `few_mmq` port failed its GPU gate and was dropped; the `kMmvqMaxRows` cliff is still open.)
- **S3, draft depth from the cost model.** Choose the window from `ms_per_window`, mean rows and acceptance (prose
  2.40 tokens at 27.7 ms, struct 7.43 at 48.3 ms); NInfer serves 3 drafts. One day, no kernel, no quality path.
- Later: a block drafter (DFlash, arXiv 2602.06036; needs a trained drafter), acceptance-targeted drafter training
  (arXiv 2602.23881). Shipped 2026-11-18: rotated 4-bit KV (D8 item 3; a depth lever, never A/B it at short context).
  Measured as not worth it: the GDN decode recurrence (FP32 state on both engines, about 1.5% of a window) and a fused
  top-k sampler.

**Per-stage profile of the dense window (2026-11-18).** The dense path has the sparse path's instrument now: `--profile`
on the qwen35 path (a diagnostic flag, off by default) runs each decode window as launched (no graph replay) and stamps
its stages with CUDA events on the window's stream, with PDL off, so a stage's ms holds the launch gap before its own
first kernel. It sums a stage over the layers, aggregates per window width T (1..16) as windows, mean ms per window and
each stage's mean ms and share, and prints the table through `halo::log::info` (tag `halo dense profile`) every 200
windows and when the session ends; each line closes with the stages' sum against the window's wall and the gap between
them, so the launch gaps and host-side accept are visible. The stages: per attention layer its norm and q/k/v, `attn_qk_prepare` (the cache
write), `gqa_decode_attn` and the output projection; per GDN layer its projections, `dec_gdn_rec` and its output; the
FFN's gate/up and down; the LM head; sampling; and the MTP drafter's draft (`mtp_window`) and history (settle). Run it as
`halocline serve PACK ... --profile`, or `halocline-bench ... -- --profile`; its numbers are not for A/B (uncaptured,
PDL off) and the batch window of several sessions is not stamped.

*Measured 2026-11-18 (`evals/2026-11-18/halocline-dense-profile`, served K8V4 flags, one server per workload):* under
`serve` the tables land in the server's log buffer (`GET /api/logs`, the stats page), not the terminal. attn-core is
1.8% of the window at short context, 10.7% at 36K and 27-29% at 137K, and it steps exactly with ceil(6T/16): 7.65 ms
for T = 1-2, 14.9 for T = 3-5, 22.3 for T = 6-8 at 137K. That is S1, measured: reading the KV once saves about 7% of
window time on prose and 11% on struct at 137K. The MTP drafter is 15-21% of every window at every depth; a draft step
costs 1.6-2.0 ms, of which the full 248,320-row head is 1.1 ms. NInfer's `--lm-head-draft` is a frequency-ranked
131,072-row draft head with an id map (FR-Spec, arXiv 2502.14856); that is the drafter lever (rows gathered as stored,
verify on the full head, so the output distribution is unchanged). GEMV at T = 6 steps up (MMQ past `kMmvqMaxRows`),
but mean T is 2.7-3.9, so S2 is third.

*Shipped 2026-11-18 (main 75726a0f, served from release 75726a0f):* S1 as W17's staged K8V4 decode kernel (one block a
KV head with every row of the window up to 8 rows, 8-12 warps, the next chunk's raw bytes staged with `cp.async`). One
K8V4 layer at 137K: 0.342 / 0.427 / 0.478 ms at T = 1 / 3 / 8 against the tiles' 0.473 / 0.926 / 1.390 (655 GB/s at
T = 1). GPU suite 124/124; depth KLD at 65,536 and 140,288 row-for-row the K8V4 reference (`evals/2026-11-18/
halocline-decode-kld`). Greedy decode, 1,200 tokens, ABBA against release b22ecbb2 (`evals/2026-11-18/
halocline-s1c-ab`): short 198.2 -> 199.0, 36K prose 150.6 -> 158.8, 36K struct 170.1 -> 182.1, 137K prose 102.8 ->
145.2, 137K struct 115.0 -> 153.5 t/s. At depth the two builds emit different text: the draft-width policy is driven by
measured round times, so a faster kernel takes wider windows, and past 5 rows the GEMV is MMQ (other rounding). The
gains are end to end for that reason; the quality gate is the depth KLD above. Served smoke on 75726a0f: 36K needle
102.9, 137K needle 88.0 t/s (77.9 before). Tried on the way and not shipped: W14's window kernel (bitwise, slower: it
was latency-bound) and W16's staged hybrid (bitwise, +7% / +18% at 137K), both in `halocline-s1c-ab/README.md`'s
lineage and the homelab evals.

**2026-11-18 (W15, branch `draft-head`): the MTP drafter's head over a frequency-ranked token subset, opt-in as
`--draft-vocab FILE`.** The flag names a committed int32 id list (`tools/draft_vocab`, FR-Spec arXiv 2502.14856); at
load the engine gathers those rows of the head tensor as stored, so a draft head row is the full head's row byte for
byte and needs no requantization (D1). The ranking's corpus is the depth bases' 40 MB wikitext-103 train cut plus the
tree's sources (7.4 MB), tokenized by the pack's own tokenizer, with the pack's 33 control ids always in; the N most
frequent ids, ties to the lower id. 131,072 rows are 525.0 MiB, 65,536 are 262.5 MiB, and the session's drafter logits
row shrinks from 248,320 floats to the subset's (`session_bytes` counts both). The verify rule is what makes this
lossless: on the MTP path acceptance is the target's own pick against the draft token on every row
(`src/program/serve/session_engine.cpp`, `src/program/generate/adapter.cpp`), and the draft's probabilities never enter
it, so only the acceptance rate can move; the verify pass still scores all 248,320 rows. (The dense block drafter's
residual path, `sampler.cu` `drawn_pick`, is exact for any draft q, a subset head included; this flag is the MTP
drafter's.) The 65,536-row head covers every id the corpus writes (63,500), so the 131,072 arm adds 67,572 zero-count
rows chosen by id. Not measured yet: any GPU run of the flag, and the acceptance and speed at N = 32K / 64K / 131K.
The draft confidence `draft_end` reports is the subset's own probability, larger than the full head's for the same
token, so the window policy may read a subset draft as likelier than it is; the A/B decides.

### D6: identity and state (state round trip done 2026-11-17 on the real pack; build-to-build identity open)

Greedy identity across the last two builds, and `qwen35_checkpoint_round_trip` with the real pack. Accept: 900 of 900
tokens and a state round trip that reproduces bytes.

### D8: 262K context, MTP and vision on one card (shipped 2026-11-18 as `--long-context`)

*Shipped 2026-11-18 (main dba5d2f9, served from release ea5868de):* d8-q4's rotated q4_0 K and V merged onto S1, with
`--long-context` setting `--kv q4_0 --max-context 262144 --mtp-kv int8 --mtp-window 32768`. The Q4 cache write and
attention read are their own compiled instantiations, so the fp16, int8 and K8V4 kernels are instruction-identical to
75726a0f and K8V4's depth KLD is unchanged (+0.00000 at 65,536 and 140,288). Rotated 4-bit against K8V4, paired: +0.00112
at 65,536, +0.00116 at 140,288, +0.00108 at 174,080; a needle at 252,483 tokens found
(`evals/2026-11-18/halocline-long-context`). Decode is slower at depth (36K needle 84.9 against 102.9 t/s, 137K 62.3
against 88.0) because a Q4 cache still decodes on the 16-row tiled kernel; W22's q4-K instantiation of S1's staged kernel
is the lossless fix. Default per standing order 8.

*W22, shipped 2026-11-18:* the staged kernel's Q4 instantiation (`decode_k8v4_kernel<..., Q4>`), bitwise to the tiled Q4
kernel at 1-16 rows, depth KLD +0.00000 at 65,536 and 140,288, K8V4's kernels instruction-identical. Thinking off at
262,144: 36K prose 68.7 -> 74.0, struct 130.7 -> 147.0; 137K prose 52.8 -> 63.5, struct 88.0 -> 129.4 t/s; short even
(`evals/2026-11-18/halocline-w22`).

Measured with the engine's own planner, vision packs, `--spec 8` (`evals/2026-11-17/halocline-dense-quality`):
262,144 cells need 11,830 MiB at int8 KV (8,448 of it the KV, 1,024 the MTP drafter's fp16 KV, the rest state and
workspace). Free after the weights: 10,589 MiB on UD-IQ4_XS, 7,597 on UD-Q4_K_XL. **At int8 or fp16 KV, that does not
fit.** Rotated 4-bit K and V (1,152 bytes a cell) with the drafter's int8 ring over 32,768 cells is 7,032 MiB, 53 MiB
under the 7,085 MiB left after the 512 MiB reserve, and the 2026-11-18 load at 262,144 confirmed it
(`evals/2026-11-18/halocline-long-context`). Q5 quants cannot fit it on 24 GB at any KV precision that keeps quality
(UD-Q5_K_XL is 19.5 GiB).

The work, in order:

1. **K8V4 and 4-bit KV in the dense GQA kernels.** The dense kernels (`gqa_decode_attn`, `gqa_prompt_attn`, the
   cache write in `attn_qk_prepare`) take fp16 and int8 only; the sparse path's K8V4 and rotated Q4_0 live in its own QSA
   kernels (`src/models/qwen4exp/kernels/kv_q4.cu`). Port the rotation and quantizers, add the K8V4 and 4-bit variants,
   CPU-reference parity tests, the planner's `cell_bytes`, snapshots. A Hadamard rotation of V commutes with attention
   (the output is rotated back once per head), so V costs one transform per row. Research: QuaRot (arXiv 2404.00456)
   for rotation before 4-bit KV; KIVI (2402.02750) and KVQuant (2401.18079) for keys needing per-channel treatment and
   values tolerating per-token groups.

   *Status 2026-11-17 (W2, branch `d8-kv`): K8V4 is in the dense path (`--kv k8v4`, 1,632 B a cell), with the block and
   the quantizer moved to shared code (`include/halo/kernels/kv_q4_layout.hpp`, `src/kernels/cuda/kv_q4_layout.cu`) so
   the sparse and dense caches quantize through one function. The planner's own formula gives 164,094 cells with MTP and
   vision on UD-Q4_K_XL, and 184,694 once the drafter's KV is the 32K ring of item 2 below - the ~184K this item quotes.
   A pass over the format's bytes measured nothing yet: the KLD table, the long-context windows and decode and prefill
   are open. Rotated 4-bit K and V is not started (the task's second phase).*

   *Measured 2026-11-17 evening (`evals/2026-11-17/halocline-d8-kv`):* K8V4 on UD-Q4_K_XL at 36K scores 0.00676 mean
   KLD against int8's 0.00582, paired +0.00093 [+0.00074, +0.00113], top-1 -0.28 points; decode within 2%; prefill
   -2.1% / -4.6% at 16K / 36K after the 8-warp prompt shapes (`7e0f43c4`; -6.7% / -12.7% at 4 warps). The K8V4 prompt
   kernel had a sign bug for blocks with a positive largest value (`2b6095a4`). The planner reaches 175,629 cells with
   `--mtp-kv int8`. Rotated 4-bit K and V (`--kv q4_0`, 1,152 B a cell) is on branch `d8-q4`: GPU parity passes
   (decode 0.00082, prompt 0.0234 against fp64), planner 241,285 cells with `--mtp-kv int8` and 265,176 adding the 32K
   ring (262,144 fits with both, 53 MiB to spare). **Its KLD at 36K** (`evals/2026-11-17/halocline-d8-kv`, arm `q4`):
   0.00779, paired +0.00197 [+0.00167, +0.00228] over int8 and +0.00104 [+0.00082, +0.00125] over K8V4, top-1 96.07%;
   decode on par; prefill 3,151 / 2,745 at 16K / 36K (-8% / -15%, 4 warps). Merged and shipped on 2026-11-18 as
   `--long-context`: the Q4 cache write and attention are their own compiled instantiations, so the fp16, int8 and K8V4
   cache-write and prompt kernels are instruction-identical to the release before it, and its decode kernels differ only
   in constant-bank offsets (`sass-identity.txt` in `evals/2026-11-18/halocline-long-context`).
2. **MTP drafter KV as a ring of its attention window** (32K) instead of full context: 1,024 MiB down to 128 at 262K.
   The drafter indexes cells by absolute position today.
   **2026-11-17:** both levers landed as opt-in flags, the default unchanged: `--mtp-kv fp16|int8` (the drafter's cache
   at 528 MiB at 262K in int8) and `--mtp-window N` (it reads the last N cells; its cache is a ring of N + 15, 128.05
   MiB at N = 32,768). A windowed session is not parked (a ring has no linear image).
   **Measured 2026-11-17:** `--mtp-kv int8` leaves the 100-chunk gate's scored rows byte-identical to fp16 (the verify
   pass decides every token) and decode within 2%, so it is the recommended setting with every format. The ring gives up
   parking and the conversation cache; no acceptance A/B has run.
   **2026-11-18:** `--long-context` makes the int8 ring over 32,768 cells part of the dense default, because it is what
   brings 262,144 cells within the card.
   **2026-11-18:** the ring was broken past one lap: `gqa_decode_attn` swept it from chunk 0, so beyond position
   `cap` the drafter read no cell (NaN logits, "the drafter failed" at depth 140,288). Fixed on branch `mtp-ring-fix`
   (sweep from the window's first chunk; a ring case in `gqa_attn_parity` reads max abs 0 against an absolute cache).
   Only the dense drafter passes a ring, so the main decode and the sparse path are unchanged
   (`evals/2026-11-17/halocline-d8-depth`).
3. **The quant is UD-Q4_K_XL** (maintainer decision, 2026-11-17: 2.8 times lower KLD than UD-IQ4_XS outweighs context).
   Its context by KV format, with ~4.6 GiB left for KV once the MTP KV is a ring: int8 ~142K, K8V4 ~184K, rotated 4-bit
   K and V ~261K (262K after a small workspace trim). **The deciding measurement:** UD-Q4_K_XL with K8V4 at 184K against
   rotated 4-bit K and V at 262K, on the long-context KLD gate (P0 item 3: windows at 64K, 137K, 184K and, for 4-bit, 261K)
   and on decode and prefill at 36K, 137K and each format's maximum. The maintainer's preference is K8V4 at ~184K if
   its decode is on par with the sparse path's served profile and NInfer; 4-bit K at 262K only if the measured KLD
   difference says it costs nothing that matters. **Whichever KV
   format wins at depth becomes the dense default, and this item stays open until that profile ships.** Until then
   (2026-11-17) the served profile was UD-Q4_K_XL, int8 KV, 122,880 tokens, the largest that fitted with MTP and vision.
   **Measured 2026-11-18** (`evals/2026-11-17/halocline-d8-depth`, 16 chunks x 1,024 rows after the prefix): K8V4
   over int8 +0.00072 [+0.00050, +0.00095] at 65,536 and +0.00066 [+0.00050, +0.00082] at 140,288, the same cost as
   at 36K; K8V4 alone at 174,080: 0.00654 mean KLD, 96.62% top-1. Rotated 4-bit K and V at 65,536: +0.00185
   [+0.00135, +0.00234] over int8, 2.6 times K8V4's increment. Its 261,119 arm did not run: the protocol needs
   262,152 cells there (the engine keeps 8 cells past the last generated token). Decode and prefill at each format's
   maximum were measured on 2026-11-18 (`evals/2026-11-18/halocline-long-context`, `evals/2026-11-18/halocline-w22`).
   **Decided 2026-11-18 (maintainer): K8V4 is the dense default.** Served profile UD-Q4_K_XL, `--kv k8v4 --mtp-kv int8`,
   175,616 tokens, MTP and vision; its llama-swap smoke passes, the 137K needle included. The engine's own default for an
   unset `--kv` is still fp16.
   **Later on 2026-11-18 (standing order 8):** the 262K profile became the default. Served profile UD-Q4_K_XL,
   `--long-context` (rotated q4_0 K and V, 262,144 tokens, the drafter's int8 ring over 32,768), MTP and vision on the
   CPU; K8V4 at 175,616 is the lower-KLD lever. The int8 122,880 profile is no longer served.
   **Open, deferred (maintainer 2026-11-18, "we will fix it later"):** make K8V4 the engine's default for an unset
   `--kv` on the dense path (`kv_format` in `src/models/qwen35/adapter.cpp`, and the "fp16 (the default)" message).
   The trap: K8V4 has no streamed form, so a run that passes `--kv-resident` without `--kv` would be refused; resolve
   that (streaming falls back to int8, or the refusal names `--kv int8`) and run the GPU suite before the change lands.
   The item predates standing order 8: with the 262K profile as the default, an engine default would be the rotated
   4-bit cache, and `q4_0` has no streamed form either, so the same trap applies.

   **2026-11-17 (W7):** the rotated 4-bit plan at 262,144 cells is 7,094 MiB with the drafter's KV as the 32K ring of
   item 2 (9 MiB short of the card's 7,597 MiB and the 512 MiB reserve) and 7,032 MiB with `--mtp-kv int8` too (53 MiB
   to spare): 262,144 fits once both drafter levers are on, without the workspace trim this item's "261K" line assumed.
   With the drafter at full context the same plan is 7,990 MiB (905 MiB over) or 7,494 (409 MiB over) at `--mtp-kv int8`.
   The numbers are the planner's own, `tests/kernels/dense_kv_planner_test.cpp`; nothing was measured on the card.

Accept: a 262K load with MTP and vision, the long-context KLD table, decode at 36K and 137K above the NInfer floors.
2026-11-18: the load and the table passed, and K8V4 decode is above the floors; the 262K profile's own decode is still
under them (`evals/2026-11-18/halocline-w22`).

### Dense quality levers (each A/B'd on the 100-chunk gate with a paired interval; keep what wins)

- **Q1, FP32 residual stream.** The dense residual is BF16 (`src/dense/internal.hpp`), rounded about 128 times through
  64 layers; llama.cpp keeps it in FP32. Mixed Precision Training (arXiv 1710.03740) and Revisiting BFloat16 Training
  (2010.06192) show the loss of BF16 accumulation with nearest rounding. Parity with llama.cpp says the cost is small;
  the A/B says how small.
- **Q2, decode GEMV without fp16 activation scales,** or with no activation quantization (W4A16: decode is bandwidth
  bound, so dequantizing in registers costs ALU, not bytes). LLM.int8() (2208.07339) and SmoothQuant (2211.10438) show
  activation outliers are what int8 activations lose on at this scale.
- **Q3, exact Q8_0 GDN gates.** `ssm_alpha`/`ssm_beta` are rounded to BF16 at load (the one step that is not lossless).
  Run them as Q8_0 products and gate after.
- **Q4, upstream llama.cpp.** The vendored ggml/MMQ/MMVQ base is `3cf03257f` (2026-09-20), 1,431 commits behind master on
  2026-11-17. Port with the GPU suite and the gate after each: #31247 (Q8_1 correction sum), #29953 (MMQ out-of-bounds
  reads), #29683 (IQ4_NL short rows), #31533 (few-row MMQ for 2-24 rows: the 6-16 row verify windows), #30517 (faster
  MMVQ for low-bit types), #29948 (fused gate/up and GLU in MMQ), #29353 (chunked GDN). Open upstream, to watch: #31802
  (fused q8_0/q4_0/FP8 KV dequant in MMA flash attention), #31669 (GDN replay for MTP), #31634 (ordered GDN), #32454
  (NORM+MUL fusion), #32374 (64-bit MMQ offsets). Upstream #32102 merges qwen3.5 tensors on convert, so a future
  Unsloth GGUF may carry merged tensors: the converter must map or refuse them.

### D7: beat NInfer and llama.cpp on quality

The comparison is one model, one quant, one card, one reference:

| Arm | Weights | What is measured |
|---|---|---|
| Halocline dense | Unsloth UD-IQ4_XS or UD-Q4_K_XL, repacked losslessly | KLD gate, speed, identity |
| llama.cpp | the same Unsloth GGUF, `llama-perplexity` and `llama-server` with the same KV | KLD gate, speed |
| NInfer | its own 27B format (it requantizes; the bytes differ) | KLD if it exposes the same gate, speed, sampled outputs |

Rules for the comparison:

- The KLD base is the same file for every arm. Lower mean KLD and higher top-1 is the win.
- Weights differ between arms because NInfer requantizes. Report that difference instead of hiding it; the claim is
  about the served result, not about identical bytes.
- Speed runs alternate arms in one session (ABBA), power limit fixed, one engine on the card.
- Quality beyond KLD uses the task suite in P2 on the same prompts, because KLD near the baseline does not rank models.
- Accept: a table with all three arms and intervals, and a statement of which arm wins on KLD, on the task set, and on
  speed. If Halocline does not win, that is the result and the README says so.

**NInfer quality, measured 2026-11-18** (`evals/2026-11-18/ninfer-depth-ppl`). NInfer exposes no logits, so this is
target-token dNLL (mean NLL of the observed token minus BF16's, paired per chunk), not KLD, on the depth bases' own
rows (16 x 1,024 at 65,536 and 140,288, the same tokens round-tripped). Served against served: Halocline K8V4 +0.0018
and +0.0020; NInfer `rk4v4-e8` +0.0199 [+0.0157, +0.0241] and +0.0201 [+0.0145, +0.0257], paired +0.018 against
Halocline at both depths. NInfer with int8 KV is still +0.0172 at 65K: most of its loss is its weight conversion, not
its 4-bit cache. Halocline wins this axis by about 10 times; on speed it is behind on prose (D5).

## P0: close the cheap gaps in the published build

These run beside P1 because they need GPU time, not converter work.

1. **Strata KLD.** Score Strata 0.2.10 on the same frozen base with its own pack and KV. Without it the speed table
   compares two engines and the quality comparison is missing. Accept: the 100-chunk row for Strata. **Retired
   2026-11-18:** Strata 0.2.10 was retired on the maintainer's machine, so this row is no longer planned work. The
   comparison rows stay as history.
2. **Sampling distribution.** Seeded runs, top-1 and top-10 frequency within the run-to-run interval of the reference
   build. Accept: the same prompts, the same seeds, the numbers recorded. The harness is `tools/sampling_dist/`
   (28277c91); it has not been run on the card.
3. **Long-context KLD.** Score windows placed at 64K, 137K and 200K of context, per KV format. This is the gate that
   would catch int8 KV drifting at depth. Accept: the table. **2026-11-18:** the dense path is measured at 65,536,
   140,288 and 174,080 for int8, K8V4 and rotated 4-bit (`evals/2026-11-17/halocline-d8-depth`,
   `evals/2026-11-18/halocline-long-context`); 200K and beyond and the sparse path stay open.
4. **Tool-call breadth.** Twenty or more prompts with a whether-to-call label. Accept: accuracy against the reference
   path. The harness is `tools/tool_calls/` (d4823f8a, 24 labelled cases); it has not been run on the card.

## P2: task-level eval (SWE-bench)

Distributional distance near the baseline does not predict task outcomes, so the repo needs a task gate. SWE-bench is
the right first one: long context, tool use and code editing in one loop.

- **Harness:** mini-swe-agent, one scaffold for every arm, OpenAI-compatible endpoint against `halocline serve`.
- **Set:** SWE-bench Lite first (300 instances), then Verified (500). Pin the dataset revision and the images.
- **Settings:** temperature 0, one attempt per instance, the 262K profile (`--long-context`), drafter on. Same flags for
  every arm.
- **Arms:** the sparse pack, the dense pack, then llama.cpp and NInfer on the same set if their harness support allows.
- **Report:** resolve rate with a 95% interval, tokens in and out, wall time per instance, and the KLD row for the
  same pack.
- **Blockers:** about 100 GB of image pulls, Docker with the NVIDIA runtime, hours per arm. Start with 25 instances.

Accept: a Lite run with a recorded resolve rate and no engine failures, repeated for each arm.

## P3: Qwen4 targets

Qwen4-Flash and Qwen4-27B are the stated targets. As of the research pass, Qwen4-Max is API-only and no Qwen4 weights
are public; Qwen4-27B's shape is a community lead. Do not plan against either until weights are on Hugging Face with a
config and a licence, the architecture matches a registered adapter or the diff is scoped, and a BF16 reference exists.
Then the order is P1 again: pack, load, KLD, speed, identity, task gate.

## P4: support and polish

- ~~Remove the Windows and Docker code paths~~: removed in 0.5.0; Windows users run the Linux build under WSL2.
- Rewrite the carried-over user docs (`docs/configuration/`, `docs/models/`, `docs/precision/`); the Basalt banner is
  gone, and the 2026-11-19 sweep brought their state lines up to date. The changelog pages stay as history.
- A release workflow: tag, archive, checksum, recorded toolchain.
- The formal trademark check for the name was never run; run it before commercial use.

## Order of work

D1-D4, the D6 round trip and D8 are done (2026-11-18). D5 and D7 have their NInfer runs; the switch bar is not met, so
the next work is the lossless levers (S2, S3, Q1-Q4) and the gates still open in [`docs/testing.md`](testing.md). P0
runs in parallel because it needs the card, not a converter. P2 can start now that both packs load. P3 waits on Qwen.

## 2026-12-31: release 0.6.0, Mistral 5 on main, family plan

**0.6.0 shipped scope** ([changelog](changelog/0.6.0.md)). The release adds the second family, the exact
draft-sampling and prefill stacks, the sm_89 mid chain, the A3B MoE tail and the serve and console batches:

- Mistral 5 Nano on `main`: adapter in `src/models/mistral5/` and `src/models/mistral5/mistral5.cmake` (44 test
  targets, `CUDA::cublas` PRIVATE), the MXFP8 trunk converter (`--trunk mxfp8`, 2.498 GiB saved) and runtime path
  (`mxfp8_proj`, opt-in), the `r6144t125` bounded prefill scheduler (`kPrefillRowCap` 6,144, `kDecodeSlicePermille`
  125), the conversation store round trip and Tekken v15 tokenizer. Gate 1 SASS record:
  [sass-m5-compare.txt](../gates/sass-m5-compare.txt) (107 objects identical, 0 differ, 0 gone, 41 new; 2,783
  functions identical, 0 differ, 2,212 new).
- Prefill workspace stack #211-#220: MMQ activation load guards and Stream-K fixup with identity tables (#211); mixed
  images and PLE rows shared (#217); A3B MMQ H/Hq shared with Dm and GU (#218); FP32 mix in the Dm tail (#213); K/V
  staging sized to the prompt prefix (#212) and staged inside the QSA region (#215); projections packed into the
  front of Dm (#220).
- Speculative sampling stack #162/#165/#170: exact speculative sampling on the sparse path (#162), dense draft window
  law (#165) and drawn drafts (#170). Sparse unseeded sampled output changes with drafts on; seeded requests and
  temperature 0 keep the old path.
- sm_89 mid chain runs the mixed (Q6_K, Q6_K, Q8_0) triple (35 of 36 Flash-Next GDN layers). GPU gate passed:
  bitwise parity on all three triples, greedy identity on QFN, QFNA, A3B6, A3BB and A3B8, QFN ABBA KLD +0.00000.
  The log is not committed under `evals/`; the release gate repeats the identity check. QFN-Abliterated was removed
  on 2026-12-31 and its gate arm is recorded as skipped.
- A3B MoE tail and glue at n_ff 512 including UD-IQ4_XS: `dm_ff_ok` admits Q4_K down at 512 and `DM_PAIRS` gains
  (23, 12). SASS record: [dm-a3b-512](../gates/dm-a3b-512/) (172 identical, 0 differ, 0 gone, 5 new).
- Serve batch #260-#274: `GET /v1/models/{id}`, `/tokenize`, `POST /v1/completions`, `stream_options.include_usage`
  and typed errors, `--queue-limit`, reuse-ranked parked-conversation eviction, client configs, the opt-in live
  contract suite and the concurrency/cancellation load gate; design notes #266-#274 under `docs/internal/`.
- Console glass-box telemetry page and Halocline column UI: 32 KiB seqlock page at `/dev/shm/halo-telem-<port>`,
  five-view Command Deck, 48 layer cores, three lenses, CPU canvas only.
- Research site: Mistral 5 page, single-GPU Ada (sm_89) positioning, model-family roadmap and the 0.6.0 quality
  reflection.
- Dropped: the `few_mmq` dense tile (branch `bp/s2-mmvq`). Its GPU gate failed: `few_mmq_parity` segfaulted on the card
  and the ABBA regressed 27B decode at 350 W (-30.5% conv, -56.2% struct, -7.2% prose), KLD +0.00000. The existing
  MMVQ path stays; no `kMmvqMaxRows` change ships.

**GPU gates (state at 2026-12-31 late).** The mid-chain gate passed (bitwise parity, greedy identity, QFN ABBA KLD
+0.00000), the A3B MoE gate passed, the console telemetry gate passed (`telemetry_shm_test` ok, greedy identity and
open and closed ABBA arms PASS), and the `few_mmq` tile failed and was dropped. The combined release gate
[m5-v060.md](../gates/m5-v060.md) passed on the RTX 4090 at 350 W; records are in
[evals/2026-12-31/release-0.6.0/](../evals/2026-12-31/release-0.6.0/README.md) and raw logs are under
`~/halo-gates/rel060/RESULT.md` on aphotic:

- 23 of 23 `mistral5_*` GPU tests pass (two skip their CPU-pool sections on the non-AVX-512 host); the UD-Q8_K_XL
  serve smoke answers chat and a `get_weather` tool call with HTTP 200; pinned greedy identity holds (`--spec 0` two
  starts, pinned `--spec 4 --draft-window 4 --suffix-draft 0` two starts, and pinned spec 4 against spec 0 with
  `--short-read 0`); unpinned `--spec 4` is not deterministic (measured draft costs, #204).
- 100-chunk KLD against `mistral5-bf16-trunk-base.kld` (sha256 `5aaa770c...`, built from UD-Q8_K_XL with
  `--trunk bf16`): `--kv bf16` mean 0.00119 / 98.57% top-1, PPL 6.9265 against base 6.9232; `--kv fp8` mean 0.00150 /
  98.37% top-1. B5 (UD-Q8_K_XL against IQ3_S) was skipped: IQ3_S was withdrawn.
- Section A (Qwen regression against v0.5.5) passed on the final binaries (`halocline` sha256 `87a99b0d...`,
  `halocline-bench` `cb7bb832...`, built from `933ee6ea` with test-only `45708d1f` and `f4498b0d`): A1 GPU suite 156
  passed, 2 skipped, 0 failed of 158 in 674 s (`window_gemm_two_gpu` needs two cards; `generate_prompt_test` needs the
  missing `Qwen3.8-FN-NVFP4.basalt` pack), `prefill_layout_a3b` 1,590 cases 0 failed; CPU suite on the reference host
  143 of 146 with 3 environment-only failures (`model_layering`, `convert_tests`, `direct_file_async_test`). A2 greedy
  identity at 900 tokens read GREEDY IDENTICAL on QFN, A3B6, A3BB, A3B8, A3B8 `--spec 0` and D27 `--spec 0` (QFNA
  skipped: pack removed). A3 100-chunk KLD at `--kv int8`: QFN 0.080983 / 90.62%, D27 0.0058224 / 96.67%, A3B6
  0.0268701 / 93.22% (KLD matches the published 0.02690; top-1 0.11 pp below the published 93.33%). A4 ABBA at 350 W:
  QFN PASS (pp32768 +1.3%, pp131072 +0.8%, tg conv +2.1%, struct +1.5%, prose +3.4%, KLD 0.08154 identical), D27 PASS
  (pp32768 -1.7%, pp131072 -1.3%, conv +0.1%, struct +0.2%, prose -0.0%, KLD 0.00582 identical); A3B6 PASS after a
  re-judge (both runs had every metric within tolerance and KLD 0.02725 identical; only `tg_conv` read RETRY because
  the gate doc's reference expectation was mistyped 178 while REF measured 115.8 to 116.4; expectation corrected to
  117 in `a2aff017`; judge returned PASS).
- Section C (console telemetry) passed: `telemetry_shm_test` rc=0 with `CUDA_VISIBLE_DEVICES=-1`, and the live page
  with a viewer read `magic=0x48414c4f version=1 seq=8 even=True viewer_ns>0 nonzero_cells=24576` (rc=0; the first
  attempt timed out while QFN loaded, poll extended). The spec-stack `sampling_dist` and long-context arms and the
  prefill-stack boundary-prompt, ABBA and reference quality runs are still finishing; the stacked code's GPU tests
  passed in A1.

CPU checks on the integration build on omarchy: 948/948 targets, ctest 143/145 (2 environment-only), serve 1,275,
console 57 and site 45 tests OK. Baseline correction: the v0.5.5 release gate record
(`evals/2026-12-29/release-0.5.5/`) supersedes the sparse baseline in standing order 3 with Flash-Next KLD 0.08098 /
90.62% top-1 and decode 146.2 / 281.8 / 147.0 tok/s at `--draft-costs fixed`; the 0.08195 / 90.45% and 131.8 / 264.6 /
133.7 figures are the earlier `halocline-kv-kld` baseline.

**Pending levers (after 0.6.1):** the 2-bit head shortlist, dual-stream graph overlap, weighted per-layer `.prof`, GDP
mid-chain fusion, tensor-core-fast `mxfp8_proj`, an AVX2-VNNI MXFP4 CPU expert kernel, DFlash2 drafter work, packed
prompt reads (#251), the 27B drafter, a Mistral 5 speed ABBA, and the A3B-Halo-24GB recipe and imatrix. The IQ3_S
pack was withdrawn and removed on 2026-12-31, and the QFN-Abliterated pack was removed the same day.

**Family plan (maintainer, 2026-12-31).** Qwen4 and Mistral 5 are the current families on `main`. Mistral 5 is the new
family in 0.6.0. Muse-Glimmer-1.5 (dense) comes later on the 27B dense line. DeepSeek and NVIDIA model families are
deferred until they run reliably on our hardware; they are not planned for `main` soon. Uncensored and community
fine-tunes of supported models run through the same architecture adapters from their packs, with no new family branch.
This section supersedes the earlier P3/P4 and multi-model phase notes above where they disagree.
