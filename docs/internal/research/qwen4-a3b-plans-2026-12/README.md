# Qwen4-35B-A3B research plans, 2026-12-09

These notes record one research session on the A3B sparse path: the ranked roadmap that came out of it, the pilot that
gates each item, the ideas the session rejected, and the facts it corrected. No GPU run backs this page. Every number
names its eval directory, file, or outside source; a number marked *synthetic*, *estimate* or *unmeasured* has no run
behind it on this card.

Checked against `main` at `ada2bcb`.

| File | What |
|---|---|
| [`quality-floor.md`](quality-floor.md) | where the remaining KLD on UD-Q8_K_XL lives, the claim ledger, and the routing-flip pilot |
| [`kv-format.md`](kv-format.md) | the red-team of the Split-Hadamard FP8 QSA blueprint, and the rotated-int8 pilot |
| [`pr71-review-and-1m-gaps.md`](pr71-review-and-1m-gaps.md) | the code-level read of PR #71, the four engine gaps it leaves ranked with their pilots, and the per-document statistics a 1M gate needs |
| [`post-day4-review.md`](post-day4-review.md) | the review of the DFlash2/DMTP, ShadowKV, Qwen4-27B and prefill tracks, plus `--kv-resident` at 500K and 1M |
| [`appendix/`](appendix/README.md) | the four external blueprints, verbatim. **Unverified drafts with known defects. Not plans.** |
| [`evals/2026-12-09/kv-fp8-vs-int8-synthetic`](../../../../evals/2026-12-09/kv-fp8-vs-int8-synthetic/README.md) | the synthetic FP8 against int8 check (CPU, random tensors) |

## Ranked roadmap

| # | Item | Status | Gate to start engine work |
|---|---|---|---|
| 1 | Long-context quality gate: depth KLD at 32K, 128K and 262K past the QSA threshold, loop and repetition metrics, route record/replay, retrieval at depth | harness in [PR 62](https://github.com/T-Crypt/halocline/pull/62), not merged and not run on the card; limits provisional until calibrated. Gate definitions: `docs/longctx-gates.md`, harness: `tools/longctx/` (both land with PR 62) | none: measurement only, touches no fused kernel |
| 2 | Rotated int8 K (and V) at the same 1,056 B cell | pilot defined, not run | rotated int8 halves attention-output error in at least 8 of 10 QSA layers on real dumps |
| 3 | DFlash2 block drafter on A3B (port of the dense path's drafter, stock RadixArk weights) | pilot defined, not run | predicted tok/s beats today's MTP by at least 15% on 2 of 3 fixtures |
| 4 | A3B MoE prefill on a grouped, token-sorted expert GEMM | scoped, not profiled | a profile at 16K shows routed experts dominate prefill time |
| 5 | `--kv-resident` on A3B at 262K, 500K and 1M | pilot defined, not run; needs no code | logprobs bit-identical to fully resident (`kv_probe.py`), with the hit rate read from the serve log |
| 6 | Qwen4-27B port on the qwen4exp spine | waiting on weights | the published config; [`docs/qwen4-27b.md`](../../../qwen4-27b.md) holds the predicted shape |

Item 1 comes first because the current gate cannot see items 2 to 5. The 512-token gate never runs QSA's top-k
selection: below `indexer_top_k + compress_ratio - 1` = 2,051 cached tokens the result is exactly dense
([llama.cpp #27742](https://github.com/ggml-org/llama.cpp/pull/27742); `qsa_selection_width` in
`src/models/qwen4exp/decode/layer.cpp`). It also cannot see loops. Every later change has to pass item 1.

## Pilots and go/no-go thresholds

Each pilot runs before any kernel work on its item. This session chose the thresholds; no paper sets them.

**Routing flips (quality floor).** Run llama.cpp `fb8774a79` on the UD-Q8_K_XL GGUF twice over chunks 1 to 4: once at
the base's batch shape, once at `-ub 1`. Dump each layer's top-8 expert ids and per-position logits. Split per-position
KLD into positions where any layer's top-8 set differs and positions where none does, stratified by base entropy.
- Go (router hypothesis holds): flipped positions carry 70% or more of the KLD. Next: verify-width invariance, route
  replay, router-input noise sweep.
- No-go: flips are rare or carry little KLD. Next: #43's per-layer fp64 reference, then finer int8 K scales.
- Cost: no Halocline code, about an hour of card time (*estimate*). Detail in [`quality-floor.md`](quality-floor.md).

**Rotated int8 KV.** Dump post-RoPE Q, K and V in FP32 for the 10 QSA layers from llama.cpp on one 32K-token document, at
depths 2K, 8K, 16K and 32K. Score offline on the real 2,051 selected cells per query, six arms: int8 b64 raw (today),
int8 b64 + H256, int8 b32 + split H64 + centering, fp8 b32 raw, fp8 b32 + split H64 + centering (the blueprint), fp16
(reference).
- Rotated int8 goes to an engine arm only if it beats today's int8 by 2x or more on attention-output error in at least
  8 of 10 layers.
- The blueprint's FP8 proceeds only if it beats today's int8 in at least 8 of 10 layers. The synthetic check predicts it
  loses.
- Cost: an afternoon, no kernel work. Detail in [`kv-format.md`](kv-format.md).

**DFlash2 on A3B.** Profile A3B decode across verify widths T = 1 to 16 on UD-IQ4_XS and UD-Q8_K_XL. Record t_verify(T),
today's MTP accepted length and t_draft on the conv, struct and prose fixtures. Price DFlash2 with RadixArk's published
acceptance (4.35 at temperature 1.0, 4.66 greedy, measured at 40,960 tokens only) and about 1 ms per draft
(*estimate*: one BF16 read of 0.79 GB).
- Go: predicted tok/s = AL / (t_draft + t_verify(8)) beats measured MTP by at least 15% on 2 of 3 fixtures.
- Detail in [`post-day4-review.md`](post-day4-review.md).

**`--kv-resident` at depth.** Run `evals/2026-12-04/qwen4-a3b-kv/kv_run.sh` with int8 KV on UD-IQ4_XS. Compare
`--kv-resident` at 20,480, 65,536 and 131,072 cells against fully resident, at 262K, 500K and 1M. Restart the server per
arm, since the serve log prints cumulative hit rate and MiB read from RAM.
- Pass: logprobs bit-identical to the resident arm (`kv_probe.py`). Then the hit rate decides whether a packed host
  record is worth building.
- Caveat: nobody has run streaming on A3B, and turning it on disables elastic KV.

## Rejected, and why

| Idea | Source | Reason |
|---|---|---|
| FP8 E4M3 KV after a Hadamard rotation (K8V8, block 32) | Appendix A | Rotation makes blocks near-Gaussian, where int8's uniform grid beats E4M3's 3-bit mantissa. Synthetic K relMSE: 5.77e-04 for the blueprint against 3.53e-05 for today's int8 (Gaussian); 4.64e-04 against 1.80e-05 for rotated int8 (outlier-heavy). *Synthetic*; real dumps pending (`evals/2026-12-09/kv-fp8-vs-int8-synthetic`) |
| Zero-shot DMTP (stock DFlash2 plus stock MTP) | Appendix B, C | The DMTP paper ([arXiv 2611.37561](https://arxiv.org/abs/2611.37561)) fine-tunes the drafter layers, selector and a zero-initialized residual adapter with target and MTP frozen. It reports no zero-shot result, and no Qwen4 DMTP weights exist. DMTP is a training project gated on the stock DFlash2 port |
| Gamma fold into the pre-MoE RMSNorm to stabilize routing | Appendix A | That norm feeds the router, every routed expert and the shared expert, so scaling gamma changes every expert's input. The calibration loss sees only router KL. VSRAQ ([arXiv 2606.05688](https://arxiv.org/abs/2606.05688)) says nothing about a gamma fold, a ±2.5% clamp or margin weighting. Calibrating and scoring on wikitext-2 leaks |
| Attention and verify kernels that sync once per key or run on one CTA | Appendix A, C | Each key costs two `__syncthreads`, a dependent load and a shuffle reduce. The FP8 decode kernel launches 32 CTAs on a 128-SM card: about 1 ms per token across 10 layers (*estimate*), against a claimed 22 µs. The DFlash2 sliding-window kernel runs 14 CTAs over up to 2,048 keys: 5 to 10 ms for 5 layers (*estimate*), more than the claimed 4.75 ms cycle. `main` already dropped this design: W14's window kernel was "bitwise, slower: it was latency-bound" (`docs/roadmap.md`) |
| A KVLinC-style `q·μ` bias in the attention logits | Appendix A | `q·μ` is constant across keys for one query, and softmax ignores a constant shift. Centering K still helps quantization; drop the bias |
| A separate ShadowKV seam | Appendix B, C | `--kv-resident` already tiers QSA KV by selection (see below) |
| A GSQ-RCO tier for Qwen4-27B that beats UD-Q8_K_XL | Appendix B | The GSQ-RCO GGUFs ship at 2.75 to 3.5 bpw and report no KLD. The "~6.6 bpw Q8_0 + Q6_K + Q5_K" tier does not exist |

The appendix code has never compiled. `struct alignas(64) QSA CellFP8H` has a stray space, and `alignas(64)` on a 1,088 B
struct pads `sizeof` to 1,152, so its `static_assert` fails after the fix.

## Corrected facts

**RTX 4090 tensor throughput** ([Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)):

| Path | Dense | Sparse |
|---|---|---|
| FP8 with FP32 accumulate (`mma ... .f32.e4m3.e4m3.f32`) | 330.3 TFLOPS | 660.6 |
| FP8 with FP16 accumulate | 660.6 TFLOPS | 1,321.2 |
| INT8 | 660.6 TOPS | 1,321.2 |

The blueprints quote 660 TFLOPS FP8 for an FP32-accumulate MMA and 1,321 TOPS INT8 without sparsity. Both are 2x high.
Decode does not reach either roof; it is bandwidth- and latency-bound (1,008 GB/s, 72 MiB L2).

**What `--kv-resident` already does** (`include/halo/models/qwen4exp/kernels/kv_stream.hpp`,
`src/models/qwen4exp/kernels/kv_stream.cu`):
- Pinned host memory holds the authoritative K and V, written through on append.
- A VRAM pool holds 4-cell pages: one indexer block, every KV head, K and V, 4,224 B in int8.
- `kv_stream_resolve` runs between selection and attention inside the captured graph. It stamps resident blocks with an
  epoch, picks victims with a parallel CLOCK sweep that skips pinned slots, and sets an overflow flag when a call cannot
  fit.
- Page and slot tables are `int32` with 64-bit byte offsets. Buffers size from `--max-context`, with no 262K cap.
- The minimum resident size is 20,480 cells (`docs/configuration/index.md`).
- An external 500K-1M plan (Appendix D) listed overflow bugs and a missing write-through path. Neither exists in
  `main`, and its VRAM table had no derivation. The one optional piece of work left is a page-packed 4,224 B host
  record, worth building only if the pilot shows RAM reads matter.

**Expert residency at 262K.** UD-Q8_K_XL keeps 56% of its expert slots on the card at 262,144 tokens
(`docs/models/qwen4-a3b.md`); only UD-IQ4_XS keeps all of them. The profile has 10,000 slots, not 10,240. int8 KV at
500K keeps 86% of IQ4_XS experts on the card at 119.0 tok/s (`evals/2026-12-04/qwen4-a3b-kv`).

**The 0.0175 floor.** `evals/2026-12-07/a3b-q8kxl-same-weights` measured it and names the router as the *suspected*
cause: "No run has tested that yet." The blueprints state it as known. It is open until the routing-flip pilot runs.

**The 0.097 "int8 drift at 250K".** That figure is mean KL from the fp16 cache over the common top-20, 12 probes on one
document (`evals/2026-12-04/qwen4-a3b-kv`). It is not KLD to BF16, and 12 probes cannot rank formats.

**Citations:**

| Cited for | What the source says |
|---|---|
| KVLinC ([arXiv 2510.05373](https://arxiv.org/abs/2510.05373)) as rotated, mean-centered keys | It does not rotate keys: rotation "redistributes each outlier dimension, thereby increasing the scaling factor". Keys are quantized channel-wise raw, values Hadamard-rotated token-wise, at 2 bits, group 128. Its linear correction is a trained adapter |
| Detent ([arXiv 2611.10611](https://arxiv.org/abs/2611.10611)) for verify-width invariance and route flips | Batch-invariant serving across batch-mates in vLLM and SGLang, at 1.04x to 1.17x stock, on Qwen3-30B-A3B |
| VSRAQ ([arXiv 2606.05688](https://arxiv.org/abs/2606.05688)) for a router gamma fold | Value-and-structure routing alignment for MoE quantization; no gamma fold, clamp or margin weighting |
| ShadowKV ([arXiv 2410.21465](https://arxiv.org/abs/2410.21465)) for >93% selection overlap between tokens | Low-rank key cache with offloaded values; reports no consecutive-token overlap figure |
| The DMTP paper for 89-93% MTP acceptance and τ 5.2-6.1 | On Qwen3.6-35B-A3B, first-token acceptance rises from 71.00% to 81.81% on code and 59.33% to 71.79% on SWE; accepted length +10.68% to +28.25% over DFlash. From RadixArk's 4.35-4.66 that gives τ of about 4.8 to 6.0 (*estimate*) |
| RadixArk DFlash2 ([model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) for 5.2-6.1 accepted tokens | 4.354 at temperature 1.0 and 4.664 greedy, over six sets, at 40,960 tokens of context only |
| transformers PR #51678 as the published Qwen4-27B shape | Code defaults (40 layers, hidden 2048, dense FFN 12,288), far below 27B parameters. The shape is unpublished |

**Throughput claims.** The blueprints project 400 to 480 tok/s for A3B decode with DMTP. Measured A3B decode is 177.8
tok/s served on a 24-token reply (`evals/2026-12-03/qwen4-a3b-first-light`). A T = 8 MoE verify window touches about 57
of 256 experts per layer if routing were independent, about 7.7 GB per round at Q8 (*estimate*), against the 3.35 GiB in
the blueprint's table.

## Kept from the blueprints

- **The route record/replay harness** (`.hroute` format, a record/replay router, `route_kld_gate.py`) in Appendix A,
  Part 1. It is the one piece that tests the cause of the 0.0175 floor. It needs fixes and wiring into the
  router at `src/models/qwen4exp/decode/layer.cpp` (`project_bf16`), and none of it has compiled. Item 1 owns it.
- **The DFlash2 constants and weight inventory** in Appendix C. Every config field matches RadixArk's `config.json`, and
  the inventory reproduces the parameter count within 0.03%. Read the safetensors header before trusting tensor names:
  the file holds 81 tensors and the inventory lists about 91.
- **The batch-invariant reduction pattern** (fixed per-lane order, fixed shuffle tree). `main` may already do part of it.
