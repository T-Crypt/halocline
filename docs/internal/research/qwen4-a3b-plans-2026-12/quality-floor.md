# Where the remaining KLD on UD-Q8_K_XL lives

Research plan, 2026-12-08, revised the same day. No GPU run backs it. Numbers name their eval or source; the expected
effects in the matrix are guesses until someone runs them.

## Summary

On UD-Q8_K_XL, Halocline scores 0.02164 against BF16 and llama.cpp scores 0.02120 on the same GGUF
(`evals/2026-12-07/a3b-q8kxl-same-weights`). Most of that distance comes from neither weight rounding nor a Halocline
kernel. Any change to llama.cpp's own arithmetic on the same Q8 weights costs about 0.0175 mean KLD and flips about 5.5%
of top-1 tokens (same eval: batch shape, CPU experts, `-ub 1`).

The working explanation: two hard selections in the model amplify small arithmetic error into jumps. MoE top-8 routing
is one. QSA top-512-block selection is the other. Quality work should attack those discontinuities, and the gate's view
of them, before it attacks smooth rounding error.

Of the Q8 row's 0.0216, about 0.004 sits above the floor. That 0.004 is the whole budget the engine has left on this gate.

## Assumptions

- Target UD-Q8_K_XL first, UD-IQ4_XS second. UD-IQ4_XS (0.06587, `evals/2026-12-04/a3b-gdn-a3b-and-kld`) has far more removable error.
- A quality claim has to hold to 262,144 tokens.
- CONTRIBUTING's rule stands: a lossy change lands behind a flag.
- A3B only. One RTX 4090, 64 GB DDR5, NVMe.

## Claim ledger

Each row is a falsifiable hypothesis that a run can kill.

| # | Hypothesis | Refuted by | Main confound |
|---|---|---|---|
| H1 | Most of the ~0.0175 floor comes from positions where at least one layer's top-8 expert set differs between two runs | Flipped positions carry no more KLD than unflipped ones, or flips touch under ~1% of positions | High-entropy positions both flip more and score higher KLD. Stratify by base entropy and top-1 margin |
| H2 | The floor grows about linearly with a pre-router perturbation, not quadratically as a smooth path would | Router-input noise at 2σ raises KLD about 4x instead of about 2x | Noise large enough to move the smooth path too. Keep σ at the measured arithmetic error |
| H3 | The 512-token gate cannot see QSA selection error | Any row differs at 512 tokens with selection forced off | None expected: below 2,051 cached tokens QSA is exactly dense ([llama.cpp #27742](https://github.com/ggml-org/llama.cpp/pull/27742)) |
| H4 | int8 KV costs measurable KLD at 512 tokens, mostly from K | A paired int8-vs-fp16 run lands inside zero again. Today: +0.001073 ± 0.000427, z 2.51 (per-window 2026-12-22: SE 0.000508, z 2.11) | Unpaired UD-Q6_K_XL rows went the other way: int8 0.02690 (`evals/2026-12-04/a3b-gdn-a3b-and-kld`), fp16 0.02755 (the site's Qwen4 page; no eval directory found). Only paired runs count |
| H5 | An NVFP4-grid KV (E2M1, E4M3 scale per 16) costs less KLD than q4_0 at the same bytes, because Qwen4 trained for it | Emulated NVFP4 scores no better than q4_0 at 32K and 128K | Only vLLM makes the training claim ([recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)); Alibaba's card is silent. Block size alone could explain a win |
| H6 | A Q8_0 engram table lowers UD-IQ4_XS KLD by about 6% relative | No paired change, or under 2% | Unsloth's -6% is on UD-Q4_K_XL over 11 sets, not wikitext-2 ([guide](https://unsloth.ai/docs/models/qwen4)) |
| H7 | Served output depends on verify width (T = 1, 3, 8 give different rows) | `ppl_gate.py --diff` shows identical rows across T | Placement. Pin it with `--adapt-swaps 0` and a fixed `--expert-cache` |
| H8 | The 8-bit read of UD-Q8_K_XL's two BF16 `down_inject` matrices adds measurable per-layer error | #43's per-layer reference shows no change at those layers | The BF16 gate cannot see it; only an fp64 reference can |

## Mechanism

The derivation below is ours, from the model's published structure. H1 and H2 test it.

**Router.** At layer l, logits z = W_r x, then softmax, top-8, renormalize. Let g = z_(8) - z_(9), the gap between the
8th and 9th expert's logit. A perturbation Δx gives δ = W_r Δx, and the route flips when δ_9 - δ_8 > g.
- If g has density ρ(0) > 0 near zero, the flip probability per layer is about ρ(0) · E|δ_9 - δ_8|: linear in the
  perturbation size ε.
- A flip swaps one expert's contribution, Δy ≈ w (E_9(x) - E_8(x)) with w of order 1/8. That is O(1) in ε.
- Per-position KLD then splits into a smooth part, about ½ Δℓᵀ F Δℓ (quadratic in ε), and a jump part, about
  P(flip) · E[KLD | flip] (linear in ε). At small ε the linear term wins. That would explain why three unrelated
  arithmetic changes all land near 0.0175.
- One flip at layer l perturbs every router above it through the 4-stream gated residual, so flips cluster in depth.
- Gaps are tiny: NInfer's synthetic A3B saw an 8th-to-9th gap of 1.3e-4 at layer 0, median 3.7e-3
  ([ninfer-all](https://github.com/iamwavecut/ninfer-all/blob/master/docs/qwen4-35b-a3b.md)). vLLM saw 97.8% of
  tokens diverge between non-batch-invariant runs ([vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)).
- The engine cannot remove near-ties; they belong to the model. It can shrink ε upstream of each router, and it can make
  ε identical between the gate's path and the served path (H7). Halocline already computes router logits from a BF16
  weight on fp32 activations (`project_bf16` in `src/models/qwen4exp/decode/layer.cpp`).

**QSA selection.** Each query scores 4-token blocks against fp32 mean-pooled indexer keys (`st.idx_pooled`) and keeps
the top 512. The same jump argument applies to the 512th/513th gap, but only past about 2,051 tokens. llama.cpp measured
3% of positions diverging from dense at 8,192 tokens, with 0.975 mean Jaccard against a 0.991 precision floor (#27742).
Halocline keeps the pooled keys in fp32 where vLLM uses FP8, so KV format does not touch selection.

**int8 KV.** A cell is 1,056 B per QSA layer: 1,024 B of codes and 32 B of fp16 scales, one per 64 values
(`docs/models/qwen4-a3b.md`). One outlier channel sets the step for its whole 64-value block. Qwen4 rotates 64 of the
256 dims, so outlier structure may differ by dim range (*inference*, to check on dumped K).

**Engram (PLE).** The n-gram rows enter at layer 2, upstream of 38 routers. Under H2, IQ4_NL table error gets the same
amplification as any other ε.

## Experiment matrix

Baselines: B0 is the served build `3b6f8c0b` on the UD-Q8_K_XL pack (int8 KV, T = 3, placement pinned). B1 is llama.cpp
`fb8774a79` on the same GGUF. References: the BF16 base (sha256 `ca42cdb0…f641`) and the same-weights base
`qwen4-35b-a3b-ud-q8kxl-llamacpp-fb8774a79-base.kld`.

Metrics: mean, median and p99 KLD and top-1 agreement as paired differences ± SE; per-layer top-8 Jaccard; per-layer
relative L2 against #43's fp64 reference; indexer-selection Jaccard; decode tok/s (ABBA); VRAM split and expert
residency. Report each per slice: top-1 margin under 0.5 nats, top-decile entropy, position 256, digits and code,
context past 2,051, thinking on and off.

| ID | Arm | Tests | Expected if the hypothesis holds | Perf cost |
|---|---|---|---|---|
| P | llama.cpp batch vs `-ub 1`, top-8 ids dumped | H1 | flipped positions carry most of the KLD | none (offline) |
| A1 | B0 at T = 1, 3 and 8 | H7 | rows differ | none |
| A2 | router-input noise at σ, 2σ, 4σ (experiment-only flag) | H2 | KLD about linear in σ | none, never shipped |
| A3 | B1's expert ids replayed into Halocline | H1, causal | KLD to the same-weights base falls well below 0.0194 | none, never shipped |
| A4 | indexer on vs forced dense at 512 tokens | H3 | identical rows | none |
| A5 | depth KLD: int8, k8v4, fp16 at 8K, 32K, 128K | H3, H4 | KLD grows past 2K; int8 above fp16 | none |
| A6 | int8 K at block 32 | H4 | part of +0.00107 recovered | +16 B a cell (1.5%) |
| A7 | fp16 K + int8 V | H4 | most of +0.00107 recovered | +1,024 B a cell a QSA layer; VRAM taken from the expert cache |
| A8 | NVFP4-emulated KV, plus int4 at block 16 as control | H5 | NVFP4 beats q4_0 and int4/16 | dequant ALU inside QSA attention, bounded by 2,051 keys a query |
| A9 | Q8_0 engram on UD-IQ4_XS | H6 | about -6% relative mean KLD | +10.3 GB host RAM |
| A10 | BF16 `hc8_down` on Q8 | H8 | lower per-layer error at the hc layers | negligible |
| A11 | llama.cpp BF16 against its own base in another batch shape | the floor itself | close to 0.0175 if the floor belongs to the model | none |

A2 and A3 need an experiment-only path that never ships.

A11 ran on 2026-12-09 (`evals/2026-12-09/a3b-bf16-same-weights`): BF16 against its own base costs 0.0162 in another
batch shape and 0.0136 with `--no-op-offload`, against 0.0180 and 0.0173 on Q8. The floor belongs to the model. It is
about 0.002 to 0.004 lower without quantization, so the Q8 row's budget above the BF16 floor is 0.005 to 0.008.

## Failure modes

- **The gate and the served path differ** (T = 3 against `--spec 8`). The gate then certifies a path nobody serves.
  Early test: A1.
- **The floor hides regressions.** A lossy kernel can score inside 0.0175. Early test: #43's fp64 reference, plus A3,
  which removes the jump term so smooth error shows.
- **Gains land only on low-margin positions.** Mean KLD moves while task output does not. Report the margin and entropy
  slices and run `tools/sampling_dist`.
- **The depth base is wrong.** llama.cpp's QSA diverges on 3% of positions at 8K against its own dense mode. Build the
  8K base twice (batch and `-ub 1`) and measure its own floor first.
- **KV changes trade quality for residency.** At UD-Q8_K_XL, each KV byte displaces experts. Log residency and hit rate
  in every A6 to A8 run.
- **The bounded verify head under sampling.** The Q8_0 bit-plane head scores an exact top-K list (at most 64) and bounds
  the rest (`q80_vhead.hpp`). A sampler that reaches past that list (top_k 0 or above 64, `logit_bias`) would sample a
  truncated distribution. Unconfirmed; test with `tools/sampling_dist` at top_k 0 against a full-head build.

## Other ranked items from the first pass

These came from the 2026-12-08 first pass and still stand behind the gate work:
1. **Q8_0 engram for UD-IQ4_XS** (A9). The PLE reader already accepts Q8_0 and BF16 (`PleFormat`); the pack needs a
   `convert.py --engram FILE` path. Check each shipped pack's table type before quoting a delta.
2. **`hc8_down` B16 template** (A10), mirroring `hc8_up<true>`, with a parity test like `hc8_up_b16_parity`
   (`evals/2026-12-05/hc-cast` measured 0.68 to 0.81% relative error from the hc8 read).
3. **Non-thinking sampling defaults.** Qwen's card gives temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5
   for thinking off ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)). `tools/convert/arch/qwen4exp.py`
   writes only the thinking set. No KLD effect.
4. **Re-fetch the MTP drafter.** Qwen pushed an MTP update on 2026-12-07 (model card). The pack's drafter predates it.

## Not verified

- vLLM's claim that Qwen4 trained for an NVFP4 KV cache.
- The engram table type inside each shipped `.halo` pack.
- The `ffn_moe_topk` tensor name on llama.cpp `fb8774a79`.
- Whether the bounded verify head can truncate a sampled distribution.
- Every expected effect in the matrix.
