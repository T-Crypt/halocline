# Review: the post-Day-4 tracks and `--kv-resident` at 1M

Review of Appendices [B](appendix/post-day4-dmtp-shadowkv-27b-prefill.md),
[C](appendix/track1-dmtp-dflash2-detail.md) and [D](appendix/kv-resident-500k-1m-plan.md), 2026-12-09. Checked
against `main` at `ada2bcb`, the model cards and the cited papers. Numbers use the int8 1,056 B cell the engine ships,
since the FP8 cell is rejected ([`kv-format.md`](kv-format.md)).

## Verdict

Two of the four tracks already live in `main`. `--kv-resident` already tiers QSA KV by selection (Track 2). The prompt
GDN already runs chunkwise on tensor cores (half of Track 4). The dense path already has a DFlash2 block drafter (Track
1's hard part).

Appendix B starts from "verification sits at the bandwidth ceiling at ~3.8 ms for T = 8", a Day 1-4 outcome nobody has
measured. It also ignores that an MoE verify window reads the union of every token's experts, so a deeper draft costs
more target bandwidth.

Ranked by value per engineering day:
1. **DFlash2 block drafter on A3B**, a port with stock weights, not DMTP.
2. **A3B grouped-MoE prefill.** The fused prompt-expert kernels stay gated off for A3B, which takes the generic MMQ path.
3. **Validate `--kv-resident` on A3B at 500K and 1M.** Measurement, no new code.
4. **Qwen4-27B and GSQ-RCO.** Blocked on weights.

## Artifact check

| Claim | Exists | What it says |
|---|---|---|
| RadixArk/Qwen4-35B-A3B-Dflash2 | yes | 395,158,784 params, 5 layers, hidden 2048, 16/2 heads, block 8, reads target layers 19, 23, 27, 31, 35. AL 4.354 at T = 1.0, 4.664 greedy, six sets, 40,960 tokens of context only; the card says that does not establish long-context acceptance. BF16, about 0.79 GB |
| DMTP, arXiv 2611.37561 | yes | MTP drafts the first token, DFlash the rest, joined by a residual adapter. +17.10% to +23.75% serving throughput over DFlash. Tested on Qwen3.6-27B, Qwen3.6-35B-A3B and Qwen3.8-Next-120B, not Qwen4. No Qwen4 DMTP weights found |
| transformers PR #51678 | merged 2026-12-03 | Code defaults (40 layers, hidden 2048, dense SwiGLU 12,288), not a released config. 40 × 2048 is far below 27B |
| ISTA-DASLab GSQ-RCO GGUF | yes | 2.75 to 3.5 bpw (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S). No KLD reported; 95-100% task recovery |
| GSQ, arXiv 2604.18556 | yes | Gumbel-softmax scalar quantization. Fine as cited |
| ShadowKV, arXiv 2410.21465 | yes | Low-rank key cache, offloaded values. No consecutive-token overlap figure; the ">93% Jaccard" has no source |

## Track 1: DFlash2 now, DMTP later

- **In the engine:** the dense path loads a DFlash 2 block drafter (`dflash.*` tensors, `docs/model-file.md`). A3B runs
  MTP only. The port is the work.
- **DMTP needs training.** The paper fine-tunes drafter layers, selector and a zero-initialized residual adapter with
  target and MTP frozen. Feeding a concrete T1 into RadixArk's checkpoint stays off-distribution until that training
  runs.
- **The cost model prices only the drafter.** The target window costs more: 8 tokens × top-8 can touch up to 64 of 256
  experts a layer, about 57 with independent routing, about 7.7 GB a round at Q8 (1.07 GB at T = 1), *estimate*. On
  UD-Q8_K_XL a wide window also pulls more experts over PCIe. Speedup = AL / (t_draft + t_verify(T)), and the profiler
  can produce t_verify(8).
- **Draft KV stays small.** The config's 2,048 sliding window caps it at 10.08 MiB at any context.
- **"0 KLD" holds for greedy only.** The Appendix C verify kernel computes softmax(logits / T) over the full vocabulary
  and ignores top_p 0.95 and top_k 20. The MTP q (`mtp_full_probs`) needs the same truncation.
- **Rejection sampling is exact only on the walk path.** Viterbi stays at temperature 0. The CDF fallback on FP32
  shortfall skews the sampled distribution a little away from the stored q.
- **Latency.** `dflash2_sliding_gqa8_attn_kernel` runs 2 × 7 = 14 CTAs, two `__syncthreads` and a dependent load a key,
  up to 2,048 keys: 5 to 10 ms for 5 layers (*estimate*), above the claimed 4.75 ms cycle.
  `dmtp_exact_verify_and_commit_kernel` puts 8 × 248,320 logits on one CTA: 0.1 to 0.3 ms a round (*estimate*).
- **Overrun.** `step_burst(4)` queues replays the host cannot stop. Past EOS, a stop string, `max_tokens` or a tool-call
  boundary, queued cycles still advance `cur_pos`, GDN state, KV and PLE history. It needs a device-side stop flag or a
  rollback.
- **Hidden-state source.** DFlash2 reads layers 19/23/27/31/35. A3B's residual is a 4-stream hyper-connection; the port
  must match SGLang's reduction or acceptance collapses without an error.
- **400-480 tok/s has no basis.** Measured A3B decode: 177.8 tok/s on a served reply
  (`evals/2026-12-03/qwen4-a3b-first-light`).

**Pilot.** Profile t_verify(T) for T = 1 to 16 on IQ4_XS and Q8_K_XL, and today's MTP accepted length and t_draft on
conv, struct and prose. Port only if AL / (t_draft + t_verify(8)) beats measured MTP by 15% on 2 of 3 fixtures. If go,
wire RadixArk's weights through the dense `BlockDrafter`, check the hidden-state source against SGLang on 64 prompts,
then A/B against MTP at 8K, 32K and 128K with acceptance reported by depth.

## Track 2: ShadowKV is `--kv-resident`

- `kv_stream.hpp` keeps authoritative K/V in pinned host memory and a VRAM pool of 4-cell pages (4,224 B in int8), and
  resolves misses with a CLOCK sweep inside the captured graphs. That is Appendix B's design. Docs cover Flash-Next and
  Qwen3.8-27B; A3B shares the qwen4exp code but nobody has measured it.
- 500K does not force K8V4. int8 runs at 500K with 86% of experts on the card at 119.0 tok/s
  (`evals/2026-12-04/qwen4-a3b-kv`).
- Recomputed at int8 1,056 B: a 1M-token host mirror over 10 layers is 10.31 GiB; a 160K VRAM pool 1.57 GiB; pooled keys
  at 500K / 1M 0.60 / 1.25 GiB.
- **Misses cannot hide behind the GDN layers.** A QSA layer's selection needs that layer's own input, so its miss list
  exists only after its indexer runs. `kv_stream_resolve` sits on the critical path between selection and attention.
  It adds tens of µs to a ~5 ms token (*estimate*), on the critical path.
- 1M on IQ4_XS adds up on paper: about 15 GiB of experts, 1.57 GiB KV pool, 1.25 GiB pooled keys, 10.3 GiB pinned on the
  host.

### Appendix D: `--kv-resident` at 500K-1M

Appendix D predicted overflow and coherence failures past 262K. `main` has none of them: `int32` ids with 64-bit byte
offsets, per-layer host pools, write-through on append, parallel CLOCK with epoch pinning and an overflow flag, and
indexer, top-k and RoPE buffers sized from `--max-context` (native 1,048,576). Its Patches 1 and 2 already ship, and its
VRAM table had no derivation. Optional: a page-packed 4,224 B host record and HugePages, only if the pilot shows RAM
reads matter. The pilot is in the [README](README.md#pilots-and-gono-go-thresholds).

## Track 3: Qwen4-27B, wait

- `docs/qwen4-27b.md` (2026-12-06) already plans 27B on the qwen4exp spine with a dense SwiGLU, predicting 64 layers,
  hidden 5120 and 16 QSA layers.
- Appendix B says the dense path assumes 64 standard attention layers. Qwen3.8-27B runs three GDN to one gated attention
  (`docs/models/qwen38-27b.md`).
- GSQ-RCO is a 2.75-3.5 bpw family. It gives no Q8-class tier, and "frees 2.4 GiB" has no derivation.

## Track 4: prefill, half done

- **GDN:** `src/kernels/cuda/gdn_prompt.cu` already runs chunks of 16 with the within-chunk solve (I + L)⁻¹ diag(β) on
  BF16/TF32 MMA, FP32 state across chunks. C = 64 is tuning.
- **MoE on A3B is the gap.** `docs/qwen4-a3b.md` (update of 2026-12-03) says the fused prompt-expert kernels (`moe_fused*.cu`, `gemm.cu`) stay
  gated off for A3B. A token-sorted grouped GEMM pays there. Profile first to confirm experts dominate at 16K.
- Halocline prefill: 10,722 (16K) and 11,389 (64K) tok/s on UD-Q6_K_XL, build `5ac1e003`
  (`evals/2026-12-04/a3b-midada-q6kxl`). The 2026-12-09 review labeled these UD-Q8_K_XL; the eval says Q6. Basalt's 20,512-24,853 at 16K on an RTX 5090 is
  unverified, and part of any gap is the card.

## Open questions

- Does t_verify(T) on A3B grow with T? If flat, DFlash2's case gets much stronger.
- Which A3B tier is the target, IQ4_XS (all experts resident) or Q8_K_XL (56%)?
- Does `--kv-resident` accept the A3B pack today, or does the adapter refuse it?
