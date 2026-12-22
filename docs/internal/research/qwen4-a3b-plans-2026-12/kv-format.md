# Red-team: the Split-Hadamard FP8 QSA blueprint

Review of [Appendix A](appendix/split-hadamard-fp8-qsa-sm89.md), 2026-12-09. Checked against `main` at `ada2bcb`, the
Ada whitepaper and the three cited arXiv pages.

## Verdict

Do not build Part 2 as written. The core claim, that Hadamard plus FP8 E4M3 at block 32 beats int8 at block 64, runs
backwards. Rotation makes blocks near-Gaussian, and a uniform int8 grid beats E4M3's 3-bit mantissa on Gaussian data. If
the KV format is worth touching, test rotated int8 at the same 1,056 B cell, reusing the H256 rotation the q4_0 path
already ships (`include/halo/kernels/kv_q4_layout.hpp`).

The payoff ceiling is small at gate depth. On the 512-token gate int8 KV costs +0.001073 ± 0.000427 KLD over fp16
(z 2.51, `evals/2026-12-07/a3b-q8kxl-same-weights`), inside a 0.0212 score of which about 0.0175 is the arithmetic
floor.

Correction, 2026-12-22: the ± 0.000427 above is a row-iid standard error. Recomputed per 512-token window from the
committed rows, the int8-over-fp16 difference is +0.001073, SE 0.000508, z 2.11, 95% [+0.00008, +0.00207].

KV format matters at depth, and the one depth number on hand (0.097 mean KL at 250K) comes from 12 probes on one
document (`evals/2026-12-04/qwen4-a3b-kv`).

## Wrong, and blocks the plan

1. **FP8 after Hadamard loses to int8.** Relative MSE of K, *synthetic*
   (`evals/2026-12-09/kv-fp8-vs-int8-synthetic`):

   | Scheme | Gaussian K | outlier-heavy K |
   |---|---|---|
   | int8 b64 raw (today) | 3.53e-05 | 2.73e-04 |
   | int8 b64 + H256 | 3.52e-05 | 1.80e-05 |
   | int8 b32 + split H64 + centering | 2.87e-05 | 7.83e-06 |
   | fp8 b32 raw | 5.74e-04 | 7.93e-05 |
   | **fp8 b32 + split H64 + centering (blueprint)** | **5.77e-04** | **4.64e-04** |

   Attention-softmax KL on the outlier set: blueprint 1.08e-02, rotated int8 1.43e-04, today's int8 2.68e-03. V: the
   blueprint's 5.86e-04 against 8.74e-05 for raw int8. The direction follows from the formats; the magnitudes need real
   K and V.
2. **The roofline numbers run 2x high.** The blueprint's own MMA (`.f32.e4m3.e4m3.f32`) is the 330 TFLOPS dense row, not
   660. INT8 is 660.6 dense, 1,321.2 sparse. 1,008 GB/s and 72 MiB L2 are right. None of this governs decode.
3. **KVLinC is misattributed.** [arXiv 2510.05373](https://arxiv.org/abs/2510.05373) does not rotate keys, quantizes them
   channel-wise raw, rotates values token-wise, and uses a trained adapter for its correction. The blueprint inverts the
   paper on keys.
4. **The decode kernel is latency-bound.** Each key costs two `__syncthreads`, one dependent global load, a 5-step
   shuffle reduce and two `expf`. The grid is 16 splits × 2 heads = 32 CTAs on a 128-SM card, about 128 serialized
   iterations a CTA. Over 100 µs a layer, over 1 ms a token across 10 layers (*estimate*), against the claimed 22 µs.
   The 22.3 MiB / 22 µs figure is the bytes floor. `qsa_decode_attn` already shares each KV chunk across the G query
   heads (templated at G 8).
5. **`struct alignas(64) QSA CellFP8H` does not compile** (stray space). Fixed, `alignas(64)` pads 1,088 B to 1,152, so
   the `static_assert` fails. The real cost is +9% a cell, not +3%.
6. **The cell layout fights the engine.** Pools are SoA, `[page][kv_head][page_size][head_dim]`, with separate scales
   (`qsa.hpp`, `kv_q8.hpp`). An AoS cell touches `kv_stream`, paging, host streaming, snapshots, the prompt kernel and the
   draft KV.
7. **The `q·μ` bias is a no-op.** It is constant across keys for one query; softmax drops it.

## Wrong, elsewhere

8. **The "exact" INT8 verify head is not exact.** `s8.s8.s32` quantizes activations to int8. It may match llama.cpp's
   q8_1 MMQ on the same GGUF, but the logits are not exact. The timing (about 0.5 ms for a 515 MiB Q8_0 head at T = 8)
   holds.
9. **FP8 dense projections lose to BF16 activations.** Gaussian relMSE: BF16 2.8e-06, FP8 b32 5.7e-04 (*synthetic*).
   Casting BF16 weights to FP8 moves the model away from the GGUF and breaks the quality-first rule.
10. **The VSRAQ gamma fold is not router-only.** The pre-MoE norm feeds the router and every expert. The paper
    ([2606.05688](https://arxiv.org/abs/2606.05688)) never mentions a gamma fold.
11. **The memory budget is wrong for Q8_K_XL.** 56% of expert slots stay on the card at 262K, from 10,000 slots, not
    10,240. Indexer keys are 128 wide (`idx_dim` 128), so pooled keys at 262K take 0.3125 GiB, not 0.671.
12. **Detent covers batch-mates** ([2611.10611](https://arxiv.org/abs/2611.10611)), not verify-window width or MoE
    route flips.
13. **The blueprint states the 0.0175 floor as route flips.** The eval calls that a suspicion.
14. **The 0.097 figure** is KL from the fp16 cache over 12 probes, not KLD to BF16.

## Holds

- Topology: 40 layers (30 GDN + 10 QSA), 16 Q / 2 KV heads, head_dim 256, NEOX partial RoPE on the first 64 dims,
  selection width 2,048 + 3 = 2,051, fp32 pooled indexer keys, int8 cell 1,056 B with an fp16 scale per 64 values.
- QSA block selection reads the fp32 indexer keys, not the KV cache, so a KV format change leaves selection alone. That
  isolates KV error.
- The `cvt.rn.satfinite.e4m3x2.f32` operand order, the FWHT-64 warp butterfly and the half-warp absmax are correct.
- Part 1's record/replay harness and route-flip analyzer are the useful part. They test the open question in item 13.

## Pilot: FP8 against int8 on real tensors

1. **Dump.** llama.cpp eval callback on the UD-Q8_K_XL GGUF, one 32K-token document. Capture post-RoPE Q, K and V for the
   10 QSA layers at 2K, 8K, 16K and 32K in FP32. Check the graph's tensor names first. About 2 GB of dumps.
2. **Score offline** per layer and KV head, with the real Q and the real 2,051 selected cells: K/V relMSE, logit RMS
   error, softmax KL, attention-output relMSE. Six arms: int8 b64 raw, int8 b64 + H256, int8 b32 + split H64 + centering,
   fp8 b32 raw, fp8 b32 + split H64 + centering, fp16 reference.
3. **Decide.** FP8 proceeds only if it beats today's int8 on output error in 8 of 10 layers. Rotated int8 proceeds to an
   engine arm only if it beats today's int8 by 2x or more in 8 of 10 layers.
4. **Then, if rotated int8 wins:** one engine arm at 1,056 B, scored on depth KL against the fp16 cache with at least 3
   documents × 64 probes at 32K, 128K and 250K, paired per position. It must also pass the long-context gate.

The synthetic script is the skeleton: swap its generators for the dumps.

## Open questions

- Does the KLD gate run through the verify window or teacher-forced prefill? If prefill only, T-invariance work does not
  move the gate number.
- Is the depth target 262K on IQ4_XS (all experts resident) or Q8_K_XL (56%)? That decides whether KV bytes matter.
- Are the 192 unrotated dims of real QSA K outlier-heavy? The dump answers this.
