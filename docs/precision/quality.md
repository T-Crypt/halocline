# How quality is measured

Halocline scores a model against a full-precision reference on the same text, through the decode path that generates
tokens. Both paths use this method. Their numbers: [Qwen3.8-Flash-Next](qwen38-flash-next.md),
[Qwen4-35B-A3B](../models/qwen4-a3b.md#quality-against-bf16) and [Qwen3.8-27B](qwen38-27b.md).

## Segmented GDN identity

Solo greedy identity does not exercise segmented verification. Compare concurrent `BGEN` requests against the reference with both expert tiers fixed.
Check each slot's token sequence and accepted prefix lengths. Include partial commits and discarded windows in `dec_gdn_parity`.
Run `dec_commit_parity --bench` for the segmented state comparison. The default commit test does not run it.
The CPU comparison reports absolute error and scales each difference by `1 + abs(reference)` before taking the maximum.

## The gate

`halocline-bench --quality` runs the gate. `tools/ppl_gate.py` runs it offline against a built engine
([commands](#reproduce-the-reference)).

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--quality-t` tokens (default 3). The
  window tokens are the reference text, so the drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--kl-divergence-base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at
  log-probability -16 or below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median, p99 and max) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics is scored on 100.
- **Determinism:** two runs of one build match row for row, with the placement pinned (see
  [greedy identity](#greedy-identity)).
- **Coverage:** the gate scores 512-token chunks, so it cannot see KV rounding that builds up deep in a long context.
  The depth bases (`tools/depth_kld`, KLD of a scored window after a 65K to 261K prefix) measure that;
  [`halocline-d8-depth`](../../evals/2026-11-17/halocline-d8-depth/) is the dense run, the 262K profile's rows are in
  [`halocline-long-context`](../../evals/2026-11-18/halocline-long-context/), and [testing](../testing.md) lists which
  depths are still open.

### Reading a `--diff` (2026-12-22)

`tools/ppl_gate.py --diff A/rows.tsv B/rows.tsv` accepts `.xz` rows files and reports changed top tokens beside the
KLD delta: the count and share of rows whose top token differs, its 95% interval from the same per-window block
bootstrap as dKLD, the split against the base (right to wrong, wrong to right, wrong to another wrong, total) with a
direction sign-flip p over per-window net counts, and the median, p99 and max of |dNLL|. A symmetric split (right to
wrong about equal to wrong to right) over a large share is a rounding difference; an unequal split is a quality
change. On `evals/2026-12-22/expert-split-kld` (qfn-6400 against qfn-3400, 25,500 rows), mean dKLD is -0.00006 (95%
[-0.00091, +0.00079]) while the top token changes on 915 rows (3.59%, 95% [3.30%, 3.90%]): 372 right to wrong, 393
wrong to right, 150 wrong to another wrong, direction p=0.417, and |dNLL| median 0.013282, p99 0.719196, max 3.565943.

## The BF16 reference

Every score is against the original model in BF16:

| Model | Base | Base PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | Unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp `436f6f89e`), 100 chunks of 512, `-b 8192 -ub 8192` | 3.2749 (3.2733 on the scored rows) |
| Qwen3.8-27B | Unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp `5676dfbe0`), wikitext-2, 100 chunks of 512, `-b 8192 -ub 8192` | 6.7437 (6.7411 on the scored rows) |
| Qwen4-35B-A3B | Unsloth's BF16 GGUF through `llama-perplexity --kl-divergence-base`, wikitext-2, 100 chunks of 512 ([`a3b-gdn-a3b-and-kld`](../../evals/2026-12-04/a3b-gdn-a3b-and-kld/)) | 7.5364 (7.5257 on the scored rows) |

Mistral 5 Nano has no full BF16 base; its reference is the BF16-trunk and MXFP4-expert self-reference described in
[Mistral 5 precision](mistral5.md). The 0.6.0 100-chunk gate against that self-reference scored 0.00119 mean KLD /
98.57% top-1 with BF16 KV and 0.00150 / 98.37% with FP8 KV ([Mistral 5 precision](mistral5.md)).

Each model has its own base because KLD is only comparable for the same model and tokenizer. The bases are published
as the [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) dataset on Hugging Face (named
for the code Halocline was forked from), with checksums: pass one to `halocline-bench --quality --kld-base FILE` to score a build or a self-converted pack. The
dense base's hash is on [the 27B precision page](qwen38-27b.md).

A quantized base is not a reference: a Q8_0 GGUF adds its own rounding, which is why the bases here are BF16.

**Packs with a card (2026-12-10).** A custom pack's quality is scored twice against the parent's base, as the
[preservation card](../preservation-card.md#measuring-quality) records it: by `llama-perplexity` at the base writer's
build and batch shape, so the scorer adds no arithmetic change of its own, and by this gate, whose per-position rows are
paired with the Unsloth control's. On Qwen4-35B-A3B the unpaired score cannot rank two near-lossless packs: the BF16
weights alone move 0.0136 to 0.0162 when only the arithmetic changes
([`a3b-bf16-same-weights`](../../evals/2026-12-09/a3b-bf16-same-weights/)).

Numerics changes: report PPL, mean KLD and top-1 next to the previous build. Bitwise-neutral changes: show greedy
identity.

## The A3B floor, and what it is made of (2026-12-11)

On Qwen4-35B-A3B, a Q8 pack sits 0.021 to 0.023 mean KLD from the BF16 base. Three measured parts reach that level on
their own. They do not subtract: KLD between two runs is not an additive distance.

| Change, UD-Q8_K_XL or its BF16 source | KLD vs the BF16 base | Interval |
|---|---|---|
| BF16, same flags (control) | 0 | max 0.000058 |
| BF16, experts on the CPU (`--no-op-offload`) | 0.01359 | ± 0.00059 |
| BF16, `-b 2048 -ub 2048` | 0.01618 | ± 0.00083 |
| Q8, the base's own shape (QZ), 20 chunks | 0.02048 | ± 0.00082 |
| Q8, the base's own shape (QZ), 40 chunks | 0.02302 | ± 0.00071 |
| Q8, `-ub 2048` (QB) | 0.01834 | ± 0.00063 |
| Q8, `--no-op-offload` (QN) | 0.01948 | ± 0.00082 |
| Halocline Q8 against the llama.cpp Q8 base, same weights | 0.02312 | n/a |
| Halocline Q8 against BF16 (R1, 4,600 slots) | 0.02307 | n/a |

- **The reference's own arithmetic reaches the floor with BF16 and no quantization.** A batch-shape or expert-placement
  change alone costs 0.0136 to 0.0162.
- **Q8 rounding reaches 0.0205 to 0.0230 in llama.cpp with only the weights changed.** Changing the shape on top of Q8
  does not add to it.
- **No measurement puts Halocline's kernels above the floor.** At the same Q8 weights, Halocline is 0.0231 from the
  llama.cpp Q8 base, while each engine is about 0.023 from BF16. The two engines act as independent perturbations of the
  floor's size, so the subtraction (0.0231 minus 0.0230) is not a kernel cost. Inside Halocline, expert placement moves
  KLD by 0.0013 across the full CPU-share range (slope -0.0031, 95% [-0.0050, -0.0010]), about 6% of the floor.
- **The floor appears without quantization, without Halocline, and between two engines.** The router is the suspected
  cause and is untested.

The intervals above are row-iid. The depth runs score four 512-token windows, so an interval over rows is narrower than
the data supports; `tools/ppl_gate.py` and `tools/longctx` now print the per-window split beside it. The stage 31 and R1
rows are not committed, so those two intervals are not yet re-reported.

Correction, 2026-12-22: the stage 31 llama.cpp intervals in the table above (the BF16 and Q8 rows) are still row-iid
and cannot be recomputed, because llama.cpp prints no per-position rows. The R1 placement rows are in tag
`archive/evals-2026-12-09-campaign`: its `fit.py` resamples the 40 chunks, so the slope interval above already uses
chunk windows, and the R1 4,600-slot arm's mean 0.02307 has per-window 95% [0.02031, 0.02582] (the repeat arm matched
all 10,200 rows). The int8-over-fp16 pair in `evals/2026-12-07/a3b-q8kxl-same-weights` recomputed per window gives
+0.001073, SE 0.000508, z 2.11, 95% [+0.00008, +0.00207] (the row-iid SE was 0.000427, z 2.51).

## Greedy identity

Different expert placement rounds differently, so pin it first: `--adapt-swaps 0` turns the adaptive tier off, and a
fixed `--expert-cache N` pins the experts in VRAM. A dense pack has no experts and needs neither.

The tools below run from a source checkout. `tools/greedy_identity.py` runs two engine builds as `--serve` on the
bench fixtures (conv, struct, prose) at temperature 0 and compares every token:

```sh
python3 tools/greedy_identity.py "$(command -v halocline)" build/bin/halocline --model PACK.halo --tokens 300 \
    -- --spec 0 --expert-cache 7000 --prefill auto
```

The first argument is the reference binary (here the installed `halocline` on `PATH`,
[installing](../building.md#installing)), the second the build under test. It pins `--adapt-swaps 0` and `--max-context 8192` itself, and prints
`GREEDY IDENTICAL` or `GREEDY DIFFERS` with the first difference. The run from the pre-removal build (`901fd9c9`) to the published build read 900 of 900 tokens
([`halocline-greedy-identity-final`](../../evals/2026-11-17/halocline-greedy-identity-final/)).

Forced-window identity works on the gate's own rows: the same window width must give the same rows.

```sh
python3 tools/ppl_gate.py --model PACK.halo --base flashnext-bf16-base.kld --chunks 20 --t 3 --out DIR \
    -- --kv int8 --prefill auto
python3 tools/ppl_gate.py --diff DIR1/rows.tsv DIR3/rows.tsv
```

## Reproduce the reference

Flash-Next base (the model does not fit in RAM and VRAM, so the experts stream from disk):

```sh
llama-perplexity -m Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base flashnext-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99 --n-cpu-moe 99 -t 16
```

The dense base's provenance and hash are on [the 27B precision page](qwen38-27b.md); the runs that score against it are
in [`halocline-dense-quality`](../../evals/2026-11-17/halocline-dense-quality/).

## Issue #66 item 2: no live FP16 activation path (2026-12-17)

Issue #66 item 2 asked for an unmerged scratch patch that feeds FP32 activations to the GPU Q8 expert kernel. A code
trace on main `8112c0dc` found no live FP16 activation path to patch for Qwen4-35B-A3B `UD-Q8_K_XL`.

The pack stores routed experts as Q8_0 in all 40 layers (`experts.layout`: `gu_type 8`, `d_type 8`, 3,342,336 B per
expert blob). The shared-expert gate, up and down matrices are BF16. The MTP drafter's routed experts are Q2_0, and its
shared expert is Q8_0.

On the verify path, the GPU computes the Q8_0 routed experts through `native_expert_grouped` and `dec_moe` with
`block_q8_1` activations (`quantize_q8_1_rows` at `src/models/qwen4exp/decode/verify/record_layer.cpp:280` and
`q8_1_store` at `src/models/qwen4exp/kernels/dec_moe_kernels.cuh:87`). The CPU pool calls `native_quant_act`
(`src/kernels/cpu/native_expert.cpp:138`), which reaches ggml `quantize_row_q8_0` and `ggml_vec_dot_q8_0_q8_0`. Both
paths use an fp16 activation scale. The GPU divides by `d` and rounds half away from zero; the CPU multiplies by
`127/amax` and rounds to nearest even. The Q2_0 drafter path and the legacy S2 paths use `quantize_q8_0_scaled` with
fp32 scales (`src/models/qwen4exp/decode/mtp/forward.cpp:262`).

The comments in `src/kernels/cuda/quantize_act.cu` about FP16 activations describe older callers. `s_gemv_kernel` and
`s_gemv_split_kernel` are the only FP16-activation kernels, and only parity tests call them. No decode, verify or
expert path calls them.

Item 2 closes on this trace and the R1 placement record (`evals/2026-12-09/a3b-placement-rounding` under tag
`archive/evals-2026-12-09-campaign`). This work does not build the scratch patch because no FP16 activation gap
exists. An FP32-activation arm would need a new scratch change in the Q8_0 GPU kernel. That probe measures activation
quantization error; it does not repair a live path.

## `--report` and KLD(new || old) (2026-12-22)

The rows files do not hold enough for `--report` to print KLD(new build || old build). Each row stores the target
NLL, the NLL and KLD against the frozen base, the two top tokens, same-top, and the base top-1 dlogp
(`include/halo/program/ppl_gate.hpp`); KLD(new || old) needs the old build's probability over every vocabulary entry
at each scored row, which no field carries. The engine must store, per scored row, the full next-token
log-probability vector of that build. For the 248,320-token vocabulary, exact fp32 normalized log-probs cost
4 * 248,320 = 993,280 bytes per row (25,328,640,000 bytes, 23.6 GiB, for 25,500 rows each arm). The base file's uint16
encoding (two floats scale and min log-prob plus padded uint16 log-probs) costs 4 * ceil(V/2) + 8 = 496,648 bytes per
row at that vocabulary (12,664,524,000 bytes, 11.8 GiB, for 25,500 rows) with quantization error. Comparing two
existing rows files needs both to carry the distribution; computing the cross-KLD during the new run still stores the
old distribution. Not implemented here.

## A3B UD-IQ4_XS on the device-planned tail (2026-12-31)

The routed experts of UD-IQ4_XS are IQ4_XS gate/up with a Q4_K down (types 23/23/12). They now pass
`dec_moe_formats_ok` at n_ff 512 and run the device-planned MoE tail on the verify path. The GPU rows are the same
`native_expert_grouped` kernels as before; the change moves the plan and tiers onto the device (`dec_moe_route`) and
keeps the row arithmetic bitwise (`dec_moe_parity --a3b`, layer `(23, 12)`). No KLD number changes; the published
0.06587 mean KLD / 89.72% top-1 stands.
