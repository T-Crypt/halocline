# Mistral 5 Nano precision

What the Mistral 5 path computes in, where it rounds, and what that costs against its reference. The method is
shared: [how quality is measured](quality.md). The measured tables are in
[`docs/mistral5-performance.md`](../mistral5-performance.md), and the research notes are in
[`docs/internal/research/halo-mistral-2026-12/`](../internal/research/halo-mistral-2026-12/README.md). The user guide
is [Mistral 5 Nano](../models/mistral5.md).

## The reference

| Item | Value |
|---|---|
| Base file | `mistral5-bf16-trunk-base.kld`, expected 13,369,752,820 bytes |
| Made by | 100 wikitext-2 chunks of 512 Tekken ids, BOS id 1, scored rows 256 to 510 (25,500 rows), stock `_logits_` header; built from a BF16-trunk and MXFP4-expert control pack with `--trunk bf16 --spec 0 --kv bf16 --expert-cache 4400 --adapt-swaps 0` |
| Status | absent on aphotic at 0.6.0; [`gates/m5-v060.md`](../../gates/m5-v060.md) B4 generates it from the flagship UD-Q8_K_XL pack |
| External reference | `jesdga/basalt-quality-v2` `mistral5-nano-preview/ref_mistral5_nano_assistant.safetensors` (417 conversations, 491,059 assistant rows); no scorer on `rel/0.6.0` |

This base is a self-reference, not a full BF16 model. llama.cpp has no Mistral 5 support, and no external BF16 KLD
base exists on the reference machine. The routed experts were trained and released as MXFP4, so the source experts
are exact; the base measures the trunk rounding and the engine arithmetic. The flagship UD-Q8_K_XL pack has the same
exact MXFP4 expert blobs and a near-BF16 trunk: 1,041 BF16 tensors plus 11 Q8_0 tensors (82,305,024 bytes, 0.8% of
tensor bytes). Against the base its BF16-KV arm is the near-zero anchor; the branch has not run that gate yet.

## Weights

### Native MXFP4 experts

The 28 target MoE layers and the one MTP layer each hold 512 experts. Every expert blob is 3,342,336 bytes:
`w1` E2M1 codes (4,096 × 384) and UE8M0 scales (4,096 × 24), then `w2` E2M1 codes (768 × 2,048) and UE8M0 scales
(768 × 128). One UE8M0 scale byte covers 32 values, so the format is 0.53125 bytes per weight. The low nibble holds
the even input value. The converters copy these bytes as stored; this is the model's training precision, not a
Halocline rounding step ([`PLAN.md`](../internal/research/halo-mistral-2026-12/PLAN.md),
[`NEMOCHONK-4090.md`](../internal/research/halo-mistral-2026-12/NEMOCHONK-4090.md)).

### MXFP8 block-32 trunk rule

The trunk has 112 matrices with a stored F32 `qscale_weight` tensor: attention `q`/`k`/`v`/`o` of the 8 sparse
layers, indexer `wq_b`, dense FFN `w1`/`w2`, shared experts `w1`/`w2` and the 8 MTP pairs. All 112 stored scales
are positive exact powers of two. The converter multiplies the BF16 weight by the exact power-of-two scale, clamps
to ±448, rounds once to E4M3 (round to nearest even), and stores the codes as GGUF type 44 (`F8_E4M3`) under
`.weight` and the scale exponent as type 24 (`I8`, encoding `ue8m0_u8`) under `.qscale_weight`. This matches the
reference `quantize_weight_to_mxfp8` byte for byte on sampled rows, and all 112 scales passed the positive
power-of-two check ([`MXFP8-MATH.md`](../internal/research/halo-mistral-2026-12/MXFP8-MATH.md)).

A pack built with `--trunk mxfp8` (`b8fee339`) also derives scales for matrices that have no source scale: the 32
GDP layers' `wq`, `wk`, `wv`, `wo_gate` and `wo`, and the untied 262,144 × 3,072 `output.weight`. For each 32
contiguous input values, the rule is:

- the scale is the smallest power of two 2^(e-127) that keeps the maximum at or below 448 (the ceiling exponent of
  amax / 448, clamped to 1..254; a zero block uses scale 1.0);
- the weight divides by that exact power of two and rounds once from BF16 to E4M3 (round to nearest even), with no
  BF16 intermediate;
- a shape that differs from `params.json`, or an input row not divisible by 32, fails loudly.

The derived set is 2,768,240,640 values: 5,536,481,280 bytes (5.157 GiB) as BF16 against 2,854,748,160 bytes
(2.659 GiB, 8.25 bits per weight) packed, a 2,681,733,120-byte (2.498 GiB) reduction. Each code and scale pair is
33/32 bytes per weight, which [`tools/halo_card.py`](../../tools/halo_card.py) cards as F8_E4M3 with its `I8`
companion ([`preservation-card.md`](../preservation-card.md)).

The runtime MXFP8 path (`src/models/mistral5/kernels/mxfp8.cu`) is weight-only, called arm W in the research notes:
`mxfp8_proj` decodes `E4M3 × 2^(e8m0-127)` in fp32 and multiplies against fp32 activations. It is a scalar fp32
kernel, one warp per output row, not a tensor-core GEMM; prompt rows run in 4,096-row chunks, and MXFP8 prefill
dequantizes weights into BF16 scratch before cuBLAS. Dynamic block-32 E4M3 activation quantization (arm WA) is not
implemented ([`MXFP8-MATH.md`](../internal/research/halo-mistral-2026-12/MXFP8-MATH.md)).

Measured 20-chunk screen on the research branch: mean KLD 0.00372, top-1 agreement 97.27% for the MXFP8 pack gate.
A 16-token prompt diagnostic kept top-1 agreement at 100% with a first-row KL of 0.02518. No 100-chunk gate has run.

### BF16 trunk and BF16X

`--trunk bf16` keeps the stored BF16 weights. The default is `--trunk bf16x`, a near-lossless packed form: on the
59,995,682,610-byte pack, BF16X covers all 443 block-aligned BF16 tensors (9.452 GiB, 99.95% of the BF16 bytes) and
stores them as 46-byte blocks per 32 weights at load. The packed GPU row layout stores 6.81 GiB at 11.52 bits per
weight, with 2.087% clamped elements and 99.437% exact bits. `--trunk bf16x-lossless` adds 411 MiB of CSR overflow
tables and reconstructs every BF16 bit (12.18 bits per weight). `--trunk bf16` and `bf16x` affect only stored BF16
matrices, not a source-quantized trunk or the experts.

Measured on four natural wikitext chunks (1,020 scored rows, rows 256 to 510), near-lossless against lossless with
the same compressed decode kernels and fixed placement: mean KLD 0.00115, median 0.00024, p99 0.01365, max 0.05487,
top-1 agreement 99.80%. This isolates the weight compression from kernel summation order. On a fixed-cache
16-token diagnostic, lossless weights restored all four greedy tokens and all four top-1 logits; logits still
differed by up to 0.58 from the different decode-kernel summation order and expert placement
([`mistral5-performance.md`](../mistral5-performance.md)).

## Decode and KV

Decode experts run from the MXFP4 blobs as stored. Experts that do not fit the card are computed on the CPU pool
when AVX-512 is present, or streamed over PCIe. `--kv bf16` is the default: 1,024-byte K/V rows and 256-byte indexer
rows at full precision, with the MTP cache in BF16 too. `--kv fp8` is opt-in and matches the reference cache layout
([`FP8-CACHE.md`](../internal/research/halo-mistral-2026-12/FP8-CACHE.md)):

- Target sparse MQA KV (8 layers): 528-byte row `[K e4m3(256) | V e4m3(256) | 4 fp32 power-of-two scales]`. Per
  128-value group, `amax` is taken on the BF16-rounded projection output, `scale = ceil_pow2(amax / 448)`, and the
  code is `clamp(x / scale, -448, 448)` rounded to E4M3 (round to nearest even). A zero group has scale 0 and zero
  codes. This checkpoint's `params.json` omits the scale floors, so they are 0.
- Target DSA indexer (8 layers): 132-byte row `[k e4m3(128) | fp32 scale]`. The fused kernel rounds the linear
  output to BF16, applies LayerNorm with epsilon 1e-6 and BF16 weight and bias, rounds the normed output to BF16,
  then uses the same upward power-of-two scale and E4M3 rounding. Each query head is quantized with the same UE8M0
  ceiling scale.
- MTP: the KV cache stays BF16 (1,024 bytes per token); the MTP indexer uses the 132-byte FP8 row.

Byte math at 262,144 tokens, checked by `mistral5_fp8_cache_test`:

| Cache | BF16 | FP8 (`--kv fp8`) |
|---|---:|---:|
| Target KV (8 layers) | 2,147,483,648 B | 1,107,296,256 B (528 B rows) |
| Target indexer (8 layers) | 536,870,912 B | 276,824,064 B (132 B rows) |
| Target total | 2,684,354,560 B (2.5000 GiB) | 1,384,120,320 B (1.2891 GiB) |
| MTP KV | 268,435,456 B (BF16) | 268,435,456 B (BF16) |
| MTP indexer | 67,108,864 B (BF16) | 34,603,008 B (FP8) |
| Target plus MTP total | 3,019,898,880 B (2.8125 GiB) | 1,687,158,784 B (1.5713 GiB) |

The target-only saving is 1,300,234,240 bytes (1.211 GiB), or 13 more expert blobs per layer at 3,342,336 bytes;
with MTP the saving is 1,332,740,096 bytes (1.241 GiB, 14 slots).

Measured 20-chunk screen for `--kv fp8` with MXFP4 experts (not IQ3_S): mean KLD 0.00140 (SE 0.00022), top-1
agreement 98.65%, PPL 6.9281 against the 6.9246 BF16 control. A 16-token prompt measured first-row KL 0.00205 with
the same top prediction; 64-token greedy continuations matched for 18 tokens before diverging. On the IQ3_S pack,
the paired depth comparison (one greedy row, no drafts, fixed 5,400 expert slots, BF16 trunk) measured mean KL from
0.00302 to 0.00355 and top-1 agreement from 98.19% to 97.41% at 32,000 to 500,000 prefix tokens; this compares the
whole FP8 mode, including attention arithmetic, not the rounding alone
([`mistral5-performance.md`](../mistral5-performance.md#iq3_s-cache-quality-through-500k-tokens)).

`--kv bf16` stays the default because 262,144 cells per slot fit with it and it is lossless; `--kv fp8` is the
long-context and multi-slot lever. `--kv int8` is refused.

## IQ3_S is not the default

The optional IQ3_S pack (`NemoChonk-Nano-95B-IQ3_S-vision.halo`, 45,021,923,566 bytes) keeps a source-quantized
trunk and per-layer IQ target experts in their GGUF encodings (`native_gguf_iq`), with the companion MTP GGUF
converted to an MXFP4 MTP layer and the Pixtral projector in `vision/mmproj`. Its sections are `gguf` 4,330,037,248
bytes (1,081 tensors), `experts` 37,320,916,992 bytes (28 native IQ layers and one MXFP4 MTP layer, 512 experts
each) and `vision/mmproj` 3,339,257,984 bytes (276 tensors).

Why it is not the flagship:

- **It is a second quantization.** The model's experts were trained as MXFP4. IQ3_S stores them in per-layer IQ
  encodings (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`), including 2-bit layers; the pair IQ3_S W1 with IQ3_XXS W2
  covers 15 of the 28 target layers. The trunk is also quantized. This adds error beyond the model's native
  precision, and no Halocline KLD exists for this pack.
- **The speed gain is not established.** Console history on the reference box measured median decode 62.1 tok/s for
  UD-Q8_K_XL and 60.7 tok/s for IQ3_S, and IQ3_S prefill 13 to 22% faster at 15K to 55K prompts when its placement
  is as warm ([`gates/m5-v060.md`](../../gates/m5-v060.md) B5.3). The CPU expert pool needs AVX-512, which the
  reference i9-14900K lacks, so every VRAM-cache miss copies over PCIe; a smaller pack does not remove that traffic.
- **No gate has run.** The keep-or-drop rule is a 100-chunk KLD against the base: keep it as an optional low-RAM
  pack only if mean KLD is at or below about 0.005 and top-1 is at least 97%; drop it above about 0.02 or below 95%
  ([`gates/m5-v060.md`](../../gates/m5-v060.md) B5.3).

`--trunk bf16` and `--trunk bf16x` affect only stored BF16 matrices on this pack (the host embedding and 134 small
BF16 matrices); they do not change the source-quantized trunk or the experts.

## Pending gates

- **100-chunk KLD for the flagship.** `gates/m5-v060.md` B4 builds `mistral5-bf16-trunk-base.kld` from the
  flagship pack with `--trunk bf16 --spec 0 --kv bf16 --expert-cache 4400 --adapt-swaps 0`, then scores the pack
  with `--kv bf16` (the near-zero anchor) and `--kv fp8` (expect the 0.00140 class).
- **100-chunk KLD for the lossy options.** The MXFP8 trunk (0.00372 at 20 chunks) and FP8 KV (0.00140 at 20 chunks)
  have only 20-chunk screens. No 100-chunk gate has run for the tensor-core WY GDP scan, one-term grouped experts or
  the Q8_0 prefill defaults either.
- **IQ3_S.** A 100-chunk KLD and the keep-or-drop decision from the rule above.
- **External reference.** `jesdga/basalt-quality-v2` `mistral5-nano-preview/ref_mistral5_nano_assistant.safetensors`
  has 417 conversations and 491,059 assistant rows. No scorer exists on `rel/0.6.0`; `gates/m5-v060.md` B5.4 only
  checks whether it is reachable and records its size and SHA-256. No score is claimed.

## Limits

- The base is a BF16-trunk and MXFP4-expert self-reference; it is not an independent full-precision reference.
- The 20-chunk screens are branch observations, not committed eval runs, and the 512-token chunks cannot see KV
  rounding that builds up at depth. The 500K IQ3_S comparison above is the only depth check.
- KV, GDP, prefill and expert summation orders can move deterministic logits; greedy identity has not run on `main`
  yet.
- **Greedy determinism with drafting (2026-12-31, rel/0.6.0 B3).** With `--spec 4` (widened to a 6-row window by
  the default `--suffix-draft 3`, `src/models/mistral5/adapter.cpp:151-153`) two starts of the same binary can
  differ: `draft_costs` is forced to `measured` (`adapter.cpp:88`), so wall-clock round times pick the window width
  and the verify shape moves with the clock (the #204 mechanism, `docs/changelog/0.5.3.md`; `docs/configuration/index.md`
  says Mistral5 always measures round times). Drafting on against `--spec 0` also differs on short prompts because
  `max_window() > 1` reads prompt spans up to `--short-read` through decode windows
  (`src/program/serve/session_engine.cpp:1630,1655`) instead of prefill, and because row arithmetic depends on the
  window width (FP8 attention split counts `src/models/mistral5/model.cpp:2974-2977`; MoE T=1 against T>1 dispatch
  `src/models/mistral5/expert_group.hpp:386`). Pin the width with `--draft-window N --suffix-draft 0` and the prompt
  path with `--short-read 0` before comparing greedy runs; the two-start `--spec 0` identity still holds.
- The MXFP8 path is weight-only (arm W), and its decode kernel is scalar fp32.
