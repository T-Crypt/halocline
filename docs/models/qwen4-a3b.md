# Qwen4-35B-A3B (sparse)

The second sparse path, and the first Qwen4 model. Qwen4-35B-A3B is a 35B mixture-of-experts model with about 3B
activated per token, 30 Gated DeltaNet layers and 10 Qwen Sparse Attention layers, and an MTP drafter. This page is the
user guide. The port's development notes are in [`docs/qwen4-a3b.md`](../qwen4-a3b.md).

| Property | Value |
|---|---|
| Architecture id | `qwen4exp` |
| Layers | 40: 30 Gated DeltaNet, 10 Qwen Sparse Attention |
| Experts | 256 per layer, 8 routed plus 1 shared, intermediate dimension 512 |
| Hidden size | 2,048 |
| Context | 1,048,576 native; served at 262,144 on a 24 GB card |
| Vocabulary | 248,320 |
| Drafting | MTP layer, `--spec 8` |
| Vision | Qwen3-VL projector (`qwen3vl_merger`, 27 layers, 1152 hidden, projection 2048), `--vision dynamic` |
| Weights | Unsloth Dynamic v3.1: `UD-Q8_K_XL` (the default), `UD-Q6_K_XL` or `UD-IQ4_XS` |
| Custom packs (2026-12-10) | quant-lab recipe GGUFs from the maintainer's Phrourios collection, each with a [preservation card](../preservation-card.md); none published yet. 2026-12-10, later: from the `ttindall` Halo Packs collection instead; Phrourios models serve only on experimental branches |

## Quality against BF16

Measured 2026-12-04 to 2026-12-06 on one RTX 4090 at 350 W, with Halocline's quality gate
(`halocline-bench --quality 100`, the method in [how quality is measured](../precision/quality.md)) against a BF16 base
built with `llama-perplexity --kl-divergence-base` from Unsloth's BF16 GGUF: wikitext-2, 100 chunks of 512, base PPL
7.5364 (7.5257 on the scored rows), sha256 `ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641`.

| Weights | Mean KLD | Median | p99 | Same top-1 | PPL |
|---|--:|--:|--:|--:|--:|
| **UD-Q8_K_XL** (the default) | **0.02164** | 0.00698 | 0.2400 | **93.98%** | 7.5387 |
| UD-Q6_K_XL | 0.02690 | 0.00907 | 0.2899 | 93.33% | 7.5236 |
| UD-IQ4_XS | 0.06587 | 0.02309 | 0.7574 | 89.72% | 7.6005 |

Sources: [`a3b-q8kxl-kld`](../../evals/2026-12-06/a3b-q8kxl-kld/) for UD-Q8_K_XL and
[`a3b-gdn-a3b-and-kld`](../../evals/2026-12-04/a3b-gdn-a3b-and-kld/) for UD-Q6_K_XL and UD-IQ4_XS.

### Against llama.cpp, and the floor under every row

| Weights | llama.cpp `fb8774a79`, f16 KV | Halocline, int8 KV | Source |
|---|--:|--:|---|
| UD-Q8_K_XL | 0.02120 | 0.02164 | [`a3b-q8kxl-same-weights`](../../evals/2026-12-07/a3b-q8kxl-same-weights/), [`a3b-q8kxl-kld`](../../evals/2026-12-06/a3b-q8kxl-kld/) |
| UD-Q6_K_XL | 0.03053 | 0.02690 | [`a3b-q6kxl-kld-vs-llamacpp`](../../evals/2026-12-05/a3b-q6kxl-kld-vs-llamacpp/) |

At UD-Q8_K_XL the two engines score the same against BF16. Halocline's lead at UD-Q6_K_XL (0.0036) does not repeat
there, and it is about the size of the 0.0026 spread between two lossless arithmetic paths on BF16 (below), so it does
not show an engine difference.

The floor: a llama.cpp base written from the UD-Q8_K_XL GGUF itself reads back exactly (KLD 0) when llama.cpp scores
in the batch shape that wrote it. Any other way of doing the same arithmetic costs about 0.0175: a different batch
shape 0.0180, the CPU's experts computed on the CPU 0.0173, one token per ubatch 0.0179, each with about 5.5% of top-1
tokens flipped. Halocline against that same-weights base scores 0.0194 (fp16 KV) and 0.0198 (int8 KV) on the same
positions. So about 0.0175 of the UD-Q8_K_XL row above comes from this floor, which no weight change can remove, and
the gate cannot rank two lossless kernels on this model. The dense Qwen3.8-27B does not show it (0.00582 at
UD-Q4_K_XL). The suspected cause, untested, is the router: a small change in activations flips a token's expert
choice. The run is [`a3b-q8kxl-same-weights`](../../evals/2026-12-07/a3b-q8kxl-same-weights/); issue #43 tracks a
reference that measures arithmetic error before the router.

The floor on BF16 (2026-12-09): the BF16 GGUF scored against the BF16 base it wrote reads back at KLD 0 in the base's
batch shape (one top-1 flip in 4,080 positions). Another batch shape costs 0.0162 and the CPU's experts on the CPU
cost 0.0136, each with about 4.5% of top-1 tokens flipped. So the floor is there without any quantization, a little
lower than on Q8 (0.0136 against 0.0173 for the same flag). The UD-Q8_K_XL row sits 0.005 to 0.008 above it. The run
is [`a3b-bf16-same-weights`](../../evals/2026-12-09/a3b-bf16-same-weights/).

## Speed

UD-Q6_K_XL and UD-IQ4_XS on the same build (`0fc23975`), ABBA, `--spec 8 --kv int8 --max-context 262144 --ple-io ram`,
decode in tok/s on the bench's three fixtures and prefill in t/s
([`a3b-q6kxl-tail`](../../evals/2026-12-04/a3b-q6kxl-tail/)):

| Weights | Conversation | Structured | Prose | Prefill 16K | Prefill 64K | On the card |
|---|--:|--:|--:|--:|--:|--:|
| UD-Q6_K_XL (runs 2, 3) | 177.2, 177.2 | 206.3, 207.6 | 161.7, 161.4 | 10,647, 10,669 | 11,388, 11,392 | 21.8 GiB |
| UD-IQ4_XS (run 5) | 208.6 | 246.5 | 198.1 | 11,532 | 12,151 | 18.5 GiB |

UD-Q8_K_XL, the default, decodes 171 conversation, 217 structured and 162 prose on `a3b-integ` (`3b6f8c0b`), with 56%
of the expert slots on the card at 262,144 tokens ([`a3b-q8kxl`](../../evals/2026-12-05/a3b-q8kxl/)). It decodes about a
fifth slower than UD-Q6_K_XL; the extra time is the BF16 projections read once per pass. Its prefill at 16K and 64K is
not measured.

UD-Q6_K_XL decodes 15 to 18% slower than UD-IQ4_XS at the same draft acceptance; the cost is the larger experts. The
sm_89 mid chain at the A3B width (build `5ac1e003`) then measured UD-Q6_K_XL at 178.0 and 178.1 conversation, 209.0
and 210.1 structured, 164.2 and 165.0 prose, with prefill at 10,722 and 10,714 (16K) and 11,389 and 11,378 (64K)
([`a3b-midada-q6kxl`](../../evals/2026-12-04/a3b-midada-q6kxl/)).

## Pack

The Unsloth GGUF comes in two files for every tier: the model with its embedded MTP head in the first, and the
engram table (`per_layer_token_embd.weight`, IQ4_NL) in the second. The vision projector is a third file,
`mmproj-BF16.gguf`. The packs are 31.5 GiB (UD-IQ4_XS), 50.0 GiB (UD-Q6_K_XL) and 61.3 GiB (UD-Q8_K_XL)
([`a3b-q8kxl`](../../evals/2026-12-05/a3b-q8kxl/)). The quant's own MTP head is stored at the quant's precision
([Unsloth's guide](https://unsloth.ai/docs/models/qwen4)). The pack uses the base checkpoint's BF16 `mtp.*` tensors
instead, so the drafter is more precise than the quant's. The MTP head is layer 40 (`blk.40.*`); the converter splits
the release's three fused tensors (`attn_qkv_gate`, `hc_*_down_inject`, `ssm_beta_alpha`) by byte range, drops that
layer, and takes the drafter from the BF16 tensors.

The converter is not installed with the program; run it from a source checkout with its `.venv`. For UD-Q8_K_XL, the
default:

```sh
.venv/bin/python tools/convert/mtp_fetch.py fetch --local-dir Qwen4-35B-A3B --out qwen4-mtp-bf16
.venv/bin/python tools/convert/convert.py \
    --gguf Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --mmproj mmproj-BF16.gguf --compat-bf16 --mtp-source qwen4-mtp-bf16 \
    --name Qwen4-35B-A3B --out Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo
```

For UD-Q6_K_XL or UD-IQ4_XS, pass that tier's first file to `--gguf` and name the output
`Qwen4-35B-A3B-UD-Q6_K_XL-vision.halo` or `Qwen4-35B-A3B-UD-IQ4_XS-vision.halo`; the other arguments are the same.

`--mtp-source` is the BF16 head from the base checkpoint. Without a drafter, `--drop-nextn` builds the same pack with no
`mtp/*` sections; the engine then runs one-token windows. The `hc_*` matrices are widened from Q8_0 to BF16
(`--compat-bf16`), the same interim step the Flash-Next pack uses, and the `hc8` section carries their 8-bit copies.

## Run

```sh
halocline serve Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo --host 127.0.0.1 --port 8099 \
    --spec 8 --prefill auto --max-context 262144 --kv int8 --vision dynamic \
    --expert-profile-save a3b-learned.prof
```

The start places experts from `data/profiles/qwen4exp-40x256.prof`, which it finds by the pack's `40x256` key.
`--expert-profile-save` writes a learned placement after real traffic, and the next start places from it. The server's
KV cache is elastic: it grows as the conversation does, so the expert cache keeps the VRAM a short conversation does
not need. Attention keeps 1,056 bytes per cell in each of the ten QSA layers at int8, plus the pooled indexer keys.

UD-Q8_K_XL, the default, keeps 56% of the expert slots on the card at 262,144 tokens. UD-IQ4_XS is the smaller tier:
every expert fits on the card at 262,144 tokens. The first-light server held 18.1 GiB of weights and state
in VRAM with all 10,000 profile slots in the cache, and its KV used 0.5 of 3.3 GiB after the first request. A CLI run
that allocates the whole 262,144-token KV up front (5.45 GiB) gives 1.7 GiB of the expert cache back to RAM
([`qwen4-a3b-first-light`](../../evals/2026-12-03/qwen4-a3b-first-light/)).

## Longer context: KV formats at 500,000 tokens

Measured 2026-12-04 on the UD-IQ4_XS pack, release `99b7cc8c`, `qwen4exp-40x256.prof` (10,000 slots), `--spec 8`, one
run per cell ([`qwen4-a3b-kv`](../../evals/2026-12-04/qwen4-a3b-kv/)):

| KV | at 500,000 cells (KV + drafter) | vs int8 | experts in VRAM at 500K | 500K decode | 500K cache hit | quality (KL from fp16 at 250K) |
|---|---|---|---|---|---|---|
| fp16 | 11.7 + 0.6 GiB | 2.0x | does not fit | - | - | reference |
| int8 | 5.71 + 0.55 GiB | 1.00x | 14.0 GiB (86%) | 119.0 t/s | 95.1% | 0.097 |
| k8v4 | 4.59 + 0.55 GiB | 0.80x | 15.1 GiB (93%) | 124.6 t/s | 97.7% | 0.132 (12/12 argmax) |
| q4_0 | 3.47 + 0.34 GiB | 0.61x | 15.9 GiB (98%) | 135.6 t/s | 99.5% | 0.289 |

- At 262K all three keep all 10,000 slots and decode in one band (143-158 t/s on a 250K prompt). The format only
  decides past ~300K, where int8's KV pushes experts into RAM.
- Quality here is the next-token distribution's shift from the fp16 cache over 12 probes on one document, not a
  llama.cpp KLD (no depth base exists for this pack). The engine is deterministic, so the shift is the cache's.
- K is the sensitive half: k8v4 (int8 K, 4-bit V) matches or beats int8, while q4_0 (4-bit K) is what costs. `q4_0` is
  this engine's name for rotated 4-bit K and V.
- A cold 500,000-token prompt prefills in ~60 s (8.0-9.2k t/s) and then decodes at 119-136 t/s. Vision
  (`--vision dynamic`) reads a screenshot at 500K in 0.2 s to the first token.
- 500K needs `--max-context 500000`. The expert cache sizes itself to the remaining VRAM, so the KV format decides how
  many experts stay on the card.

## First light (2026-12-03, UD-IQ4_XS)

The first runs on the RTX 4090, greedy, one run each. They are correctness runs, not a benchmark
([`qwen4-a3b-first-light`](../../evals/2026-12-03/qwen4-a3b-first-light/)):

| Run | Prefill | Decode |
|---|---|---|
| 3,000-slot profile, 1,024 cells, no drafter | 73.7 tok/s | 39.5 tok/s |
| 10,000-slot profile, 1,024 cells, no drafter | 114.6 tok/s | 91.2 tok/s |
| 10,000-slot profile, 8,192 cells, no drafter | 118.1 tok/s | 102.6 tok/s |
| 10,000-slot profile, 8,192 cells, `--spec 8` | 111.2 tok/s | 155.0 tok/s |
| Server, 262,144 cells, elastic KV, 18.1 GiB of weights, `--spec 8` | 442 tok/s (34-token prompt) | 177.8 tok/s (14 of 18 drafts) |
| Console, same pack and settings | 475 tok/s (28-token prompt) | 186.3 tok/s (11 of 16 drafts) |
| Live agent traffic, 21K-65K prompts | 5,296 tok/s on 12,195 fresh tokens | 194-328 tok/s, 724 of 1,068 drafts |
| Vision, 1,021-token image prompt (1,440x692 screenshot) | 4,143.7 tok/s | 193.3 tok/s, 46 of 67 drafts, 0.9 s wall |

The MTP run accepted 16 of 22 drafts (72.7%, 2.00 tokens per round) and produced the same 32 greedy tokens as the
run without the drafter.

## The dealign.ai Q4_K_M pack (2026-12-08)

The dealign.ai Q4_K_M pack stores the PLE engram table as Q5_1, so the PLE
table reader accepts Q5_1 rows (issue #57, option 1):
[`dealignai-q4k-ple-q51`](../../evals/2026-12-08/dealignai-q4k-ple-q51/).

## Not measured yet

- A count of routing flips between two llama.cpp runs, and whether the flipped positions carry the floor's KLD.
- Greedy identity against llama.cpp on UD-Q8_K_XL. KLD against llama.cpp has run (above).
- Prefill at 16K and 64K on UD-Q8_K_XL.
- Generation at 1,048,576 tokens. 500,000 is measured (above); 1M is a memory question.
- Vision quality beyond smoke images. The ChartQA, DocVQA and TextVQA gates have not run.
- MTP depth tuning (`--spec 1` to `6`).
