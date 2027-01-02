# Mistral 5 Nano (sparse)

The second model family, and the first sparse model outside Qwen4. Mistral 5 Nano
(NemoChonk-Nano-95B-A7B-Preview,
[card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) is a 95.2B mixture-of-experts model with
6.7B activated per token, 32 Gated DeltaProduct mixers, 8 sparse-MQA layers, 28 latent shortcut MoE layers and an MTP
drafter. It runs on `main` from 0.6.0 through its own adapter in [`src/models/mistral5/`](../../src/models/mistral5/).
This page is the user guide. The development notes are in
[`docs/internal/research/halo-mistral-2026-12/`](../internal/research/halo-mistral-2026-12/README.md), and the
historical measurements are in [`docs/mistral5-performance.md`](../mistral5-performance.md).

| Property | Value |
|---|---|
| Architecture id | `mistral5` |
| Parameters | 95.2B total, 6.7B active per token |
| Sublayers | 72: 32 Gated DeltaProduct mixers (3 Householder steps), 8 NoPE sparse-MQA layers with a 4-head DSA indexer (top 2,048), 28 shortcut latent MoE layers (clamped ReLU²), 4 dense MLPs |
| Experts | 512 routed per MoE sublayer, top 10 plus 1 shared; latent width 768, expert hidden width 4,096 |
| Hidden size | 3,072 |
| Residual | 3-stream wide residual, NoPE (no rotary position embedding) |
| Context | 262,144 native target; the config allows 1,048,576 |
| Vocabulary | 262,144, Tekken v15 |
| Drafting | MTP layer (depth 3), `--spec 4` default, `--spec` ceiling 8 |
| Vision | Pixtral ViT (30 layers, hidden 2,048, patch 14), `--vision dynamic`; pack section `vision/mmproj` |
| Licence | Mistral 5 Ecosystem Open-Weight License |

## Weights and packs

There are two converters. The checkpoint converter [`tools/convert/mistral5.py`](../../tools/convert/mistral5.py)
turns Mistral's 4 consolidated safetensors shards into a native MXFP4 pack. The GGUF converter
[`tools/convert/mistral5_gguf.py`](../../tools/convert/mistral5_gguf.py) turns a NemoChonk GGUF into a compact pack
that keeps the quantized trunk and expert blobs in their source encodings.

### Checkpoint pack

The checkpoint is 4 safetensors shards with 63.28 GB of tensor payload at revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The converter copies the non-expert tensors as stored (BF16 and F32,
including the 112 F32 `qscale_weight` tensors) into `gguf`, writes 29 × 512 MXFP4 expert blobs of 3,342,336 bytes
(28 target MoE layers and the MTP layer) into `experts`, and writes the Tekken files under `tokenizer/`. The text pack
is 55.879 GiB (59,995,682,610 bytes): `gguf` 9.61 GiB, `experts` 46.22 GiB, plus the tokenizer, `meta` and
`experts.layout` sections. `--vision` adds the 3.31 GB Pixtral encoder as `vision/mmproj`.

```sh
.venv/bin/python tools/convert/mistral5.py --checkpoint /path/to/NemoChonk-Nano-95B-A7B-Preview \
    --vision --out Mistral-5-Nano-MXFP4-mtp-vision.halo
```

`--trunk mxfp8` makes the converter write block-32 MXFP8 for the 112 stored `qscale_weight` pairs and also derive
UE8M0 scales for the 32 GDP layers (`wq`, `wk`, `wv`, `wo_gate`, `wo`) and the untied 262,144-row head. It writes
type 44 `.weight` and type 24 `.qscale_weight` pairs, with one rounding from BF16 per 32 input values and the smallest
power-of-two scale that keeps the maximum at most 448. The derived set is 2,768,240,640 values: 5.157 GiB as BF16
against 2.659 GiB packed at 8.25 bits per weight, a 2.498 GiB reduction. `tools/halo_card.py` cards F8_E4M3 at
33/32 bytes per weight with its `I8` scale companion. The precision page covers the rule and its measured costs:
[Mistral 5 precision](../precision/mistral5.md).

`--verify PACK` re-reads the checkpoint and checks every tensor, expert blob and section.
`python3 tools/model_file.py verify PACK.halo` checks every section against its SHA-256.

### GGUF pack and the flagship

```sh
.venv/bin/python tools/convert/mistral5_gguf.py --gguf NEMOCHONK.gguf --mtp-source MTP.gguf \
    --mmproj MMPROJ.gguf --out NemoChonk-Nano-95B-UD-Q8_K_XL-vision.halo
```

For a split GGUF, pass shard 1; the other shards are found beside it. Both companions are optional: without MTP,
use `--spec 0`; without a projector, the pack is text only.

For [Xylolabs IQ3_XXS](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/4cbd4c25ac527ad3690c65b42f9c9e24bc73362f), use the same converter and a distinct output name.
The [mixed layout](../precision/mistral5.md#mixed-gguf-experts) keeps the MXFP4 up blocks and IQ down blocks in their original encodings.
The Q5_K embedding stays compressed in host RAM. The engine expands requested rows to BF16 during lookup.
Use `--dry-run` to validate input types and `--verify` to check the written sections.

The 0.6.0 flagship pack is the Unsloth UD-Q8_K_XL conversion
`NemoChonk-Nano-95B-UD-Q8_K_XL-vision.halo`, 63,082,597,226 bytes
([`gates/m5-v060.md`](../../gates/m5-v060.md)). It carries the exact MXFP4 expert blobs (29 × 512, 46.22 GiB), a
near-BF16 trunk (1,041 BF16 tensors and 11 Q8_0 tensors, 82,305,024 bytes of Q8_0), the `gguf` section at 9.39 GiB
and the Pixtral `vision/mmproj` section at 3.31 GB. Its source tensors stay in the pack; nothing is re-quantized.

The optional IQ3_S pack (`NemoChonk-Nano-95B-IQ3_S-vision.halo`) was withdrawn on 2026-12-31 and its pack and
sources were removed. It re-quantized the MXFP4-trained experts, including 2-bit layers, and showed no decode gain;
see [Mistral 5 precision](../precision/mistral5.md). For lower VRAM use native MXFP4 experts with the MXFP8
block-32 trunk and FP8 KV.

## Build and run

Build all models with the default `HALO_MODELS`, or Mistral 5 alone with `-DHALO_MODELS=mistral5`. The adapter lives
in [`src/models/mistral5/mistral5.cmake`](../../src/models/mistral5/mistral5.cmake), links `CUDA::cublas` privately,
and builds only when `mistral5` is in `HALO_MODELS` ([building](../building.md)).

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5
ninja -C build halocline
```

```sh
halocline serve NemoChonk-Nano-95B-UD-Q8_K_XL-vision.halo --host 127.0.0.1 --port 8106 \
    --fit-max-tokens --max-context 262144 --kv bf16 --spec 4 --resident-experts \
    --vision dynamic --ram-reserve-mib 2048 --expert-profile-save mistral5-learned.prof
```

`--resident-experts` copies the complement of the planned VRAM slots into page-locked RAM. The CPU pool computes
misses it supports; the rest copy over PCIe (see [Known limits](#known-limits)). `--expert-profile-save` writes the
current placement and routing heat on exit and periodically, and the next start places from it.

| Flag | Values | What it does |
|---|---|---|
| `--kv` | `bf16` (default), `fp16` (alias), `fp8` | `bf16` stores target, MTP and indexer caches at BF16 precision (1,024 B KV and 256 B indexer rows per layer per token). `fp8` uses the reference rows: 528 B KV and 132 B indexer per layer per token. `int8` is refused. |
| `--trunk` | `bf16x` (default), `bf16`, `bf16x-lossless`, `mxfp8` | `bf16x` packs block-aligned BF16 tensors at load into 46-byte/32-weight blocks (11.5 bpw, near-lossless; 2.24 GiB less GPU weights than BF16 in the branch load). `bf16` keeps the stored weights. `bf16x-lossless` adds sparse overflow tables and is bit-exact (12.18 bpw). `mxfp8` quantizes the stored `qscale_weight` matrices to MXFP8 block-32 at load (lossy); a pack built with `--trunk mxfp8` also carries the GDP layers and head in MXFP8. |
| `--spec` | `4` default with a drafter, `0` off; ceiling 8 | Verify windows of at most N tokens. The MTP layer runs up to three drafts with one anchor. Prompt lookup may widen a window by up to 2, capped at 8. `--draft-window` caps solo windows for diagnostics. |
| Bounded prefill | r6144t125 | The planned prompt block is capped at 16,384 rows. While any decoder is active, a scheduled prefill read takes at most 6,144 rows and the decoders earn a decode slice equal to 12.5% of that read's elapsed time. With no active decoder, the full prompt-batch budget applies (`kPrefillRowCap` and `kDecodeSlicePermille` in [`src/program/serve/prompt_batch.hpp`](../../src/program/serve/prompt_batch.hpp)). `--prefill auto`, `auto:8192`, `auto:16384` or 8 to 16,384 rows sets the block. |
| `--expert-cache` | `N` or `auto` | Number of expert blobs resident in VRAM. Default `auto` with an expert profile: as many as fit after the weights, session and reserve. |
| `--resident-experts` | switch | Keep experts the GPU cache does not hold in page-locked RAM. `--resident-budget-gib N` caps it; `--resident-cpu-experts` (with `--mmap-experts`) keeps the copy pageable; `--mmap-experts` uses the file mapping. |
| `--expert-profile-save` | file | Save placement and routing heat on exit and every `--expert-profile-save-every` minutes (default 10, `0` = exit only). The next start uses the nonempty saved profile unless you specify `--expert-profile`. |
| `--vision` | `dynamic` (only accepted mode) | Encode images in this process with the Pixtral encoder, borrowing expert-cache slots and returning them. `--vision-external` is refused. `--vision-weights resident` (default) keeps a page-locked host copy between images; `on-demand` re-reads the section for each image. |
| `--max-context` | tokens | KV and state capacity. 262,144 with BF16 KV on a 24 GB card; the config allows 1,048,576. |
| `--fit-max-tokens` | server switch | Clamp `max_tokens` to the remaining context instead of returning a 400 error. |

## Quality against the self-reference

There is no full BF16 reference for Mistral 5. llama.cpp has no Mistral 5 support, and no external BF16 KLD base
exists on the reference machine. The reference is a frozen self-reference, `mistral5-bf16-trunk-base.kld`, built
from the flagship UD-Q8_K_XL pack with `--trunk bf16 --spec 0 --kv bf16 --expert-cache 4400 --adapt-swaps 0`: 100
wikitext-2 chunks of 512 Tekken ids, BOS id 1, scored rows 256 to 510 (25,500 rows), 13,369,752,820 bytes, SHA-256
`5aaa770c264c241bdc5ffb2db03779449c047044eaf376ebe67071079be8d3ee` ([`gates/m5-v060.md`](../../gates/m5-v060.md) B4).
Because the experts are MXFP4 as trained, this base is the closest available control, not an external full-precision
model.

The 100-chunk release gate ran on the RTX 4090 at 350 W against that base; the records are in
[`evals/2026-12-31/release-0.6.0/kld-summary.md`](../../evals/2026-12-31/release-0.6.0/kld-summary.md) and the raw
gate log is `~/halo-gates/rel060/RESULT.md` on aphotic. The 20-chunk rows are earlier branch screens, kept for the
MXFP8 trunk and BF16X comparisons that the release gate did not repeat.

| Weights and KV | Mean KLD | Same top-1 | Source |
|---|--:|--:|---|
| UD-Q8_K_XL, `--kv bf16` (100-chunk gate) | 0.00119 | 98.57% | [`gates/m5-v060.md`](../../gates/m5-v060.md) B4; `evals/2026-12-31/release-0.6.0/kld-summary.md` |
| UD-Q8_K_XL, `--kv fp8` (100-chunk gate) | 0.00150 | 98.37% | [`gates/m5-v060.md`](../../gates/m5-v060.md) B4; `evals/2026-12-31/release-0.6.0/kld-summary.md` |
| MXFP8 block-32 trunk (pack gate, 20-chunk branch screen) | 0.00372 | 97.27% | [`mistral5-performance.md`](../mistral5-performance.md) |
| `--kv fp8` with MXFP4 experts (20-chunk branch screen) | 0.00140 (SE 0.00022) | 98.65% | [`mistral5-performance.md`](../mistral5-performance.md#kv-format-comparison) |
| `--trunk bf16x` against `bf16x-lossless` (4 wikitext chunks, 1,020 scored rows) | 0.00115 | 99.80% | [`mistral5-performance.md`](../mistral5-performance.md) |

The BF16-KV gate arm is the near-zero anchor: PPL 6.9265 against base PPL 6.9232, mean KLD 0.00119 (95% [0.00108,
0.00130]). The FP8 arm measured PPL 6.9307 against 6.9232, mean KLD 0.00150 (95% [0.00139, 0.00161]). The 20-chunk
FP8 screen also measured PPL 6.9281 against the 6.9246 BF16 control. The 100-chunk gate scores the default engine
path, including the tensor-core WY GDP scan and one-term grouped experts, against the self-reference; it does not
isolate each rounding. The MXFP8 trunk has only its 20-chunk screen. The external reference `jesdga/basalt-quality-v2`
`mistral5-nano-preview/ref_mistral5_nano_assistant.safetensors` (417 conversations, 491,059 assistant rows) has no
scorer on `rel/0.6.0`. The rule for each rounding is in [Mistral 5 precision](../precision/mistral5.md).

### 0.6.0 release gate

The Mistral 5 part of [`gates/m5-v060.md`](../../gates/m5-v060.md) ran on the RTX 4090 at 350 W; records are in
[`evals/2026-12-31/release-0.6.0/`](../../evals/2026-12-31/release-0.6.0/README.md) and raw logs are under
`~/halo-gates/rel060/RESULT.md` on aphotic.

- 23 of 23 `mistral5_*` GPU tests pass. On the non-AVX-512 i9-14900K, `mistral5_colmajor_down_test` and
  `mistral5_device_moe_gpu_test` skip their CPU-pool sections and still run their GPU checks.
- Serve smoke on UD-Q8_K_XL: the chat request answers "Paris" and the `get_weather` tool call returns
  `{"city": "Paris"}` with HTTP 200. A smoke test makes no speed claim.
- Greedy identity: two `--spec 0` starts match; two starts with `--spec 4 --draft-window 4 --suffix-draft 0` match;
  pinned `--spec 4` against `--spec 0 --short-read 0` matches. With unpinned `--spec 4` two starts can differ
  because `draft_costs` is forced to `measured` (#204); the invariant is greedy identity for a fixed execution
  configuration ([Mistral 5 precision](../precision/mistral5.md)).
- No speed ABBA ran on the 0.6.0 build; B5 (UD-Q8_K_XL against IQ3_S) was skipped after the IQ3_S pack was
  withdrawn.

## Speed

Every speed number here is a historical local observation from
[`docs/mistral5-performance.md`](../mistral5-performance.md), not a repository eval and not a measurement on the
0.6.0 build. No Mistral 5 speed benchmark or ABBA has run on 0.6.0; the release gate's B5 arm was skipped when the
IQ3_S pack was withdrawn. The local GPU results use one RTX 4090; the document tests use 450 W, fresh engine processes, a warm
filesystem cache, mapped expert weights, zero prompt reuse and an empty GPU expert cache.

Document prefill in tokens per second, exact control `934fbc0` against the final build `86b064b`:

| Input tokens | Exact `934fbc0` | Final `86b064b` | Accelerated median | Samples |
|---:|---:|---:|---:|---:|
| 4,096 | 663.3 | 1,829.1 / 1,858.1 | 1,968.2 | 4 |
| 8,192 | not run | 3,055.0 / 3,159.9 | 3,107.4 | 2 |
| 14,852 | 652.3 | 3,763.9 / 3,830.6 | 3,914.1 | 4 |
| 32,768 | not run | 4,275.4 / 4,304.6 | 4,290.0 | 2 |
| 64,000 | not run | 4,244.1 / 4,272.8 | 4,244.6 | 4 |

The 4,096-token rates differ between sessions, so the doc keeps both sample sets visible. With `--spec 4`,
`ppMtpDoc` measured 3,853.8 and 3,911.3 tok/s at 14,852 tokens and accepted 15 of 28 drafts.

Decode, from the `peakExact` and `peakExactrev` runs (384-token prompt, 164 generated tokens, four samples per
build, opposite run orders): prefill 287.0 tok/s exact against 272.4 tok/s candidate (5.1% lower); decode with MTP
108.0 against 110.3 tok/s (2.1% higher). The doc leaves the short-prefill regression open.

Current fast prompt path: on the RTX 4090 with `--prefill-tc --spec 4 --kv fp8 --kv-resident 5120
--max-context 500000`, a 14,852-token prompt measured 3,341 ms (4,446 tok/s) and a 64,000-token prompt 11,066 ms
(5,783 tok/s). The earlier split-BF16 projection path with the FP32 GDP scan measured 3,994 ms on the same 14,852
prompt. These are single-slot native prompt times; MTP accepted 0 drafts on the one-token decode in that fixture.

Packed BF16X and prompt FP8 attention pair, on fresh RTX 4090 processes at 450 W with the production argument
vector, `--profile` and a 49,379-token repository-docs prompt, paired against control `1bb730a4` (two launches each):
prompt read wall time 13,451 / 11,951 ms against 11,573 / 11,641 ms; warm reused-prefix decode 1,616 / 1,741 ms
against 1,546 / 1,458 ms; the prompt sparse-attention event sum fell about 29% (1,528 / 1,541 ms to 1,090 / 1,083 ms).
Profiles disable decode graphs and synchronize each block, so these are attribution runs, not live latency.

Long context and slots: on a four-slot server at 1,048,576 cells per slot, BF16 KV pinned 7.96 GiB of target KV per
slot (31.84 GiB total), left about 12.6 GiB for experts and measured 16.1 aggregate tok/s on a fresh four-slot
80-token test with 12.65 GiB of expert RAM. FP8 KV pinned 4.10 GiB per slot (16.40 GiB total), `--resident-experts`
kept the full 33.87 GiB expert copy, and the same test measured 109.5 to 115.7 aggregate tok/s with `--trunk bf16x`
and 1,000,000 cells per slot. At 262,144 cells BF16 is the lossless default; FP8 is the long-context and multi-slot
lever.

The same document lists NInfer's published 2,910 tok/s at 4,096 and 8,200 at 64,000 on a 450 W RTX 4090 as research
targets with a different weight format. They are not paired comparisons and not Halocline measurements. The full
tables, profiles, KV comparisons and roadmap are in
[`docs/mistral5-performance.md`](../mistral5-performance.md); the capability comparison with Flash-Next is in
[`docs/mistral5-qfn-matrix.md`](../mistral5-qfn-matrix.md).

## Known limits

- **The CPU expert pool needs AVX-512.** [`src/models/mistral5/cpu_expert.cpp`](../../src/models/mistral5/cpu_expert.cpp)
  refuses the pool without AVX-512F/BW/VL/DQ. The reference i9-14900K has no AVX-512, so every VRAM-cache miss
  copies over PCIe instead of being computed on the CPU. An AVX2-VNNI MXFP4 path is future work. `--no-pool`
  disables host experts on AVX-512 hosts too.
- **`mxfp8_proj` is scalar fp32.** It decodes E4M3 codes with UE8M0 scales against fp32 activations one warp per
  output row (`src/models/mistral5/kernels/mxfp8.cu`); it is not a tensor-core GEMM. This is the MXFP8 decode path
  for the GDP projections and the head, and prompt rows run in chunks of 4,096. MXFP8 prefill dequantizes weights
  into BF16 scratch before cuBLAS. Dynamic block-32 E4M3 activation quantization (arm WA) is not implemented.
- **Prefill GDP fallback.** Blocks of at least 64 rows use the BF16 tensor-core WY GDP scan (state stays fp32;
  measured 0.00376 output and 0.00314 state relative L2 on the 1,025-row parity case). Blocks below 64 rows keep the
  FP32 scan. The 100-chunk gate scores the default path with this scan against the self-reference; it does not
  isolate the scan's own rounding.
- **Vision scope.** `--vision dynamic` is the only accepted mode; `--vision-external` is refused. The flagship
  UD-Q8_K_XL pack carries `vision/mmproj` (Pixtral 30-layer ViT, 276 BF16 tensors, 3.31 GB). The checkpoint
  converter packs it only with `--vision`; the GGUF converter with `--mmproj`. The research notes still list encoder
  parity and known-answer image checks as GPU validation to run, and no vision quality gate is recorded.
- **100-chunk KLD and fixed-configuration greedy identity are measured; speed ABBA is not.** The 0.6.0 release gate
  ([`gates/m5-v060.md`](../../gates/m5-v060.md) B) measured the 23 GPU tests, the serve smoke, pinned greedy identity
  and the 100-chunk KLD. No ABBA speed run exists on the 0.6.0 build. The KLD base is a self-reference, not a full
  BF16 model.
- **`--kv int8` is refused**, `--shared-expert-arena` is not accepted, and the adaptive tier lacks QFN's dynamic
  resident spares ([QFN matrix](../mistral5-qfn-matrix.md)).
- **`--prefill-tc` is opt-in and lossy.** It uses one-term BF16 projections; on a 512-token prompt the first scored
  row measured KL 0.00315 and a different top-1 token. The default keeps split-BF16 projections and one-term
  grouped experts.

## Files map

| Path | What |
|---|---|
| [`src/models/mistral5/`](../../src/models/mistral5/) | `adapter.cpp`, `model.cpp`, `cpu_expert.cpp`, `vision.cpp`, `vision_cuda.cu`, `bf16x.cpp`, `kernels/` (MXFP4, MXFP8, GDP, indexer, FP8 cache, Q8_0 prefill, projections, router, KV gather, native IQ, sampler rows), `prefill/` (private `mmq_m5` copy) |
| [`src/models/mistral5/mistral5.cmake`](../../src/models/mistral5/mistral5.cmake) | `model_mistral5` and `mmq_m5` targets, 44 test targets; included only with `HALO_MODEL_MISTRAL5` |
| [`include/halo/models/mistral5/`](../../include/halo/models/mistral5/) | `options.hpp`, `kernels.hpp`, `fp8_cache.hpp`, `bf16x.hpp` and the other adapter headers |
| [`src/program/tokenizer/tekken.cpp`](../../src/program/tokenizer/tekken.cpp), [`pretok_mistral.cpp`](../../src/program/tokenizer/pretok_mistral.cpp) | Tekken v15 loader and Mistral pre-tokenizer |
| [`serve/models/mistral5.py`](../../serve/models/mistral5.py) | v15 template, thinking split, `[TOOL_CALLS]name[ARGS]` parser, `[IMG]` expansion; tests in `serve/tests/test_mistral5_dialect.py` and `test_mistral5_parser.py` |
| [`tools/convert/mistral5.py`](../../tools/convert/mistral5.py), [`mistral5_gguf.py`](../../tools/convert/mistral5_gguf.py) | checkpoint and GGUF converters; `tools/tokenizer.py` (Python Tekken), `tools/halo_card.py` (F8_E4M3) |
| [`tests/models/mistral5/`](../../tests/models/mistral5/) | CPU and GPU parity, draft, conversation store, parked cells and vision tests |
| [`docs/mistral5-performance.md`](../mistral5-performance.md), [`docs/mistral5-qfn-matrix.md`](../mistral5-qfn-matrix.md) | historical performance record and the comparison with Flash-Next |
| [`docs/internal/research/halo-mistral-2026-12/`](../internal/research/halo-mistral-2026-12/README.md) | 23 research notes: model plan, FP8 cache, MXFP8 math, GDP, MTP, parked cells and prefill |
| [`gates/sass-m5-compare.txt`](../../gates/sass-m5-compare.txt), [`gates/sass-m5-compare-funcs.txt`](../../gates/sass-m5-compare-funcs.txt) | SASS gate 1 records; raw hashes in `gates/sass-rc055*.txt` and `gates/sass-m5*.txt` |
| [`gates/m5-v060.md`](../../gates/m5-v060.md) | combined 0.6.0 GPU gate request, including the Mistral 5 KLD base generation |

## SASS gate record

Gate 1 compared `origin/main` built with `HALO_MODELS=qwen4exp;qwen35` against the Mistral 5 port built with
`HALO_MODELS=mistral5;qwen4exp;qwen35`. Objects: 107 identical, 0 differ, 0 gone, 41 new (all `mistral5*`, `mmq_m5*`
or test objects). Functions: 2,783 identical, 0 differ, 0 gone, 2,212 new. The records are
[`sass-m5-compare.txt`](../../gates/sass-m5-compare.txt) and
[`sass-m5-compare-funcs.txt`](../../gates/sass-m5-compare-funcs.txt); the full hash lists are
`sass-rc055.txt`, `sass-rc055.funcs.txt`, `sass-m5.txt` and `sass-m5.funcs.txt` under `gates/`.

## Not measured yet

- A 100-chunk KLD gate for the MXFP8 trunk (20-chunk screen only) and a gate that isolates the tensor-core WY GDP
  scan and one-term grouped experts from the rest of the default path.
- An ABBA speed run or any speed number on the 0.6.0 build; all numbers in `docs/mistral5-performance.md` are
  historical local observations and their build IDs are listed there.
- Scoring against the external `basalt-quality-v2` reference (no scorer on 0.6.0).
- Vision encoder parity and known-answer image checks on the card.
