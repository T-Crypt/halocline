# `branches/halo-mistral/`

**Local integration:** See the [RTX 4090 performance roadmap](../../docs/mistral5-performance.md) for measurements, precision tradeoffs and the next experiments.
The dated evaluations below describe individual builds, not the integrated baseline.

Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, Mistral AI, 2026-12-17) on Halocline's own forward. **Research and
unsupported.** This branch is not supported the way `main` is. The build is available: it compiles, converts the
checkpoint to a `.halo` pack, and serves text chat on one RTX 4090. `main` never writes in this folder.
Research model. Locally deployed as `nemochonk-5-nano` on the RTX 4090; no console release uses it.

## The model

Mistral 5 Nano Preview has 95.2B parameters and 6.7B active per token. Source:
<https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>, revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. Reference implementation:
<https://github.com/mistral/Mistral5-NemoChonk-Preview> (Mistral's vLLM fork, Apache-2.0).

| Property | Value |
|---|---|
| Architecture id | `mistral5` |
| Parameters | 95.2B total, 6.7B active |
| Sublayers | 72: 32 Gated DeltaProduct, 8 sparse MQA with a DSA indexer, 28 shortcut latent MoE, 4 dense FFN |
| Experts | 512 routed per MoE sublayer, top 10 plus 1 shared; latent width 768, expert hidden width 4096 |
| Residual | 3-stream wide residual, NoPE (no rotary position embedding) |
| Context | 262,144 native target (config allows 1,048,576); local service runs at 1,048,576 with BF16 KV via `--kv-host`; earlier measurements at 8,192 and 65,536 |
| Vocabulary | 262,144, Tekken v15 |
| Drafting | `--spec 4` verifies up to three MTP drafts with one anchor. `--spec 0` disables drafting. |
| Vision | Pixtral encoder; not packed |
| Licence | Mistral 5 Ecosystem Open-Weight License |

The checkpoint is 4 safetensors shards with 63.28 GB of tensor payload. [`PLAN.md`](PLAN.md) has the research, source
values, layer math and layout corrections measured from the checkpoint.

## What this branch adds

| Path | What |
|---|---|
| `src/models/mistral5/adapter.cpp`, `model.cpp`, `model.hpp` | registration, validation, geometry, Mistral pre-tokenizer, BF16 trunk weights in VRAM, layer-specific VRAM expert budgets, mapped experts section copies, 40-block forward, running-state checkpoints |
| `src/models/mistral5/kernels/mxfp4.cu` | routed expert w1 clamped ReLU^2 and weighted w2 sum over packed E2M1 + E8M0 blobs |
| `src/models/mistral5/kernels/ops.cu`, `include/halo/models/mistral5/kernels.hpp` | wide residual read/write, conv4 + SiLU, GDP recurrence, gated RMSNorm, LayerNorm, indexer scores, sparse MQA attention, BF16 cache stores, clamped ReLU^2, embedding gather |
| `serve/models/mistral5.py` | Mistral v15 dialect: template, thinking split, `[TOOL_CALLS]name[ARGS]` parser, `[IMG]` markers; registered in `serve/models/__init__.py` |
| `serve/server.py`, `serve/handler.py`, `serve/engine/modelfile.py` | Mistral template and tokenizer pack support |
| `src/program/tokenizer/tekken.cpp`, `pretok_mistral.cpp`, `bpe.cpp`, `unicode_flags.*` | Tekken v15 tokenizer, Mistral pre-tokenizer, Unicode flags |
| `src/program/serve/protocol.cpp` | loads `tokenizer/tekken.json` when a pack carries it |
| `tools/convert/mistral5.py`, `tools/convert/test_mistral5.py` | checkpoint to `.halo` pack, with tests |
| `tools/tokenizer.py`, `tools/test_tokenizer.py` | Python Tekken tokenizer and parity tests |
| `CMakeLists.txt`, `cmake/models.cmake`, `tools/check_model_layering.py` | builds `mistral5` as part of `HALO_MODELS` |
| `branches/halo-mistral/` | `PLAN.md`, this README, `examples/mistral5-text.json`, `examples/mistral5-text-bf16.json`, `examples/README.md`, `evals/2026-12-17/` |

The shared engine changes stay narrow: a tokenizer pre-tokenizer, Tekken loading in the protocol, the model build entry
and the layering check.

## Pack

Text-only pack on the reference machine:

    /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo

Size 55.879 GiB. `tools/convert/mistral5.py` streams the 4 shards into:

- `gguf`: 1193 non-vision, non-expert tensors copied as stored (BF16/F32, including the 112 `qscale_weight` tensors),
  9.61 GiB
- `experts`: 29 layers x 512 MXFP4 expert blobs of 3,342,336 bytes (28 target MoE layers in block order, then the MTP
  layer), 46.22 GiB
- `tokenizer/`: raw `tekken.json` (v15) plus `vocab.json`, `token_type.json`, `tokenizer.json`,
  `chat_template.jinja`
- `meta`, `experts.layout`

`tools/model_file.py verify` reports 10 sections, 0 bad. The converter's 14 synthetic tests pass. Sample tensor bytes
and the first expert blob match the source shards. The raw 59 GiB checkpoint stays at
`/mnt/models/hf/mistral-5-nano-preview` on aphotic.

## Build and run

```sh
cmake -S . -B build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5
ninja -C build-89 halocline
python3 tools/convert/mistral5.py \
    --checkpoint /path/to/NemoChonk-Nano-95B-A7B-Preview \
    --out Mistral-5-Nano-MXFP4-mtp.halo
build-89/bin/halocline serve Mistral-5-Nano-MXFP4-mtp.halo --python .venv/bin/python \
    --host 127.0.0.1 --port 8100 --max-context 8192 --no-grammar
```

- The converter reads `consolidated.safetensors.index.json`, `params.json` and `tekken.json` from `--checkpoint`.
- `halocline serve` runs the Python server from the source tree. It needs the packages in `requirements.txt`; `--python`
  picks the interpreter.
- `--no-grammar` is required in this build: `tool_form()` is empty, so the server parses Mistral's
  `[TOOL_CALLS]name[ARGS]{json}` calls but does not enforce a tool grammar.
- `--max-context 8192` matches the short profile. The local service uses 1,048,576 with `--kv bf16 --kv-host`; earlier remote entries used 65,536.

Example server configs: `examples/mistral5-text.json`, and `examples/mistral5-text-bf16.json` (a relative-path pack with drafting disabled; see `examples/README.md`).

Live service on the reference machine (2026-12-17): the Halocline console fleet entry `Halocline-Mistral-5-Nano`
(aliases `mistral5`, `mistral-5-nano`, `Mistral-5-Nano-95B-A7B-Preview`) in homelab
`reference/halocline/console-fleet.toml`. It runs on loopback port 8106 through Berth, behind the console at
`https://aphotic.tail2a8bb.ts.net:9785/v1`. Release copy: `/home/tcrypt/halocline/releases/halo-mistral-538cc49`.
Context 65,536, grammar off, text only. The measured profile below used 8,192; the live entry uses 65,536 so HADAL prompts fit. The earlier standalone test server on port 8100 and its tailnet proxy are
stopped. The engine holds 23.4 GiB of VRAM, so stop or switch it from the console before another GPU job.

## Short tests (RTX 4090, 2026-12-17)

Raw run notes: [`evals/2026-12-17/live-first-light.md`](evals/2026-12-17/live-first-light.md). Greedy, one row per
window, no MTP, BF16 K/V, context 8,192.

| Test | Result |
|---|---|
| Pack | 55.879 GiB text pack; `tools/model_file.py verify` 10 sections, 0 bad; 1193 trunk tensors 9.61 GiB; 29 x 512 expert blobs 46.22 GiB |
| Fit | 9.46 GiB BF16 trunk on the card plus 12.90 GiB expert cache (4,144 slots, 148 per layer); 725 MiB VRAM free with everything loaded |
| Chat, new prompt | "What is the capital of Italy? Answer briefly.", max_tokens 64: 25 prompt tokens in 1,138 ms (22.0 tok/s), 41 generated tokens in 1,914 ms (21.4 tok/s), answer "Rome.", HTTP 3.17 s; expert cache hit 83.1% |
| Thinking-budget wrap | Server closed the 40-token thinking budget; the next request reused 65 of 66 prompt tokens from a running-state checkpoint, read 1 token in 0 ms, generated 4 tokens in 114 ms (35.2 tok/s); hit 91.0% |
| Warm repeat | 41 generated tokens in 1,026 ms (39.9 tok/s), hit 88.9%; prompt read 643 ms (38.9 tok/s) |
| Multi-turn | 2+2 then 3+3: 35 prompt tokens in 1,680 ms (20.8 tok/s), 43 generated tokens in 1,824 ms (23.6 tok/s), answer "6" |
| Complex prompt | "Explain in two sentences why the sky is blue.", max_tokens 128: 81 generated tokens in 4,674 ms (17.3 tok/s), then 47 in 1,897 ms (24.8 tok/s) after the wrap-up; HTTP 13.4 s; hits 84.8% and 87.1% |
| Output check | `mistral-common` decodes the output as `[THINK]...[/THINK]` plus the answer; greedy tokens for the France prompt are identical before and after the VRAM expert cache was added |
| Server | OpenAI chat completions and Anthropic messages endpoints; reasoning split; prompt-cache checkpoints; tailnet host check |
| Tokenizer | Tekken v15 against mistral-common: 75,963 cases, 0 mismatches (7,963 fixed and 35,000 random); 15 Python tokenizer tests pass |
| Dialect and parser | 27 tests pass |
| Converter | 14 tests pass |
| Checks | `tools/check_model_layering.py` and `tools/check_cu_includes.sh` pass; no external BF16 KLD base exists for this model, so no KLD gate ran |

The expert cache hit rate is high on chat traffic because repeated prompts and top experts stay resident. A cold new
prompt reads mapped expert blobs from disk. Warm the pack into page cache before a throughput run:

```sh
dd if=/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo of=/dev/null \
    iflag=skip_bytes,count_bytes skip=50331648 count=49627004928 bs=64M
```

The live server started with the page cache warm.

## Limits of the first short tests

- **Speed:** 17 to 40 tok/s decode and 20 to 39 tok/s prefill on chat prompts. `main` models reach 130 to 260 tok/s.
  The gap comes from one-row windows, token-by-token prefill and `--spec 0`.
- **MTP:** the pack carries the MTP layer and experts; the runtime runs one row per window. Wiring the 3-token drafter
  is the largest decode lever.
- **Batched prefill:** prompt tokens run through the single-row path, so long prompts are slow.
- **Caches:** BF16 K/V and FP32 indexer scores. The reference uses FP8 K/V (528-byte rows) and an FP8 indexer cache
  (132-byte rows). The branch does not run 262K; the plan estimates 1.57 GiB for 262K KV and indexer caches.
- **Vision:** the 3.31 GiB Pixtral encoder is not packed; `--vision` is refused.
- **Conversation parking:** only running-state checkpoints for GDP and conv state exist. Prompt-cache checkpoints work
  in-session; `save_cells` and `restore_cells` do not.
- **Grammar and tools:** the live server runs `--no-grammar`; `tool_form()` is empty. The dialect parser handles
  Mistral's tool-call format.
- **Quality:** no external BF16 KLD base exists for this model on this engine. Checks cover tensor verification,
  coherent outputs, layer math review and greedy identity before and after the expert cache.

## Speed runtime changes (2026-12-17, `halo-mistral-speed`)

Worktree `/home/tcrypt/wt-halo-mistral-speed`, branch `halo-mistral-speed`. Build/test done on omarchy; GPU
validation on the 4090 is left to the main agent.

- **MTP drafter wired:** `--spec 2..4` (default planned 4 when the pack carries `mtp_linear.weight`; pass `--spec 0` for the
  old path). The session loads the `mtp_layers.0.*` non-expert tensors from the `gguf` section, uses expert ordinal 28
  from the `experts` section, keeps its own BF16 sparse-MQA K/V and indexer K caches, fills them from the target's
  normed hidden rows during prefill and accepted windows, and drafts 1..3 tokens through the MTP trunk, sparse MQA,
  indexer, shortcut latent MoE and shared/untied head. Drafts are verified by the target window through the shared
  `ModelSession::draft_begin`/`draft_end`/`decode_window` path; greedy output is checked against `--spec 0` on the
  card.
- **Embeddings:** the input table stays mapped from the pack. Each session stages only the requested rows in pinned memory.
  The target and [draft history](MTP-HISTORY.md) share the device copy until the next block.
- **Draft vocabulary:** the drafter keeps the first 32,768 embedding rows on the GPU by default.
  `--draft-vocab FILE` selects strictly ascending int32 token IDs for both draft embeddings and head rows.
  Draft steps use compact row numbers. `draft_end` returns token IDs. The target always verifies against the full output head.
- **Batched rows:** `prefill_chunk` and `decode_window` use the same forward pass. Verification uses one to four rows.
  BF16 projections reduce eight-by-eight tiles in the same order as single-row decode.
  The [indexer](TILED-INDEXER.md) ranks up to 128 rows together.
- **Checks run:** `ninja halocline` (Release, sm_89, CUDA 13.5), `mistral5_draft_vocab_test` (CPU, pass),
  `tools/check_model_layering.py` and `tools/check_cu_includes.sh` pass. GPU validation pending: greedy identity
  `--spec 0` old vs new, `--spec 4` vs `--spec 0`, acceptance and speed at 8K/64K/262K, MTP memory fit.

## Vision and MXFP8 trunk (2026-12-17)

Added on `halo-mistral-vision` (build `/var/tmp/halo-mistral-vision-build`, no GPU validation yet):

- **Vision pack:** `tools/convert/mistral5.py --vision` writes the 3.31 GiB Pixtral encoder as the `vision/mmproj`
  section: a GGUF v3 `clip` projector (projector type `pixtral`) with the 276 BF16 tensors in checkpoint names,
  the Pixtral hyper-parameters (patch 14, merge 2, 30 layers, hidden 2048, FFN 6144, 16 heads, max side 1540,
  projection 3072, RoPE theta 10000) and the CLIP mean/std. Without `--vision` the converter still writes the
  text-only pack (unchanged layout). `verify_pack` re-reads the section and compares every tensor to its source.
- **Vision runtime:** `src/models/mistral5/vision.{hpp,cpp}` and `vision_cuda.cu` implement mistral-common's
  `_image_to_num_tokens` grid, area resize, CLIP normalization, raster patchify, the 30-layer Pixtral ViT (2D RoPE,
  RMSNorm 1e-5, SwiGLU), `pre_mm_projector_norm`, `patch_merger` 8192->2048, and `vision_language_adapter`
  2048->3072 with GELU tanh. Weights are read from the pack's mmap and uploaded one layer at a time into a ~110 MiB
  device buffer; the ~420 MiB workspace is allocated for an image and freed by `images_done`. The prompt expands one
  `[IMG]` marker into `nx*ny` `[IMG]` pads with `[IMG_BREAK]` per row and `[IMG_END]` on the last row
  (`serve/service.py::_expand_images`, `serve/engine/vision.py::encode_detailed`); the engine feeds embedding rows at
  the pad token positions and runs the break/end tokens through the text path (`session_engine.cpp` Block positions).
  `--vision dynamic` is the only accepted mode (`in_engine_vision = True`; `--vision-external` is refused by the
  adapter). Text-only default is unchanged. Known-answer images and a client:
  `branches/halo-mistral/examples/vision/{red_square,three_bars}.png`,
  `python3 branches/halo-mistral/examples/mistral5_vision_check.py http://127.0.0.1:8100`.
- **MXFP8 trunk:** `--trunk mxfp8` quantizes the 112 `qscale_weight` pairs (attention q/k/v/o of the 8 sparse layers,
  indexer `wq_b`, dense FFN w1/w2, shared experts w1/w2, and the MTP pairs) with the reference formula
  `scaled = clamp(weight_bf16 / qscale_f32, -448, 448)`, E4M3 RNE code, UE8M0 exponent byte from the F32 scale
  ((bits >> 23) & 0xff). The pack stores the codes as GGUF type 44 (`F8_E4M3`) under the original `.weight` name and
  the scale bytes as type 24 (`I8`, encoding `ue8m0_u8`) under `.qscale_weight`; `meta.trunk` records the format and
  sizes. The default `--trunk bf16` keeps the original pack format; use a separate output file for the MXFP8 pack.
  The engine keeps the E4M3 codes and UE8M0 bytes in VRAM and multiplies them in `kernels/mxfp8.cu::mxfp8_proj`
  (fp32 activations; no activation quantization). `verify_pack` re-quantizes every pair from the checkpoint and
  compares both tensors.
  - Real checkpoint check: all 112 `qscale_weight` tensors are positive powers of two (0 invalid); the first 4 rows
    of `layers.12.attention.wk.weight` + its qscale matched an independent scalar reference byte for byte.
  - Pack commands (run on omarchy; keep the existing text-only pack untouched):
    ```sh
    python3 tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
        --out Mistral-5-Nano-MXFP4-mtp-vision.halo --vision
    python3 tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
        --out Mistral-5-Nano-MXFP4-mtp-mxfp8.halo --trunk mxfp8
    python3 tools/convert/mistral5.py --checkpoint /mnt/models/hf/mistral-5-nano-preview \
        --verify Mistral-5-Nano-MXFP4-mtp-mxfp8.halo
    ```
  - Quality: no accuracy is claimed. No external BF16 KLD base exists for this model (llama.cpp has no Mistral 5
    support). The official gate command, once a llama.cpp `_logits_` base exists, is:
    ```sh
    build/bin/halocline-bench --model Mistral-5-Nano-MXFP4-mtp-mxfp8.halo --quality 100 \
        --kld-base mistral5-bf16-base.kld -- --max-context 4096
    ```
    Until then the diagnostic compares the two packs' greedy logits on one prompt (row 0 is the strict same-input
    distribution distance; later rows follow each pack's own continuation):
    ```sh
    build/bin/halocline generate --model Mistral-5-Nano-MXFP4-mtp.halo --tokens-file PROMPT.ids \
        --max-new 16 --max-context 8192 --greedy --diag-logits bf16.logits
    build/bin/halocline generate --model Mistral-5-Nano-MXFP4-mtp-mxfp8.halo --tokens-file PROMPT.ids \
        --max-new 16 --max-context 8192 --greedy --diag-logits mxfp8.logits
    python3 branches/halo-mistral/examples/mxfp8_logit_diff.py bf16.logits mxfp8.logits 262144
    ```
    Keep every eval output under `branches/halo-mistral/evals/<date>/`; do not delete eval artifacts or bases.
- **Checks run here:** converter tests 17 pass; `serve.tests.test_mistral5_dialect`, `test_vision_cache`,
  `test_modelfile`, `test_lazy_vision`, `test_tool_result_images`, `test_mistral5_parser` pass; `halocline`,
  `halocline-bench`, `halocline-probe`, `halocline-vision` build on omarchy with `HALO_MODELS=mistral5` (Release,
  sm_89, CUDA 13.5); `tools/check_model_layering.py` and `tools/check_cu_includes.sh` pass. GPU validation (encoder
  parity, vision answers, MXFP8 logits/KLD, VRAM peak, text speed) is still required on aphotic.

## Research follow-up (2026-12-17, after RESEARCH-speed-quality-attention-vision.md)

- **Vision preprocessing parity:** the Pixtral preprocessor now composites RGBA on white and resamples the float32
  RGB image with a separable area (box) filter before CLIP normalization, matching mistral-common's
  `transform_image` data path (`cv2.resize(..., INTER_AREA)` on float32). OpenCV is not installed in
  `/home/tcrypt/.venvs/mistral5` (no `cv2`; Pillow 13.0.0 is present), so a parity run needs a separate reference venv
  with opencv; `cv2.INTER_AREA`'s upscale branch is the main remaining difference to check. The `fit_size` grid was
  checked against mistral-common `_image_to_num_tokens` on 1x1, 14x14, 28x28, 1540x1540, 1540x28, 28x1540, 333x777,
  168x168, 336x168 and 500x3000 (all match: e.g. 333x777 -> 12x28 canvas 336x784; 1540x1540 -> 55x55).
- **Pack projector string:** the section is `vision/mmproj` GGUF v3 `clip` with `clip.projector_type="pixtral"`
  (the research note proposed `pixtral_patch_merge`; the in-engine Pixtral encoder matches `"pixtral"`).
- **Isolation from mainline:** the shared Pixtral layout path is gated by `ModelSession::images_spread()` (default
  false; true only for Mistral5), so Qwen3-VL/Qwen35 keep the contiguous pad-run `prepare_image` error and expansion.
  The shared `encode_detailed`/`_expand_images` grid path only runs when a dialect defines `image_break` and
  `image_end` (Mistral5 only). `--vision dynamic` is selected by `Mistral5.in_engine_vision = True`.
- **KLD gate against the frozen 46cb91a self-reference base:** the main agent freezes the base at
  `/mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld` (section 3.2 of the research note).
  Score the control BF16 pack and the MXFP8 pack with the same base, T=1, flags `--spec 0 --kv bf16`, pinning the
  power limit and expert placement, and keep every row/log/report:
  ```sh
  python3 tools/ppl_gate.py --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
      --base /mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld \
      --out branches/halo-mistral/evals/2026-12-17/quality-mxfp8-control \
      --chunks 100 --t 1 --engine-bin build/bin/halocline -- --spec 0 --kv bf16
  python3 tools/ppl_gate.py --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp-mxfp8.halo \
      --base /mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld \
      --out branches/halo-mistral/evals/2026-12-17/quality-mxfp8-weight-only \
      --chunks 100 --t 1 --engine-bin build/bin/halocline -- --spec 0 --kv bf16
  python3 tools/ppl_gate.py --diff \
      branches/halo-mistral/evals/2026-12-17/quality-mxfp8-control/rows.tsv \
      branches/halo-mistral/evals/2026-12-17/quality-mxfp8-weight-only/rows.tsv
  ```
  or the same runs through `build/bin/halocline-bench --quality 100 --kld-base BASE --quality-t 1 -- --spec 0 --kv bf16`.
  Notes: `tools/ppl_gate.py`/`greedy_identity.pinned_flags` must stop adding `--adapt-swaps 0` for `mistral5`
  (research section 7.1), and a Mistral5 KLD base exists only as the frozen BF16-trunk + MXFP4-expert self-reference,
  not a true BF16 model. The current MXFP8 engine path is arm W (weight-only: E4M3 codes dequantized with per-32
  E8M0 scales against fp32 activations); arm WA (dynamic block-32 E4M3 activation quantization) is not implemented.
  Do not delete bases, rows.tsv, logs, or eval artifacts.

## Performance paper (2026-12-18)

[`NEMOCHONK-4090.md`](NEMOCHONK-4090.md) explains why NemoChonk runs at 17-41 tok/s decode and 20-39 tok/s
prefill on the 4090, compares bytes read per token with QFN, and ranks branch fixes. The paper records measured
inputs from `evals/2026-12-17/validation.md` and marks computed estimates.

[`PR-PLAN-2026-12-18.md`](PR-PLAN-2026-12-18.md) records the review verdicts for the 21 open Mistral PRs
and their landing order.

## Fast Mistral prefill

Mistral5 uses the quality-preserving split-BF16 tensor-core prefill on blocks above the small-block thresholds; exact prefill runs automatically below them. There is no separate long-prompt precision flag.

```sh
build/bin/halocline --serve --model PACK.halo --max-context 65536 --spec 4
```

- The split-BF16 path reports `proj=bf16-tc-split` and is not reported lossy. Projections split FP32 activations into two BF16 terms; grouped experts split them into three. Both accumulate tensor-core products in FP32. Unpack MXFP4 weights to exact BF16 values with one thread per 32 values. Consecutive projections that share an input reuse its BF16 split; the cache is invalidated when a cached buffer is overwritten. The clamped-ReLU² kernel writes rounded BF16 bits directly for dense and shared-expert w2 inputs. w2 uses the reference's already BF16-rounded activation. It also uses the parallel FP32 GDP scan with next-row prefetch, fused conv-plus-Q/K-normalization for tensor prefill, and the split-query BF16 indexer. Prompt sparse-attention slices with at least 32 rows and `k >= 512` use an FP32 online-softmax kernel; decode and short slices keep the bitwise tile kernel.
- Kernel checks give relative L2 `2.0e-7` for grouped MoE against the exact grouped path and `2.6e-6` for the split projection. The online sparse-attention kernel is within `1.1e-6` absolute and `3.0e-5` relative of the per-head reference. On AVX-512 hosts, grouped-MoE experts excluded from VRAM residency (prompt blocks and decode windows) also run on host workers while the GPU computes resident experts; the CPU expert path's relative L2 is `1.0e-7` against the GPU exact path. Summation order differs, so deterministic logits can change where exact block or kernel order also changes; use exact mode when bitwise identity is required.
- On the 4,096/14,852-token document prompts at context 65,536, `--spec 0`, `--kv bf16`, with CPU expert assist: earlier exact control 4,952/17,953 ms, split-BF16 1,592/3,297 ms. Sparse attention, GDP scan, split reuse, direct BF16 activation and CPU expert scheduling changes reduce the fast prompt time by about 16% at 14,852 tokens.
- CPU expert assist uses the shared `auto_pool_workers` topology sizing. `HALO_MISTRAL_CPU=0` disables it and `HALO_MISTRAL_CPU_MS` overrides the per-layer host-work budget.
- Decode retains its arithmetic, but changed prompt state can change the answer.
- Automatic sizing allows up to 16,384 rows for one slot and 2,048 rows with more than one batch slot. Larger blocks leave fewer GPU expert slots.
- `HALO_MISTRAL_PREFILL_ROWS` overrides the block size (8 to 16,384). Check the startup allocation before comparing throughput.
- With `--batch N`, startup reserves every session's fixed VRAM, then allocates one shared VRAM expert cache and, with `--kv-host`, one shared prefix-staging buffer. Every slot keeps its own KV, indexer and per-session scratch. Four slots fit at 16K/64K BF16, 64K/1M FP8 with `--kv-host`, and 1M BF16 with `--kv-host` only with a small cache. Slot windows decode one session at a time.
- At 1,048,576 context on a 24 GiB RTX 4090, `--kv bf16 --kv-host` pins 9.00 GiB of target and MTP K/V, keeps BF16 indexers in VRAM, and leaves about 2,400 expert slots (7.5 GiB) and an 8,192-row automatic prefill block. BF16 without `--kv-host` falls to about 550 slots and a 256-row block; FP8 KV uses less VRAM but has FP8 KV precision.
- `--resident-experts` uses the shared `FileExpertSource` resident mechanism that QFN uses: it copies the complement of the planned per-layer VRAM slots (12,409 of 14,848 experts, 38.63 GiB at the deployed 1M geometry) into page-locked RAM, ranked by `--expert-profile` or router bias, and keeps what fits when RAM is short. `--resident-budget-gib N` caps it; `--resident-cpu-experts --mmap-experts` keeps it pageable.

## Mistral prefill and decode

- `--kv-host` keeps the eight target sparse-layer K/V caches and the MTP K/V cache in pinned host RAM. The BF16 and FP8 indexer caches stay in VRAM. BF16 pins two 512-byte K/V planes per cell; FP8 pins one 528-byte row; the MTP cache stays BF16. Selected rows gather into per-row VRAM scratch segments for up to four rows per batched attention call. When a prompt chunk or short window selects more cells than its prefix, one layer's prefix is staged into VRAM instead. The staging buffer is 1 GiB for BF16 and 528 MiB for FP8 at 1,048,576 cells; batch slots share it. Arithmetic is unchanged. Conversation cell parking is off in host mode.
- [GDP](GDP-WINDOW.md) uses five launches per exact multi-row block. Only verification saves intermediate states.
- BF16 attention batches causal rows. Short prefixes skip query ranking but still write all index keys.
- The first six MoE layers and the drafter receive larger cache budgets when space permits. Each cached layer retains at least ten slots.
- The session stages mapped experts in three pinned buffers (9.56 MiB total). A worker copies the second half while the caller stages and submits the first. Already pinned experts transfer directly.
- Exact prompt kernels reuse each decoded MXFP4 weight across four consecutive selections when all four reference the same expert.
- [Expert scheduling](LAYERWISE-PREFILL.md) overlaps uploads with computation. Verification processes cache hits first.
- GDP, sparse attention and expert kernels reuse temporary space on the compute stream. Saved states and upload destinations stay separate.
