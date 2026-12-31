# halo-mistral: Mistral 5 Nano (NemoChonk 95B-A7B-Preview) in Halocline

Plan written 2026-12-17. Worktree: `/home/tcrypt/wt-halo-mistral`, branch `halo-mistral`, cut from
`origin/main` at `c0a8069`. The release 0.5.2 session works in `/var/tmp/halo-release/0.5.2`; this branch touches
neither that worktree nor `release/0.5.2`.

Status: research and plan only. No code or downloads yet.

## 1. Sources

- Model card and files: <https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>, revision
  `9cd610c3f4de49ebdaed5ca745acee74757713d6`, released 2026-12-17. Checkpoint is 4 safetensors shards,
  `consolidated.safetensors.index.json` (60,861 tensors), `params.json`, `tekken.json`, `LICENSE.md`.
- Reference implementation: <https://github.com/mistral/Mistral5-NemoChonk-Preview> (Mistral's vLLM fork, Apache-2.0).
  The model code is under `vllm/models/mistral/mistral_large5/nvidia/`, config under
  `vllm/transformers_utils/configs/mistral.py`, layer pattern in `vllm/models/mistral/common/layer_pattern.py`,
  dialect/parser in `vllm/parser/mistral.py` and `vllm/tool_parsers/mistral_tool_parser.py`.
- Tokenizer and chat template: `tekken.json` v15 in the checkpoint, and mistral-common 2.0.0rc1
  (<https://github.com/mistralai/mistral-common>), including `tests/data/chat_templates/v15_*.jinja` and the v15
  expected outputs.
- Local facts: `params.json`, `tekken.json`, and the safetensors headers were read directly. Tensor bytes below are
  sums of the safetensors header offsets.

## 2. Model facts

### What it is

Mistral 5 Nano Preview: 95.2B total, 6.7B active, mixture of experts with 512 routed experts (top 10) plus 1 shared
expert per MoE sublayer. Trained with NVIDIA through the Nemotron Coalition. 1M token context, text and image input,
reasoning effort low/high/max, built-in 3-token MTP drafter. License: Mistral 5 Ecosystem Open-Weight License
(modified MIT; MaaS and over-$1B revenue clause).

Checkpoint storage by component (safetensors payload, 63.28 GB with qscale tensors):

| Component | Params | Bytes | Storage |
|---|---:|---:|---|
| Routed experts, 28 layers x 512 | 47.92B | 47.92 GB | MXFP4 codes + E8M0 scales, packed per expert |
| MTP routed experts, 1 layer x 512 | 1.71B | 1.71 GB | MXFP4, same packing |
| GDP layers, 32 | 1.97B | 3.95 GB | BF16 (no `qscale_weight`) |
| Embeddings + untied LM head, 262,144 x 3,072 each | 1.61B | 3.22 GB | BF16 |
| MoE projections, shared experts, routers, norms (28 layers) | 0.88B | 1.76 GB | BF16; shared experts have `qscale_weight` |
| Dense FFN layers, 4 | 0.30B | 0.60 GB | BF16 with `qscale_weight` |
| Sparse MQA layers, 8, and indexers | 0.23B | 0.46 GB | BF16 with `qscale_weight` |
| MTP non-expert weights | 0.08B | 0.16 GB | BF16, some with `qscale_weight` |
| Vision encoder (Pixtral 30-layer ViT) | 1.65B | 3.31 GB | BF16 |
| `qscale_weight` block scales (F32) | 0 | 0.16 GB | F32, 112 weight matrices |

Total tensor payload is 63,283,851,710 bytes; the HF repository reports 63,357,639,373 bytes used storage.
Every expert blob is 3,342,336 bytes: w1 codes 4096 x 384, w1 scales 4096 x 24, w2 codes 768 x 2048, w2 scales
768 x 128. MXFP4 is E2M1, low nibble for the even value, with one E8M0 byte per 32 values (0.53125 bytes per weight).

Active bytes per token, if the trunk stays BF16 and the experts stay MXFP4 as stored:

- Routed experts: 10 experts x 28 layers x 3,342,336 bytes = 0.936 GB.
- Trunk: 8.42 GB per token (head 1.61 GB, GDP projections 3.95 GB, shared experts and MoE projections 1.76 GB,
  dense FFN 0.60 GB, sparse attention 0.46 GB, small items). The embedding table is a lookup, not a full read.
- Total: 9.36 GB per token of active weights. Converting the 112 matrices that carry `qscale_weight` to their
  reference MXFP8 block-32 form would cut the trunk to 7.22 GB and the total to 8.16 GB per token.

### Architecture

`params.json` describes 72 sublayers, not 72 transformer blocks. `hybrid_layer_pattern` is
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`:

- `M` (32): Gated DeltaProduct linear attention.
- `*` (8): Sparse MQA full attention, at sublayers 5, 12, 21, 30, 39, 48, 57, 64. Every one owns a DSA indexer.
- `E` (28): shortcut latent MoE feed-forward.
- `-` (4): dense FFN, at sublayers 1, 3, 69, 71.

Weight names `layers.N.*` use the sublayer index N from this pattern. The model has no positional encoding: no
RoPE in GDP, sparse MQA or MTP.

Wide residual:

- 3 streams of width 3072. The input embedding is repeated into all three.
- Each sublayer has a reader (sigmoid-weighted mix of the 3 streams, then RMSNorm) and a writer
  (`out = stream * retention + update * write`), with `retention = 1 - 0.1 * sigmoid(-retention_logit)` and
  `write = 2 * sigmoid(write_logit)`. Logits are 3 F32/BF16 values per connection.
- Attention sublayers own `attention_connection.*`, FFN sublayers own `ffn_connection.*`, MoE sublayers also own
  `shortcut_moe_reader.read_logit`, and the model ends with `wide_residual_readout.read_logit` and RMSNorm.
- Reference files: `wide_residual.py`, `model.py` (`MistralLarge5DecoderLayer`, `MistralLarge5Model`).

GDP (Gated DeltaProduct, 32 layers), from `gdp.py`:

- 24 key/query heads, head_k_dim 128, 24 value heads, head_v_dim 64, 3 Householder updates, conv width 4.
- Input projection `wqkv_gate`: hidden 3072 -> q 3072 + k 9216 (24 x 3 x 128) + v 4608 (24 x 3 x 64) + output gate
  1536. Separate stored tensors `wq`, `wk`, `wv`, `wo_gate`; conv weights `q_conv1d`, `k_conv1d`, `v_conv1d`
  (channel, 4), SiLU after the causal depthwise conv.
- Decay and beta projection `w_decay` (24) and `w_beta` (72), BF16; `A_log` and `dt_bias` (24) BF16; in fp32
  `g = -exp(A_log) * softplus(decay + dt_bias)` and `beta = sigmoid(beta_logits)` (no decay lower bound).
- q and k are L2-normalized per head inside the recurrence; q is scaled by `128^-0.5`. The token's decay applies
  once before the first Householder update, then 3 delta-rule updates `S += beta_i * (v_i - S k_i) k_i^T`, then the
  output is read with q on the last update. State is 24 x 64 x 128 fp32 per sequence per layer (786 KB; 24 MB for
  32 layers). Conv history is 3 taps over 16,896 channels per layer.
- Output: RMSNormGated with group size 64, SiLU gate, then `wo` 1536 -> 3072.
- Reference FLA calls set `use_qk_l2norm_in_kernel=True` and scale `q.shape[-1] ** -0.5`.

Sparse MQA (8 layers), from `sparse_mqa.py` and `indexer.py`:

- 16 query heads x 256, 1 KV head x 256, NoPE, scale `256^-0.5`. Output `wo` 3072 x 4096.
- Each query token attends to the top 2,048 positions chosen by its layer's DSA indexer.
- Indexer: input LayerNorm(3072, eps 1e-6), `wq_b` 512 x 3072 (4 heads x 128), `wk` 128 x 3072, `k_norm`
  LayerNorm(128, eps 1e-6), `weights_proj` 4 x 3072. Score is the weighted sum over 4 heads of
  `relu(q_h . k)` with `weights_scale = 128^-0.5 * 4^-0.5 = 1/32`; q and k are FP8 E4M3 with UE8M0 scales and
  1e-10 amax floors. Indexer K cache row: 132 bytes (128 FP8 values + 4-byte scale) per token per layer.
- Reference KV cache is `fp8_ds_mla`: 528-byte rows of K E4M3(256) + V E4M3(256) + 4 fp32 power-of-two scales,
  one per 128 values (K and V groups). MTP uses BF16 KV (1,024 bytes/token) with an FP8 indexer.

MoE (28 layers) and dense FFN, from `moe.py`, `mlp.py`, `model.py`:

- Latent shortcut MoE. Router input is the block-input wide-residual shortcut read, mixed and RMSNormed by
  `shortcut_moe_pre_norm`; router `gate` is 512 x 3072 with fp32 logits.
- Routing: `scores = sigmoid(logits)`, keys = `scores + router_biases` (bias in score space), top 10 keys, weights =
  selected scores renormalized to 1, then times `routed_scale = 3.16`.
- Routed path: `routed_expert_down_proj` 3072 -> 768, then each expert is w1 (4096 x 768) -> clamped ReLU^2 ->
  w2 (768 x 4096), weighted sum in latent 768, `routed_expert_norm` RMSNorm(768), `routed_expert_up_proj`
  768 -> 3072. Hidden width 4096, latent 768.
- Clamped ReLU^2: `clamped = 16 * tanh(x / 16)` rounded to the activation dtype, then `relu(clamped)^2` (pin the
  exact rounding point against `moe.py:clamped_relu2`).
- Shared expert: full width 3072 -> 4096 -> 3072 with the same activation, one per MoE layer. Dense FFN sublayers are
  3072 -> 12288 -> 3072 with the same activation.
- Routed and shared outputs are summed and written to the FFN wide residual connection.

MTP drafter, from `mtp.py` and `config.get_mistral_large_5_mtp_config`:

- `mtp.n_layers = 1`, `depth = 3`, `is_moe = true`, `shortcut_moe = true`, `norm_strategy = megatron`. One shared
  layer is run 3 times sequentially to propose 3 tokens. The target verifies a 4-row window, so Halocline's
  `--spec 4` is the direct match.
- Input: `norm_e(embed(input_ids))` and `norm_h(hidden_states)` concatenated 6144 -> 3072 by `mtp_linear`, then one
  decoder layer (input norm, sparse MQA with its own indexer, residual add, post-attention norm, shortcut latent
  MoE with `shortcut_moe_pre_norm`, residual add, `mtp_norm`). It reuses the target embeddings and LM head.
- Weights: MTP non-expert 0.16 GB, 512 MXFP4 routed experts 1.71 GB, indexer and sparse MQA tensors present.

Vision (optional phase, from `pixtral.py` and `params.json`):

- Pixtral ViT: patch conv 14x14 -> 2048, RMSNorm eps 1e-5, 30 layers, 16 heads, hidden 2048, intermediate 6144
  SwiGLU (`w1` gate, `w3` up, `w2` down), 2D RoPE (theta 10000), RMSNorm before attention and FFN.
- Spatial merge 2x2 (`patch_merger.merging_layer` 8192 -> 2048), `pre_mm_projector_norm`,
  `vision_language_adapter` w_in 2048 -> 3072, GELU tanh, w_out 3072 -> 3072.
- Image tokens: `[IMG]` id 10, `[IMG_BREAK]` id 12, `[IMG_END]` id 13. Input image max side 1540, patch 14,
  spatial merge 2.
- 3.31 GB BF16. It does not fit beside the text trunk and expert cache. Plan: text-only pack first; vision weights
  read from the pack on demand or held in page-locked RAM a layer at a time, as the Inkling 2 branch did.

Tokenizer and chat, from `tekken.json` v15 and mistral-common:

- `tekken.json` holds `config.pattern` (Tekken regex pretokenizer), 261,144 BPE entries with base64 token bytes and
  ranks, and 1,000 special tokens. Regular token ids are `1000 + rank` (1000..262143); special token ids are their
  ranks 0..999.
- Key special ids: `<unk>` 0, `<s>` 1, `</s>` 2, `[INST]` 3, `[/INST]` 4, `[AVAILABLE_TOOLS]` 5,
  `[/AVAILABLE_TOOLS]` 6, `[TOOL_RESULTS]` 7, `[/TOOL_RESULTS]` 8, `[TOOL_CALLS]` 9, `[IMG]` 10, `[IMG_BREAK]` 12,
  `[IMG_END]` 13, `[SYSTEM_PROMPT]` 17, `[/SYSTEM_PROMPT]` 18, `[TOOL_CONTENT]` 19, `[ARGS]` 32, `[CALL_ID]` 33,
  `[THINK]` 34, `[/THINK]` 35, `[MODEL_SETTINGS]` 36, `[/MODEL_SETTINGS]` 37.
- The v15 chat template: `<s>`, system as `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, tools as
  `[AVAILABLE_TOOLS][json][/AVAILABLE_TOOLS]` and `[MODEL_SETTINGS]{"reasoning_effort":"..."}[/MODEL_SETTINGS]`
  emitted before the first user message, user as `[INST]...[/INST]`, assistant text/thinking and
  `[TOOL_CALLS]name[ARGS]{json}` calls (no call id in v13+), tool results as `[TOOL_RESULTS]...[/TOOL_RESULTS]`,
  assistant turn ends with `</s>`. Thinking is `[THINK]...[/THINK]`.
- `model_settings_builder.reasoning_effort`: values `low`, `high`, `max`, default `high`, `accepts_none: true`.
  The HF card says default high; the fork README says the server default is low when omitted. The tokenizer builder
  is the authority for the template. Record the discrepancy in the branch README.
- Recommended sampling: temperature 1.0, top_p 1.0, min_p 0.005. `unemb_logits_in_fp32: true` (head logits fp32).

## 3. Fit on this machine

Machine: aphotic has an RTX 4090 (24,564 MiB VRAM), 64 GB RAM (i9-14900K, 24 cores, 32 threads), and
`/mnt/models` with 457 GB free. The root filesystem has 83 GB free, so all model files go under `/mnt/models`.

Budget for a text-only pack, exact BF16 trunk, MXFP4 experts:

| Item | GiB |
|---|---:|
| Trunk weights (BF16, no vision, no MTP) | 9.33 |
| KV + indexer caches at 262,144 tokens: target KV 1.03, target indexers 0.26, MTP KV 0.25, MTP indexer 0.03 | 1.57 |
| GDP running state per sequence (fp32, 32 layers) plus conv history | 0.03 |
| VRAM reserve, CUDA graphs, workspaces and staging | 1.5-2.0 |
| Free for the VRAM expert cache | about 10-11 |
| Target experts kept in page-locked RAM (the rest of 44.6 GiB) | about 34 |
| MTP experts (1.6 GiB) plus MTP non-expert weights (0.15 GiB) | 1.7 |

Consequences:

- All 46.2 GiB of expert blobs fit in VRAM plus page-locked RAM. No expert stays on the SSD.
- About 3,200-3,500 of the 14,336 target expert blobs fit in VRAM (22-25% of slots at 262,144 tokens). Adaptive
  routing skew can raise the hit rate; measure it. If the MTP experts stay in RAM, the target cache keeps all slots.
- RAM: about 34-36 GiB pinned experts plus 2 GiB reserve and host buffers fits in 64 GB with room.
- Pack with BF16 trunk: 10.0 GB trunk + 49.6 GB experts + 0.16 GB scales + tokenizer/meta, about 60 GB. Vision adds
  3.31 GB. Raw checkpoint is 59.0 GiB. Both fit on `/mnt/models` with room to keep the raw checkpoint until the
  pack verifies.
- 1M context would need about 6.3 GiB of KV/indexer caches and would cut the VRAM expert cache to about 5 GiB.
  Serve 262,144 first. Treat 1M as a later profile.

## 4. Branch shape

Branch conventions: `main` stays untouched; branch files live under `branches/halo-mistral/`; the branch README lists
the engine changes the model needs. Use port 8100 for the branch (8092-8099 are taken by main and other branches).

Architecture id: `mistral5`. Planned files:

- `branches/halo-mistral/README.md` (model, weights, engine changes, run lines, measurements, not-done list),
  `branches/halo-mistral/PLAN.md` (this file), `branches/halo-mistral/evals/`, `branches/halo-mistral/examples/`.
- `include/halo/models/mistral5/` and `src/models/mistral5/`:
  - `adapter.cpp`, `meta.hpp`: validation, geometry, tokenizer spec, token names, tool form, flags (`--kv`, `--spec`),
    `planned_spec` default 4 when the pack carries MTP.
  - `model.cpp`, `session.cpp`: `ModelAdapter::load()` returning a `LoadedModel`, and a `ModelSession` like Inkling
    2's. This gets the shared server, draft policy, conversation cache, vision hooks, bench and probe paths without
    copying the 30k-line Qwen-specific `run_engine` runtime. If the shared session path limits overlap or batch
    serving later, move the hot loop inside the session rather than forking the server.
  - `weights.cpp`: pack reader and tensor placement; trunk to VRAM; expert cache through `core::ExpertCache`;
    remaining experts to page-locked RAM through the shared `ExpertSource`/`FileExpertSource`/resident arena helpers.
  - `experts.cpp`: Mistral expert tiers and routing; reuse `ExpertCache`, `HostPlan`, `ExpertPool` scheduling and
    the adaptive tier logic patterns from `src/models/qwen4exp/serve/tiers.cpp`.
  - `kernels/` (one `.cu` per kernel, no `.cu` includes):
    - `wide_residual.cu`: stream init (repeat embed), read/mix + RMSNorm, write/retain, final readout.
    - `mxfp4.cu`: GPU MXFP4 decode plus GEMV for 1..4-row windows and dequant-to-FP16/BF16 GEMM tiles for prompt
      chunks. Ada has no native FP4 tensor cores.
    - `gdp.cu`: causal depthwise conv4 + SiLU, decay/beta gates in fp32, 3-Householder delta recurrence for decode
      windows (state in VRAM), chunked prompt recurrence (first light can run a sequential kernel; speed phase adds
      a chunked form), gated RMSNorm with SiLU gate, o_proj input preparation.
    - `sparse_mqa.cu`: FP8/FP16 KV cache write (528-byte rows, 4 fp32 group scales), sparse attention over top-k
      indices for decode rows and prompt chunks, output path.
    - `indexer.cu`: LayerNorm, q/k FP8 UE8M0 quantization, K cache write (132-byte rows), score kernel, causal
      top-2048 selection, q/k weight folding.
    - `mlp.cu`: clamped ReLU^2 with the reference rounding point, router sigmoid + score-space bias + top-10 +
      scale 3.16, shared/dense FFN helpers.
    - `mtp.cu`: eagle input projection, MTP sparse MQA/indexer step, shortcut MoE step, shared head call.
  - `vision.cpp`/`vision.cu` (later): Pixtral ViT and projector.
  - `tokenizer/`: Tekken BPE and Mistral pre-tokenizer in `src/program/tokenizer/` (shared tokenizer library).
- `serve/models/mistral5.py`: `Dialect` with the v15 template, `[THINK]`/`[/THINK]` parser, `[TOOL_CALLS]name[ARGS]`
  tool calls, `[MODEL_SETTINGS]` reasoning effort, `[IMG]` markers and caps. Register `mistral5` in
  `serve/models/__init__.py`.
- `tools/convert/mistral5.py`: checkpoint directory -> `.halo` pack; copies BF16/F32 tensors and MXFP4 expert bytes
  as stored, records sources and SHA-256 per tensor; writes tokenizer sections; optional `--no-vision`.
- `tests/models/mistral5/`: kernel parity, layer reference parity, end-to-end greedy and draft-identity tests.
- `cmake/models.cmake`: add `mistral5` to `HALO_BUILTIN_MODELS`; add model guard in `CMakeLists.txt`. Update
  `MODELS` in `tools/check_model_layering.py`.

Pack layout (new routes, keep the `.halo` container):

- `meta`: `general.architecture = mistral5`, `params.json` copy, tensor table, source hashes, license name.
- `tokenizer/`: `vocab.json`, `token_type.json`, `tokenizer.json` (mode `tekken` + pretokenizer name),
  `tekken.json` (raw ranks/specials/pattern, 33.5 MB), `chat_template.jinja` (generated from mistral-common v15).
- `gguf` (or a `mistral5/trunk` section): trunk and MTP non-expert tensors in BF16/F32; qscale tensors kept as
  stored.
- `experts`, `experts.layout`: 29 layers x 512 MXFP4 blobs of 3,342,336 bytes (28 target layers + MTP layer 0),
  with a layout version the engine reads. Verify tensor hashes after conversion.
- `vision/pixtral`: optional, added after the text path works.

Shared engine changes the branch needs (list them in the branch README):

1. Model registration and layering check (`cmake/models.cmake`, `CMakeLists.txt`, `tools/check_model_layering.py`).
2. Tokenizer: Tekken BPE with rank-priority merges, special-token ids, and the Tekken pre-tokenizer. Extend
   `unicode_flags` with the Unicode categories the pattern needs (`Lu`, `Lt`, `Lm`, `Lo`, `Ll`, `M`, `N`, `L`,
   whitespace) and add `pretok_mistral.cpp`. Python `tools/tokenizer.py` gets the same path for tests and fixture
   generation.
3. Pack tensor type and layout support for MXFP4 expert blobs (and optionally MXFP8 block-32 trunk tensors later).
4. CPU expert pool: MXFP4 row kernels (AVX2 and AVX-512) with a single-w1 clamped-ReLU^2 expert layout (768 -> 4096
   -> 768), since the existing native path assumes ggml quant types and gated SwiGLU.
5. `serve/models/__init__.py` dialect registration.
6. Optional later: session-engine adjustments only if a measured bottleneck needs them.

## 5. Work plan

Estimates are rough focused-engineer days, not calendar days.

### Phase 0: local staging (0.5 day)

- Create a Python venv with `mistral_common==2.0.0rc1`, `huggingface_hub`, `regex`, `numpy` on omarchy.
- Download the 4 safetensors shards, `params.json`, `tekken.json`, `consolidated.safetensors.index.json`,
  `LICENSE.md` to `/mnt/models/mistral/mistral-5-nano-preview/` on aphotic at revision `9cd610c3`. Use a streaming
  download; keep the raw files until the pack verifies.
- Generate `chat_template.jinja` from the checkpoint's `tekken.json` with mistral-common's
  `convert_tokenizer_to_chat_template`; store the v15 expected cases as dialect test fixtures.
- Record tokenizer round-trip IDs against mistral-common on a fixed corpus.
- Acceptance: all shard sizes match the HF API; tokenizer encode/decode matches mistral-common on the corpus.

### Phase 1: pack, tokenizer, adapter skeleton, dialect (2-3 days)

- Write `tools/convert/mistral5.py` with streaming reads and per-tensor SHA-256 checks. Build a text-only pack at
  `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo` (about 60 GB).
  - Note: section starts are 2 MiB aligned. The container has a 64 KiB header with at most 511 sections, so the
    60,861 tensors go inside `gguf` or a section table, not into sections.
- Write `tools/model_file.py verify` check and converter verify mode (tensor bytes, counts, shapes, source hashes).
- Implement the Tekken tokenizer and pre-tokenizer in C++ plus Python reference; add parity tests against
  mistral-common/tiktoken over fixed cases and 35,000 random strings, as the Inkling pre-tokenizer test does.
- Create `data/bench/mistral5/{conv,struct,prose,prefill}.ids` using the tokenizer and chat template.
- Add the adapter skeleton (`validate`, `describe`, token names, tool form, tokenizer spec), CMake wiring, and the
  `serve/models/mistral5.py` dialect. Render tests against mistral-common v15 expected outputs (system, tools,
  reasoning effort low/high/max and absent, tool calls/results, thinking chunks).
- Acceptance: pack section verify is clean; every tensor hash matches the source; tokenizer parity is 100%;
  dialect tests pass; `tools/verify.sh` structure checks pass.

### Phase 2: kernels and parity (4-6 days)

- Implement the kernels listed in section 4, starting with the pieces Phase 3 can run alone.
- Parity tests: each kernel against a C++/numpy double reference at real geometry, recording max absolute and
  relative error; check that output does not depend on window width or position.
- Real-weight layer checks: load one GDP layer, one sparse MQA+indexer layer, one MoE layer, and the MTP projection
  and layer from the checkpoint with a small numpy harness; compare activations and logits on a 2-token input with
  the engine's layer dumps. This proves the layout, weight order, activation rounding points, L2 norms, router bias
  and scaling against the Mistral formulas without running the full 95B model in Python.
- Microbench lines for each new kernel (us per call, achieved GB/s or TFLOP/s) and SASS hashes under
  `gates/` if the branch keeps them.
- Acceptance: parity errors within double-precision reference tolerance; real-weight layer outputs match at the
  expected fp32/bf16 precision; one GDP layer's 3-Householder update matches the reference exactly in order.

### Phase 3: load and first light (2-3 days)

- Implement `LoadedModel`/`ModelSession`: load pack, put the trunk in VRAM, build the VRAM expert cache and pinned
  RAM complement, run prefill chunks and decode windows, implement MTP draft_begin/draft_end.
- Build on omarchy (never on aphotic): Release, sm_89, `-DHALO_MODELS=mistral5`. Copy binaries to aphotic.
- Run on aphotic with the card free:
  1. short prompt, `--max-context 32768 --spec 0`, check coherent chat, no NaN, correct stop token.
  2. `--spec 4`, verify greedy output is token-identical to `--spec 0` (draft verification must not change output).
  3. check load log: no expert spill (`spill_experts=0`), RAM and VRAM in budget.
  4. reasoning prompt (`[THINK]...` parse), tool call, two-turn chat.
  5. server suite and `halocline-bench` smoke.
- Acceptance: coherent answers on 3 prompts; greedy repeat runs identical; draft identity passes; no spill;
  server tests pass.

### Phase 4: speed baseline and levers (4-6 days)

- Run the standard `halocline-bench` fixtures and report: decode t/s for conv/struct/prose, ms per window, passes
  per second, tokens per pass, draft acceptance, prefill t/s at 4K/16K/64K, expert cache hit rate, CPU/GPU split,
  VRAM and peak host RAM, power limit (450 W or state the limit).
- Compare with the current QFN numbers: int8 KV, `--spec 8`: decode conv 131.8, struct 264.6, prose 133.7 t/s
  (`site/data/sparse.json`, source `evals/2026-11-17/halocline-kv-kld/`); served smoke 147.8-181.6 t/s warm short,
  121-123 t/s at 36K/137K; prefill 5,664-6,298 t/s.
- Levers, in order, each measured A/B with the previous arm on the same card session:
  1. MTP window size (try 2..4 rows; 4 = 3 drafts as trained). Verified output stays identical.
  2. Expert placement: target cache slots from auto sizing, per-layer admission, adaptive swaps, learned profile;
     MTP experts in VRAM versus RAM. Placement changes rounding when experts move, so report greedy repeat and
     pin for identity checks.
  3. Draft head vocabulary subset for the MTP sampling head only (`mtp/draft_vocab` as QFN has). Each MTP step
     currently reads the 1.61 GB head; a subset cuts up to 4.8 GB per draft round while the target verifies the
     full head. Output stays identical.
  4. CUDA graphs for decode windows (widths 1..4) and MTP steps; fuse wide-residual read/write with adjacent
     norms; reduce kernel launches across 72 sublayers.
  5. CPU pool speed: MXFP4 AVX2/AVX-512 row kernels, worker count and affinity; overlap CPU misses with GPU work
     (device-planned tail pattern from qwen4exp).
  6. Prefill: batched BF16 GEMMs on Ada tensor cores; MXFP4 expert grouped GEMM (dequant to FP16/BF16 tiles);
     chunked GDP prompt kernel; prompt sparse attention over top-k; indexer scoring/top-k at depth.
  7. Opt-in MXFP8 trunk variant: convert only the 112 matrices with `qscale_weight` to E4M3 block-32 with their
     stored UE8M0 scales (what the vLLM reference does). Saves 1.19 GB of VRAM and raises expert slots; compare
     logits and greedy output against the BF16 trunk build before calling it safe.
  8. Larger levers only with operator sign-off: quantizing GDP projections or the LM head, which are BF16 today and
     cost 3.95 GB and 1.61 GB per round. Measure logit/ppl shift first; do not default.
- Acceptance: short decode competitive with QFN (target roughly QFN's prose/struct range), prefill within the same
  order; all safe levers preserve output identity; every number in `branches/halo-mistral/evals/<date>/<name>/`.

### Phase 5: long context and serving state (2-3 days)

- 262,144-token profile: FP8 KV (528-byte rows) and FP8 indexer cache (132-byte rows), MTP BF16 KV.
- Needle checks at 36K, 137K, and near 250K; decode rate at depth.
- Conversation state: GDP state + conv checkpoints, sparse MQA KV cells, MTP cache; prefix reuse on turn two.
- Optional: 1M profile after measuring VRAM cost; `--kv` choices; prompt cache and disk conversation cache.
- Acceptance: needle found at the depths tested; reported decode at 36K/137K; second turn reuses prefix.

### Phase 6: vision (2-4 days, after text speed)

- Pack `vision/pixtral`; Pixtral preprocessor (resize cap 1540, patch 14, merge 2); image token layout with
  `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`; encoder kernels or shared BF16 GEMM with weights streamed from the pack or
  page-locked RAM a layer at a time; adapter projection.
- Known-answer image tests (drawn text/shapes, like the Inkling branch); check VRAM peak with a full context.
- Acceptance: two known-answer images return the expected text; text speed and VRAM unchanged at rest.

### Phase 7: branch docs and clean commits (1 day)

- `branches/halo-mistral/README.md` with sources, pack commands, engine-change table, run lines, measurements and
  open items. Add the branch row to the branch README's branch table if following the branch pattern.
- Commit series: converter/tokenizer, kernels, model/session, dialect, docs/evals. No attribution trailers.
- Do not push without approval.

## 6. Levers and safety

| Lever | Output identity | Expected effect |
|---|---|---|
| MTP `--spec 4` (3 drafts) | identical (target verifies) | large decode gain; depends on acceptance |
| MTP draft vocab subset | identical (only draft head) | cuts 1.6-4.8 GB head reads per draft round |
| Expert VRAM cache + profile + overlap | placement changes rounding when adapting; pin to compare | large decode gain; raises hit rate |
| CUDA graphs / fused residual kernels | same math, check greedy identity | removes launch overhead across 72 sublayers |
| CPU MXFP4 AVX-512 pool | same values as GPU dequant math | lowers miss time |
| Prefill batched GEMM + chunked GDP | check logits | 5-10x prefill over a token loop |
| MXFP8 on 112 qscale matrices | reference serving precision; measure vs BF16 trunk | 1.19 GB VRAM back, faster projections |
| MXFP8/4-bit GDP and head | changes numerics; needs measurement and sign-off | up to ~4.5 GB active bytes per round |

## 7. Verification without a full KLD gate

Trev asked for no gating on this branch. The plan still keeps these checks because they catch layout and math
errors cheaply:

- Every new kernel: parity vs double reference and window-width independence.
- Real-weight layer parity for GDP, sparse MQA+indexer, MoE, MTP (numpy reference against engine dumps).
- Tokenizer and chat-template parity against mistral-common v15.
- Greedy repeat identity and draft/no-draft identity on the full pack.
- Pack tensor SHA-256 verification against the safetensors source.
- Record outputs and numbers under `branches/halo-mistral/evals/`.

No BF16 KLD base can be made here: the reference vLLM fork supports Hopper/Blackwell only, and llama.cpp has no
support for this architecture yet. Any quality statement compares against our own BF16-trunk build or a
teacher-forced logit diff, not an external BF16 base.

## 8. Risks and odd numbers

- Preview release: weights and licenses may change. Pin revision `9cd610c3`. License is modified MIT with a $1B
  revenue / MaaS clause.
- Reference kernels are SM90/SM100 only. We cannot run the reference on the 4090 to settle a disagreement; parity
  comes from transcribing the fork and from real-weight layer checks.
- Reference `fp8_ds_mla` row is 528 bytes per token per layer; target + MTP caches at 262,144 are 1.57 GiB. At 1M
  they are 6.3 GiB and cut the expert cache roughly in half.
- Heavy active footprint: GDP alone is 3.95 GB BF16 per token and the LM head 1.61 GB. The BF16 trunk is 8.42 GB
  per token, about 9.36 GB with routed experts. QFN is smaller per token because its trunk is quantized. Speed
  parity depends on MTP acceptance, expert hit rate and the optional MXFP8 lever.
- MTP drafting uses the full 262,144-row head unless a subset is added. That is 1.61 GB per draft step, up to
  4.8 GB per draft round.
- Single-w1 clamped-ReLU^2 experts in latent 768 do not match the shared CPU pool's ggml SwiGLU layout; new CPU
  kernels are required.
- The model has no positional encoding. Long-context retrieval quality has to be measured on this engine; do not
  assume the 1M claim transfers to our kernels without needles.
- Card says default reasoning effort high; fork README says low when omitted. Use the tokenizer's
  `model_settings_builder` default (high) and record the difference.
- Only one GPU job at a time on aphotic; never compile there. Build on omarchy and copy binaries.

## 9. Open decisions

1. Vision: recommend text-only pack first and add Pixtral after the speed baseline. Vision adds 3.31 GB and a
   separate encoder path.
2. Context profile: recommend 262,144 first, 1M later.
3. Default trunk precision: recommend exact BF16 trunk first, then measure the MXFP8-on-qscale variant as an
   opt-in lever.
4. Keep the raw 59 GiB checkpoint on `/mnt/models` after pack verification: yes, space allows and it is
   re-downloadable.

## 10. Implementation notes (2026-12-17)

Corrections to the research above, measured from the checkpoint headers and the Mistral reference code:

- The indexer `weights_scale` is `128^-0.5 * 4^-0.5 = 0.04419417` (1/sqrt(512)); the 1/32 value in section 2 is wrong.
- The 72-character pattern is 40 blocks: 32 GDP mixers and 8 sparse MQA mixers, 32 of them with an FFN (4 dense, 28 MoE)
  and 8 mixer-only blocks. Checkpoint `layers.N` uses the sublayer index. A MoE block stores its MoE weights under its
  mixer's layer index (28 MoE weight layers: 5,7,9,12,...,66). A dense FFN stores its weights in its own layer index
  (1, 3, 69, 71). There are 44 checkpoint weight-layer groups, not 72.
- The MTP layer uses `mtp_layers.0.*` plus `mtp_linear.weight`, `mtp_norm.weight`, `mtp_norm_e.weight`,
  `mtp_norm_h.weight`; its experts live under `mtp_layers.0.experts.*`.
- Text-only pack built by `tools/convert/mistral5.py`: 55.879 GiB at
  `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo` on aphotic. Non-expert tensors 1193, vision tensors
  skipped (276), experts blob 3,342,336 bytes each, 29 x 512 blobs. First and sample tensor bytes match the source.

First-light build state:

- `model_mistral5` loads the BF16 trunk and MXFP4 experts, runs the 40 blocks with BF16 K/V and BF16 indexer K cache,
  one row per window, and processes prompt tokens through the same single-row path.
- Tekken v15 tokenizer merged on the branch, wired into `protocol.cpp`; the adapter reports the Mistral pre-tokenizer.
- Not yet in this build: MTP drafting, batched prompt kernels, FP8 K/V and FP8 indexer cache, vision, conversation
  checkpoints. These are the speed and long-context levers from section 5.

## 10. Checkpoint layout corrections (2026-12-17)

Recorded while writing `tools/convert/mistral5.py`, from the actual shard headers and index:

- Weight layer numbers are not the flat sublayer index for MoE FFN. Attention sublayers `M`/`*` at pattern position
  p use `layers.p.attention.*`. A MoE sublayer `E` at position q stores its FFN, router and experts under
  `layers.(q-1).*` (the preceding attention layer), so the 28 target MoE weight layers are
  5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66 (E sublayers are
  6,8,10,13,15,17,19,22,24,26,28,31,33,35,37,40,42,44,46,49,51,53,55,58,60,62,65,67). Dense FFN `-` sublayers
  stay at `layers.q.ffn.ffn.*` (q = 1,3,69,71). MTP layer 0 uses `mtp_layers.0.*`; MTP input norm and projection are
  `mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_linear.weight`, `mtp_linear.qscale_weight`, `mtp_norm.weight`.
- Expert `weight_scale` tensors are U8 (UE8M0 bytes), not F32. Each expert's four source tensors are contiguous in
  the shard in blob order (w1.weight, w1.weight_scale, w2.weight, w2.weight_scale). `qscale_weight` (112 tensors) is
  F32 `[out, in/32]`; `router_biases` is F32 `[512]`. Payload bytes: trunk 10,317,615,550; experts 49,627,004,928
  (29 x 512 x 3,342,336); vision 3,339,231,232 (276 tensors); total 63,283,851,710 (matches the index total_size).
- `tekken.json`: `config.num_vocab_tokens` and `config.default_vocab_size` are the total 262,144 (1,000 special
  tokens + 261,144 BPE entries with ranks 0..261143; ids are 1000 + rank). Special tokens 34 `[THINK]` and 35
  `[/THINK]` have `is_control: false`; the other 998 have `is_control: true`. GPT-2 byte-level keys for all 262,144
  tokens have no collisions with the special token strings. There is no merge list in `tekken.json`.
