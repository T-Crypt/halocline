# Qwen4-35B-A3B: readiness

State on 2026-11-30. No weights, config or tokenizer for Qwen4-35B-A3B are public. This page records what the
sources say, the shape the engine expects, what a pack of that shape does today, and the port plan. Replace the
predictions with the real config the day it lands.

## Release, 2026-12-03

The weights landed and the predictions above held on every width (the release's `config.json` and the UD-IQ4_XS
GGUF's `qwen4exp.*` keys). What the official Unsloth guide (https://unsloth.ai/docs/models/qwen4) adds to the pack:

- **Context is 1,048,576 native.** No YaRN is needed for 1M; `max_position_embeddings` is 1048576 and the rope is
  partial (0.25) with theta 1e7. The pack's `context_length` is 1048576.
- **The MTP head is inside the first GGUF split**, as layer 40 (`blk.40.*`, `nextn_predict_layers` 1), not a separate
  download. Its precision follows the quant: Q5_K (0.59 GB) for UD-IQ4, Q4_K for 1-3 bit, Q6_K/Q8_0 above. The
  converter drops it and takes the BF16 `mtp.*` tensors from the Qwen/Qwen4-35B-A3B checkpoint, so the pack's drafter
  is BF16 where llama.cpp's is Q5_K. A head read from the GGUF's own blk.40 (dequantized to BF16) is the exact-quant
  alternative if the BF16 drafter costs too much.
- **The second GGUF split is the engram table**, IQ4_NL at 11.5 GB for UD-IQ4_XS (`per_layer_token_embd.weight`).
  It is swappable in llama.cpp (`--ple`); the pack keeps it in the `gguf` section and reads PLE rows from storage, so
  a table swap means rebuilding that section (no engram-only section yet).
- **Sampling defaults**, for the later llama-swap row and the smoke battery: thinking temp 1.0, top_p 0.95, top_k 20,
  min_p 0; non-thinking temp 0.7, top_p 0.8, top_k 20, min_p 0, presence 1.5. `reasoning_effort` is
  xhigh/high/low/off; `enable_thinking=false` is `off`.
- **Reference numbers for the quant gate**: UD-IQ4_XS is 32.0 GB download, 20.5 GB weights with the engram on disk,
  mean KLD 0.0532 vs BF16 over 11 sets, top-1 91.83%, accuracy 95.2%. The engine gate is different: the pack must
  reproduce the same GGUF's logits (KLD ~1e-5 against llama.cpp on UD-IQ4_XS), and 0.0532 is the quant's own
  distance from BF16, not an engine error budget.

## Sources

| Source | What it shows | Tier |
|---|---|---|
| Community post (2026-11), quoting withdrawn PRs sgl-project/sgl-amd-mono#227 and ROCm/aiter#8940 | 35B-A3B: 40 layers (30 GDN + 10 sparse attention), 256 experts, 8 routed + 1 shared, hidden 2048, hyper-connections, PLE n-gram embeddings, native MTP, 1M context, `Qwen4ExpForConditionalGeneration` | T4 lead. Both PRs are now titled "Withdrawn" and their diffs return 404; nothing can be checked |
| openvinotoolkit/openvino#40118 (merged) | QSA (indexer + sparse attention, paged and stateful) validated on `Qwen4-4B-Base-1113-ov-int4-gsadj` | T3 |
| rkazants/openvino c6574311 | GatedResidual fused for "Qwen4-27B" int4 on an Arc Pro B70: C*D 20480, L 640, and a "tiny Flash-Next" with L 8 | T3 |
| QwenLM/qwen-code#15762 (merged 2026-10-28) | `^qwen4` sized at a 1M window (qwen4, -plus, -coder-plus, qwen4.5-max) | T3, hosted models |
| ggml-org/llama.cpp#31072 | "Get ready for qwen4": an empty feature request | none |
| HF `Qwen/Qwen3.6-35B-A3B` config.json | hidden 2048, 40 layers, interval 4, 256 experts x 512, 8 routed, shared 512, 16 q / 2 kv heads x 256, GDN 16 k / 32 v heads x 128, vocab 248320 | T3 |

The leaked numbers are exactly the Qwen3.6-35B-A3B backbone, and the Flash-Next tech report ran its QSA ablations
at 35B-A3B scale. The prediction below is that backbone with Flash-Next's layers (QSA, gated residual, PLE, MTP).

## The shape

| Key | Flash-Next (shipped) | 35B-A3B (predicted) | Basis |
|---|---|---|---|
| `block_count` | 48 | 40 | leak, Qwen3.6 |
| `embedding_length` | 2560 | 2048 | leak, Qwen3.6 |
| `full_attention_interval` | 4 (12 QSA) | 4 (10 QSA) | leak (30 + 10) |
| `expert_count` / `expert_used_count` | 512 / 10 | 256 / 8 | leak |
| `expert_feed_forward_length` (and shared) | 640 | 512 | Qwen3.6 |
| `attention.head_count` / `_kv` / `key_length` | 24 / 2 / 256 | 16 / 2 / 256 | Qwen3.6 |
| `attention.indexer.head_count` / `key_length` / `top_k` | 4 / 128 / 2048 | 4 / 128 / 2048 | Flash-Next |
| `ssm.group_count` / `time_step_rank` / `inner_size` | 16 / 48 / 6144 | 16 / 32 / 4096 | Qwen3.6 |
| `hyper_connection.count` / `low_rank` | 4 / 320 | 4 / 256 | Flash-Next ratio n_embd / 8; Qwen4-27B's L 640 = 5120 / 8 agrees |
| `embedding_length_per_layer_input` (PLE) | 160 | 128 | n_embd / 16 heads |
| `context_length` | 262144 | 262144 native, 1M with YaRN | qwen-code sizes qwen4 at 1M |

`meta.hpp` reads every one of these keys from the pack (`read_geometry`) and compares them with the shape the
kernels were compiled for (`unsupported_geometry`). The CPU test `adapter_registry_test` holds both shapes.

## What a 35B-A3B pack does today

It is refused when the pack is opened, before any weight moves, with every dimension that differs:

```
this pack is the Qwen4-35B-A3B shape, which needs the A3B kernel variants (docs/qwen4-a3b.md): block_count 40
(kernels: 48), embedding_length 2048 (kernels: 2560), expert_used_count 8 (kernels: 10), ...
```

Before this change the pack check compared only `block_count`, `embedding_length` and the two attention head counts,
and `model.cpp` took the GDN, indexer, gated-residual and expert-width values from the compiled defaults, so a pack
that matched those four keys but differed elsewhere would have run on the wrong widths.

Ready without changes:

- **Architecture id and tensor names.** The leak names the same `Qwen4ExpForConditionalGeneration`. The converter
  (`tools/convert/checkpoint.py`) maps tensors by name and has no width constants.
- **Context.** No 262144 ceiling in the engine; `resolve_rope_scaling` applies YaRN past `context_length`, and the
  KV is elastic. 1M is a memory question (below), not a code limit.
- **PLE from storage.** The PLE table is already read row by row from the pack on the host (`side_tables`).

## The port

The qwen4exp kernels are compiled for one shape. About 65 files carry its widths as `constexpr` (2560 in 47, the
expert width 640 in 23, top-10 in 20, the GDN widths in 22, hc_lr 320 in 16, 12 query heads per KV head in 3). Each
needs a second instantiation at the A3B widths, one `.cu` per variant behind a getter (CONTRIBUTING, "Build
structure"), picked once at start from the pack's geometry. That is one compiled path per shape, not a run-time
option.

Order, each wave with its parity tests at the A3B geometry against the CPU reference (random weights, so this does
not wait for the release):

1. **Geometry plumbing.** `include/halo/models/qwen4exp/geometry.hpp` (K, H, FF, NE, blob layout) becomes a
   per-shape trait; `ModelGeometry` comes from `read_geometry` everywhere (`sessions.cpp` still builds the draft's
   geometry from defaults); `prefill/common.hpp`, `plan/plan.hpp`, `decode/layout.cpp`.
2. **MoE.** Router top-8 over 256 (`router_top10.cu`), `dec_moe*`, `s2_expert_grouped.cu`, `s_gemv.cu`,
   `prefill/moe_fused*.cu`, `expert_mmq.cpp`, `pk_moe.cuh`, the CPU expert tier (blob layout from FF and H), the
   shared expert.
3. **Gated residual.** `hc_fused*.cu`, `hc_read_ada.cu`, `fused_gr.cu`, `gr.cu`, `prefill/kernels.cu` at
   N 2048, LR 256 (D 8192).
4. **GDN.** `mid_chain*.cu`, `attn_chain_kernel.cuh` (P_NQ 8192, P_NZ 4096, R_HV 32), `fused_gdn.cu`,
   `native_gdn*.cu`, `prefill/common.hpp`.
5. **QSA.** `qsa_dec_attn.cu`, `qsa_decode_attn.cu`, `qsa_prompt_attn.cu` at G 8.
6. **PLE and heads.** `ngram.hpp`, `ple.cu`, `native_ple_postops.cu` (N 2048), `q5k_head.cu`, `q6k_head.cu`
   (blocks per row from n_embd), `q80_*`.
7. **MTP.** The draft layer at the A3B widths.

Progress:

| Wave | State | Evidence |
|---|---|---|
| 1. Plumbing | done: `kernels/dims.hpp` names both shapes' widths and the active one (set at start from the pack); the pack check accepts a shape only if it is one of the compiled ones, and the A3B shape behind `kA3BKernelsReady`; the prefill host sizes every buffer from the pack (`set_dims`), the 640 / 1280 / 12288 / 24 literals named; the expert pool's verify windows take the pack's width | `adapter_registry_test` 14 of 14; greedy identity against main 3037795b on the Flash-Next pack: 900 tokens identical |
| 3. Gated residual, first step | the 2560-only reads (`hc_fused`, `hc_fused_ada`) run only for Flash-Next; any other width takes the 8-bit copies' read (`hc8_gr.cu`, any width), which the BF16 read now calls with the pack's width | the tuned A3B reads are still to come |
| 6. PLE, first step | built, not yet run on the GPU: the hash constants from the pack's metadata, the table's head width from its shape, `native_ple_postops` built once per shape (`.cuh` body, `_fn` and `_a3b` files), `ple.cu` and every host stride of the history at the active width | `ple_parity`, `ple_win_parity`, `ple_key_rows_parity` and greedy identity wait for a free card |
| Decode routes audited | GDN (`mid_chain` and the fused recurrence take only 2560; the unfused sequence takes any width), QSA (every kernel takes its shapes), MoE (the tuned grouped kernels check `n_ff == 640` / `n_embd == 2560` / `k == 10`, the generic ones take any), heads (`q5k`/`q6k` check the width, `lm_head` takes any) | reading, not measurement |
| Synthetic A3B | `tools/synth_qwen4exp.py` writes a random-weight A3B GGUF (40 layers, 16 of the 256 experts, PLE heads of about 2000 rows) from the shipped pack's tensor table and keys; llama-quantize to the shipped type mix; llama.cpp runs it (PPL 284818 on random weights) and wrote the KLD base; `tools/convert/convert.py --compat-bf16 --no-vision` packs it (4.25 GiB, with hc8) | the engine against that base waits for a free card |
| 5. QSA | done: `qsa_decode_attn.cu`, `qsa_dec_attn.cu` (verify and the draft layer's tensor-core form), `qsa_prompt_attn.cu` take G as a template parameter, built at 12 and 8 | `qsa_decode_attn_groups_parity`: 18 of 18 against the CPU reference at G 12 and G 8, FP16 and INT8 KV, the decode kernel bitwise equal to the reference kernel at both; the existing `qsa_dec_attn_parity`, `qsa_seg_parity` (bitwise), `qsa_prompt_attn_parity`, `kv_stream_parity`, `kv_hybrid_parity` pass unchanged |
| 6-7. First light (2026-12-03) | the prompt kernels take the pack's N/D/LR/FF/K, the GDN prompt kernels take 32 value heads, Q4_K down is in the expert format lists, the QFN start reads its geometry from the pack; the fused prompt experts stay Flash-Next-only and A3B takes the MMQ path | synthetic 8-token prompt and the real UD-IQ4_XS chat prompt decode and prefill (numbers below) |

Still to port: the prefill kernels (`prefill/kernels.cu`: N 2560, LR 320 and the 24-head query split, then `moe_fused*.cu`, `gemm.cu`), the tuned A3B variants of the 2560-only decode kernels, the MTP draft layer, and `kA3BKernelsReady` once the synthetic pack scores near zero KLD against llama.cpp.

**Update 2026-12-03:** the first clause above is done as a width-generic port, not as tuned A3B variants: `prefill/kernels.cu` now reads every width from the pack. The fused prompt expert kernels (`moe_fused*.cu`, `gemm.cu`) are gated off for A3B and the generic MMQ path runs there, so their A3B variants are a speed item, not a correctness one. `kA3BKernelsReady` is true; the MTP draft layer is the one path still refused, by name.

Then the gates on the real weights: greedy identity against a reference, the KLD gate against BF16, `halo-bench`
decode and prefill, depth rows to 262K and 1M.

## Memory on the reference machine (RTX 4090, 62 GiB)

Estimates from Flash-Next's pack (experts 56.2 GiB at 4.0 bits per weight, PLE in the 31.0 GiB `gguf` section) and
its elastic KV (about 20 KiB per token over 12 QSA layers at int8, from the engine log).

| Part | Flash-Next | 35B-A3B (predicted) |
|---|---|---|
| Routed experts, UD-IQ4_XS class | 56.2 GiB (120.8B weights) | about 15 GiB (32.2B weights): close to fitting in VRAM |
| PLE table on storage | about 31 GiB (51.2B weights) | about 25 GiB if the n-gram vocabulary stays at 20M per head (41B weights); read from storage, not resident |
| KV, int8, per token | about 20 KiB | about 17 KiB (10 QSA layers) |
| KV at 262K / 1M | about 5 GiB / 20 GiB | about 4.3 GiB / 17 GiB |

At 262K the A3B model fits on the card with most experts in VRAM. At 1M the KV takes most of the card and the
experts move to the host tier, so decode speed at 1M will be well below the 262K speed. Measure it; do not quote this
table.

## Qwen4-27B (dense)

The only 27B signal is the OpenVINO commit: hidden 5120 (C*D 20480 over 4 branches) with a gated residual of rank 640.
That puts the gated residual in the dense line too, which the `qwen35` dense stack does not have. Nothing else is
known; this page covers the 35B-A3B.

## First light on the release, 2026-12-03

`kA3BKernelsReady` is true: a synthetic A3B pack and the real UD-IQ4_XS pack both run the decode and prompt paths.
Numbers are single runs on the RTX 4090, not tuned results. The commands, raw output and gates are in
`evals/2026-12-03/qwen4-a3b-first-light/`.

- **Synthetic A3B** (40 layers, 16 of 256 experts, pure IQ4_XS, random weights, no drafter, 3.8 GiB pack): prompt of
  8 tokens, 7-token prefill 126.7 ms (55 t/s), 8 tokens decoded in 71.0 ms (113 t/s) at 1,024 cells. The output is
  nonsense because the weights are random; the point is that every path ran.
- **Real UD-IQ4_XS** (30.4 GiB pack, no drafter, a generated 3,000-slot profile): the chat prompt
  `<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n` prefilled 14 tokens in
  189.9 ms (74 t/s), then 16 tokens in 405.5 ms (39 t/s) at 1,024 cells, 24.2 s to the first token (load and PLE).
  The output is `<think>The user is asking a simple factual question: "What is the capital of` - coherent, so the
  dense, GDN, QSA, PLE and MoE paths agree on the real weights well enough to reason. With a 10,000-slot profile
  (15.9 GiB, 98% of the experts in VRAM) the same run is 91 t/s at 1,024 cells and 102.6 t/s at 8,192 cells, prefill
  118 t/s, first token 1.0 s, and the 32-token answer ends "The answer is Paris. I should give a direct, concise
  answer." The speed is a placement question, not a kernel wall.
- The real pack's experts are IQ4_XS gate/up with Q4_K down (types 23/23/12). Q4_K down was in neither expert format
  list; it is now (`D_FMTS`, `DM_D_FMTS`) and the decode grouped kernels take it at FF 512. The device-planned MoE
  tail still says "an expert format the kernels do not cover", so those layers keep the host plan and the CPU/MMVQ
  path.
- Prompt-path fixes this needed: every `prefill/kernels.cu` kernel takes the pack's N/D/LR/FF/K as arguments; the
  GDN prompt kernels take 32 value heads as well as 48; the fused prefill expert kernels are gated off for A3B (their
  bodies carry 2560/640 as compile-time constants); the QFN start reads its geometry from the pack for the expert
  layout and the token embedding instead of the compiled defaults; the verify gate and the fused-GR self-test accept
  A3B, since the 8-bit GR copies take any width.
- Still open: the A3B drafter (wave 8; a pack that carries `mtp/*` is now refused by name), the device-planned MoE
  tail for Q4_K down, a shipped `qwen4exp-40x256` expert profile, the KLD and greedy gates against llama.cpp,
  vision, and a learned rather than hand-written placement (the 10,000-slot profile is layer-major; the engine's
  `--expert-profile-save` is the way to rank by routing).

## 2026-12-31: the device-planned tail covers UD-IQ4_XS (Q4_K down) at n_ff 512

On main `9017090a` `dm_ff_ok` allowed only a Q8_0 or Q6_K down at widths other than 640 and `DM_PAIRS` had no IQ4_XS /
Q4_K pair, so the Unsloth UD-IQ4_XS pack (types 23/23/12) ran the host plan and the CPU/MMVQ path. `dm_ff_ok` now admits
a Q4_K down at other widths when `n_ff` is a multiple of its 256-value block, and `DM_PAIRS` carries `(23, 12)`. The
verify window of that pack now runs the device-planned tail: `dec_moe_route` builds the plan and the q8_1 rows on
the device, the VRAM share runs `native_expert_grouped`, and `dec_moe_combine` sums the tiered rows.

The grouped glue accepts n_ff 512 and the A3B packs' gate/up formats: Q8_0, Q4_K, Q5_K, Q6_K and NVFP4 through
`dm_glue_gu1_kernel`, and IQ4_XS through that kernel where the gu2 pair kernel's 80-call row does not fit (n_embd 2048
has 64 calls a row). On Ada the engine still keeps the glue off (`glue_on = false` in `record_layer.cpp`: the sm_89 hc
read writes no q8_1 rows), so the live verify window is route, `native_expert_grouped` and `dec_moe_combine`; the glue
runs in `dec_moe_parity` and `native_grouped_parity --glue`. Mixed gate/up layers stay 2560/640-only (only
Flash-Next UD-IQ1_S has one). `dec_moe_parity --a3b` runs the new `(23, 12)` layer, a double CPU reference at
2048/512 with top-8 plus the shared expert, and the window-width check at T 1..8.
