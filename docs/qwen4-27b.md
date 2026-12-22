# Qwen4-27B: readiness

State on 2026-12-06. No weights, config or tokenizer for Qwen4-27B are public. This page records what the sources say,
the shape the engine expects, what a pack of that shape would hit today, and the port plan for serving it on release
day. Replace the predictions with the real config the day it lands, as [`qwen4-a3b.md`](qwen4-a3b.md) did for the A3B:
every width it predicted held.

## Sources

| Source | What it shows | Tier |
|---|---|---|
| rkazants/openvino c6574311 (cited in [`qwen4-a3b.md`](qwen4-a3b.md)) | GatedResidual fused for "Qwen4-27B": C*D 20480, L 640, so 4 streams at n_embd 5120 with low rank 640 = 5120 / 8 | T3 |
| HF `Qwen/Qwen3.8-27B` config.json ([`models/qwen38-27b.md`](models/qwen38-27b.md)) | 64 layers, three GDN to one attention, hidden 5120, 24 query / 4 KV heads x 256, GDN 16 key / 48 value heads x 128, dense SwiGLU 17,408, vocab 248,320 | T3 |
| The Qwen4-35B-A3B release (2026-12-03) | The Qwen4 recipe on the Qwen3.6-35B-A3B backbone: QSA (indexer and sparse attention), the 4-stream gated residual at rank n_embd / 8, PLE with the n-gram engram table, MTP at layer `block_count`, 1,048,576 native context with partial rope | T3 |
| The operator (2026-12-06) | Qwen4-27B ships as the model plus an n-gram table, as the 35B does | operator |

The A3B was its predecessor's backbone with the Qwen4 layers. The prediction below is the same rule applied to
Qwen3.8-27B, and the OpenVINO gated-residual width agrees with it.

## The shape

| Key | 35B-A3B (released) | 27B (predicted) | Basis |
|---|---|---|---|
| `block_count` | 40 | 64 | Qwen3.8-27B |
| `embedding_length` | 2048 | 5120 | Qwen3.8-27B; OpenVINO C*D / 4 |
| `full_attention_interval` | 4 (10 QSA) | 4 (16 QSA) | Qwen3.8-27B (three GDN to one attention) |
| experts | 256, 8 routed + 1 shared | none: one dense SwiGLU per layer | Qwen3.8-27B |
| `feed_forward_length` | 512 (experts and shared) | 17,408 | Qwen3.8-27B |
| `attention.head_count` / `_kv` / `key_length` | 16 / 2 / 256 | 24 / 4 / 256 | Qwen3.8-27B |
| `attention.indexer.*` | 4 / 128 / 2048 | 4 / 128 / 2048 | Flash-Next and A3B |
| `ssm.group_count` / `time_step_rank` / `inner_size` | 16 / 32 / 4096 | 16 / 48 / 6144 | Qwen3.8-27B (Flash-Next's GDN widths) |
| `hyper_connection.count` / `low_rank` | 4 / 256 | 4 / 640 | OpenVINO |
| `embedding_length_per_layer_input` (PLE) | 128 | 320 | n_embd / 16, as both released shapes |
| n-gram engram table | 16 hash heads of about 20 M rows | present (operator); constants to read from the pack | A3B |
| context | 1,048,576 native | 1,048,576 native expected | the Qwen4 family so far |

**Update 2026-12-22: the converter takes every candidate value.** No config is public yet, and the public code names
other values for some keys. `tools/convert/arch/qwen4exp.py` and `tools/day0_config.py` now accept:

| Key | Accepted | Source of the second value |
|---|---|---|
| `feed_forward_length` | 14,336 or 17,408 | vllm-xpu-kernels #22 |
| `hyper_connection.low_rank` | 320 or 640 | vllm-xpu-kernels #22 (320 per card on two cards) |
| `attention.indexer.head_count` x `key_length` | 4 x 128 or 16 x 256 | the dense class defaults in transformers #51678 |
| n-gram table and `ple.*` keys | all or none | transformers #51678 has no table in the dense class |

A 4 x 256 indexer is refused, because no kernel is built for it. A source that holds its drafter as layer 64 keeps 65
entries in the per-layer arrays, and the converter now takes the extra one. The engine still refuses every 27B pack.

The engine also refuses a pack whose `rope.dimension_count` is not 64, whose `rope.dimension_sections` are not 11/11/10,
or whose `attention.layer_norm_rms_epsilon` is not 1e-6. The kernels have those values compiled in, so such a pack used
to load and answer wrong.

## What a 27B pack hits today

The pack check (`src/models/qwen4exp/meta.hpp`, `read_geometry` and `unsupported_geometry`) compares every key with the
two compiled shapes and refuses the pack with each dimension that differs, before any weight moves. Past that check,
these paths assume a shape the 27B does not have:

| Path | Today | What the 27B needs |
|---|---|---|
| Experts | Expert cache sizing, offload, routing and the prefill expert streams assume routed experts (`load/cache_size.cpp`, `load/qfn_run.cpp`, `prefill/routing.cpp`, `prefill/expert_stream.cpp`) | an `n_expert == 0` path that skips all of them |
| Dense FFN | none in `qwen4exp`; the shared expert is a SwiGLU at the expert width | the shared-expert path (`kernels/shared_expert.cu`, native and BF16 projections) as the layer's FFN at 17,408, without the sigmoid gate |
| Hyper-connection read | `hc_read_ada.cu:39` `kMaxLR = 320` | rank 640: a wider scratch and a third instantiation |
| Fused gated residual and draft read | `fused_gr.cu:24,27` and `hc_fused_ada.cu:31,34` pin N 2560, LR 320 | template on the shape |
| Mid-layer chain (GDN layers) | `mid_chain_ada.cu` takes n_embd 256 x {Flash-Next, A3B} only | a 5120 variant (nj 20) |
| GDN recurrence | `gdn_window.cu:429` already takes 5120 (the dense path runs it) | none |
| Sparse attention | `qsa_dec_attn.cu:726` builds query groups of 12 and 8 | group 6 (24 / 4) |
| Heads | Q8_0 head and proxy at widths 2560 and 2048 (`q80p.cuh`, `head_proxy.cuh:17`); Q5_K and Q6_K heads at 2560 only (`q5k_head.cu:367`, `q6k_head.cu:25`) | width 5120 for each head format the tiers use |
| PLE n-gram hash | constants written into `ngram.cpp` from the Flash-Next/A3B metadata | read from the pack's metadata, with the parity test holding them |
| Verify unrolled path | `verify_kernels.cu:860` unrolls rows of 2560 | the generic path is correct; an unroll at 5120 is a speed item |

## Memory on one 24 GB card

Unsloth's Qwen3.8-27B tiers are the closest sizes on record (HF `unsloth/Qwen3.8-27B-GGUF`): UD-Q4_K_XL 17.7 GB,
UD-Q5_K_XL 21.0 GB, UD-Q6_K_XL 25.3 GB. The engram table stays on storage or in RAM, as on the A3B. KV at 262,144 tokens
follows the dense path's measured formats (q4_0 serves 262,144 today; K8V4 reaches 175,616). UD-Q6_K_XL is larger than
the card on its own: a dense model has no experts to leave in RAM, so Q6 and Q8 tiers need a dense layer offload the
engine does not have. UD-Q4_K_XL is the day-one tier, UD-Q5_K_XL the one to measure next, and Q6/Q8 a separate
capability.

`tools/day0_formats.py` on those GGUFs' headers (range reads, 2026-12-06): no tier has a BF16 matrix. UD-Q4_K_XL is
Q8_0, Q3_K-Q6_K, IQ4_NL and IQ4_XS with a Q6_K head and a Q4_K embedding; UD-Q6_K_XL is Q8_0, Q4_K-Q6_K with a Q8_0
head and a Q6_K embedding. Every projection type is one `native_mmvq` takes, so the dense dispatch needs no new matrix
format. The head kernels do: a Q6_K head and a Q8_0 head at width 5120.

## Port plan, in order

1. **Shape and pack check.** A third shape in `dims.hpp` with the widths above and `NE = 0`; `meta.hpp` accepts it.
2. **No routed experts.** Every expert path checks `n_expert == 0` and steps aside; the FFN is the shared-expert path
   at 17,408 without the sigmoid gate (tensor names `ffn_gate`, `ffn_up`, `ffn_down`).
3. **Kernels at 5120.** Hyper-connection read (rank 640), fused gated residual and draft read, the mid chain, QSA
   group 6, and the heads at width 5120; each with its parity test at the new shape and Flash-Next's SASS unchanged.
4. **PLE constants from the pack.**
5. **A synthetic 27B pack** from `tools/synth_qwen4exp.py` at the predicted shape, so steps 1 to 4 run end to end and
   pass parity before the weights exist.
6. **Release day:** `tools/day0_formats.py` on the GGUF headers, the real `config.json` against this table, convert,
   KLD against a BF16 base built the same day.
   **Update 2026-12-18:** `tools/day0_config.py` is the config half of this step. It reads a release `config.json`
   (and an optional GGUF header) and prints each shape key next to Flash-Next, A3B and the predicted 27B values,
   names the matching shape or each differing key, and prints the architectures field, vocab size, rope settings
   and `max_position_embeddings`. Its tests are in `tools/test_day0_config.py`.

## Quality on the dense path

- **The one rounding left.** The dense path rounds `ssm_alpha` and `ssm_beta` from Q8_0 to BF16 at load because the
  gating kernels read BF16 ([`models/qwen38-27b.md`](models/qwen38-27b.md)). A Q8_0 read in the gating kernel removes it,
  for Qwen3.8-27B now and for the 27B on the same layers.
- **Every BF16 projection on its fp32 input.** The A3B work found BF16 matrices read on q8_1-rounded activations;
  `bf16_proj` is the one entry that avoids it, and the dense path's BF16 tensors take it too.
- **KV.** q4_0 at 262,144 costs +0.0011 mean KLD over K8V4; K8V4 caps the context at 175,616 on 24 GB.
