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

## Steps 1, 2 and 4, 2026-12-18

Branch `feat/qwen4-27b-shape`. Step 1 is done, step 4 is done for the constants, and step 2 is done where a path
could step aside in a few lines. Step 3 is not started. No GPU ran any of it; the CPU tests are the evidence.

**Step 1, the shape and the pack check.**

- `kernels/dims.hpp` has a third shape, `qwen4exp_dims::Q27` (N 5120, HC 4, LR 640, NE 0, KT 0, FF 17408, NH 24,
  NKV 4, HK 16, HV 48, S 128), `Qwen4Shape::Q27`, and `active_n_embd()` returns 5120 for it.
- Every switch on the shape names Q27. A switch with no Q27 variant calls `refuse_active_shape`, which ends the
  process with the call's name and the shape's: `native_ple_postops.cu` (three entry points), `s2_expert_grouped.cu`,
  and `ple.cu` `ple_block` (its scratch holds n_embd 2560). The fused prompt expert gates (`prefill/layout.cpp`
  `fused_ring`, `prefill/experts.hpp` `fused_ok`) now take Flash-Next only, not "anything but A3B". The verify window
  (`decode/verify/lifecycle.cpp:143`) refuses Q27 by name before its expert-tier check.
- `meta.hpp`: `read_geometry` takes a pack with no expert keys, or `expert_count` 0, as dense: `n_expert` and
  `n_expert_used` 0 and `n_ff` from `qwen4exp.feed_forward_length`, which such a pack must carry. `expert_used_count`
  without `expert_count` is refused. `q27_geometry()`, `shape_of` and `geometry_diff` know Q27 (a shape with no
  experts takes `expert_count` 0 only; the FFN width is named `feed_forward_length` for it). `k27BKernelsReady` is
  false, so a 27B pack is refused by name: "this pack is the Qwen4-27B shape, whose kernels are not finished yet". A
  dense pack at other widths is refused with each difference from the 27B shape.
- `describe_meta` reads `n_vocab` from the length of `tokenizer.ggml.tokens` (the converter pads it to the
  checkpoint's `vocab_size`), and `n_ff_exp` is 0 for a dense pack.
- `load/qfn_run.cpp` runs the pack check before it looks for the pack's sections. The start used to check the
  sections first, so a 27B pack (no `experts` section) was refused as a missing section, not by its shape.

**Step 4, the PLE constants.** Wave 6 of the A3B work read the hash multipliers, head vocabularies and offsets from
the pack (`ple_consts_from`) and took the table's head width from its shape. What was left, now done:
`qwen4exp.ple.eos_token_id` is read into `PleConsts::eos` and the hash cuts at it (248044 when the key is absent);
`qwen4exp.ple.ngram_size`, `heads_per_ngram` and `conv_kernel` are compiled in, and a pack that states another value
is refused by the key's name instead of being hashed with the compiled one. The shipped packs' value of
`ple.eos_token_id` was not read here; if it is not 248044, their hash changes, so check it on the next GPU run.
What remains for the 27B is width, which is step 3: `NG_N_EMBD` 2560 (`kernels/ngram.hpp:34`) sizes the PLE scratch
and the gathered row, `PLE_HEAD_DIM` 160 (`kernels/ngram.hpp:35`) sizes the row buffers, so a table of 320-value
heads is refused by its width (`kernels/ngram.cpp:230`), and `native_ple_postops` needs a build at N 5120.

**Step 2, no routed experts.** Done: the pack check above, the planner (`plan/plan.hpp:145`: with `expert_blob` 0 the
plan has no expert cache and no "no room for one slot" refusal), the grouped expert kernels and the verify window
refuse Q27 by name. Each path below still assumes `n_expert > 0`; none is reached while `k27BKernelsReady` is false.

| Path | File:line | What it needs |
|---|---|---|
| Pack sections | `load/qfn_run.cpp:41` | `experts` and `experts.layout` required only when the pack has routed experts |
| Expert profile | `load/qfn_run.cpp:53`, `load/model.cpp:93,104`, `cli/options.cpp:22` | no profile lookup, no `--resident-experts` error at 0 experts |
| Expert layout | `load/qfn_run.cpp:135,146` | skipped at 0 experts; the dense FFN's formats checked in its place |
| Expert sources | `load/sources.cpp:57,63` | no `ExpertSource` / `ArenaExpertSource` (both refuse `n_expert <= 0`: `core/expert_source.cpp:48,188`); `srcp` null downstream |
| Expert cache sizing | `load/cache_size.cpp:251` | no `ExpertCache` (refuses `n_expert <= 0`: `core/expert_cache.cpp:285`); the VRAM it would take goes to KV |
| Residency and tiers | `load/token_path.cpp:24,224`, `load/resident_plan.cpp:47,71`, `load/dispatch.cpp:65,80` (divides by `n_layers * n_expert`), `load/decode.cpp:96`, `load/prefill.cpp:100` | skipped as a block |
| Decode MoE | `decode/layer.cpp:287,292` (`moe_buffers_init`, router), `decode/expert_dispatch.cpp`, `decode/verify/record_moe.cpp:94`, `decode/verify/expert_resources.cpp:52` | the layer's FFN is the shared-expert path at 17,408 without the sigmoid gate |
| Dense FFN tensors | `decode/layout.cpp:60-63`, `decode/layer.cpp:330` (`moe_shared` needs `ffn_gate_inp_shexp` and the `_shexp` names) | `ffn_gate`, `ffn_up`, `ffn_down`, no router, no gate input |
| Prefill experts | `prefill/lifecycle.cpp:63` (refuses `n_expert < 1`), `prefill/routing.cpp:25`, `prefill/expert_stream.cpp:23`, `prefill/experts.hpp`, `prefill/expert_fused.cpp`, `prefill/cpu_experts.cpp` | a dense prompt FFN |
| Learned profile and swaps | `serve/tier_profile.cpp:14`, `serve/tiers.cpp`, `serve/memory.cpp`, `serve/rank_swaps.inc` | skipped at 0 experts |
| Drafter | `load/sessions.cpp:185` | the 27B drafter's geometry |
| Quality flags | `adapter.cpp:43` (`--resident-experts`) | flags without the expert tier for a dense pack |
| Token embedding | `load/model.cpp:59` (vocabulary 248320 written in) | the vocabulary from the pack, as `describe_meta` now reads it |

Evidence: `adapter_registry_test` 24 of 24 (10 new: the 27B pack accepted as geometry and refused by name, no expert
keys and `expert_count` 0, the missing FFN width, the vocabulary from the pack); `ple_reader_test --selftest`
(`ple_consts_from`: the pack's EOS, a structural key refused, a 320-wide head refused); the changed `.cu` files
compile to main's PTX (`gates/qwen4-27b-shape/ptx-compare.txt`). Flash-Next and A3B output on a card is not checked:
greedy identity against main and `ple_parity` wait for a GPU.

**Update 2026-12-18, the PLE EOS.** The pack read of `qwen4exp.ple.eos_token_id` above is removed; the hash cuts at the
compiled `PLE_EOS_TOKEN_ID` (248044) again. `tools/convert/checkpoint.py:590` writes that key from
`text_config.eos_token_id`, which in a Qwen config can be `<|im_end|>` (248046), not `<|endoftext|>`; reading it would
change the PLE hash of a shipped pack that carries 248046 and break the llama.cpp parity. No shipped pack's value has
been read. The `ngram_size`, `heads_per_ngram` and `conv_kernel` refusals stay. Release day: compare the pack's
qwen4exp.ple.eos_token_id with PLE_EOS_TOKEN_ID before reading it from the pack.

## Step 3, 2026-12-18

**(a) QSA query group 6: done.** `qsa_decode_attn.cu`, `qsa_dec_attn.cu` (verify, segment, draft) and
`qsa_prompt_attn.cu` are built at G 6 beside 12 and 8. A group narrower than 8 needed guards that the wider groups
never reach (one head per warp in the chunk softmax, MMA rows 0 to 7 in the draft and prompt kernels, and the int8
prompt merge's rows `warp * G + gid`, where rows 6 and 7 would land on the next warp's). Every G 12 and G 8 function
compiles to the same PTX as main (`gates/qwen4-27b-shape/ptx-qsa-g6.txt`). `qsa_decode_attn_groups_parity` runs G 6;
it waits for a GPU.

**(b) The gated-residual read at rank 640: needs a design decision, not started.** The table above says "a wider
scratch and a third instantiation"; the code needs more than that.

- `hc8_gr.cu:25` `MAX_LR = 512`: the generic 8-bit read, the one `hc_read_ada` must equal bit for bit, refuses rank
  640 (`hc8_gr.cu:291`). Raising it changes the up kernel's shared array (`hc8_gr.cu:180`) and loop count
  (`hc8_gr.cu:200,224`) for Flash-Next and A3B too, so it needs a template on the rank bound or a second build.
- `hc_read_ada.cu:57`: the class geometry takes 160 < D / 32 <= 320 scale groups per row: each down thread takes two
  runs of groups (g and g + 160). At n_embd 5120, D / 32 is 640, four runs. The class tile (`kPlaneF4`, two runs), the
  per-thread weight registers (`down_unit`'s `qa[2][2]`, under `__launch_bounds__(512, 1)`) and the shared-memory
  budget (`kSmemMax` 98 KiB) are all built for two runs.
- The choice: route the 27B through `hc8_gr`'s three kernels only (a rank bound of 640 there; `hc_read_ada` stays at
  Flash-Next and A3B, a speed item for later), or redesign `hc_read_ada`'s down phase for four runs.

## Step 3, (b) to (d), 2026-12-18

Decisions by the maintainer on 2026-12-18: the 27B's gated-residual read runs on `hc8_gr` only, and the tuned 2560
reads refuse the 27B by name.

- **(b) Rank 640: done on `hc8_gr`.** The up kernel's rank bound is a template parameter (`hc8_up_body`), built at 512
  for Flash-Next and the A3B and at 640 for the 27B. `hc_read_ada` reports the 27B as unsupported and refuses it by name
  if it is called. hc_read_ada at rank 640 is a speed item: four runs per row need a new down-phase layout.
  `hc8_parity` checks the 27B read (n_embd 5120, rank 640) against the copies' exact values in double.
- **(c) The tuned 2560 reads: done.** `fused_gr_read`, `fused_gr_read_multi` (the BF16 read) and `hc_fused_ada_read`
  refuse the 27B by name; the 27B takes the 8-bit read, as the A3B does. Tuned reads at n_embd 5120 and rank 640 are a
  speed item.
- **(d) The heads at n_in 5120: done for the Q6_K exact head and its fused argmax, and for the Q8_0 heads** (the
  plane-layout exact and two-stage head, `q80_vhead.cu`, and the 2-bit draft copy, `q80_proxy.cu`). The Q6_K 2-bit
  copies (`q6k_proxy_*`) and the Q6_K verify head (`q6k_vhead`) are 2560-only entries with no width argument: they
  refuse the 27B by name (`refuse_active_shape`), and `q6k_vhead_supported` answers false (Step 2). At 160 blocks the
  Q8_0 draft argmax's final kernel spills 120 bytes (ptxas): a speed item.
- Every changed `.cu` compiles to main's PTX for Flash-Next and the A3B (`gates/qwen4-27b-shape/ptx-gr-rank640.txt`,
  `ptx-heads-5120.txt`). The parity tests at the 27B's widths (`hc8_parity`, `q6k_head_parity_q27`,
  `q80_vhead_parity_q27`, `q80_proxy_parity_q27`, `qsa_decode_attn_groups_parity`) wait for a GPU; they skip (exit 77)
  without one.

GPU tests that do not skip without a CUDA device (no `SKIP_RETURN_CODE 77` in `CMakeLists.txt`, 2026-12-18): 58 of
the 120. On this host `qsa_dec_attn_parity` and `qsa_seg_parity` exit 2 at their first CUDA call, with the same source
as main. `cuda_device_selftest` fails without a device on purpose.

## Step 2, the dense FFN and the 2560-only entries, 2026-12-18

**The 2560-only head entries refuse the 27B by name.** `q6k_proxy_pack`, `q6k_proxy_top1`, `q6k_vproxy_pack`,
`q6k_vhead` (`q6k_head.cu`) and `q5k_proxy_pack`, `q5k_proxy_top1` (`q5k_head.cu`) take no row width and read rows of
2560; `q6k_vhead_supported` answers false for the 27B. Each entry ends with its name and the shape
(`refuse_active_shape`) when the 27B is active, so no 27B run reaches them with rows of 5120. Host code only: the PTX
of every existing kernel is as main (`gates/qwen4-27b-shape/ptx-heads-refuse-and-dense-ffn.txt`).

**The dense FFN (`n_expert == 0`), done for decode, verify and prefill.** The layer's FFN is one SwiGLU at `n_ff`
(17,408) with tensors `ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`, no router and no scalar gate. The
shared-expert path takes that width without a redesign: `shared_expert_multi` is a sequence of element-wise SwiGLU,
quantize and generic `native_mmvq` launches with grids from `n_ff` and no shared memory; `shared_expert_scratch_bytes`
and `native_q8_1_bytes` scale with `n_ff`; `native_mmvq` and `bf16_proj` take any width that is a multiple of 32
(17,408 is). `shared_expert_multi` gains one branch: a null `gate_inp_bf16` skips the scalar gate and its multiply, so
`out` is `down(swiglu(gate, up))` alone. Flash-Next and A3B call it with the gate and compile as before.

- `decode/layout.cpp`: a dense pack requires `ffn_gate/up/down.weight` and no `ffn_gate_inp`, `_shexp` or
  `ffn_gate_inp_shexp`; a pack with experts the reverse. `native_dense.cpp` serves the three dense names as native
  matrices (their `native_q8_1` is sized for `max(ne0)` = 17,408).
- `decode/layer.cpp`: `block_layer_pre` stage 4 runs `dense_ffn` instead of the router and rings no doorbell;
  `block_layer_post` combines nothing. The dense FFN calls `shared_expert_multi` with `n_tok` 1, the gate and up rows
  in `MoEBuffers::sh_scratch`, the q8_1 rows in the native matrices' workspace.
- `decode/verify`: the verifier no longer refuses Q27 by name. For `n_expert == 0` it needs no expert tier, sets
  `all_resident_` (the zero-doorbell graph), skips `dm_init`, allocates no ring staging or expert scratch, and sizes
  the q8_1 workspace to `max(n_embd, n_ff)`. `record_layer.cpp` does the half-1 gated-residual read as before and then
  `dense_ffn` (the window's rows at once, `shared_expert_multi` with no gate) into `bo_`; `record_moe.cpp` skips the
  ring and combine and runs only the tail (`post_tail`: the last layer's `gr_write` and a control vector).
- `prefill`: `Prefill::init` accepts `n_expert == 0`; `moe()` returns `dense_ffn` (the shared-expert projections
  with `Gemm::native`, no gate, into `bo_`) before any router or expert code; `moe_bufs` and the `dq_*` dequantized
  expert blobs take no space for a dense pack. A dense chunk still holds the shared-expert scratch (`sgate`, `sup`,
  `sh_h`: `T * n_ff` each), which at 17,408 is about 2.3 GB at 8,192 tokens: a layout item.

Not wired for a dense pack: the loader (`load/*` still expects a pack with expert sections and an expert profile),
the legacy `session_capture`/`session_loop` host loop (its captured graphs would wait on a doorbell a dense layer
does not ring), and the draft layer. `k27BKernelsReady` stays false. Tests: `layout_check_test` adds a dense geometry
(5120, 64 layers, 17,408, no experts): its table passes and a missing `ffn_down`, a wrong FFN width and a routed table
against the dense geometry each fail. No test runs on a GPU here.

## Step 3, PLE at 5120 and mid_chain, 2026-12-18

**PLE table at 320-value heads (`PLE_HEAD_DIM`).** `ngram.hpp` adds `PLE_HEAD_DIM_MAX` 320 (the 27B's n_embd / 16)
and `PLE_ROW_BYTES_MAX` 640 (a BF16 row at that width, the longest format). `PleTable`'s row buffers (`raw`,
`prefetch_raw`, `read_row`) are sized from it, `open` accepts a head of up to 320 values and refuses more by its
width, and `decode` already reads `hd / 32` blocks. `ple_reader_test --selftest` opens a synthetic 320-wide Q8_0
table, checks `head_dim() == 320`, gathers 16 rows into 5120 floats matching the fixture rows dequantized, and
refuses a 640-wide head.

**PLE post-ops and scratch at 5120.** `native_ple_postops.cuh` was built for 2560 and 2048 with fixed pass counts:
the 512-thread gate dot took 8 passes of 512 values (4096) and the 1024-thread row kernel 3 per thread (3072). Both
are now `PARTS = max(8, ceil(N/512))` and `LOOP = max(3, ceil(N/1024))` (10 and 5 at 5120; the same 8 and 3 at 2560
and 2048, whose PTX is identical to main). The shared `kq[2][N]` row is 41,092 B at 5120 (PTX), under the 48 KiB
static limit. `native_ple_postops_q27.cu` builds `v_q27`, dispatched by `native_ple_postops.cu` and listed in the
build; `ple.cu` sizes `ple_block_scratch_bytes` for the widest built shape (5120 / 20,480) and no longer refuses the
27B. `ple_parity`, `ple_win_parity` and `ple_key_rows_parity` compile; none has run on a GPU.

**mid_chain at 5120: width-generic path first, a speed item.** The tuned `mid_chain_ada.cu` stays built at n_embd 2560
(Flash-Next) and 2048 (A3B): `ada_pick` has no NJ 20 instantiation and `mid_ada_supported` returns false for 5120, so
`record_gdn.cpp` takes the unfused GDN sequence. That path is generic at 5120: `gdn_window.cu` already instantiates NJ
20 (`dec_gdn_rec_supported`), `gdn_conv_l2_multi`, `gdn_ab_multi`, `gdn_step_norm_multi` read their widths from
arguments, and `dense_proj` uses `native_mmvq`. Mid-chain at 5120 is a speed item; `mid_chain_ada.cu` is unchanged
(8 of 8 PTX functions identical to main). Not verified on a GPU.

## Read-only audit for step 5 and k27BKernelsReady, 2026-12-18

No code changed in this entry. Line numbers are the commit before it.

**k27BKernelsReady.** Defined at `src/models/qwen4exp/meta.hpp:118` (`false`). Read only at `meta.hpp:164`
(`unsupported_geometry`), called by `validate_meta` through `model::check_architecture` (`src/model/registry.cpp:84`)
at start (`src/program/cli/startup.cpp:110`, `src/program/generate/adapter.cpp:326`). Its other readers are the
comment in `load/qfn_run.cpp:28` and `tests/model/adapter_registry_test.cpp:152,154` (static assert and refusal check).
While it is false a 27B pack is refused by the name "Qwen4-27B shape, whose kernels are not finished yet" before any
weight moves.

**Path audit.** "Compiles" means the target builds here and the GPU test, where one exists, did not run (no card).

| Path | File:line | 27B behaviour | Evidence |
|---|---|---|---|
| `refuse_active_shape` in `fused_gr_read_multi`, `fused_gr_read` | `kernels/fused_gr.cu:695,725` | Not reached: `hc8_gr_read_multi` succeeds first at 5120 / rank 640 through `hc8_up_wide_kernel` | compiles; `hc8_parity` Q27 section added, not run |
| `refuse_active_shape` in `hc_fused_ada_read` | `kernels/hc_fused_ada.cu:1176` | Draft layer only; `hc_fused_ada_supported()` is false for Q27 (`hc_fused_ada.cu:1169`), so the draft takes `fused_gr_read_multi` | compiles; no 5120 test |
| `refuse_active_shape` in `hc_read_ada` | `kernels/hc_read_ada.cu:700`; `hc_read_ada_supported` 678-681 | `hc_read_ada_supported` false; callers `record_layer.cpp:110-118`, `record_head.cpp:47-50` take `fused_gr_read_multi`, which takes `hc8_gr` (3 kernels) | compiles; `hc_read_ada_parity` 2560/2048 only; `hc8_parity` Q27 not run |
| `native_ple_postops`, `native_ple_window`, `native_ple_postops_batch` refuse | `kernels/native_ple_postops.cu:37,46,59` | Not reached; switch returns `v_q27` (`native_ple_postops_q27.cu`) | compiles; `ple_parity`, `ple_win_parity`, `ple_key_rows_parity` 2560 only, not run |
| `q5k_proxy_pack`, `q5k_proxy_top1` refuse | `kernels/q5k_head.cu:515,530` | Draft head only; no proxy is built at 5120 (`decode/mtp/head.cpp:154` builds non-Q8_0 proxy only at 2560) | compiles; no 5120 test |
| `q6k_proxy_pack`, `q6k_proxy_top1`, `q6k_vproxy_pack`, `q6k_vhead` refuse; `q6k_vhead_supported` | `kernels/q6k_head.cu:797,812,837,864`; `856-858` | `q6k_vhead_supported` false for Q27 (`857`): no vproxy, no vhead scratch (`decode/native_head.cpp:37,105`, `verify/lifecycle.cpp:270-276`); verify head and sampling take the exact `q6k_head_mmvq` at 5120 (`verify/record_head.cpp:72-73`, `verify/sampling.cpp:76-82`, `q6k_head.cu:720-721`, `764-774`) | compiles; `q6k_head_parity --q27` added, not run |
| `refuse_active_shape` in `s2_expert_grouped` | `kernels/s2_expert_grouped.cu:60` | Not reached (dense: `n_expert` 0, no routed experts) | compiles; no Q27 test |
| `fused_gr_supported` | `kernels/fused_gr.cu:713`; `decode/layer.cpp:1175,1319`; `verify/lifecycle.cpp:163` | False at 5120/640. Verify takes `hc8_gr`; decode takes the generic `gr_read`/`gr_write` (`gr.cu`), whose 8-bit path is `hc8_gr` | compiles; parity tests 2560/2048; `hc8_parity` Q27 not run |
| `mid_chain_supported` / `mid_ada_supported` | `kernels/mid_chain.cu:23`; `kernels/mid_chain_ada.cu:320-327,396-411` | False (only NJ 10 and 8 are built). Fallback: unfused GDN sequence in `verify/record_gdn.cpp:57-95` (`gdn_conv_l2_multi`, `gdn_ab_multi`, `gdn_step_norm_multi`, `dense_proj`), width-generic | compiles; `mid_chain_parity` and `dec_gdn_parity` are 2560/2048 only; untested at 5120 |
| `qsa_dec_fused_supported` | `kernels/qsa_dec_fused.cu:290-292` | True for Q27 (head_dim 256, idx 128, block 4, n_rot 64). It assumes rope width 64: `meta.hpp` does not read `rope.dimension_count` | compiles; no 5120 GPU test |
| `qsa_dec_attn_supported` / `group_built` | `kernels/qsa_dec_attn.cu:788-789`, `732-734` | True for fp16 and int8 KV; false for `q4_0`/K8V4 KV, which fall back to `qsa_decode_attn_batch` (`qsa_decode_attn.cu:236-238`, group 6 accepted) | compiles; `qsa_decode_attn_groups_parity` G 6 added, not run |
| `qsa_prompt_attn_batch` | `kernels/qsa_prompt_attn.cu:858-866` | Accepts group 6 (`s.n_head == 6 * s.n_head_kv`) | compiles; prompt parity 2560 only, not run |
| `q5k_head_supported` / `q5k_head_mmvq` / `q5k_head_top1` | `kernels/q5k_head.cu:368-369,374-378,383` | `q5k_head_supported(5120, ncols)` true for 1..6 columns via the generic `BPR=0` kernel (`117-140`), false for 7..8 (shared memory > 96 KiB), which fall back to `native_mmvq` (`record_head.cpp:83`). `q5k_head_top1` returns false for any `n_in != 2560`; the draft falls back to `q5k_head_mmvq` (`mtp/forward.cpp:345-353`) | compiles; `q5k_head_parity` is 2560 only; untested at 5120 |
| `q6k_head_supported` / `q6k_head_mmvq` | `kernels/q6k_head.cu:720-721`, `764-774` | True at 5120 (`BPR_WIDE = 20`); exact head built. `q6k_vhead` not built for 5120 | compiles; `q6k_head_parity --q27` added, not run |
| `q80p_supported`, `q80p_*`, `q80_proxy_*` | `kernels/q80_vhead.cu:766-768`; `kernels/q80_proxy.cu:209,217,230,246`; `head_proxy.cuh` | True at 5120 (160 blocks). The screen uses dynamic shared memory and opt-in at this width (`q80_vhead.cu`); proxy and verify head take 5120 | compiles; `q80_vhead_parity --q27`, `q80_proxy_parity --q27` added, not run |
| `dense_tc_supported` | `kernels/dense_tc.cu:548-554`, mask `600` | True at 5120 and 6144 (both multiples of 512); mask 29 uses dense_tc for GDN qkv, GDN out, QSA q and QSA out | compiles; `dense_tc_parity` is 2560 only; untested at 5120/6144 |
| Verify unrolled `gdn_ab_multi` | `kernels/verify_kernels.cu:860-876` | Only `n_embd == 2560` takes `gdn_ab_multi_unrolled_kernel<...,10>`; 5120 takes generic `gdn_ab_multi_kernel<4 or kVerifyMaxT>` | compiles; `dec_gdn_parity` 2560/2048; untested at 5120 |
| `dec_gdn_rec_supported` | `src/kernels/cuda/gdn_window.cu:429,433-443` | True at 5120 (NJ 20); decode GDN path | compiles; `gdn_seg_split_parity` has 5120; not run |
| `gdn_prompt_supported` | `src/kernels/cuda/gdn_prompt.cu:575-579` | True for 27B (state 128, 16 key / 48 value heads, 4 taps) | compiles |
| Dense FFN (`n_expert` 0) | `decode/layer.cpp:389,1265`; `verify/record_layer.cpp:292`; `prefill/routing.cpp:17` | Runs `shared_expert_multi` / `Gemm::native` at `n_ff` 17,408; `layout_check_test` proves the dense tensor contract | CPU test (`layout_check_test`); kernels compile, no GPU run at 17,408 |
| PLE table at 320 | `kernels/ngram.cpp:225-232`, `kernels/ngram.hpp:60-64` | Accepts 320-wide heads and gathers 16 x 320 into 5120 floats | CPU test (`ple_reader_test --selftest`) |
| Prefill `gr_write_norm_rs_kernel` | `prefill/kernels.cu:276,288` | **Not a fallback: out of bounds.** `v[GRW_PER]` holds 10 values for n 2560; at n 5120 the loop writes `v[10..19]`. Must be fixed before a 27B prefill runs | compiles only |
| Native embedding vocabulary | `load/model.cpp:59` | Calls `native_embed.load(..., 248320)` with the vocabulary written in, not read from the pack (the 27B prediction is 248,320, so it fits only if the release keeps it) | compiles; no test with another vocabulary |
| Loader for a dense pack | `load/qfn_run.cpp:41`, `load/sources.cpp:57,63`, `load/cache_size.cpp:251`, `load/model.cpp:84-104` | Refuses to start even with `k27BKernelsReady` true: requires `experts` and `experts.layout` sections; `ExpertSource`/`ExpertCache` refuse `n_expert <= 0`; profile and expert arena paths still run | no dense-pack test |
| Draft layer / MTP | `load/sessions.cpp:184-199`, `decode/mtp/load.cpp:112-120` | Not wired for dense 27B; if the pack carries `mtp/*` the drafter assumes an expert section and 2560/2048 draft widths; the docs' step 2 entry says so | no test |

**Sum of the audit.** With `k27BKernelsReady` set true, the work that blocks a real pack is not the kernel fallbacks
above, which all compile and are generic at 5120, but: the loader for a pack without experts (`load/qfn_run.cpp:41`
and the rest above), the prefill `GRW_PER` out-of-bounds (`prefill/kernels.cu:276`), and the converter/synthetic
support below. The speed items (tuned kernels at 5120) are listed in the earlier entries.

### Step 5 feasibility

`tools/synth_qwen4exp.py` has only the `a3b` shape (`SHAPES`, lines 36-53) and writes a router plus three expert
tensors per layer; it has no dense `q27` shape yet. A dense 27B synthetic from it, in F16 (`dt` F16 for the 2-D
weights, F32 for the small tensors its `is_f32` names), has these parameters (from the tensor set in
`decode/layout.cpp` and `tools/convert/checkpoint.py`, with the predicted widths: n_embd 5120, 64 layers, 48 GDN,
16 QSA, n_ff 17,408, vocab 248,320, default `--ple-vocab 2003`):

| Group | Parameters | GiB F16 |
|---|---|---|
| Dense FFN `ffn_gate/up/down` (64 layers) | 17,112.8 M | 31.88 |
| Gated residual `hc_*` down/up/inject/norm (64 layers) | 3,368.6 M | 6.27 |
| GDN tensors (48 layers: qkv, gate, out, conv1d, alpha, beta, a, dt, norm) | 5,562.1 M | 10.36 |
| QSA tensors (16 layers: q, k, v, o, indexer q/k, norms) | 1,730.2 M | 3.22 |
| PLE layer `blk.1` (`ple_key`, `ple_value`, conv1d, norms) | 131.2 M | 0.24 |
| `token_embd.weight` (5120 x 248,320) | 1,271.4 M | 2.37 |
| `output.weight` (5120 x 248,320) | 1,271.4 M | 2.37 |
| `output_hc_norm/down/up` | 26.2 M | 0.05 |
| `per_layer_token_embd.weight` (320 x 32,288 rows) | 10.3 M | 0.02 |
| **Total** | **30,484.1 M** | **56.78** |

With the script's F32 small tensors (36.9 M parameters) the file is 56.85 GiB plus metadata and tokenizer (a few MB
with the shipped tokenizer). The default in the script is `--ple-vocab 2003` (32,288 rows in all, the table above); if
the shipped 16 heads of about 20 M rows each were used instead, the table alone would be 320 x ~320 M = 102.4 G
parameters, 190.7 GiB F16. `df -h /home` here: 248G total, 224G used, **23G free** (22.1 GiB, 23,743,901,696 bytes).
A full synthetic 27B F16 GGUF is not possible on this host, and llama-quantize needs that F16 file first while it
writes a quantized copy (about 18 to 25 GB for a tier at these widths), so quantization is doubly impossible here.

**What fits instead.** A small synthetic file for `meta.hpp`, the adapter's shape check and `tools/convert:`

- `meta.hpp` and the adapter shape check need metadata only: `general.architecture qwen4exp`, the sixteen keys
  `read_geometry` reads for a dense pack (`block_count 64`, `embedding_length 5120`, `feed_forward_length 17408`,
  `attention.head_count 24`, `attention.head_count_kv 4`, `attention.key_length 256`,
  `full_attention_interval 4`, `attention.indexer.head_count 4`, `attention.indexer.key_length 128`,
  `ssm.state_size 128`, `ssm.group_count 16`, `ssm.time_step_rank 48`, `ssm.conv_kernel 4`, `ssm.inner_size 6144`,
  `hyper_connection.count 4`, `hyper_connection.low_rank 640`) and `tokenizer.ggml.tokens` for `describe_meta`
  (`n_vocab`). No weight tensors are needed. This also exercises `unsupported_geometry`'s refusal (until the flag).
- `tools/convert` at this commit requires `tokenizer.ggml.{model,tokens,token_type,merges}` (`export_tokenizer`) and
  `S.Experts` needs, per layer, `blk.N.ffn_gate_inp.weight` and `blk.N.ffn_{gate,up,down}_exps.weight`, with
  `per_layer_token_embd.weight` in PLE_READER_TYPES. A dense 27B source today fails `S.Experts` with "the model has
  no expert tensors" (`tools/convert/model_sections.py:274-276`), so converter dense support is a prerequisite.
- **Recommendation:** build one tiny (tens of KB to a few MB) synthetic GGUF for converter and shape checks, and
  keep the full F16 file off this host:
  - metadata: the sixteen Q27 keys above (no `expert_count`/`expert_used_count`), plus a small tokenizer metadata
    with the full 248,320-token list only if testing `n_vocab` (about 3 MB; a 256-token test tokenizer works for the
    mechanics);
  - tensors: a few KB, sized only to pass the converter: `token_embd.weight`, `output.weight` (small),
    `blk.0/1` tensors with the 27B names (`ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` as the dense FFN
    to test the converter mapping; `blk.1.ple_*` and `per_layer_token_embd.weight` Q8_0), and for converter code as
    it stands today, tiny placeholder `blk.N.ffn_gate_inp.weight` and `blk.N.ffn_{gate,up,down}_exps.weight`
    (3-D, `n_expert` 4) because `S.Experts` rejects a file with no expert tensors. Run
    `tools/convert/convert.py --dry-run --no-vision` on it, and feed the same file to `model::check_architecture`
    (or a small `adapter_registry_test` case) to exercise `read_geometry`, `shape_of`, `geometry_diff` and
    `describe_meta`.
  - A two-block file with real 27B widths would be about 6.8 GiB in F16 with the full vocabulary (or 1.8 GiB with a
    small tokenizer), before any conversion output; it adds little over the tiny file and still fails the shape
    check on `block_count` 2 unless the metadata says 64.

### What must exist before k27BKernelsReady can be true

1. Fix `prefill/kernels.cu:276` (`GRW_PER` = 20, or a loop not bounded by 2560). This is a host/kernel-bound edit
   (CPU-only work) but its proof needs the 5120 prefill parity run in item 5.
2. **CPU-only work:** dense-pack loader: `load/qfn_run.cpp:41` and `load/sources.cpp` / `load/model.cpp` skip expert
   sections, expert profile, expert source, expert cache and pools when `n_expert == 0`; update `load/model.cpp:59`
   to read the vocabulary from the pack instead of 248320.
3. **CPU-only work:** converter and synth: dense branch in `tools/convert/model_sections.py` (`Experts`) and
   `tools/convert/checkpoint.py` (`feed_forward_length`, dense FFN tensors, `qwen4exp.ple` for 27B);
   `tools/synth_qwen4exp.py` `q27` shape (dense FFN, 5120/10240/17408 mapping, K/V 4 heads -> 1024, PLE head 320).
4. **CPU-only tests:** update `adapter_registry_test` (static assert and acceptance when the flag is true), keep
   `layout_check_test` (already dense) and add the tiny converter/shape synthetic and a Q27 metadata-only test.
5. **GPU parity at the 27B widths (not CPU-only):** run and pass `hc8_parity` Q27 section (and `gr_parity` /
   `hc_read_ada` fallback at rank 640), `qsa_decode_attn_groups_parity` G 6 and `qsa_prompt_attn_batch` G 6,
   `q6k_head_parity --q27`, `q80_vhead_parity --q27`, `q80_proxy_parity --q27`, `ple_parity`/`ple_win_parity`/
   `ple_key_rows_parity` at 5120 (Q27 variant), `dense_tc_parity` or `dense_ops_parity` at 5120/6144, the dense FFN
   at 17,408, the 5120 prefill case, and the unfused GDN sequence (`gdn_ab_multi` generic) at 5120; then a synthetic
   Q27 pack end to end against llama.cpp.
6. **Not CPU-only:** wire or refuse the draft layer for a dense pack (`mtp/load.cpp`, `mtp/forward.cpp`).
7. **Speed items, after correctness (not blockers):** tuned 5120 versions of `hc_read_ada`, `mid_chain_ada`,
   `fused_gr`/`hc_fused_ada`, the `gdn_ab_multi` unrolled kernel, `q6k_vhead`/2-bit copies and proxies at 5120,
   `q5k_head_top1` at 5120, and the PLE host/kernel launch layout if measurement needs it.

## Prefill KV append geometry and prompt buffers, 2026-12-18

**KV append now takes the pack's head count and width.** `prefill/kernels.cu` keeps `kv_append_kernel` (2 x 256) and its
dispatch path for Flash-Next and A3B, and adds `kv_append_kernel_geo` with `n_kv_heads` and `head_dim` kernel arguments
for the 27B's 4 x 256. Host `kv_append` (`prefill/kernels.hpp`) takes `n_kv_heads` and `head_dim`, refuses a width not
a multiple of 64, calls the narrow kernel at 2 x 256 and the geometry kernel otherwise; its grid is
`(T, n_kv_heads, 2 * (head_dim / 64))`, the row stride is `n_kv_heads * head_dim`, and the INT8 scale stride is
`head_dim / 64`. `prefill/qsa.cpp` passes `s.n_head_kv`/`s.head_dim` and uses those shapes for `rms_rows`, `rope`,
`fwht256_inplace`, and the indexer's `s.idx_n_head`/`s.idx_dim`; `prefill/draft_kv.cpp` passes `g.n_head_kv`/
`g.head_dim` (its other K/V steps were already geometry-driven). The PTX comparison against main `1d44365` is
`gates/qwen4-27b-shape/ptx-prefill-kv.txt`: 29 functions identical (including `kv_append_kernel`, same normalized
body hash), 0 differ or gone, 2 new (`kv_append_kernel_geo` and the earlier `gr_write_norm_rs_wide_kernel`). This host
has no cuobjdump or nvdisasm, so SASS is unverified.

**Kc/Vc buffers and other prompt-side checks.** `prefill/layout.cpp` sizes `m.Kc`/`m.Vc` as `T * n_head_kv * head_dim`
floats (1024 per token at the 27B, 512 at Flash-Next/A3B), and `idx_raw`/`q_idx` from `s.idx_dim`/
`s.idx_n_head * s.idx_dim`, in both `carve` and `qsa_set_bytes`. `layout_check_test` now links the prefill
layout and checks that `qsa_set_bytes` grows by exactly the two extra K/V head rows per token from 2 to 4 KV heads
(65,536 bytes at 16 tokens x 256 dim); it passes. `take_stage`, hybrid K8V4 and Q4_0 paths already used those shape
fields. Other prompt-side paths checked at the 27B widths: `qsa_prompt_attn_batch` takes 4 KV heads and group 6
(`grid.y = s.n_head_kv`, row index uses runtime `n_kv_heads`, group guards are the step 3(a) ones); there is no head
call in the prefill path (the prompt ends at `load/prefill.cpp` decode handoff; the head path at 5120 is the decode
one recorded earlier); PLE uses active `N` 5120 and `ple_hc_dim` 20480 with the 320-wide table (CPU selftest passes);
dense FFN uses `FF` 17408 through the shared-expert path (CPU layout test passes).

**What still waits for a GPU.**
- `kv_append_kernel_geo` at 4 x 256 (and the narrow kernel at 2 x 256, to confirm unchanged values) against the
  reference layout: no GPU here; only compilation and PTX comparison were checked.
- QSA prompt attention at 4 KV heads and group 6 (`qsa_prompt_attn_batch` / `qsa_prompt_attn.cu`), including the
  prompt-path parity or a synthetic 4-head test; `qsa_decode_attn_groups_parity` G 6 still skips with exit 77 here.
- 5120 prefill: `layout_check_test` checks sizing math, not device buffers; the 5120 prefill run at dense FFN 17408,
  PLE 320/5120 post-ops, GDN prompt sequence and the QSA prompt path waits for a card, as do `hc8_parity` Q27,
  `q6k_head_parity --q27`, `q80_vhead_parity --q27`, `q80_proxy_parity --q27`, and end to end on a synthetic Q27 pack.
- `k27BKernelsReady` stays false; converter dense support and the `q27` synthetic shape are still undone (audit
  items 3 and 4). The earlier `gr_write_norm_rs` wide kernel and dense-pack loader fixes (`5268c22`, `be1c503`) also
  wait on the same GPU prefill checks; SASS on a host with cuobjdump.

## Dense draft layer (MTP) for a dense pack, 2026-12-18

The drafter reuses the main dense FFN path without a new kernel. The audit found routed-expert assumptions in the
pack/drafter wiring, not in the draft head or in verify of drafted rows: `load/qfn_run.cpp` and
`adapter.cpp planned_spec` only enabled a drafter when `mtp/experts` existed; `load/sessions.cpp` derived the draft
geometry's expert count from `mtp/experts`; `decode/mtp/load.cpp` required `mtp/experts` and `mlp.shared_expert.*`
weights; and `decode/mtp/forward.cpp` always ran the router (`mlp.gate.weight`), routed experts, combine and the
scalar-gated shared expert, with `logits_`/`parts_`/`hit_*` buffers and `xqr_` sized for the 2560/2048 expert widths.
The draft head (`head.cpp`) and the verifier's dense branch (`verify/lifecycle.cpp`, `record_layer.cpp`,
`expert_resources.cpp`, `record_moe.cpp`) already take 5120 and `n_expert == 0`.

Changes:
- `load/qfn_run.cpp` and `adapter.cpp` enable `mtp/*` on a dense pack without `mtp/experts`; `load/sessions.cpp` keeps
  `draft_geometry.n_expert == 0` and derives expert counts only for a sparse target.
- `decode/mtp/load.cpp` skips the experts section and its allocation at `n_expert == 0`; the dense index is checked for
  Q8_0 `fc_embedding`, `fc_hidden`, `self_attn.{q,k,v,o}_proj`, and dense FFN `ffn_gate/up/down.weight` (or the HF
  `mlp.gate_proj/up_proj/down_proj.weight` names) with the 27B shapes; expert buffers and `moe_hit_grouped_scratch_bytes`
  are not allocated, and `xqr_` is sized for `max(n_embd, n_ff) = 17,408`.
- `decode/mtp/forward.cpp` runs `shared_expert_multi` with `gate_inp_bf16 = nullptr` and the dense Q8_0 FFN weights,
  writing `y_` directly; no router, routed experts, combine or scalar gate. `decode/mtp/tensors.cpp plan_bytes` checks
  the dense tensors and counts no experts. `decode/mtp/draft_kv` and K/V state sizing already use the pack geometry.
- `layout_check_test` now covers `plan_bytes` for a dense MTP index: canonical and HF FFN names pass, a missing
  `ffn_down` and a wrong FFN width fail with their names.

PTX: no `.cu` or `.cuh` changed (`gates/qwen4-27b-shape/ptx-mtp-dense.txt`), so Flash-Next and A3B PTX is unchanged
from `f77bea6` and the earlier main comparisons; the dense FFN reuses `shared_expert.cu` as recorded in
`ptx-heads-refuse-and-dense-ffn.txt`. This host has no cuobjdump, so SASS is unverified.

**What still waits for a GPU.**
- `MtpDrafter::load` and dense graph capture/launch at 27B widths (`n_embd` 5120, `n_ff` 17,408, 4 KV heads, group 6
  QSA, 4-source dense FFN) on a real card; only the host code compiled and the CPU file check ran here.
- Draft head paths at 5120 on a dense pack (Q6_K/Q8_0/Q5_K heads and the Q5_K fallback), draft attention with 4 KV
  heads and group 6, and verify windows containing drafted rows.
- A dense 27B end-to-end run with an MTP section, including prefill-draft K/V, `--spec 8`, and the main dense FFN at
  17,408; all GPU tests here skip with exit 77.
- Converter and synthetic support (audit items 3 and 4) must write the dense `mtp/dense.index` contract above and put
  the dense FFN tensors in `MTP_Q8`; `k27BKernelsReady` stays false.

## First GPU session gate checklist, 2026-12-18

Run this in order once a 24 GB Ada card is available. This host has no card: the CPU rows below were run here; the
card rows were not, and each card test that has a skip exits 77 without a device. Build once:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/var/tmp/halo-cuda/p135/nvidia/cu13/bin/nvcc \
  -DCUDAToolkit_ROOT=/var/tmp/halo-cuda/p135/nvidia/cu13
ninja -C build -j 2 layout_check_test adapter_registry_test model_file_test ple_reader_test \
  hc8_parity qsa_decode_attn_groups_parity q6k_head_parity q80_vhead_parity q80_proxy_parity \
  dense_tc_parity gdn_seg_split_parity
```

**CPU rows (run first, no card needed).**

| Test | Command | What pass looks like |
|---|---|---|
| Dense layout and MTP files | `./build/layout_check_test` | `layout_check_test: passed`; covers dense 27B layout, MTP dense `plan_bytes`, QSA K/V sizing at 4 heads, Q8_0 draft-proxy bytes at 5120, Q27 `Prefill::layout_fits` |
| Adapter geometry | `./build/adapter_registry_test` | exit 0 and every line starts `ok`; Q27 recognition and the current by-name refusal while the flag is false |
| Model file sections | `./build/model_file_test` | all checks `ok` and `all passed` |
| PLE table at 320 | `./build/ple_reader_test --selftest` | exit 0; `Q8_0/Q5_1/BF16 PLE row decode: OK`, `PleTable::warm_rows: OK`, `ple_consts_from: OK`; 320-value head reads, 640-wide refused |

**Card rows, in run order.** Run each directly; `ctest --test-dir build --output-on-failure -R '<name>'` runs the
same binary. `q6k_head_parity_q27`, `q80_vhead_parity_q27` and `q80_proxy_parity_q27` are the ctest names.

| Area | Command | What pass looks like |
|---|---|---|
| hc8 rank 640 | `./build/hc8_parity` | `hc8_parity: ok`; lines `27B read (n_embd 5120, rank 640) ...` and `token count / column independence: bitwise` |
| QSA group 6 decode + prompt | `./build/qsa_decode_attn_groups_parity` | `qsa_decode_attn_groups_parity: all passed`; lines `24/4 (G 6)` for FP16/INT8 are `bitwise` and `prompt_attn ... ran` (also covers the draft cap 8192) |
| Q6_K head at 5120 | `./build/q6k_head_parity 20000 5 --q27` | `q6k_head_parity: OK (bitwise)` |
| Q8_0 vhead at 5120 | `./build/q80_vhead_parity 20000 3 --q27` | `q80_vhead_parity: OK` |
| Q8_0 proxy at 5120 | `./build/q80_proxy_parity 100000 200 --q27` | `q80_proxy_parity: OK` |
| dense_tc at 5120/6144/17408 | `./build/dense_tc_parity` | `PASS`; includes the Q27 `q27 qkv Q8_0`, `q27 q/out/z`, `q27 FFN gate/down Q6_K` cases (5120/6144/17408) |
| GDN generic sequence at 5120 | `./build/gdn_seg_split_parity` | `PASS`; the `n_embd 5120` segment rows are `bitwise` |

**Not yet a GPU target; do not flip the flag until these pass (or a synthetic Q27 run covers them):**

- **5120 PLE block/window/key:** `ple_parity`, `ple_win_parity` and `ple_key_rows_parity` still use the 2560 fixture
  (`--selftest` requires the fixture; no Q27 mode). The CPU table test above is the only PLE 320/5120 check today.
- **Dense FFN 17408:** `dense_tc_parity` covers its projections; no GPU `shared_expert_multi`/verify/prefill test at
  `n_ff` 17,408 exists yet.
- **Prefill at 5120 and 4 KV heads:** QSA prompt attention at G 6 is covered by
  `qsa_decode_attn_groups_parity`; generic GDN at 5120 by `gdn_seg_split_parity`; `layout_check_test` covers the Q27
  prompt buffer layout; no full 5120 prefill parity remains a target to add.
- **Dense MTP on GPU:** load, draft graphs, 5120 draft head and verify of drafted rows have no Q27 GPU test; only
  `layout_check_test` covers the dense index and proxy sizing.
- `q6k_vhead_parity` and `q6k_proxy_*` are 2560-only; `q6k_vhead_supported` is false for Q27 and they must refuse Q27.
- `qsa_prompt_attn_parity 32768 2048 1` is a 2560 test; use `qsa_decode_attn_groups_parity` for G 6/4 KV heads.

**The one-line edit when the gate is green.** In `src/models/qwen4exp/meta.hpp:118`:

```cpp
inline constexpr bool k27BKernelsReady = true;   // was false
```

That is the only engine-code edit that enables the shape; the flag is still `false`. In the same change update
`tests/model/adapter_registry_test.cpp:152-155`, whose `static_assert(!k27BKernelsReady)` and by-name refusal check
otherwise fail to compile or pass, and update the refusal note here.

**What must stay refused until then:** any Q27 pack is refused by name at the adapter/model pack check
(`unsupported_geometry`, `meta.hpp:159-168`; `load/qfn_run.cpp:29-36`) before a weight is read. The 2560-only entries
must also stay refused (or fall back, never run at 5120): `q5k_proxy_pack`/`q5k_proxy_top1` (`q5k_head.cu:513,527`),
`q6k_proxy_pack`/`q6k_proxy_top1`/`q6k_vproxy_pack`/`q6k_vhead_supported`/`q6k_vhead` (`q6k_head.cu:794,809,835,856,861`),
`hc_read_ada_supported`/`hc_read_ada` (`hc_read_ada.cu:678,699`), `hc_fused_ada_supported`/`hc_fused_ada_read` (`hc_fused_ada.cu:1169,1174`), the BF16
`fused_gr_read*` path when no hc8 copy exists (`fused_gr.cu:675,717`), `mid_ada_supported` (`mid_chain_ada.cu:396`, false at 5120), and
the grouped expert kernels `s2_expert_grouped` (`s2_expert_grouped.cu:55-60`). `q5k_head_top1` returns false at
5120 so the draft falls back to `q5k_head_mmvq`; `qsa_dec_fused`/`native_rope` assume rotation 64, which needs the
release's `rope.dimension_count` checked before the flag.

## Dense 27B fixed-width sweep, 2026-12-18

Swept `src/models/qwen4exp`, `src/core` (weights, planner, layout), `include/halo/models/qwen4exp` and the shared
kernels on the dense 27B path. **One real mis-size was found and fixed:** `MtpDrafter` sized the draft head's
leading-rows 2-bit copy with `q5k_proxy_bytes()` for every head format. A Q8_0 head at 5120 has 160 blocks per row
(80 uint4, `q80_proxy_bytes`), twice the Q5_K/Q6_K copy's 40 uint4, so `q80_proxy_pack` wrote past the allocation.
`decode/mtp/head.cpp` now chooses `proxy_bytes(head_type, n, n_embd)` (`q80_proxy_bytes` for Q8_0, `q5k_proxy_bytes`
otherwise), and `layout_check_test` checks the 5120 Q8_0 size is twice `q5k_proxy_bytes`. No `.cu`/`.cuh` changed:
`gates/qwen4-27b-shape/ptx-sweep-fixed-width.txt` records the empty device diff, so Flash-Next/A3B PTX is unchanged;
all earlier branch device changes remain as recorded against main `1d44365`.

Other hits, with whether the dense 27B shape reaches them:

| Hit (file:line) | Fixed value/assumption | Reached by dense 27B? |
|---|---|---|
| `include/halo/models/qwen4exp/decode/layout.hpp:28,29,42,49,54` | ModelGeometry defaults 2560, 48 layers, 2 KV, 320 rank, FF 640 | Defaults only until `read_geometry` writes 5120/64/4/640/17408; `shape_of` refuses a mismatch. No size bug |
| `include/halo/models/qwen4exp/kernels/dims.hpp:45-54` | Q27 `N` 5120, `NKV` 4, `LR` 640, `FF` 17408 | Reached; Q27 constants are correct |
| `include/halo/models/qwen4exp/kernels/qsa.hpp:95-109` | QSA defaults 24 heads, 2 KV, 64 rot, idx 4/128/4/2048 | `qsa_shapes(g)`/`shapes_of` overwrite head counts for Q27; indexer/page fields are the same. Reached, correct |
| `include/halo/models/qwen4exp/kernels/ngram.hpp:34-35,42,54-61`; `src/models/qwen4exp/kernels/ngram.cpp:170-171,361-362` | 160 PLE head / 2560 / 10240 defaults | `PleTable::open` sets runtime `hd` and `rb`; buffers are `PLE_HEAD_DIM_MAX` 320; `ple_reader_test --selftest` 320/640 refusal passes. No OOB |
| `include/halo/models/qwen4exp/kernels/native_ple_postops.hpp:8-53`; `native_ple_postops.cuh:43,110,273`; `ple.cu:78-81` | Old 2560/10240 comments; `PARTS`/`LOOP`, `BlockSize` 1024 | Implementation is per-shape; Q27 build uses 10/5 and 41,092 B shared; `ple_block_scratch_bytes` Q27 sized. Reached, correct; GPU parity pending |
| `include/halo/models/qwen4exp/kernels/head_proxy.cuh:17` | default `kNw4 = 2560/64 = 40` | Q5_K/Q6_K proxy paths are 2560-only and refuse Q27; Q8_0 uses `NW4<80>`; not reached by Q27 after fix |
| `src/models/qwen4exp/decode/mtp/head.cpp:14-18,38-40,130-132,157-162`; `mtp/tensors.cpp:89-91` | draft proxy bytes | **Fixed**: Q8_0 5120 needed `q80_proxy_bytes`, not `q5k_proxy_bytes`; CPU test added |
| `src/models/qwen4exp/kernels/q80_proxy.cu:21,209-214,225-255`; `q80_vhead.cu:162-168,758,766-777` | 160 blocks / 80 uint4 at 5120 | Reached for Q8_0 head/proxy; supported at 5120, correct; GPU tests in checklist |
| `src/models/qwen4exp/kernels/q6k_head.cu:26-27,719-774,856-864` | BPR 10 / BPR_WIDE 20; proxy/vhead 2560-only | Exact Q6_K head at 5120 reached and supported; proxies/vhead refuse Q27 (by name / `q6k_vhead_supported` false) |
| `src/models/qwen4exp/kernels/q5k_head.cu:368,383,509-514` | BPR 10, 2560-only top1/proxy | Q5_K draft head at 5120 falls back to `q5k_head_mmvq` (generic `BPR=0`, supported); top1 returns false; proxies refuse Q27. No OOB |
| `src/models/qwen4exp/decode/mtp/load.cpp:226-249`; `mtp/forward.cpp:60,152-177,253-276` | `NKV`, `HD`, `xqr_` = max(N, FF), dense FFN | Reached; uses geometry, `xqr_` 17408 and dense branch; correct |
| `src/models/qwen4exp/decode/layout.cpp:25-26,34-38,67-69,87` | Dense FFN names and FFN kind 2 | Reached; dense contract correct (old 2560 not in code) |
| `src/models/qwen4exp/decode/native_dense.cpp:26-30,55,141` | `ffn_gate/up/down` names; `blk.1.ple_key.weight` | Reached; dense names and PLE layer 1 match the predicted release (PLE layer index needs release confirmation) |
| `src/models/qwen4exp/decode/layer.cpp:484-489,494,780-791` | KV pool formulas; resident threshold 20480 | Reached; all widths use geometry; 20480 is a cell threshold, not a width |
| `src/models/qwen4exp/prefill/common.hpp:22-23` | Prefill defaults 2560/320/640/FF 640 | `set_dims(g)` sets Q27 values in init/layout; reached, correct |
| `src/models/qwen4exp/prefill/layout.cpp:105-108,160-161,235-238,345-347` | QSA K/V and dense MoE buffers | Reached; Kc/Vc `T * 4 * 256`, dense `moe_bufs` zero, FFN buffers 17408; layout CPU test passes |
| `src/models/qwen4exp/prefill/kernels.cu:280-312,544-583,663,723` | `gr_write_norm_rs` 10/20 slots; KV append 2x256 narrow | Q27 selects wide slots 20 and `kv_append_kernel_geo`; narrow path not reached Q27; PTX of both recorded |
| `src/models/qwen4exp/kernels/qsa_prompt_attn.cu:22,66-78,395-397,743-748` | HD 256, G template, 16 rows, G 6 guards | Reached at 4 KV heads/G 6; guards keep rows 6/7 out; GPU parity pending |
| `src/models/qwen4exp/kernels/qsa_dec_attn.cu:25,733-734,812-813,842-843`; `qsa_decode_attn.cu:18,237-245` | Groups 12/8 and 6 | Reached at G 6; supported; GPU parity pending |
| `src/models/qwen4exp/kernels/qsa_dec_fused.cu:24,291` | HD 256, ID 128, R 4, ROT 64 | Reached; Q27 matches; `qsa_dec_fused_supported` does not read rope dim (release check below) |
| `src/models/qwen4exp/kernels/qsa_select.cu:20,722,764,777`; `native_qsa_indexer.cu:34,300,318` | IDX 128/4/4; commit max 16 layers | Reached; Q27 has idx 4/128/4 and exactly 16 QSA layers, so the boundary fits; validators refuse other values |
| `src/models/qwen4exp/kernels/native_rope.cu:100-106`; `qsa_dec_fused.cu:24`; `prefill/kernels.cu:846-848` | head_dim 128/256, rotation 64 | Reached; Q27 is 256/64 as predicted; `meta.hpp` does not read `rope.dimension_count`, check on the real pack |
| `src/models/qwen4exp/kernels/kv_q4.cu:108`; `kv_q8.cu:23,76` | head_dim 256; multiple of 64 | Reached when those KV formats are selected; Q27 head_dim 256, no OOB |
| `src/models/qwen4exp/kernels/verify_kernels.cu:860,590` | unrolled `gdn_ab` only 2560; `fetch_blobs` grid 48*8 | Q27 takes generic `gdn_ab_multi_kernel` (reached, correct; unroll is a speed item); `fetch_blobs` is grid-stride, not a layer bound, and not dense |
| `src/kernels/cuda/gdn_prompt.cu:28,576`; `gdn_window.cu:429-475` | GDN 128 state, 16 key / 48 value heads, n_embd 5120 | Reached; `set_dims` sets 48/10240, `dec_gdn_rec_supported` includes 5120; correct |
| `src/models/qwen4exp/kernels/hc8_gr.cu:25-26,306,335-341` | rank bounds 512 / 640 | Reached rank 640 via wide kernels; correct (prior fix) |
| `src/models/qwen4exp/kernels/fused_gr.cu:24-27,693-728`; `hc_fused_ada.cu:31-34,1169,1176`; `hc_read_ada.cu:39,681,700`; `mid_chain_ada.cu:411`; `mid_chain.cu:23` | 2560/320/2048 speed kernels | Not reached for Q27: hc8_gr/generic GDN selected, or refused by name/false support; pure speed items |
| `src/models/qwen4exp/kernels/dec_moe.cuh:788,825-826`; `dec_moe_host.cuh:83-117,208-221`; `pk_moe.cuh:14-15,247`; `s2_expert_grouped.cuh:46-48,615`; `prefill/moe_fused.cu:47-54,200`; `prefill/moe_fused_iq.cu:76,355`; `include/halo/kernels/cpu/expert.hpp:29,44` | 2560/640 expert widths, FF/gu slot arrays, 10/20 slot arrays | Not reached: dense has `n_expert` 0, no router/routed/CPU expert path; grouped kernels refuse Q27; no fix |
| `src/models/qwen4exp/decode/session.hpp:52`; `layer.cpp:295,314`; `mtp/forward.cpp:239`; `kernels/hc_fused.hpp:46-47`; `verify.hpp:390-405`; `serve/batch.cpp:86,338` | `k=10`/`[10]`/`[8]` arrays | Expert `k=10` paths not reached dense (`K=0`, dense branch); `[8]` arrays are batch/window slots and `[10]` digest words, reached and safe |
| `src/models/qwen4exp/load/engine_local.cpp:24,48` | routing trace layer `< 48` | Not reached dense: no expert dispatch/routing trace; if dense routing tracing is ever added use `g.n_layers` |
| `src/models/qwen4exp/measure/gpu_modes.cpp:215`; `plan/plan.hpp:24,52`; `plan/device_main.cpp:77`, `plan/plan_main.cpp:17-68` | "48 layers" label; planner defaults 48 layers/48 value heads | Not reached by dense pack start; standalone `halocline-plan`/label still Flash-Next defaults (update if the planner is used for Q27) |
| `src/models/qwen4exp/decode/session.cpp:601+` | legacy `session_loop`/token-graph doorbell waits | Not reached by the dense start (verify path); not wired for a dense layer, list as pending rather than a width fix |

## Merge of 0.5.3 and the candidate shapes, 2026-12-22

**Card results so far (PR #167).** On 2026-12-19 every row of the checklist above passed on the RTX 4090 at `9bce117`.
The four `q27_*_parity` tests passed too, the PLE one after a fix to the test (`49acb9f`). A 64-layer synthetic Q4_K_M pack
converted, loaded and decoded 4 tokens. All of this was before this merge.

**The merge.** Ten files conflicted. Three more places merged without a conflict and were wrong for the 27B:

- `mtp_router_refusal` refused a drafter with 0 experts. It now passes a dense drafter, and `mtp_router_test` covers it.
- `q6k_head_mmvq` sent every width except 2560 to the generic kernel, so the 5120 build never ran. It runs again.
- `kv_q8_parity` called `kv_append` without the head count and width.

Every engine kernel on main compiles to the same PTX after the merge: 1,525 of 1,525 functions
(`gates/qwen4-27b-shape/ptx-merge-main-0.5.3.txt`). This is PTX, not SASS.

**Candidate shapes.** `q27_candidate` in `meta.hpp` accepts FFN 14,336 or 17,408, rank 320 or 640, and a 4 x 128 or
16 x 256 indexer. A pack with no n-gram table loads too. `k27BKernelsReady` stays false, so a normal build still refuses
every 27B pack by name.

**Next card session, on a `HALO_Q27_GATE_BUILD=ON` build.** None of these has run:

| Check | Command | Why |
|---|---|---|
| The checklist above, again | as listed | the merge changed host code on every path |
| Gated-residual read at rank 320 | `./build/hc8_parity` | new case at n_embd 5120 |
| Dense FFN at 14,336 | `./build/q27_dense_ffn_parity` | new case |
| Indexer at 16 x 256 with 24 query and 4 KV heads | no test yet; the pack below covers it end to end | main tests 16 x 256 at Flash-Next's heads only |
| Likely shape, end to end | `tools/synth_qwen4exp.py --shape dense27b-ff14336 --no-ple`, quantize, convert, `generate --spec 2` | no table, FFN 14,336 and the 16 x 256 indexer in one pack |

**Card run after the merge, 2026-12-22 08:29, at `51ab667`.** RTX 4090, 350 W, driver 615.78.08, CUDA 13.5, a normal build
under a Berth lease. All 14 tests passed: `q27_gate_test`, `adapter_registry_test`, `hc8_parity` (rank 640 and the new
rank 320), `q27_dense_ffn_parity` (17,408 and the new 14,336), `q27_ple_postops_parity`, `q27_prefill_qsa_parity`,
`q27_dense_mtp_step_parity`, `qsa_decode_attn_groups_parity`, `q6k_head_parity --q27`, `q80_vhead_parity --q27`,
`q80_proxy_parity --q27`, `dense_tc_parity`, `gdn_seg_split_parity` and `kv_q8_parity`.

**Greedy identity, 2026-12-22, the 0.5.3 release against `51ab667`** (`tools/greedy_identity.py`, 900 tokens a run):

| Pack | Drafts off | Drafts on |
|---|---|---|
| Flash-Next UD-IQ4_XS | identical | identical, 2 runs of 2, with `--expert-cache 6400` on both |
| A3B UD-Q6_K_XL | identical | identical |

With auto-sized tiers, Flash-Next with drafts differed at token 89 of `conv`: the builds fitted 7,487 and 7,485 experts,
and placement changes rounding. An earlier attempt at 08:31 does not count: the binary had no `data/` folder beside it.

**The likely shape end to end, 2026-12-22 09:11.** A synthetic pack with FFN 14,336, a 16 x 256 indexer and no n-gram
table went through `tools/synth_qwen4exp.py`, `llama-quantize` to Q4_K_M, the converter and `verify_pack.py` (10
sections, 1,301 tensors). The converter was the one in PR #229 at `e98be02f`; this branch's own still refuses FFN 14,336.

- The `HALO_Q27_GATE_BUILD=ON` build loaded it and decoded 16 tokens with `--spec 2`.
- The normal build refused it by name.
- `halocline generate` refuses `--spec 0` on this path, as it does for the other sparse packs. `--serve` takes 0.

The weights are random, so this shows that the shape loads and runs. It says nothing about quality or speed, and the
logits were not compared with a reference.

**Update 2026-12-22:** `q27_prefill_qsa_parity` now covers the 16 x 256 indexer with 24 query and 4 KV heads at
n_embd 5120 (prefill, decode T = 1 and T = 4, exact selected ids, negative controls). It passed on the
RTX 4090 the same day. The converter on this branch now takes the candidate shapes too, from #229.
