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
  plane-layout exact and two-stage head, `q80_vhead.cu`, and the 2-bit draft copy, `q80_proxy.cu`). Not done: the Q6_K
  2-bit copies (`q6k_proxy_*`, whose API takes no width) and the Q6_K verify head (`q6k_vhead`); both refuse any width
  but 2560 only through `q6k_vhead_supported`, and `q6k_proxy_*` does not check the width. At 160 blocks the Q8_0
  draft argmax's final kernel spills 120 bytes (ptxas): a speed item.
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
