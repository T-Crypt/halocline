# Mistral 5 Nano research: quality, attention/caches, vision, speed

Date: 2026-12-17. Branch: `halo-mistral`, worktree `/home/tcrypt/wt-halo-mistral`, commit `46cb91a`.
Reference: `/var/tmp/mistral5-ref`, commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (2026-12-17).
Scope: read-only research. This file records source evidence; it changes no engine or server code.

## Answer first

1. **Quality gate is missing wiring, not a missing model path.** The shared decode-path gate
   (`include/halo/program/ppl_gate.hpp`, `src/program/serve/decode_loop.hpp`) already works with a one-row session.
   `mistral5` has `copy_logits(row 0)` and `prefill_chunk`, so `--quality-t 1` works. `tools/ppl_gate.py` currently
   adds `--adapt-swaps 0` for every non-`qwen35` pack (`tools/greedy_identity.py:29,38-40`), and Mistral5 rejects
   that unknown flag (`src/program/cli/arguments.cpp:124-132`). Fix that first.
2. **A Mistral KLD base can be made on aphotic, but only as a self-reference.** There is no full-BF16 checkpoint
   (routed experts exist only as MXFP4 codes) and no independent engine that runs this architecture on SM89:
   llama.cpp has no Mistral5 model, and `MistralSparseMQABackend.supports_compute_capability` accepts only major 9
   and 10 (`sparse_mqa.py:227-229`); the README targets H100/H200/B200/GB300. Make a frozen `.kld` base from the BF16-trunk
   + MXFP4-expert build at `46cb91a` (or after only bitwise-neutral changes). It measures everything against our
   own stored-precision control; it cannot measure distance to a true BF16 model.
   Generation path already exists: `halocline generate --diag-serial-prompt --diag-logits FILE` writes each prompt
   row's fp32 logits (`src/program/generate/adapter.cpp:57,122-128,161-168`). Convert rows 256..510 of each 512-token
   chunk with llama.cpp's exact `log_softmax` quantization (`tools/perplexity/perplexity.cpp:82-108` in
   `/home/tcrypt/wt/llama.cpp-b13001-cpu`) into the `_logits_` file (`include/halo/program/ppl_gate.hpp:3-7`).
3. **Quantization facts are clean.** All 112 `qscale_weight` tensors are F32 `[out, in/32]`; all 40,796,160 values are
   exact positive powers of two (biased exponents 56..121, 66 distinct values, zero invalid values). Total BF16 bytes of
   the 112 matrices: 2,610,954,240. Reference MXFP8 codes + E8M0 scales: 1,346,273,280 bytes; saving 1,264,680,960 bytes
   (1.178 GiB). Trunk-only (104 matrices, MTP excluded): saving 1,194,590,208 bytes (1.113 GiB).
   The 112 matrices are exactly the sparse-MQA wq/wk/wv/wo, indexer wq_b, dense FFN w1/w2, shared-expert w1/w2, and
   8 MTP matrices. GDP projections, routed down/up projections, indexer wk/weights_proj, router gate, embeddings, LM head,
   norms, and all vision tensors have no `qscale_weight` and are BF16 in the reference.
4. **Vision is not a drop-in for the existing encoder.** Existing `Mmproj`/`CudaEncoder`/`CpuEncoder` and
   `src/vision/preprocess.cpp` are hardcoded for Qwen3-VL clip geometry (patch 16, merge 2, 768/1536 patch vectors,
   GELU/bias layers, no 2D RoPE, 1-layer or 2-layer merger, `qwen3vl_merger` projector). Pixtral differs on every one
   of these: patch 14, merge 2, hidden 2048, 16 heads, head_dim 128, 30 layers, RMSNorm, SwiGLU w1/w3/w2, no biases,
   2D RoPE theta 10000, a single-linear merger `8192 -> 2048`, pre-norm, then adapter `2048 -> 3072 -> 3072` with
   GELU tanh and no biases. It needs a new Pixtral encoder path and a pack section; the weights are 276 BF16 tensors,
   3,339,231,232 bytes (3.110 GiB).
5. **262K cache arithmetic.** At 262,144 tokens:
   - Current BF16 / uint16: target K/V 2.0000 GiB + target indexer 0.5000 GiB = 2.5000 GiB.
   - Reference formats: target FP8 `fp8_ds_mla` 528-byte rows = 1.0312 GiB, target indexer 132-byte rows = 0.2578 GiB,
     MTP BF16 KV (1 layer, 1024 B/token) = 0.2500 GiB, MTP FP8 indexer = 0.0322 GiB. Total 1.5713 GiB.
   - Current code allocates no MTP caches. With BF16 trunk and 262K BF16 caches, the expert cache drops from 148 slots/
     layer (8K) to about 120 slots/layer. With reference FP8 target caches + MTP caches it is about 131 slots/layer.
     Freeing the extra 1.11 GiB from MXFP8 trunk adds about 13 slots/layer (about 360 slots total).
6. **Speed reality.** The branch runs 17-40 tok/s decode and 20-39 tok/s prefill because it runs one row per window,
   prefill token-by-token, and does 36 host synchronizations per token (8 sparse layer syncs + 28 MoE router syncs;
   `model.cpp:760-765`, `789-810`, `813-862`). The top levers in order are:
   1) remove per-layer host syncs: GPU router top-k + GPU expert pointer table + side-stream expert copies;
   2) GPU indexer scoring and top-k (mandatory at 262K; current kernel launches one block per cached position and
      copies `pos+1` floats to the host every sparse layer);
   3) multi-row windows + MTP drafter (`--spec 4`): expected ~1.6-2.5x decode if verify batches weights/head, plus
      draft-vocab subset for another large step;
   4) batched prefill (chunked BF16 GEMM + chunked GDP + batched sparse MQA/indexer + grouped MXFP4 experts);
   5) CUDA graphs/fused wide residual only after syncs are gone;
   6) FP8 KV/indexer caches, MXFP8 trunk, expert staging/pinning.
   Each must be measured against the frozen base; do not default a lossy lever without the operator decision.
7. **Two-implementer split.**
   - Speed/attention (A): `model.cpp` hot loop/session, new kernels (`router`, `indexer`, `sparse_mqa`, `gdp`,
     `mxfp4`, `mtp`, prefill), `--kv`/`--spec`, CUDA graphs, caches.
   - Vision + trunk quant/converter (B): `tools/convert/mistral5.py` + `test_mistral5.py`, new Pixtral encoder/parser/
     preprocessor under `src/vision/` + `include/halo/vision/`, `vision/mmproj` or `vision/pixtral` pack section, MXFP8
     loader/kernels, server image layout (`serve/models/mistral5.py`, `serve/service.py`, `session_engine.cpp` image
     block).
   - First land a mechanical split of `model.cpp` loader vs session (bitwise-neutral) and a frozen KLD base before
     either writes numerics-affecting code.

---

## 1. Reference forward (Mistral vLLM fork)

All paths below are under `/var/tmp/mistral5-ref/` unless absolute.

### 1.1 MTP drafter

Relevant files: `vllm/models/mistral/mistral_large5/nvidia/mtp.py`,
`vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`,
`vllm/transformers_utils/configs/mistral.py`.

- Config: `params.json` has `mtp.n_layers=1`, `mtp.depth=3`, `is_moe=true`,
  `shortcut_moe=true`, `norm_strategy="megatron"`, `nope="nope"`, `target_activation_layers="-1"`;
  `mtp.dsa`: `topk=2048, n_heads=4, head_dim=128, rope_head_dim=0, norm_eps=1e-6, fp8_indexer=true,
  fp8_kv_cache=false`.
- `get_mistral_large_5_mtp_config` (`configs/mistral.py:850-939`) sets `model_type="mistral_large5_mtp"`,
  `n_predict=1`, `mtp_depth=3`, `num_hidden_layers=1`, `layer_types=["full_attention"]`,
  `ffn_layer_types=["moe"]`, `num_residual_streams=1`, `latent_moe_shortcut=true`,
  `mtp_norm_strategy="megatron"`, `index_topk=2048`, `index_n_heads=4`, `index_head_dim=128`,
  `indexer_norm_eps=1e-6`, `dsa_fp8_indexer=true`, `index_kv_dtype="fp8"`,
  `dsa_fp8_kv_cache=false`. Comment at lines 890-893: `n_predict=1` keeps vLLM on the
  single-module sequential MTP path. README lines 178-188 serve with
  `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.
- Weight mapping (`mtp.py:43-74`): `mtp_linear.* -> model.eagle_linear.*`,
  `mtp_norm_e.* -> model.norm_e.*`, `mtp_norm_h.* -> model.norm_h.*`,
  `mtp_norm.* -> model.norm.*`, `mtp_layers.0.* -> model.layers.<layer_offset>.*`.
  MTP input projection is `RowParallelLinear(hidden*2, hidden, bias=False)` (`mtp.py:104-118`).
- Forward per draft step (`TargetDependentARSpeculator`, `speculator.py:103-440,620-721`):
  1. Target produces `last_hidden_states` = final normed hidden used by the target LM head
     (`model.py:783-831`: `wide_residual_readout.read_normed(residual_streams, self.norm)`).
  2. `inputs_embeds = target.embed_tokens(token)` (shared target embedding).
  3. Because `norm_strategy=="megatron"`: `inputs_embeds = norm_e(inputs_embeds)`,
     `hidden_states = norm_h(hidden_states)` (`mtp.py:283-287`), RMSNorm eps 1e-5.
  4. `x = eagle_linear(concat([inputs_embeds, hidden_states], dim=-1))` (`mtp.py:288`),
     i.e. `mtp_linear.weight` [3072, 6144] applied to `[norm_e(embed); norm_h(hidden)]`.
  5. One MTP decoder layer (`mtp.py:120-200`) with single residual stream:
     - `residual = x`, `normed_attn = input_layernorm(x)` (RMSNorm 3072, eps 1e-5).
     - `shortcut_in = residual`.
     - `attn_out = self_attn(normed_attn)`: Sparse MQA with its own DSA indexer, no RoPE,
       heads 16 × 256, KV 1 × 256, indexer topk 2048, 4 heads × 128.
     - `normed_ffn, residual = post_attention_layernorm(attn_out, residual)`
       (fused add: residual += attn_out, then norm).
     - `routed_in = shortcut_norm(shortcut_in)` (RMSNorm 3072 eps 1e-5).
     - `routed_out, shared_out = MistralLatentMoE(normed_ffn, routed_in, routed_in)`:
       router gate from `routed_in` (sigmoid + score-space bias, top 10, renormalize, ×3.16),
       `routed_expert_down_proj` 3072->768, 512 MXFP4 experts w1 4096×768 -> clamped ReLU² ->
       w2 768×4096, weighted sum, `routed_expert_norm` RMSNorm(768), `routed_expert_up_proj` 768->3072;
       shared expert `shared_experts.w1/w2` 3072->4096->3072 on `normed_ffn`;
       `ffn_out = routed_out + shared_out`.
     - return `(ffn_out, residual)`.
  6. After the layer loop: `x = mtp_norm(ffn_out + residual)` (`mtp.py:292-296`),
     i.e. RMSNorm(3072, eps 1e-5) over the sum.
  7. Draft logits: shared target `lm_head` (`ParallelLMHead(262144, 3072, quant_config=None)`,
     `mtp.py:360-369`). `params.unemb_logits_in_fp32:true` maps to `head_dtype="float32"`
     (`configs/mistral.py:636-637`); `LogitsProcessor._apply_head` uses
     `torch.mm(hidden, lm_head.weight.T, out_dtype=float32)` (`logits_processor.py:140-186`).
  8. Next draft step (`update_draft_inputs`, `speculator.py:620-721`): the sampled draft token becomes
     next step's `input_ids`, and the MTP layer's returned hidden becomes next step's
     `hidden_states`; `sample_src_positions` advances by 1. This runs until
     `num_speculative_tokens` drafts are produced (3 in the README command; `mtp/config.py:95-116`
     warns that >1 speculative token runs the same MTP layer repeatedly).
- Target verify/acceptance: standard vLLM rejection sampler
  (`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`); `draft_sample_method` defaults to
  `"greedy"` (`vllm/config/speculative.py:696`). Target drafts are verified in one target pass
  (4-row window for 3 drafts + anchor). Halocline's shared engine already has the verify loop:
  `decode_window` rows, `accept_drafts` = `while (a < T-1 && window[a+1] == outv[a]) ++a` for
  greedy (`session_engine.cpp:463-468`), `drawn_drafts` flag for stochastic speculative sampling
  (`adapter.hpp:117-119`, `session_engine.cpp:457`), and `draft_begin/draft_end` hooks
  (`adapter.hpp:170-183`). MTP must plug into those hooks; `max_window()` becomes 4 when enabled.
- Draft cache/state: the MTP layer has its own Sparse MQA KV cache and indexer cache.
  `mtp.dsa.fp8_kv_cache=false` means BF16 KV rows (1024 B/token), `fp8_indexer=true` means
  132-byte indexer rows. Reference prefills the draft model over prompt tokens to keep its KV
  in sync (`TargetDependentARSpeculator._prefill`, `speculator.py:339-389`, "No drafts are
  needed; this pass only keeps the drafter KV in sync"). MTP has no wide residual streams and no
  positional encoding (`mtp.py:278` deletes `positions`).
- Pack state: MTP non-expert tensors and 512 MTP experts are already in the text pack:
  `mtp_linear.weight` [3072,6144] BF16 + `mtp_linear.qscale_weight` [3072,192] F32;
  `mtp_norm{,_e,_h}.weight` [3072]; `mtp_layers.0.attention_norm.weight` [3072];
  `mtp_layers.0.ffn_norm.weight` [3072]; `mtp_layers.0.attention.{wq [4096,3072],
  wk [256,3072], wv [256,3072], wo [3072,4096]}`; indexer `q_input_norm.weight/bias` [3072],
  `wq_b.weight` [512,3072], `wk.weight` [128,3072], `weights_proj.weight` [4,3072],
  `k_norm.weight/bias` [128]; `gate.weight` [512,3072]; `router_biases` [512] F32;
  `routed_expert_down_proj.weight` [768,3072]; `routed_expert_norm.weight` [768];
  `routed_expert_up_proj.weight` [3072,768]; `shortcut_moe_pre_norm.weight` [3072];
  `shared_experts.w1.weight` [4096,3072], `w2.weight` [3072,4096];
  `mtp_layers.0.experts.<0..511>.{w1.weight [4096,384] U8, w1.weight_scale [4096,24] U8,
  w2.weight [768,2048] U8, w2.weight_scale [768,128] U8}`.
  The converter already puts MTP experts at ordinal 28 (29×512 blobs in `experts`;
  `tools/convert/mistral5.py:31-54`, `experts.layout`). Runtime ignores them today
  (`model.cpp:180` skips `mtp_layers.0.experts.*`; `load_layers` never loads `mtp_*`).

### 1.2 GDP (Gated DeltaProduct, 32 layers)

Relevant files: `vllm/models/mistral/mistral_large5/nvidia/gdp.py`,
`vllm/third_party/flash_linear_attention/ops/l2norm.py`, `wide_residual.py`.

- Geometry: 24 QK heads, head_k_dim 128, 24 value heads, head_v_dim 64, 3 Householder updates,
  conv width 4 (`params.json`; `gdp.py:684-800`). No RoPE.
- Projections: `wqkv_gate` merged [wq 3072, wk 9216, wv 4608, wo_gate 1536] from 3072 hidden;
  `w_decay_beta` merged [w_decay 24, w_beta 72] BF16 (explicitly not quantized,
  `gdp.py:741-754`); `o_norm` RMSNormGated group_size 64, `norm_before_gate=false`
  (out = norm(x * silu(gate))), weight [1536] (`gdp.py:792-800`).
- Gates: `g = -exp(A_log.float()) * softplus(decay.float() + dt_bias)` in fp32
  (`compute_log_decay`, `gdp.py:672-681`; `lower_bound=null` so no clamp). `beta =
  sigmoid(beta_logits)` in fp32 (`gdp.py:931-936`; comment: BF16 beta >0.998 snaps to 1).
- Recurrence (`_expand_householder_updates`, `gdp.py:122-149`):
  each token applies decay only on step 0 (`expanded_g[:,0]=g`, others 0), runs 3 delta-rule
  updates `S += beta_i * (v_i - S k_i) k_i^T`, and reads `o = S q` only on the last step
  (`expanded_q[:,-1]=q`). `q` and `k` are L2-normalized per head with eps 1e-6
  (`l2norm_fwd` default `eps=1e-6`, `l2norm.py:139-140`; `use_qk_l2norm_in_kernel=True`,
  `gdp.py:200,351,509`) and `scale = q.shape[-1] ** -0.5 = 128^-0.5` (`gdp.py:344`).
  Halocline `gdp_kernel` (`ops.cu:139-200`) matches: `qscale = rsqrt(qsq+1e-6)*rsqrt(kdim)`,
  `kn = k * rsqrt(ksq+1e-6)`, decay applied once before 3 updates, q read after.
- Convolution: `causal_conv1d_fn`/`causal_conv1d_update` width 4 over packed
  `[q(3072) | k(9216) | v(4608)]` = 16,896 channels, SiLU output (`gdp.py:777-790, 995-1130`).
  Weight tensors are `q_conv1d.weight [3072,4]`, `k_conv1d.weight [9216,4]`,
  `v_conv1d.weight [4608,4]`.
- State: `state_shape` (`gdp.py:868-889`):
  conv state `[conv_len = conv_kernel_size - 1 + num_spec, conv_dim = 16896]` (with `num_spec=3`
  in reference serving; `conv_len = 3 + num_spec`), recurrent state
  `[num_v_heads=24, v_dim=64, k_dim=128]` per sequence. `state_dtype` (`gdp.py:891-903`):
  conv state in model/cache dtype, recurrent state in fp32 unless `mamba_ssm_cache_dtype` says
  otherwise ("as the trainer keeps it"). Draft speculative verify uses per-token state slots
  and accepted counts (`gated_delta_net_decode`, `gdp.py:454-511`; `cake_window_slots`,
  `gdp.py:514-534`), so rollback to the accepted prefix is possible. Halocline currently has
  only one state buffer per layer (`model.cpp:499-500`) and updates it in place for one row.
- Reference decode/prefill kernels: cuDNN GDP on SM100, FLA/Cake on SM90; no Ada path. We
  transcribe the math, not the kernel.

### 1.3 Sparse MQA + DSA indexer

Relevant files: `sparse_mqa.py`, `sparse_mqa_fp8_cache.py`, `indexer.py`,
`sparse_mqa_triton.py`.

- Sparse MQA layer (`sparse_mqa.py:718-813`): 16 query heads × 256, 1 KV head × 256, NoPE
  (`class docstring: "Sparse MQA (DSA) attention layer for Mistral Large 5 (NoPE)"`),
  `self.scaling = head_dim**-0.5 = 1/16` (`sparse_mqa.py:757`). `qkv_proj` maps wq/wk/wv;
  `o_proj` 4096->3072. Each query attends up to `index_topk=2048` positions from the layer's
  DSA indexer. Reference pads/scores rows with `valid_counts` and -1 indices.
- Indexer (`indexer.py:570-704`):
  - `q_input_norm = LayerNorm(3072, eps=1e-6)` on the hidden states, then `wq_b` 3072->512
    (4 heads × 128). `wk_weights_proj` merged [wk 3072->128, weights_proj 3072->4], both
    BF16 (quant_config None, `indexer.py:601-612`). `k_norm = LayerNorm(128, eps=1e-6)`.
  - `weights_scale = head_dim**-0.5 * n_heads**-0.5 = 128^-0.5 * 4^-0.5 = 1/sqrt(512)
    = 0.044194173824159216` (`indexer.py:625`).
  - FP8 indexer path (`dsa_fp8_indexer=true`, `indexer.py:657-704`):
    q and k are FP8 E4M3 with UE8M0 scales and amax floor 1e-10
    (`DEFAULT_DSA_FP8_INDEXER_Q/K_AMAX_FLOOR=1e-10`, lines 55-56).
    `_ue8m0_scale_from_amax` (`indexer.py:93-103`): `amax=max(|x|,floor)`;
    `scale=ceil_pow2(amax/448)` via bit trick `((bits+0x7FFFFF)&0x7F800000)`;
    `q_fp8 = clamp(x/scale, ±448)` to E4M3. For q: one scale per (token, head);
    weights are folded: `weights_out = weight * q_scale * weights_scale` (`indexer.py:145-160`).
    For k (`sparse_mqa_fp8_cache.py:261-299`, `indexer.py:300-362`):
    LayerNorm result is rounded to input dtype (BF16) then to fp32 (`indexer.py:351-353`),
    then one UE8M0 scale over all 128 values (`HEAD_DIM=128`, one group), stored as 128 E4M3
    bytes + 4-byte scale; row is `head_dim + head_dim//128*4 = 132` bytes
    (`indexer_cache_row`, `indexer.py:459-466`; `dsa_fp8_indexer=false` gives BF16 128
    values = 256 bytes).
  - Score: `sum_h relu(q_fp8_h · k_fp8) * weights_out_h` (the head weights already hold
    `weights_scale` and `q_scale`), scaled by the k cache scale; top-2048 selected and written
    to a shared `topk_indices_buffer` (`[tokens, topk]` int32, -1 padded), then sparse MQA
    consumes it. Reference supports `index_sharing` modes and MTP sharing is rejected
    (`configs/mistral.py:641-644`, `get_mistral_large_5_mtp_config` lines 902-906). In
    `params.json`, the 72-entry `dsa.sharing` string has `full` exactly at the 8 sparse layer
    positions (5,12,21,30,39,48,57,64) and `off` elsewhere (`get_ml5_layer_specs`,
    `layer_pattern.py:60-126`; `configs/mistral.py:600-637`), so every sparse layer has its own
    indexer (`has_indexer = mode == "full"`) and GDP layers have none.
- Sparse MQA KV cache (`sparse_mqa.py:169-225`, `sparse_mqa_fp8_cache.py`):
  - Supported `kv_cache_dtype`: `auto`, `bfloat16`, `fp8_ds_mla` (`sparse_mqa.py:171-175`);
    no INT8 KV format exists in the reference for this model.
  - BF16 row: `[K 256 | V 256]` BF16 = 1024 bytes/token/layer.
  - `fp8_ds_mla` row (`sparse_mqa_fp8_cache.py:16-66`): 528 bytes =
    `[K E4M3 256 | V E4M3 256 | 4 fp32 scales]`. One scale per 128 values (2 K groups,
    2 V groups). Writer: `amax = max(max|x|, amax_floor)` with `scale_floor=0.0` default;
    `scale = ceil_pow2(amax / 448)` via `((bits + 0x7FFFFF) & 0x7F800000)`;
    `q = clamp(x / scale, ±448)` to E4M3. The reference notes power-of-two scales keep its
    bf16 matmuls exact (`sparse_mqa.py:15-20`).
  - Paged cache: page size multiple of 64, block-outermost layouts accepted; packed hybrid
    block size shares blocks for GDP state, MQA rows, indexer rows and draft rows
    (`indexer.py:472-519`). Prefill with FP8 cache has two routes: short prefills / decodes run
    the FP8 kernel directly; long prefills dequantize selected rows into a BF16 workspace
    (`rows/query` threshold 256/160/560 depending on platform and head count,
    `sparse_mqa.py:92-112,606-645`).

### 1.4 Wide residual, dense FFN, MoE

Relevant files: `wide_residual.py`, `moe.py`, `mlp.py`, `model.py`.

- Wide residual (`wide_residual.py:462-485`): 3 streams; writer:
  `write = 2 * sigmoid(write_logit.float())`, `retention = 1 - max_forget * sigmoid(-retention_logit.float())`
  with `max_forget=0.1`; `stream = stream * retention + update * write`. Logit tensors are
  loaded as BF16 from checkpoint (`layers.*.attention_connection.*`, `ffn_connection.*`,
  `shortcut_moe_reader.read_logit`) into fp32 parameters. Read: `factors = sigmoid(read_logit.float())`,
  mixed sum in fp32; fused kernel rounds each factor to stream dtype (BF16) before multiply
  (`wide_residual.py:192-194`), rounds `mix` to `w.dtype` before variance and output, and
  stores normed output in BF16 (`_rms_norm_store`, lines 59-89). `WideResidualReadout.read_normed`
  casts mixed result to norm weight dtype (BF16) before RMSNorm (`wide_residual.py:443-448`).
  **Halocline difference:** `wide_read_kernel` (`src/models/mistral5/kernels/ops.cu:70-99`) mixes
  in fp32 and computes variance/output in fp32 without the reference's BF16 rounding of mix and
  normed output; `wide_write_kernel` (`ops.cu:101-113`) rounds update/write/retention to BF16
  and stores BF16 stream, matching the reference write rounding. This is a systematic numerics
  difference to account for in the KLD base and in any "reference parity" claim.
- Dense FFN (`mlp.py:72-109`): `w1 [12288,3072] -> clamped_relu2 -> w2 [3072,12288]`.
  `clamped_relu2` (`moe.py:195-199`): `clamped = 16 * tanh(input.float()/16); clamped =
  clamped.to(input.dtype); return relu(clamped).square()`. Input dtype is BF16 because the
  preceding linear outputs BF16. Halocline `mxfp4.cu:55-62` matches for routed experts;
  `ops.cu:116-122` for dense/shared receives fp32 projection output and rounds only the
  clamped value (not the pre-tanh input) to BF16, another small numerics difference.
- MoE (`moe.py:277-453`):
  - `shortcut_norm = RMSNorm(3072, eps=1e-5)` on shortcut read; router `gate` 3072->512 in
    fp32 (`GateLinear(force_fp32_compute=True)`, `router_logits_dtype=fp32`).
  - `router_biases` F32 [512], `router_bias_space="score"`, `routed_scale=3.16`,
    `renormalize=True`. Algorithm (`sigmoid_bias_routing`, `moe.py:154-193`, and kernel
    `_sigmoid_bias_topk_kernel`, lines 51-101): `scores = sigmoid(logits)`;
    `keys = scores + bias`; take top 10 by key; `weights = selected_scores`; normalize to sum 1;
    multiply by 3.16.
  - `routed_expert_down_proj` 3072->768; experts are `w1 [4096,768]` (packed MXFP4 as
    `w1.weight [4096,384]` + `w1.weight_scale [4096,24]` UE8M0), activation clamped ReLU², then
    `w2 [768,4096]` (packed `[768,2048]` + `[768,128]`); weighted sum in latent 768;
    `routed_expert_norm` RMSNorm(768); `routed_expert_up_proj` 768->3072. Shared expert 3072 ->
    4096 -> 3072 on the FFN normed input. Routed and shared outputs summed, then written to the
    FFN wide residual connection.
  - MXFP4 format: E2M1 low nibble for even input value, high nibble for odd; E8M0 scale per 32
    values (`tools/convert/mistral5.py:33-54`; `ops.cu`/`mxfp4.cu` decode matches).
- No positional encoding anywhere in trunk or MTP: `params.json` has `"nope": "nope"`,
  `dsa.rope_head_dim=0`, `mtp.nope="nope"`; sparse MQA forward takes no positions; MTP
  `del positions` (`mtp.py:278`). Only the vision encoder uses 2D RoPE.

---

## 2. Quantization: `qscale_weight`, MXFP8 block-32, and Halocline reuse

### 2.1 The 112 qscale_weight matrices

All are F32 `[out, in/32]` in the checkpoint. Verified from safetensors headers on aphotic
(read-only): 112 tensors, 40,796,160 F32 values total (163,184,640 bytes); every value is a
positive exact power of two (mantissa bits zero, sign zero, biased exponent 56..121, 66 distinct
exponents, zero zero/NaN/subnormal values). Group counts:

| Group | Count | Names |
|---|---:|---|
| Dense FFN | 8 | `layers.{1,3,69,71}.ffn.ffn.w1.qscale_weight` [12288,96]; `...w2.qscale_weight` [3072,384] |
| Sparse MQA projections | 32 | `layers.{5,12,21,30,39,48,57,64}.attention.{wq [4096,96], wk [256,96], wv [256,96], wo [3072,128]}.qscale_weight` |
| Indexer q projection | 8 | `layers.{5,12,21,30,39,48,57,64}.attention.indexer.wq_b.qscale_weight` [512,96] |
| Shared experts | 56 | `layers.{5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66}.shared_experts.{w1 [4096,96], w2 [3072,128]}.qscale_weight` |
| MTP | 8 | `mtp_layers.0.attention.{wq [4096,96], wk [256,96], wv [256,96], wo [3072,128]}.qscale_weight`; `mtp_layers.0.attention.indexer.wq_b.qscale_weight` [512,96]; `mtp_layers.0.shared_experts.{w1 [4096,96], w2 [3072,128]}.qscale_weight`; `mtp_linear.qscale_weight` [3072,192] |

Total 8+32+8+56+8 = 112.

No `qscale_weight` exists for: any GDP projection (`attention.wq/wk/wv/wo/wo_gate/w_decay/w_beta`),
sparse MQA `indexer.wk` / `weights_proj`, `routed_expert_down_proj` / `routed_expert_up_proj`,
router `gate.weight`, embeddings, output head, norms, connection logits, or any vision tensor.
This matches `vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py:26-27` (`_DELTA_NET_PROJECTIONS`,
`_LATENT_PROJECTIONS`), which serves DeltaNet mixers and latent-MoE projections in BF16 when the
checkpoint has no scales. The reference `prepare_ml5_weights` (`model.py:910-1032`) similarly
excludes `*lm_head`, `*output` (`configs/mistral.py:319-337`) and processes MXFP8 targets from
BF16 weights + `qscale_weight`.

### 2.2 Exact reference math

- `mxfp8_scale_exponents` (`model.py:133-150`): asserts positive power of two, biased exponent
  1..254; returns `exp = (bits >> 23) & 0xFF` as uint8 E8M0. Our verification shows all 112
  tensors satisfy this.
- `quantize_weight_to_mxfp8` (`model.py:152-182`):
  - `scale` may be F32 power-of-two or E8M0 uint8; scale_f32 = `(e8m0 << 23)` bitcast float32.
  - block grid `[m=out, n=in/32]`, `bm=1`, `bn=32`;
    `scaled[o,k] = W[o,k] / scale_f32[o, floor(k/32)]`.
  - `qweight = clamp(scaled, -448, 448).to(E4M3)` (round-to-nearest-even, saturating).
  - Return `qweight` (E4M3, 1 byte/weight) and `qscale` E8M0 uint8
    (1 byte per 32 values). Dequant: `W'[o,k] = code[o,k].float() * 2^(e8m0[o,g]-127)`,
    cast to BF16 for BF16 layers (`dequantize_fp8_weight_to_bf16`, `model.py:184-205`).
- MXFP8 dynamic activation quant (`wide_residual._rms_norm_store`, `wide_residual.py:59-111`):
  per 32-value group of the BF16 normed output: `bits = (max|y| * (1/448)).to(int32 bitcast)`;
  `exponent = (bits >> 23) & 0xFF`; `mantissa = bits & 0x7FFFFF`;
  `round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))`;
  `e8m0 = min(exponent + round_up, 254)`; `inv_scale = e8m0 == 0 ? 0 : ((254 - e8m0) << 23)`;
  `q = clamp(y * inv_scale, ±448).to(E4M3, rtne)`. Note weights use stored power-of-two scales;
  activations round the scale UP to the next power of two (ceiling) from `amax/448`.
- Params: `qformat_weight="fp8_e4m3"`, `qscheme_weight="BLOCK"`, `block_size_out=1`,
  `block_size_in=32`, `use_ue8m0_for_qscales=true`, `qdynamic_act=true`,
  `qformat_act="fp8_e4m3"`, `quantize_attn_projections=true`,
  `quantize_indexer_q_projection=true`.

### 2.3 Expected bytes and quality risk

From the checkpoint headers (BF16 bytes = 2 × elements; MXFP8 = 1 byte code + 1/32 byte E8M0):

| Set | Matrices | Elements | BF16 bytes | MXFP8+E8M0 bytes | Saving |
|---|---:|---:|---:|---:|---:|
| Trunk (dense FFN, sparse MQA, indexer wq_b, shared experts) | 104 | 1,233,125,376 | 2,466,250,752 | 1,271,660,544 | 1,194,590,208 (1.195 GB / 1.113 GiB) |
| MTP matrices | 8 | 72,351,744 | 144,703,488 | 74,612,736 | 70,090,752 |
| All 112 | 112 | 1,305,477,120 | 2,610,954,240 | 1,346,273,280 | 1,264,680,960 (1.265 GB / 1.178 GiB) |

If F32 `qscale_weight` is kept instead of E8M0, scale bytes are 163,184,640 instead of
40,796,160; the saving drops by 122,388,480 bytes (all 112: 1,142,292,480 bytes).

Active weight bytes per token (main matrices from checkpoint shapes; excludes tiny norms/logits):
- Trunk BF16: 8,385,113,408 B = 8.385 GB (PLAN rounds 8.42 GB including norms/MTP accounting).
- Active routed experts (10 × 28 × 3,342,336): 935,854,080 B = 0.936 GB.
- Total BF16 trunk: 9.321 GB per token (PLAN 9.36 GB).
- MXFP8 trunk: 7.190 GB trunk, 8.126 GB total (saves 1.195 GB per token, 12.8%).
- MTP when drafting: non-expert 132,931,584 B + 10 active experts 33,423,360 B = 0.166 GB per
  draft step before the 1.61 GB LM head.

Quality risk: E4M3 block-32 is coarser than Q8 (3-bit mantissa); activation quantization adds a
second loss. It is the reference serving precision for Nano (`README.md` "Auto-detected
quantization: Nano ... MXFP8 trunk + MXFP4 routed experts"), but our proposed base is BF16 trunk,
so the delta must be measured, not assumed. All qscale values are exact powers of two, so
conversion is deterministic and lossless in the scale domain.

### 2.4 Halocline reuse and limits

Halocline has no MXFP8 loader yet:
- `include/halo/artifact/gguf_reader.hpp` knows type 44 `F8_E4M3` (one E4M3 code per value + a
  separate `<name>.scale` F32 scalar). `src/prefill/fp8_gemm.cu` does W8A8 E4M3 with one FP32
  scale per matrix and one FP32 scale per activation row (`amax/448`), decoding E4M3 codes to
  F16 and using `mma.sync.m16n8k16.f32.f16.f16` because Ada FP8 mma accumulation is too lossy
  (1.2e-3 of sum |w a| at K 6144 vs 1.5e-4 with k32 scaling; `docs/internal/ADA_PORT_NOTES.md:122-125`).
- `src/kernels/cuda/window_gemm_f8.cu` / `window_gemm_sliced.cuh` support `Format::F8` for
  decode windows with a scalar tensor scale or per-row scale (`include/halo/kernels/window_gemm.hpp:48-60`).
- Conversion helpers exist (`__nv_cvt_float_to_fp8`, `cvt.rn.f16x2.e4m3x2`,
  `tools/convert/checkpoint_qwen35.py:344-369` E4M3/UE4M3 tables), and dense model type 44
  loader (`src/dense/model.cpp`).
- None of these apply per-32-block UE8M0 scale. Needed: new tensor type/section for
  `MXFP8_E4M3_B32` (codes [rows][cols] + E8M0 scales [rows][cols/32]), loader support in
  `GgufFile`/`model.cpp`, and a GEMV/GEMM that applies a different scale per 32 K inputs.
  Ada has no block-scaled mma; the usable route is decode E4M3 to F16/BF16 with per-32 scale
  applied in the accumulator (or scaled F16 products), preserving fp32 accumulation.
  Currently `model.cpp` references only BF16/F32 tensors and rejects other types
  (`model.cpp:301-310`, `bf16()` at 137-151); `skipped_weight` drops `.qscale_weight`
  (`model.cpp:177`).

---

## 3. Quality evaluation: harness, base conventions, concrete plan

### 3.1 Harness facts

- `halocline-bench --quality [N] --kld-base FILE [--quality-t T]` runs the gate
  (`src/program/bench_main.cpp:280-284,1160-1215`). Engine flags follow `--`.
- `tools/ppl_gate.py --model PACK --base BASE.kld --out DIR --chunks 20|100 --t 3 -- ENGINE_ARGS`
  runs the same gate offline; `--report DIR/rows.tsv` prints summary; `--diff A B` computes
  paired per-window differences (`tools/ppl_gate.py` docstring and options).
- Method (`docs/precision/quality.md:8-26`): wikitext-2, 512-token chunks, first 256 prefilled,
  rows 256..510 scored through decode in windows of `T` tokens (`--quality-t`, default 3),
  20 chunks quick / 100 for numerics, KLD = `KL(base || test)` over full vocabulary from fp32
  log-softmax summed in double, skip base log-prob ≤ -16, report PPL, mean/median/p99/max KLD,
  top-1 agreement. Depth KLD uses `tools/depth_kld` (`_logitsF` bases) for long-context windows.
- Base file format (`include/halo/program/ppl_gate.hpp:3-10,95-181`):
  - Header: magic `_logits_` (8 bytes), `n_ctx` u32, `n_vocab` i32, `n_chunk` i32; depth base
    magic `_logitsF` plus `first` i32 after `n_chunk` (24-byte header).
  - Then `n_chunk * n_ctx` int32 token ids.
  - Then per chunk, for each scored row `first .. n_ctx-2`: 2 floats `(scale, min_log_prob)` +
    `n_vocab` uint16 log-probs padded to an even count. C++ row words
    `row_u16_ = 2 * ((n_vocab + 1) / 2) + 4`; bytes `row_u16_ * 2`.
  - `n_vocab=262144`: `row_u16=262148`, row bytes 524,296. 100 chunks × 255 rows: base size
    `20 + 4*512*100 + 100*255*524296 = 13,369,752,820` bytes (12.45 GiB). 20 chunks:
    `20 + 4*512*20 + 20*255*524296 = 2,673,950,580` bytes (2.49 GiB).
  - Quantization (llama.cpp `log_softmax`, `/home/tcrypt/wt/llama.cpp-b13001-cpu/tools/perplexity/perplexity.cpp:82-108`):
    `max_logit=max(logits)`, `min_logit=min(logits)` clamped to `max_logit-16`;
    `sum_exp=sum(expf(logits[i]-max_logit))` in double; `log_sum_exp=log(sum_exp)`;
    `scale=(max_logit-min_logit)/65535`; `min_log_prob=min_logit-max_logit-log_sum_exp`;
    `q[i]=logits[i]>min_logit ? nearest_int((logits[i]-min_logit)/scale) : 0`; `nearest_int`
    uses the float add-const trick (`perplexity.cpp:72-79`).
- Existing bases are llama.cpp BF16 GGUFs through `--kl-divergence-base`; catalog is
  `data/packs/kld-bases.json` (only Qwen4 A3B entry today). There is no Mistral entry.

### 3.2 Can a Mistral KLD base be made on aphotic?

Yes, as a self-reference base; no, as an independent full-BF16 base.

- `llama.cpp` on this machine has conversion scripts for mistral/mistral3/mistral4, no Mistral5
  architecture (`grep` over `/home/tcrypt/wt/llama.cpp-b13001-cpu/src` and `conversion` found no
  `mistral_large5`/`mistral5`). It cannot load the checkpoint.
- The vLLM fork cannot run on the 4090: `MistralSparseMQABackend.supports_compute_capability`
  accepts only major 9 and 10 (`sparse_mqa.py:227-229`), README targets H100/H200/B200/GB300;
  no SM89 path for sparse MQA and no BF16 expert weights in the checkpoint anyway.
- The checkpoint itself stores routed experts only as MXFP4 codes. No full-BF16 expert weights
  exist to build a true BF16 reference. Any "BF16 base" is BF16 trunk + MXFP4 experts.
- A self-reference base at the branch's stored precision is fully feasible on aphotic:
  1. Freeze control build `46cb91a` (BF16 trunk, BF16 KV, uint16 indexer, one-row path). Fix
     `tools/greedy_identity.py:pinned_flags` to return `[]` for `mistral5` (or add `--adapt-swaps`
     no-op to adapter) so `ppl_gate.py` does not pass an unknown flag.
  2. Get `wiki.test.raw` (not found on aphotic `/mnt/models` or omarchy; `get-wikitext-2.sh`
     exists under `/home/tcrypt/wt/llama.cpp-b13001-cpu/scripts/`; HF cache has only
     `datasets--Salesforce--wikitext/refs/main`). Download and record sha256.
  3. Tokenize with Tekken v15 (`tools/tokenizer.py:TekkenTokenizer`; check `regex` availability
     on omarchy venv). Record BOS policy: llama.cpp `common_tokenize(..., true)` adds BOS; decide
     and document whether to add `<s>` id 1 to each chunk. Split exactly into 100 chunks of 512
     ids; store `chunk-XXX.ids` and the script.
  4. For each chunk run, on aphotic, one GPU job at a time:
     `halocline generate --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
       --tokens-file chunk-XXX.ids --max-new 1 --max-context 1024 \
       --diag-serial-prompt --diag-logits chunk-XXX.f32 --gpu 0`
     `--diag-serial-prompt` runs one `decode_window` per prompt token (`adapter.cpp:114-135`) and
     writes each row's fp32 logits (`adapter.cpp:122-128,161-168`). This matches the gate's
     T=1 decode path (`prefill_chunk` is token-by-token `forward_one`, identical math). Each
     chunk scratch is 512 × 262144 × 4 = 536,870,912 bytes (512 MiB); all 100 raw rows are ~53.7 GB.
  5. Convert rows 256..510 per chunk to the uint16 base row with a Python writer implementing
     the exact llama.cpp `log_softmax` above; write header + chunk ids + rows. Delete nothing
     research-related: keep the base, tokenized chunk ids, per-chunk logs, conversion script and
     `rows.tsv`/report in `branches/halo-mistral/evals/2026-12-17/mistral5-kld-base/`; keep raw
     logits scratch under `/mnt/models/halocline/kld-bases/mistral5/` if space allows (342 GB
     free on `/mnt/models`), or stream-convert per chunk without retaining raw logits after the
     base row is written and say so in the log. Keep the base under
     `/mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld` (new directory,
     do not delete) and record sha256 in the eval README and, if the maintainer wants it in the
     catalog, `data/packs/kld-bases.json`.
  6. Verify base format with `tools/depth_kld/depth_kld.py check BASE` (it checks header/size
     arithmetic; no llama.cpp model needed) and score the control build against it (expected
     KLD ~0 up to base quantization; row-iid/paired).
  - Time estimate: one-row path ~20-40 tok/s, 512 tokens/chunk ~13-25 s + load; 100 chunks
    ~30-60 min on the 4090 (plus 54 GB logits writes). This is acceptable once, before parallel
    work starts. A batched logits dump could be added later but would change arithmetic; keep the
    base frozen on the control decode path.
  - Depth base later: same writer with magic `_logitsF` and `first=D` after `n_chunk`; for depth
    contexts use `halocline generate` with a long prefix and scored window 512; keep separately
    per depth (e.g. 36K, 137K, 262K; at 262K one-row generation is slow, run after speed work
    with a bitwise-equivalent batched prefill or accept long run).

### 3.3 Concrete eval plan (lowest mean KLD)

All runs write to `branches/halo-mistral/evals/<date>/<arm>/` with commands, engine logs,
`rows.tsv`, report JSON; never delete bases, rows, logs or eval artifacts. Pin GPU power limit
and expert placement in every run. For reference-rivaling checks, run both `ppl_gate.py` and
`halocline-bench --quality 100 --kld-base BASE --quality-t 1 -- --spec 0 --kv bf16`.

Arms, in order:
1. **Control / base generator:** BF16 trunk, BF16 KV, BF16 indexer, current kernels, T=1.
   Generate base; score control (20 then 100 chunks; fills `base PPL` and noise floor).
2. **Fast-path neutrality (bitwise-neutral changes):** GPU router, GPU indexer top-k, multi-row
   verify, MTP, CUDA graphs, fused wide residual. For each: `tools/greedy_identity.py` (conv,
   struct, prose 300 tokens, temperature 0; `--spec 0` and `--spec 4`) must be `GREEDY IDENTICAL`
   vs control; draft/no-draft identity; window-width independence (`T=1,2,4` forced rows same
   bits). Add `tools/ppl_gate.py --diff control/rows.tsv arm/rows.tsv` on 20 chunks when
   arithmetic is expected identical.
3. **MXFP8 trunk, weight-only vs reference activations:**
   - arm W: MXFP8 weights dequantized to BF16 per product (BF16 activations) vs base.
   - arm WA: MXFP8 weights + dynamic block-32 E4M3 activations (reference serving math) vs base.
   - arm WA2 (optional): MXFP8 weights with existing BF16 projections left as BF16; only the 104
     trunk matrices converted (exclude MTP first so MTP speed work is independent).
   Run 100 chunks (numerics change). Report PPL, mean/median/p99/max KLD, top-1 vs base and
   `--diff` paired per-window deltas. Add task canaries (1 reasoning, 1 coding, 1 QA) and needle
   checks at 36K/137K because KLD can be insensitive near BF16 (`docs/internal/design/BUILD_SPEC.md:25,126-134`).
4. **KV/indexer cache formats at 262K:**
   - BF16 KV + BF16 indexer (current, 2.5000 GiB target)
   - FP8 KV 528-byte + BF16 indexer (1.5312 GiB target)
   - FP8 KV + FP8 indexer 132-byte (1.2891 GiB target)
   - BF16 KV + FP8 indexer (2.2578 GiB target)
   - plus MTP caches: BF16 KV + FP8 indexer (0.2822 GiB) per reference; optionally FP8 MTP KV
     would be 0.132 GiB but is not the reference config (`mtp.dsa.fp8_kv_cache=false`).
   Score 20/100 chunks at T=1 and T=4 against the base, and depth KLD + needle retrieval at
   36K/137K/262K. Report cache bytes, expert cache slots, hit rate, decode t/s at depth.
5. **Kernels/prefill/chunked GDP:** any new reduction order (chunked GDP prefill, batched GEMM
   accumulation, CPU expert pool) gets KLD vs base (100 chunks) plus greedy identity where
   applicable. Report PPL, mean KLD, top-1 next to previous build.
6. **Sampling/stochastic draft check:** MTP with temperature > 0 must preserve target sampling
   distribution (exact speculative sampling) or be restricted to greedy drafts; test seeded
   distributions vs no-draft control; record `draft_log` acceptance by depth.
7. **Cache/placement determinism:** two runs of one build with same flags match row for row;
   expert cache size affects slots only, not math in the current kernel, but pin sizes and
   verify greedy repeat when adaptive/CPU paths are added.

---

## 4. Vision (Pixtral)

### 4.1 Checkpoint tensors

276 tensors, all BF16, total 3,339,231,232 bytes (3.110 GiB). No biases, no
`image_tokens_fake_quantizer` tensor exists in the checkpoint.

| Tensor | Shape | Count |
|---|---|---:|
| `vision_encoder.patch_conv.weight` | [2048, 3, 14, 14] | 1 |
| `vision_encoder.ln_pre.weight` | [2048] | 1 |
| `vision_encoder.transformer.layers.N.attention.{wq,wk,wv,wo}.weight` | [2048, 2048] each | 30×4 |
| `vision_encoder.transformer.layers.N.attention_norm.weight` | [2048] | 30 |
| `vision_encoder.transformer.layers.N.feed_forward.w1.weight` | [6144, 2048] | 30 |
| `vision_encoder.transformer.layers.N.feed_forward.w3.weight` | [6144, 2048] | 30 |
| `vision_encoder.transformer.layers.N.feed_forward.w2.weight` | [2048, 6144] | 30 |
| `vision_encoder.transformer.layers.N.ffn_norm.weight` | [2048] | 30 |
| `pre_mm_projector_norm.weight` | [2048] | 1 |
| `patch_merger.merging_layer.weight` | [2048, 8192] | 1 |
| `vision_language_adapter.w_in.weight` | [3072, 2048] | 1 |
| `vision_language_adapter.w_out.weight` | [3072, 3072] | 1 |

Total 1+1+120+30+90+30+1+1+2 = 276. The converter's `VISION_PREFIXES`
(`tools/convert/mistral5.py:151`) already matches all four prefixes; it currently skips them
and `--vision` raises (`mistral5.py:1000-1005`). Pack meta records skipped count 276 and bytes
3,339,231,232 (`mistral5.py:930-932,1153-1157`); no `vision/mmproj` section exists in the
verified pack (header sections: 10 sections, no vision).

### 4.2 Preprocessing and token layout (mistral-common / Pixtral)

Source: `/home/tcrypt/.venvs/mistral5/lib/python3.14/site-packages/mistral_common/tokens/tokenizers/image.py`
(version 2.0.0rc1) and `vllm/model_executor/models/pixtral.py`.

- `tekken.json` image config (verified on aphotic): `image_patch_size=14`,
  `max_image_size=1540`, `spatial_merge_size=2`.
- Resize rule (`ImageEncoder._image_to_num_tokens`, `image.py:279-322`):
  - `ratio = max(h / 1540, w / 1540)`; if `ratio > 1`: `w = max(round(w / ratio), 1)`,
    `h = max(round(h / ratio), 1)` (Python `round`, half-to-even); if `ratio <= 1`, no downscale.
  - `width_tokens = (w - 1) // (14*2) + 1`, `height_tokens = (h - 1) // 28 + 1`.
  - target pixel size = `(width_tokens*28, height_tokens*28)`. Max side 1540 = 55×28, so max
    grid 55×55 = 3025 merged tokens, 110×110 = 12,100 patches.
  - Image conversion: RGB, RGBA composited on white, then `cv2.resize(..., (W,H),
    interpolation=cv2.INTER_AREA)` on float32 HWC, divide by 255, subtract
    `(0.48145466, 0.4578275, 0.40821073)`, divide by `(0.26862954, 0.26130258, 0.27577711)`,
    transpose to CHW float32 (`image.py:115-118,188-243`). `cv2` is not installed in the
    `/home/tcrypt/.venvs/mistral5` venv (checked: no `cv2`, no `torch`, PIL 13.0.0); install
    opencv in a separate reference venv for preprocessing parity.
- Prompt token layout (`pixtral.py:351-375`; `image.py:310-322`):
  `tokens = ([image_token_id]*ncols + [image_break_id]) * nrows`, then
  `tokens[-1] = image_end_id`. Ids: `[IMG]` 10, `[IMG_BREAK]` 12, `[IMG_END]` 13 (verified in
  `tekken.json`). Only `[IMG]` positions receive image embeddings; `[IMG_BREAK]`/`[IMG_END]` are
  normal text tokens embedded from `tok_embeddings`. A 55×55 image therefore consumes
  55×(55 pads + 1 break/end) = 3080 prompt positions, of which 3025 are embedding rows.
- Chat template (v15, `serve/models/mistral5.py:84-120,335,356-380`): image content renders as
  one `[IMG]` marker (`template` lines 100-118); when a user message has one trailing image
  preceded only by text blocks, the template puts the image block first (`lines 89-104`).
  Literal `[IMG]`, `[IMG_BREAK]`, `[IMG_END]` in user text are escaped via `literal_tags`
  (`serve/models/mistral5.py:335,790-797`; test `test_mistral5_dialect.py:166-200`). Server
  refuses system-role images and images when started without `--vision`
  (`serve/service.py:990-1000`). Tool messages may contain images (`template support_images`
  for tool content, line 309).
- Existing Halocline image expansion is incompatible: `serve/service.py:1115-1133`
  `_expand_images` replaces one pad with `counts[k]` identical pads and knows only total count,
  not grid; `serve/engine/vision.py:300-328` (`Vision.encode`) keeps only `line.split()[1]`.
  `SessionRequest::prepare_image` (`src/program/serve/session_engine.cpp:874-912`) expects one
  contiguous run of identical pad tokens per picture (`hdr[1] == run`) and calls
  `prefill_embeddings` once (`lines 921-924`). Pixtral needs: grid-aware expansion in the server
  (sidecar `ENC` reply already returns `OK <n> <nx> <ny> <ms>`; `.sve` header stores `n, nx, ny, n_embd`,
  `tools/vision/vision.cpp:18-19,229`), and engine support for a picture whose rows are
  interrupted by `[IMG_BREAK]`/`[IMG_END]` tokens. A simple implementation is row-by-row:
  `prefill_embeddings(ncols rows, pos)` then `prefill_chunk([break/end], pos+ncols, 1)`, repeated
  per row, with `ImageGrid` unused because Mistral5 has no positional encoding; or add a
  `ModelSession::prefill_image` hook.

### 4.3 Encoder forward math (verified against `pixtral.py`)

- Patch embedding: `patch_conv` is 14×14 stride 14 conv with weight [2048,3,14,14] applied as
  `F.linear(patches, weight.reshape(2048, 588))` to patches flattened in (C,H,W) order
  (`pixtral.py:1262-1267,1352-1371`). Patches are raster order within each image; multiple
  images are packed as varlen sequences with bidirectional attention within each image (no
  causal mask; `MMEncoderAttention` with `cu_seqlens`, `pixtral.py:1126-1164`).
- `ln_pre = RMSNorm(2048, eps=1e-5)` after patch conv (`pixtral.py:1269,1371`).
- 30 Transformer blocks (`pixtral.py:1167-1208`), each:
  - `r = Attention(attention_norm(x), freqs_cis)`; `x = x + r`.
  - `x = x + FeedForward(ffn_norm(x))`.
  - `attention_norm` and `ffn_norm` are RMSNorm(2048, eps=1e-5). No biases anywhere.
  - Attention: 16 heads, head_dim 128, scale 1/sqrt(128) (MMEncoderAttention default),
    `wq/wk/wv/wo` [2048,2048] (QKV packed but checkpoint tensors separate); 2D RoPE applied to
    q and k (`apply_rotary_emb_vit`, `pixtral.py:1023-1045`).
  - 2D RoPE (`precompute_freqs_cis_2d`, `pixtral.py:964-1020`): `freqs = 1/theta**(arange(0,128,2)/128)`
    (64 values, theta 10000); height uses `freqs[::2]` (32 values), width uses `freqs[1::2]`
    (32 values); `freqs_h = outer(h, freqs[::2])`, `freqs_w = outer(w, freqs[1::2])`; concatenate
    height then width per (row,col) giving 64 complex frequencies; multiply complex pairs of q/k
    per head (`reshape(...,-1,2)` complex multiply), cast back to input dtype. Position `(row,col)`
    is the patch grid coordinate 0..109 (not merged-token grid).
  - FFN: SwiGLU: `w1` [6144,2048] is gate, `w3` [6144,2048] is up; `act = SiLU(w1 x) * (w3 x)`;
    `w2` [2048,6144] down (`pixtral.py:1047-1084`; `_trainer_vision_mapper` maps w1->gate_proj,
    w3->up_proj, w2->down_proj, lines 610-617).
- Post-encoder: `pre_mm_projector_norm = RMSNorm(2048, eps=rms_norm_eps)` where
  `model.py:1249-1252` sets `variance_epsilon = rms_norm_eps` (params 1e-5), applied before the
  merger (`pixtral.py:719-721`).
- Patch merger (`PatchMerger`, `pixtral.py:1425-1464`, `_merge_patches_by_index`,
  `_make_merge_indices` lines 179-201): group each 2×2 patch block in raster (dy,dx) order into
  a vector of length 4×2048 = 8192, ordered for each feature channel d: the four patch values
  `[p(0,0)[d], p(0,1)[d], p(1,0)[d], p(1,1)[d]]` (unfold order); then one linear
  `merging_layer.weight` [2048,8192] -> 2048, no bias. Number of merged rows per image =
  `nrows*ncols`.
- Adapter (`VisionLanguageAdapter`, `pixtral.py:1406-1422`; model.py sets GELU approximate
  `"tanh"` at lines 1240-1247 because `projector_gelu_tanh_approximate=true`):
  `w_in` [3072,2048] (no bias) -> GELU(tanh approximation) -> `w_out` [3072,3072] (no bias).
  Output rows [merged_tokens, 3072] replace the `[IMG]` embedding rows.

### 4.4 Pack layout and mapping to Halocline vision paths

Existing paths and their assumptions:
- `core::ModelSources` reads only `vision/mmproj` (`src/core/model_file.cpp:437`,
  `include/halo/core/model_file.hpp:116-121`); `model_format.hpp:31-32` allows `vision/<name>`.
- `vision::Mmproj::parse` (`src/vision/mmproj.cpp:111-190`) requires GGUF v3,
  `general.architecture=="clip"` and `clip.projector_type == projector` (default
  `"qwen3vl_merger"`), parses `clip.vision.*` hparams (image_size, patch_size, embedding_length,
  feed_forward_length, block_count, attention.head_count, spatial_merge_size, projection_dim,
  eps, mean/std) and looks up Qwen tensor names (`v.patch_embd.weight`, `v.blk.N.*`, `mm.0/2`).
- `vision::CudaEncoder` (`src/vision/encoder_cuda.cu:145-230`) rejects any geometry except
  `patch==16 && merge==2`, embeds 768/1536 patch vectors, uses bias+GELU blocks, has no 2D RoPE
  and no SwiGLU; `CpuEncoder` is similar. `preprocess.cpp` `fit_size` is Qwen3-VL smart-resize
  with patch 16, merge 2, min 8/max 4096 merged tokens, bicubic resample, [-1,1] normalization,
  and patchify in 2x2 merge-group order. None matches Pixtral.
- Server `vision_config` (`serve/engine/modelfile.py:76-140`) requires `"vision/mmproj"` for
  sidecar or `--vision dynamic`; `Dialect.in_engine_vision=False` for Mistral5 means the server
  defaults to a sidecar, while `Adapter::load` refuses `req.vision` (`src/models/mistral5/adapter.cpp:50`).
  Note the sidecar GPU mode opens a separate CUDA context on the same card; with the engine
  holding 23.4 GiB of a 24 GiB card (`branches/halo-mistral/README.md:92-97`) a 3.11 GiB sidecar
  will not fit unless the engine is unloaded or the sidecar runs on CPU (`--vision cpu`). The
  in-engine `--vision dynamic` route, which borrows expert-cache slots like Qwen4, is the practical
  first target for a 24 GiB card.
- Qwen4 vision staging pattern to reuse conceptually: `src/models/qwen4exp/load/vision.cpp:137-180`
  stages the projector in pinned host memory, warms up in a temporary device region, sizes the
  expert cache after it, and borrows cache slots for each `ENC`; `src/models/qwen4exp/serve/vision.cpp:141-260`
  reopens/stages on demand (`--vision-weights on-demand`) and releases. Mistral5 should do the
  same with a Pixtral encoder and its own `--vision` session hook (`ModelSession::encode_image`,
  `adapter.hpp:226-231`, plus `prefill_embeddings`/row expansion).

Recommended pack layout (proposed names marked):
- Reuse section name `vision/mmproj` so `model_sources`, `serve/engine/modelfile.py` and the
  sidecar/engine CLI find it without a new section name (or add `vision/pixtral` if a separate
  parser is preferred; then update `model_sources` at `src/core/model_file.cpp:437` and
  `modelfile.py:81`).
- Write a GGUF v3 with `general.architecture="clip"` and a new
  `clip.projector_type="pixtral_patch_merge"` (proposed string), plus metadata:
  `clip.vision.image_size=1540`, `clip.vision.patch_size=14`,
  `clip.vision.spatial_merge_size=2`, `clip.vision.embedding_length=2048`,
  `clip.vision.feed_forward_length=6144`, `clip.vision.block_count=30`,
  `clip.vision.attention.head_count=16`, `clip.vision.attention.layer_norm_epsilon=1e-5`,
  proposed `clip.vision.rope_theta=10000.0`, proposed `clip.vision.projection_dim=3072`,
  proposed image token ids 10/12/13. Tensors: keep the 276 checkpoint names and shapes exactly,
  type BF16 30; append 64-bit or 32-bit offsets; GGUF tensor metadata overhead is tiny. This lets
  `GgufFile`/`pack_vision` style tools and `verify` hash the bytes.
- Converter `tools/convert/mistral5.py --vision`: add a `vision_sections` equivalent that writes
  the GGUF (or direct section), sets `meta.vision.packed=true`, records section name, tensor
  count 276, bytes 3,339,231,232, source hashes; update `verify` (`mistral5.py:1263-1285`) and
  the synthetic tests in `test_mistral5.py` (currently asserts vision skipped count 5 and
  `--vision` fails at lines 335-336,572-574). Pack grows by ~3.11 GiB to ~59.0 GiB.
- `Mmproj::parse`: accept the new projector type (or make expected type a parameter selected by
  arch); extend `Hparams` with rope_theta, image token ids, adapter dims/flags. Add
  `PixtralEncoder` (CPU and CUDA) under `src/vision/`; dispatch on projector type in
  `tools/vision/vision.cpp` and `CudaEncoder` callers; update `CMakeLists.txt`/`tools/vision/CMakeLists.txt`
  and `src/program/cli/help.cpp` wording (`vision/mmproj`).
- Alternative if keeping `vision/mmproj` untouched: use a separate `vision/pixtral` section with
  its own small header/tensor table and parser; more code but does not disturb Qwen mmproj.

VRAM/RAM cost:
- Weights 3.110 GiB BF16.
- Max image 110×110 patches = 12,100 patches. Hidden [12100,2048] BF16 = 49.6 MB; FFN
  intermediate per projection [12100,6144] BF16 = 148.7 MB; attention q/k/v ~149 MB total.
  Do not materialize attention scores ([16,12100,12100] would be ~4.7 GB FP16); use tiled
  online-softmax attention. A token-tiled workspace is ~0.5-0.8 GiB; full weights resident plus
  workspace needs ~3.7-4.0 GiB VRAM. Streaming one layer at a time from pinned host needs
  ~218 MB double-buffered weights + ~0.5-0.8 GiB workspace (~1 GiB).
- Pinned host staging: 3.110 GiB page-locked if resident; only during encode if on-demand.
  With 262K caches, engine VRAM is already ~22-23 GiB; borrowing ~1 GiB of expert slots during
  encode (streaming weights) or ~3.8 GiB (full upload) is the realistic in-engine path.

Known-answer test plan:
1. Converter/pack: 276 tensors SHA-256 against source safetensors; `model_file.py verify` clean;
   synthetic `test_mistral5.py` adds vision section and verify mode.
2. Preprocess parity: Python reference implementing mistral-common resize/normalize (with
   opencv) vs C++ Pixtral preprocessor on images: 1×1, 14×14, 28×28, 1540×1540, 1540×28,
   28×1540, RGBA, odd sizes (e.g. 333×777), tiny extreme aspect. Compare `(nrows,ncols)`, token
   layout `[10]*ncols+[12]... last 13`, normalized pixels max abs diff (expect ≤1e-4 for area
   resample, exact if box-filter matches cv2). Also verify `[IMG]` literal text is not expanded.
3. Encoder layer parity: run a small synthetic image (14×14 -> 1 patch; 28×28 -> 4 patches ->
   1 merged token) through a Python/NumPy transcription of the reference (patch conv, ln_pre,
   30 blocks with 2D RoPE, SwiGLU, pre-norm, merger unfold order, adapter GELU tanh) and engine
   dumps; report max abs/rel error. Explicitly test merger ordering and RoPE height/width
   split, which are the easiest silent mistakes.
4. End-to-end known-answer: generated images with Pillow (text "HALO 42", counted shapes/colors,
   a 3×2 grid of symbols); prompts asking exact text/count/positions; two images in one prompt;
   image in a later user turn and in a tool result; greedy token identity across repeats and
   across `--vision dynamic` vs CPU encoder output (within expected numerical tolerance).
5. Resource tests: text-only prompt output unchanged, VRAM at rest unchanged, peak VRAM during
   encode, encode latency for 28×28 and 1540×1540; 262K-context request with an image; verify
   encode cache reuse (same image bytes hits `.sve` cache) and that an image whose tokens are
   followed by text works (prompt must end with text, `session_engine.cpp:905`).

---

## 5. Speed levers: current code and ranking

### 5.1 Current code paths (what limits speed now)

- `decode_window` rejects anything but one row (`model.cpp:555-556`); `max_window()=1`,
  `copy_drafts()=false` (`model.cpp:603-604`). Prefill processes prompt tokens one at a time
  through `forward_one` (`model.cpp:592-600`).
- Each `forward_one` (`model.cpp:714-881`) runs 40 blocks with one kernel per small operation
  (roughly 1000+ launches/token), and for each block reads the 3-stream wide residual in BF16.
- Per sparse layer (8 per token): `cudaStreamSynchronize`, D2H copy of `pos+1` scores, CPU
  `std::nth_element` top-2048, H2D copy of indices (`model.cpp:759-769`). `indexer_scores_kernel`
  launches `n = pos+1` blocks of 128 threads and computes 4 head dot products serially per block
  with `__syncthreads` (`ops.cu:273-297,451-458`).
- Per MoE layer (28 per token): sync, D2H router logits, CPU `partial_sort`/sigmoid/bias with
  pinned host buffers, H2D weights, per-layer CPU LRU cache update, and for every miss a
  `cudaMemcpyAsync` of a 3,342,336-byte blob from the mapped experts section into VRAM on the
  same stream (`model.cpp:786-862`). 10 experts/layer = 280 lookups/token.
- Expert cache: per-session allocation of `slots_per_layer_ = min(512, (free - 700 MiB) /
  blobBytes / 28)` (`model.cpp:508-532`); at 8K context it reports 148 slots/layer, 4,144 slots,
  12.90 GiB. LRU per layer (`slot_stamp_`, `use_clock_`). Hit rate 83.1-91.0% in first-light
  chat logs (`evals/2026-12-17/live-first-light.md`), i.e. about 25-48 misses/token at 91-83% hit
  (48 misses × 3.34 MB = 159 MB/token from host at 83%, ~6-13 ms at 25-12 GB/s PCIe, plus stream
  stalls), and 148/512 = 29% uniform capacity. `host_stage_` pinned buffer is allocated but
  unused (`model.cpp:506`); `HALO_MISTRAL_PIN_EXPERTS=1` (an env knob; CONTRIBUTING allows
  flags only) madvises and `cudaHostRegister`s the whole 46.2 GiB mapped section
  (`model.cpp:363-412`). No pinned RAM complement tier, no CPU expert compute, no overlap of
  copies with GPU work, no adaptive tier or routing profile.
- KV/indexer allocations are session-wide arrays: `kv_cache_` uint16 `[8][max_ctx][256]` K and V
  split (`kv_per_layer = max_ctx * 256 * 2` elements; each token K+V is 512 uint16 = 1024 B),
  `ik_cache_` uint16 `[8][max_ctx][128]` (256 B/token/layer) (`model.cpp:457,496-502,746-748`).
  No MTP cache arrays or MTP layer code.
- Session allocation order: all activations and caches allocated, then expert cache sized from
  free VRAM. `reset_state()` memsets the entire KV and indexer cache on `pos == 0`
  (`model.cpp:545-547,704-710`). `copy_logits` only row 0 (`model.cpp:631-636`); `running_state`
  saves only GDP recurrent state and conv state (`model.cpp:656-675`), not sparse KV/indexer
  cells; `save_cells/restore_cells` are not implemented (defaults return NotImplemented);
  `set_low_memory/set_vram_reserve` return -1 (`model.cpp:679-687`).
- `--diag-mistral-timing` prints the per-token split for sparse sync, router sync, host copy, and
  launch/other (`model.cpp:892-899`); use it once to get the baseline breakdown.

### 5.2 Ranked levers

Expected speedups are estimates from bytes and the current code shape; measure every one on the
card. "Quality risk" is relative to the frozen BF16-trunk/MXFP4-expert base.

| Rank | Lever | Expected speedup | VRAM delta at 262K | Quality risk | Main files |
|---:|---|---:|---:|---|---|
| 1 | Remove per-layer host syncs: GPU router top-k + GPU expert pointer table + pinned/host-staged blobs + side-stream prefetch of misses | 1.3-2x decode now; more at low hit rate | +0 to +0.5 GiB (pointer tables; host pinned) | none if same bytes and expert kernel; greedy identity required | `model.cpp` forward, new `kernels/router.cu` + expert dispatch/loader, `mxfp4.cu`; expert cache shared across sessions |
| 2 | GPU indexer scoring + GPU top-k selection (replace 8 syncs/token, D2H scores, CPU nth_element, n-block kernel) | 10-30% at 8K; orders of magnitude at 262K (current reads 537 MB/token BF16 + 8 MiB D2H + CPU top-k) | +small scratch (top-k buffers ~0.1 GiB); FP8 indexer saves 0.242 GiB target | same top-k if tie-stable; BF16 scores vs FP32 order can change rare ties; test | `kernels/ops.cu` -> new `indexer.cu`, `model.cpp` |
| 3 | Multi-row windows + MTP drafter (`T=4`, 3 drafts), batched head for verify, MTP prefill KV sync, GDP/conv rollback, draft-vocab subset | ~1.6-2.5x decode with MTP if verify batches weights/head; up to ~3x with draft vocab subset (estimates) | MTP caches +0.282 GiB (BF16 KV + FP8 idx); MTP weights already in trunk; MTP expert cache/streaming | target verify keeps greedy identical; stochastic drafting needs exact sampling correction; draft-vocab subset only valid with correction or greedy | `model.cpp` session/draft hooks, new `kernels/mtp.cu`, `gdp.cu`, `sparse_mqa.cu`, `router.cu`; `adapter.cpp` `planned_spec` |
| 4 | Batched prefill: BF16 GEMM chunks on tensor cores, chunked GDP, batched sparse MQA/indexer, grouped MXFP4 expert GEMM/dequant tiles | 5-10x+ prefill over token loop; expert host traffic ~34 GB per large chunk bounds ceiling (~hundreds-thousands tok/s) | prefill workspaces ~0.5-2 GiB (borrow session/scratch) | reduced-order GDP/GEMM changes logits; KLD gate required | new `kernels/prefill_*.cu`, `gdp.cu`, `indexer.cu`, `mxfp4.cu`, `model.cpp` |
| 5 | CUDA graphs for decode windows/MTP steps + fuse wide-residual read/write/norm/quant | 10-25% decode after sync removal; larger launch-overhead share now | graph pool ~100-300 MiB | same kernels => greedy identity; capture-safe allocations | `model.cpp`, `ops.cu`/new `wide_residual.cu`, runtime |
| 6 | FP8 KV (528-byte rows) + FP8 indexer cache (132-byte rows) + `--kv` | modest at 8K (half KV/indexer bytes); ~+10-11 expert slots/layer and required to fit 262K comfortably; indexer depth gain is mostly rank 2 | -1.211 GiB target at 262K (2.500 -> 1.289 GiB), +0.282 GiB MTP when added | reference format, but measurable KLD vs BF16 base; depth KLD needed | `model.cpp`, new `sparse_mqa.cu`, `indexer.cu`, `adapter.cpp` flags |
| 7 | MXFP8 trunk on 104+8 qscale matrices (+ optional dynamic block-32 activations) | 10-25% decode on affected projections (read half bytes; Ada needs decode/F16 mma, measure; could be neutral) | -1.113 GiB trunk (-1.178 GiB with MTP) -> ~+13 expert slots/layer (~+360 slots total) | lossy vs BF16 base; must measure 100-chunk KLD; operator chooses default by lowest mean KLD | `tools/convert/mistral5.py`, new `kernels/mxfp8.cu`, loader/`model.cpp`, `adapter.cpp` |
| 8 | Expert staging/page-locked RAM complement, adaptive tiers, routing profile; optional CPU MXFP4 AVX2/AVX-512 pool | raises hit rate and overlap; largest when VRAM cache small or hit rate drops | +host RAM pinned (34+ GiB possible); -VRAM if staging only | placement changes rounding if CPU path computes; pin for identity; CPU math must match | `model.cpp`, new `experts.cpp`, CPU kernels, profiles |
| 9 | MTP draft vocabulary subset (after MTP lands) | further 1.3-2x decode by cutting draft head reads from 1.61 GB/step to subset size | +subset weights (~0.1-0.4 GiB) or index table | greedy verify identical; stochastic output changes unless exact proposal correction | `model.cpp` draft head, pack/draft vocab file, `tools/draft_vocab` pattern |

Notes on estimates:
- Active target bytes/token are ~9.36 GB (8.39 GB BF16 trunk + 0.94 GB routed experts). At an
  effective ~0.5-1 TB/s memory path, ideal one-row decode is 10-20 ms/token (50-100 tok/s)
  before LM head/launch overhead; current 17-40 tok/s leaves large launch/sync/copy overhead.
- MTP per draft step reads MTP non-expert 0.133 GB + 10 MTP experts 0.033 GB + LM head 1.61 GB
  = ~1.78 GB; 3 steps ~5.34 GB vs verify target ~9.36 GB + head 1.61 GB (if head GEMM is
  batched over rows). If verify runs the head once per row instead of once per window, the 4×
  head reads (6.44 GB) erase much of the gain; batch the head over window rows.
- Batched prefill on 512-2048 token chunks: all 512 experts are likely touched per MoE layer;
  with ~148/512 cached per layer, about 34 GB of expert blobs move from host per chunk over
  PCIe (~0.5-1.4 s at 25-12 GB/s), giving a few hundred to a few thousand tok/s depending on
  chunk size and hit rate. Prefill is therefore bounded by expert host traffic and by BF16
  tensor-core compute (~13.4 GFLOP/token active, well under Ada BF16 peak for compute).
- CUDA graphs cannot capture the current token loop because of the 36 host syncs; do rank 1,
  rank 2, and multi-row kernels first.

Specific MTP implementation traps for A:
- Target hidden must be the final normed hidden (`norm_` before `out_head`, `model.cpp:875-876`)
  and should be BF16-rounded like the reference `read_normed` output before `norm_h` if matching
  reference numerics.
- MTP needs its own KV/indexer cache rows at positions of all context tokens. Reference runs the
  MTP layer over prompt tokens (`_prefill`) to build it; Halocline must either do the same during
  prefill (extra one block of compute and experts per prompt token) or recompute; the first is
  required before drafting can attend to the prompt.
- GDP/conv rollback: for a 4-row verify window, stats and conv histories advance for every row,
  but only the accepted prefix may persist. Reference keeps `num_spec` extra conv history taps
  and per-row state slots (`gdp.py:868-889,454-511`). Halocline's `gdp_recurrence` and
  `conv4_silu` update in place (`ops.cu:125-137,139-200`); implement temporary state copies or
  per-row slots and commit only accepted rows.
- Sparse KV/indexer writes for rejected draft rows: write at their positions, then ensure the
  next round's top-k range and attention only uses positions up to the new accepted position;
  overwritten rows are harmless. MTP's own KV writes for drafted tokens must similarly be
  overwritten after rejection or rebuilt from the accepted stream.
- Draft head vocabulary subset: the verify pass still scores the full 262,144-vocab target
  head; only the draft head uses the subset. For stochastic sampling, the proposal distribution
  must be restricted and the rejection sampler corrected; easiest safe default is greedy draft
  sampling (`draft_sample_method="greedy"` in reference, `config/speculative.py:696`).

---

## 6. Attention and 262K: exact bytes and traps

### 6.1 Exact cache bytes at 262,144 tokens

Definitions: target has 8 sparse MQA layers; MTP has 1 sparse MQA layer. Head dim 256 for K
and V; indexer head_dim 128, 1 KV row per token; BF16 is 2 bytes; FP8 E4M3 is 1 byte.

| Cache | Row bytes/token/layer | Layers | 262,144 tokens | GiB |
|---|---:|---:|---:|---:|
| Current target BF16 K+V (2×256×2) | 1024 | 8 | 2,147,483,648 | 2.0000 |
| Current target BF16 indexer (128×2) | 256 | 8 | 536,870,912 | 0.5000 |
| **Current target total** | 1280 | 8 | **2,684,354,560** | **2.5000** |
| Reference target FP8 KV 528-byte rows (`[K256|V256|4 fp32 scales]`) | 528 | 8 | 1,107,296,256 | 1.03125 |
| Reference target FP8 indexer 132-byte rows (128 E4M3 + 4-byte scale) | 132 | 8 | 276,824,064 | 0.2578125 |
| **Reference target total** | 660 | 8 | **1,384,120,320** | **1.2890625** |
| MTP BF16 KV (mtp.dsa.fp8_kv_cache=false) | 1024 | 1 | 268,435,456 | 0.2500 |
| MTP FP8 indexer (mtp.dsa.fp8_indexer=true) | 132 | 1 | 34,603,008 | 0.0322266 |
| **MTP cache total** | 1156 | 1 | **303,038,464** | **0.2822266** |
| **Reference target + MTP** | | 9 | **1,687,158,784** | **1.5712891** |

Other numbers:
- MTP BF16 indexer alternative (if fp8_indexer disabled): 256 B/token × 262144 = 67,108,864 B
  (0.0625 GiB); MTP FP8 KV alternative (not reference): 528 B ×262144 = 138,412,032 B (0.1289 GiB).
- At 1,048,576 tokens, reference target + MTP caches scale ×4 to 6,748,635,136 bytes (6.2852 GiB);
  current BF16 target caches alone scale to 10.0 GiB.
- GDP/conv running state (current and reference-ish): recurrent state 32×24×64×128×4 =
  25,165,824 B (24 MiB); conv state current fp32 32×3×16,896×4 = 6,488,064 B (6.19 MiB);
  total ~31.65 MB (0.030 GiB). Halocline `running_bytes` only covers these two (`model.cpp:656-657`).
- Expert cache capacity at 262K (from first-light numbers: 9.46 GiB trunk, 12.90 GiB cache at
  8K, 725 MiB free): 8K caches are 8×8192×1280 B ≈ 80 MiB; moving to 262K BF16 adds 2.42 GiB,
  leaving ~10.48 GiB for expert slots = ~120 slots/layer (28×3,342,336 = 93,585,408 B per
  slot/layer). Reference FP8 target + MTP caches (1.571 GiB vs current 2.500 GiB at 262K) free
  ~0.93 GiB relative to 262K BF16 target-only, leaving ~11.4 GiB ≈ 131 slots/layer.
  MXFP8 trunk saves another 1.11 GiB ≈ +13 slots/layer -> ~144 slots/layer.

### 6.2 Correctness and memory traps to fix

1. `copy_logits` only row 0 (`model.cpp:631-636`); gate T>1 fails. Fine for T=1 base; multi-row
   gate/MTP needs per-row logits or gate stays T=1 (planner: `quality_window()` default 1 and
   `--quality-t` clamp in `bench_main.cpp:866-880`).
2. `tools/ppl_gate.py`/`greedy_identity.pinned_flags` passes `--adapt-swaps 0` to Mistral5; the
   adapter rejects unknown flags (`arguments.cpp:124-132`). Fix tool or adapter before gate.
3. `Mistral5` adapter does not override `planned_spec` or `quality_flags`; default
   `planned_spec` returns `o.spec >= 2 ? o.spec : 0` (`src/model/registry.cpp:16`). With
   `max_window()==1` it still reports a speculative plan. Override to 0 until MTP is wired.
4. Multi-row verify/MTP: GDP state and conv history update in place; no rollback. Need
   per-row state slots/temporary copies and commit of the accepted prefix only. Reference
   state_shape keeps `conv_kernel_size - 1 + num_spec` taps (`gdp.py:868-889`).
5. Sparse KV/indexer writes in verify windows: indices for attention are `top-k` over causal
   keys up to the row's position. Current code computes indexer scores over `pos+1` and top-k
   over all in one host call; for T>1 each row needs its own causal limit and top-k buffer, and
   rejected positions must not be visible to later rows. Reference uses `valid_counts` and -1
   padding (`sparse_mqa_triton.py`, `sparse_mqa.py:600-645`).
6. Indexer kernel scaling trap when moving to FP8: reference multiplies each head weight by
   `q_scale` and `weights_scale` (`indexer.py:145-160`), uses k's stored scale, applies k_norm
   and rounds its output to BF16 before FP8 quantization (`indexer.py:351-353`), and uses amax
   floors 1e-10. Current BF16 path uses a single `wscale` after summing relu dots
   (`ops.cu:273-297`); same formula only when no quant scales are present. Do not mix the two.
7. Indexer top-k tie/order: current CPU comparator sorts by score then index
   (`model.cpp:424-434`). A GPU radix/bitonic top-k can change tie order and therefore attention
   output; add a tie-stable rule and test identical selected sets on random inputs and real
   layers. Reference topk order feeds sparse attention; ordering doesn't affect softmax sum,
   but the selected set does.
8. Cache row layout: reference rows are interleaved `[K|V|scales]` 528 bytes and indexer 132
   bytes per token. If Halocline stores K and V separately, byte traffic is the same but exact
   reference parity tests need the same row values (scale per 128 values, per-32/128 groups
   correct). 132-byte rows are 4-byte aligned but not 16-byte aligned; plan vector loads or
   padded internal layout if needed, while keeping byte counts exact for compatibility.
9. `reset_state()` memsets full KV+indexer caches at every `pos==0` (`model.cpp:704-711`);
   at 262K that is 2.5 GiB BF16 (or 1.29 GiB FP8) of zeroing per new prompt; use valid-length
   counters/generation tags or clear only used cells. `init` also memsets all caches before
   first use (`model.cpp:543-551`).
10. Expert cache is allocated per Session (`model.cpp:508-532`) and sized from free VRAM at
    session init. With `--batch`/multiple sessions, the first session can consume nearly all
    free VRAM, leaving later sessions `slots_per_layer_=0` and forcing the staging path (10
    blob copies per layer per token). Share the cache or size it globally. `set_low_memory` and
    `set_vram_reserve` are stubs, so sleep/resize cannot return slots.
11. `running_state` does not include sparse KV/indexer cells; `save_cells`/`restore_cells` are
    not implemented. Prefix reuse/checkpoints work only in-session because sparse caches are
    append/overwrite and the position range limits reads; parked conversations or new sessions
    need cell save/restore or a full re-prefill. At 262K re-prefill is expensive.
12. Indexer cost at depth: scoring all `pos+1` keys for 8 layers at 262K reads 8×262144×256 B =
    536,870,912 B/token in BF16 (FP8: 8×262144×132 ≈ 276.8 MB/token), plus 8 host copies of
    1 MiB scores/token (8 MiB/token D2H), plus 8 CPU top-k over 262K values. This is a hard
    blocker for 262K decode until moved to GPU; it also inflates 8K latency. Reference uses a
    fused GPU indexer + topk buffer; the indexer cache is self-addressed and shares blocks with
    attention (`indexer.py:459-520`).
13. Sparse attention shared memory: `sparse_attn_kernel` fixes `ss[2048]`, `probs[2048]`,
    `sq[256]` (`ops.cu:315-324`) and rejects `k > 2048` (`ops.cu:473-480`); multi-row/windows
    need one softmax state per query row or a tiled loop; do not materialize 2048-wide arrays
    per head in global memory. Attention scale is passed `1.0f/16.0f` (`model.cpp:769`), matching
    reference `head_dim**-0.5` (`sparse_mqa.py:757`).
14. BF16 vs FP32 reference rounding differences in Halocline (wide residual mix/norm, linear
    outputs, clamped ReLU² input) mean the current branch is not bit-identical to the vLLM
    reference layer math even in BF16. Record this as part of the base definition; if a closer
    reference match is wanted, add BF16 rounding points and measure.

---

## 7. Two-implementer split

### 7.1 Shared prerequisites (land first, small and bitwise-neutral)

1. **Freeze the KLD base** from `46cb91a` as in section 3.2. Fix `pinned_flags` for `mistral5`;
   add a small Python base writer script (reads `--diag-logits` rows and writes `_logits_`) under
   `tools/` or `branches/halo-mistral/` scripts. Keep all artifacts and logs; do not commit
   the base binary to git (note its path/sha256 in the branch eval README).
2. **Mechanical split of `src/models/mistral5/model.cpp`** into `model.cpp` (session/forward),
   `weights.cpp` (pack loaders/layout), `model.hpp` (shared `LayerW`/`Model` fields), without
   changing arithmetic; verify greedy identity vs control. This lets A edit `model.cpp` and B
   edit `weights.cpp`, `vision.cpp`, `quant.cpp` without merge conflicts. Agree `LayerW` fields
   upfront: BF16 pointers plus optional MXFP8 `codes`/`scale` pointers and a per-matrix format
   tag; MTP layer weights struct; vision handle pointer in Model/Session.
3. **Add `--kv` / `--spec` flag plumbing in `adapter.cpp`** (A owns), with defaults equal to
   current behavior (bf16, spec 0 until MTP wired), and `quality_flags()` override for the gate
   (`--spec 0`; no `--adapt-swaps`). Test greedy identity unchanged.

### 7.2 Implementer A: speed, attention, caches

Owns: `src/models/mistral5/model.cpp`, `src/models/mistral5/adapter.cpp`, `model.hpp`,
`include/halo/models/mistral5/kernels.hpp`, `src/models/mistral5/kernels/{ops.cu, mxfp4.cu}`
and new `router.cu`, `indexer.cu`, `sparse_mqa.cu`, `gdp.cu`, `mlp.cu`, `mtp.cu`, `prefill_*.cu`;
`tests/models/mistral5/` speed/parity tests; `branches/halo-mistral/evals/<date>/speed-*`.

Order of work:
1. `--diag-mistral-timing` baseline split (sparse sync, router sync, host copy, launch/other) on
   the frozen control; record in evals.
2. GPU router top-k + expert pointer dispatch + pinned/host-staged expert sources + side-stream
   miss copies + shared expert cache (remove 28 syncs/token). Parity tests: router top-10/weights
   against CPU reference on real logits; mxfp4 kernel parity; greedy identity; benchmark.
3. GPU indexer scoring + GPU top-k (remove 8 syncs/token and CPU top-k); parity tests vs CPU
   double reference and tie-stable ordering; greedy identity; measure 8K and simulated depth
   (long prefix) decode.
4. Multi-row decode windows (`T=1..4`) + MTP drafter: MTP layer kernels/state, MTP cache
   allocation and prompt-time KV sync, `draft_begin/draft_end`, `max_window=4`, batched verify
   projections and head, GDP/conv state slots + accepted-prefix commit, draft-vocab subset.
   Tests: draft/no-draft greedy identity, T=1/T=4 forced-row identity, window-width invariance,
   MTP layer real-weight parity vs NumPy/PyTorch reference, acceptance stats.
5. Batched prefill kernels and chunked GDP (with kernel parity, logits check, KLD gate).
6. `--kv` FP8 KV 528-byte + FP8 indexer 132-byte + MTP cache formats; depth KLD and needle tests
   at 36K/137K/262K; measure VRAM and expert slots.
7. CUDA graphs for decode windows/MTP steps, fused wide-residual read/write/norm; greedy
   identity and SASS hashes under `gates/`.

### 7.3 Implementer B: vision, trunk quant, converter

Owns: `tools/convert/mistral5.py`, `tools/convert/test_mistral5.py`, new converter tests;
`src/models/mistral5/weights.cpp`, `quant.cpp`/`kernels/mxfp8.cu`, `vision.cpp`/kernels;
new `include/halo/vision/pixtral*.hpp`, `src/vision/pixtral_*`; `vision/mmproj` parser extension
(`src/vision/mmproj.cpp`) or `vision/pixtral`; `serve/models/mistral5.py`, `serve/service.py`
image expansion hook, `serve/engine/vision.py` grid return, `src/program/serve/session_engine.cpp`
image block layout; `branches/halo-mistral/evals/<date>/vision-*`, `quality-mxfp8-*`.

Order of work:
1. `--vision` converter path and pack section (`vision/mmproj` proposed GGUF v3 with
   `clip.projector_type="pixtral_patch_merge"`); verify mode + synthetic tests; keep text-only
   pack working unchanged. Pack size/bytes/hash record in evals.
2. Pixtral preprocessor + encoder (CPU reference first for parity, then CUDA BF16/FP16 tensor
   cores; tiled attention, token-tiled FFN workspace). Known-answer and layer-parity tests in
   section 4.4. Reuse existing BF16 GEMM code where it is generic; do not force Qwen clip
   geometry.
3. Server image layout: return grid from `Vision.encode` (parse `nx,ny`), add Mistral5 image
   expansion `([IMG]*ncols+[IMG_BREAK])*nrows` with last `[IMG_END]`, support non-contiguous pad
   runs in `SessionRequest::prepare_image/read_to` and `Session::prefill_embeddings` (row-by-row
   calls or a new hook), reject system images as today, keep literal `[IMG]` text escaped.
4. Root `docs`/branch README update for vision; `--vision dynamic` in-engine borrow-slot path
   (or sidecar CPU fallback first; GPU sidecar does not fit beside the engine's 23.4 GiB).
5. MXFP8 trunk: converter turns the 112 matrices (or 104 trunk first) from BF16 + F32 qscale
   into E4M3 codes + E8M0 scales, new tensor type/section, loader/builder; kernels for decode
   GEMV and prompt GEMM on Ada (decode E4M3 to F16 plus per-32 scale, fp32 accumulate; no
   block-scaled mma on sm_89). Tests: weight dequant parity vs `code * 2^(e8m0-127)`, GEMV/GEMM
   parity vs double CPU, greedy identity for weight-only vs BF16-dequant path, 100-chunk KLD
   arms (weight-only and reference dynamic activation math) against the frozen base.
6. Coordinate with A: quality runs for FP8 caches are shared; B records MXFP8 KLD, A records
   cache KLD; both use the same base and eval directory structure with distinct arm names.

---

## 8. Unknowns and items not verified on hardware

- No Mistral5 forward was executed in this task (read-only); all runtime statements are from
  code reading and first-light logs in `branches/halo-mistral/evals/2026-12-17/`.
- Reference vLLM fork was not run (SM90/SM100 only; no matching GPU on aphotic). Its
  `ref` math is transcribed from the fork commit `16916ca`.
- Exact full prompt tokenization convention for a future Mistral KLD base (BOS `<s>` or not) is
  not decided; record it in the base eval README. llama.cpp `common_tokenize(..., true)` adds
  BOS for its models; Tekken's own convention must be checked against `mistral-common` and the
  pack tokenizer.
- `wikitext-2` text file is not present on aphotic/mnt or omarchy source tree; only a Hugging
  Face cache `refs/main` was found. Fetch and record sha256 before generating a base.
- OpenCV is not installed in `/home/tcrypt/.venvs/mistral5`; Pixtral preprocessing reference
  parity needs `opencv-python-headless` in a separate venv (mistral-common `transform_image`
  calls `assert_opencv_installed`, `image.py:223-243`).
- Reference `dsa.sharing` resolves to `index_topk_pattern` F at all 8 sparse layers and D at
  all GDP layers (`layer_pattern.py:92-126`), so all 8 sparse layers own an indexer; no shared
  indexer path is used for Nano.
- No RMSNorm/linear activation rounding parity tests exist yet for Halocline vs reference; the
  BF16-rounding differences noted in section 1.4 should be measured if "reference precision" is
  claimed.
- MTP draft acceptance rate and real speedup on the 4090 are unknown; references are target
  verify and draft step byte counts only.
- Exact sidecar behavior for a new projector type and whether `vision/text_vocab` is needed for
  Pixtral were not tested; `tools/vision/vision.cpp` only opens `vision/mmproj` and the server
  currently only passes `vision/mmproj` to the sidecar/engine.
- All speedup numbers in section 5 are estimates, not measurements. Every change needs an
  ABBA run, power-limit note, and eval directory per CONTRIBUTING.

## 9. Sources and exact evidence index

- Checkpoint on aphotic: `/mnt/models/hf/mistral-5-nano-preview/{params.json, tekken.json,
  consolidated.safetensors.index.json, consolidated-0000{1..4}-of-00004.safetensors}` (read-only).
  Verified headers: 60,861 tensors; 112 qscale F32 tensors, 40,796,160 values; vision 276
  tensors / 3,339,231,232 bytes; 29×512 experts × 3,342,336 bytes.
- Pack on aphotic: `/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo`, 59,999,661,159
  bytes, sections in header: `tokenizer/chat_template.jinja`, `tokenizer/merges.txt` (0 bytes),
  `tokenizer/tekken.json` (33,528,416), `tokenizer/token_type.json` (786,432),
  `tokenizer/tokenizer.json` (24,171), `tokenizer/vocab.json` (6,513,539), `experts`
  (49,627,004,928), `experts.layout` (1,889), `gguf` (10,319,364,102), `meta` (142,439).
- Branch docs: `branches/halo-mistral/PLAN.md`, `README.md`, `evals/2026-12-17/live-first-light.md`.
- Reference fork (commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`):
  - MTP: `vllm/models/mistral/mistral_large5/nvidia/mtp.py:43-118,120-200,203-298,300-438`;
    `vllm/transformers_utils/configs/mistral.py:850-939`;
    `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:103-440,620-721`;
    `vllm/v1/worker/gpu/spec_decode/mtp/config.py:95-116`;
    `vllm/config/speculative.py:696,847-862`; README lines 174-206.
  - Quantization: `vllm/models/mistral/mistral_large5/nvidia/model.py:133-205,875-1032,1217-1290`;
    `fp8_scales.py:26-27,42-186`; `configs/mistral.py:277-380,636-637`;
    `vllm/model_executor/layers/logits_processor.py:140-186`.
  - GDP: `gdp.py:122-149,160-203,454-511,514-534,672-681,684-800,868-903,931-936`;
    `vllm/third_party/flash_linear_attention/ops/l2norm.py:139-140`.
  - Sparse MQA/indexer: `sparse_mqa.py:15-20,92-112,169-225,458-545,560-645,718-813`;
    `sparse_mqa_fp8_cache.py:16-75`; `indexer.py:55-56,93-166,261-362,459-520,570-704`.
  - Wide residual/MoE/MLP: `wide_residual.py:59-111,192-194,433-485`;
    `moe.py:51-101,105-199,277-453`; `mlp.py:72-109`.
  - Vision: `vllm/model_executor/models/pixtral.py:110-201,208-385,587-760,964-1084,
    1087-1208,1252-1401,1406-1464`; `vllm/models/mistral/mistral_large5/nvidia/model.py:1217-1252,1290`;
    `vllm/transformers_utils/processors/pixtral.py:1-100`.
- Mistral-common 2.0.0rc1: `/home/tcrypt/.venvs/mistral5/lib/python3.14/site-packages/mistral_common/tokens/tokenizers/image.py:115-118,148-322`;
  `tokens/tokenizers/tekken.py:127-128,315-320,353-366`.
- Halocline source (branch `46cb91a`):
  - `src/models/mistral5/model.cpp:46-74,173-264,266-415,437-553,555-635,656-711,714-881`;
    `adapter.cpp:1-77`; `kernels/ops.cu:70-122,125-137,139-200,273-370,451-480`;
    `kernels/mxfp4.cu:17-115`.
  - `include/halo/model/adapter.hpp:105-248`; `include/halo/program/ppl_gate.hpp:1-181`;
    `src/program/serve/decode_loop.hpp:1-210`; `src/program/serve/session_engine.cpp:874-935,963-1030`;
    `src/program/generate/adapter.cpp:57,114-168,250-340`;
    `src/program/bench_main.cpp:280-284,631-700,1160-1215`;
    `src/program/cli/arguments.cpp:60-132`; `src/model/registry.cpp:16`.
  - `tools/ppl_gate.py`; `tools/greedy_identity.py:29,38-40`; `tools/depth_kld/depth_kld.py:114-140`;
    `tools/convert/mistral5.py:15-120,151,626-945,999-1170,1263-1285`;
    `tools/convert/test_mistral5.py:335-336,572-574`; `tools/convert/pack_vision.py:1-80`.
  - Engine: `include/halo/core/model_file.hpp:116-121`; `src/core/model_file.cpp:437`;
    `include/halo/core/model_format.hpp:31-32`; `include/halo/vision/mmproj.hpp:1-60`;
    `src/vision/mmproj.cpp:90-190`; `src/vision/encoder_cuda.cu:145-230`;
    `src/vision/preprocess.cpp:48-70,194-...`; `include/halo/vision/preprocess.hpp:1-60`;
    `tools/vision/vision.cpp:1-120,203-231`; `serve/models/mistral5.py:84-120,348-380,755-807`;
    `serve/service.py:960-1133`; `serve/engine/vision.py:180-330,463-560`;
    `serve/engine/modelfile.py:76-140`; `src/models/qwen4exp/load/vision.cpp:137-180`;
    `src/models/qwen4exp/serve/vision.cpp:141-260`.
  - FP8 reuse: `include/halo/prefill/fp8_gemm.hpp:1-60`; `src/prefill/fp8_gemm.cu:1-20`;
    `include/halo/kernels/window_gemm.hpp:22,48-60`; `docs/internal/ADA_PORT_NOTES.md:122-125`;
    `tools/convert/checkpoint_qwen35.py:344-369`.

## Appendix A: 112 qscale_weight matrices (exact names)

Dense FFN (8):
`layers.1.ffn.ffn.w1.qscale_weight` [12288,96], `layers.1.ffn.ffn.w2.qscale_weight` [3072,384],
`layers.3.ffn.ffn.w1.qscale_weight` [12288,96], `layers.3.ffn.ffn.w2.qscale_weight` [3072,384],
`layers.69.ffn.ffn.w1.qscale_weight` [12288,96], `layers.69.ffn.ffn.w2.qscale_weight` [3072,384],
`layers.71.ffn.ffn.w1.qscale_weight` [12288,96], `layers.71.ffn.ffn.w2.qscale_weight` [3072,384].

Sparse MQA (32) for N in {5,12,21,30,39,48,57,64}:
`layers.N.attention.wq.qscale_weight` [4096,96], `layers.N.attention.wk.qscale_weight` [256,96],
`layers.N.attention.wv.qscale_weight` [256,96], `layers.N.attention.wo.qscale_weight` [3072,128].

Indexer q (8) for N in {5,12,21,30,39,48,57,64}:
`layers.N.attention.indexer.wq_b.qscale_weight` [512,96].

Shared experts (56) for N in
{5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66}:
`layers.N.shared_experts.w1.qscale_weight` [4096,96],
`layers.N.shared_experts.w2.qscale_weight` [3072,128].

MTP (8):
`mtp_layers.0.attention.wq.qscale_weight` [4096,96],
`mtp_layers.0.attention.wk.qscale_weight` [256,96],
`mtp_layers.0.attention.wv.qscale_weight` [256,96],
`mtp_layers.0.attention.wo.qscale_weight` [3072,128],
`mtp_layers.0.attention.indexer.wq_b.qscale_weight` [512,96],
`mtp_layers.0.shared_experts.w1.qscale_weight` [4096,96],
`mtp_layers.0.shared_experts.w2.qscale_weight` [3072,128],
`mtp_linear.qscale_weight` [3072,192].
