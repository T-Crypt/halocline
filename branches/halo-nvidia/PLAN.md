# halo-nvidia: NemotronH-MoE (Nemotron-Cascade-3 30B-A3B) in Halocline

Plan and implementation notes, 2026-12-18. Worktree `/home/tcrypt/wt-halo-nvidia`, branch `halo-nvidia`, cut from
`origin/main` at `9518ab6`. Nothing is pushed. `main` never writes in this folder.

Status: first-light engine, tokenizer, dialect and lossless GGUF pack converter are implemented and compile on omarchy
with CUDA 13.5 (sm_89); CPU and Python tests pass. GPU validation is the next step: aphotic was offline during this
session, so no real pack was loaded, no kernel parity run on a card, and no speed was measured. No model weights were
downloaded (omarchy had 23 GiB free; the Cascade-3 BF16 checkpoint is 63.17 GB).

Space rule (operator, 2026-12-18): keep enough space on the model box that NemoChonk 95B (the ~59 GiB raw checkpoint,
or a re-download of it) can fit. Do not let Cascade-3 downloads or packs consume the last ~64 GiB of `/mnt/models` or
the pack filesystem.

## 1. Sources

- Model card and config: <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B>, revision `69f8b672dd`
  (model uploaded 2026-12-19 00:12 UTC). Files read directly: `config.json`, `modeling_nemotron_h.py`,
  `configuration_nemotron_h.py`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
  `generation_config.json`, `model.safetensors.index.json`, first shard header.
- Reference math: the checkpoint's own `modeling_nemotron_h.py` (NemotronHMamba2Mixer, NemotronHRMSNorm,
  NemotronHBlock, NemotronHMLP, NemotronHMOE, NemotronHTopkRouter, NemotronHAttention) and llama.cpp's
  `src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp`, `src/llama-arch.cpp` and `conversion/nemotron.py` at
  llama.cpp b11115 / master.
- GGUF layout checked against the public `bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF` headers:
  `nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf` and `...-Q4_K_M.gguf`. Cascade-2 is post-trained from the same
  Nemotron-3-Nano-30B-A3B base and its GGUF metadata, tensor names, shapes and layer pattern match Cascade-3 exactly.
  Cascade-2 is therefore the ready-made smoke-test pack until a Cascade-3 GGUF lands.
- Tokenizer pre-tokenizer: the `Split` regex in Cascade-3's `tokenizer.json`, also carried in llama.cpp
  `LLAMA_VOCAB_PRE_TYPE_TEKKEN` (`src/llama-vocab.cpp`, commented as the original `tokenizer.json` regex). The
  Cascade-2 GGUF names it `tokenizer.ggml.pre = tekken`.

## 2. Model facts (Cascade-3 30B-A3B)

| Property | Value |
|---|---|
| Architecture id | `nemotron_h_moe` (`NemotronHForCausalLM`, model type `nemotron_h`) |
| Parameters | 31,577,937,344 total, ~3B active per token (`config.json` / checkpoint index) |
| Layers | 52: 23 Mamba2, 6 attention, 23 MoE (`hybrid_override_pattern` `MEMEM*EMEMEM*...`; attention at 5, 12, 19, 26, 33, 42) |
| Hidden size | 2,688; vocabulary 131,072 (untied head; embeddings + head = 704.6M parameters) |
| MoE | 128 routed experts, top-6 plus 1 shared; expert FF 1,856, shared FF 3,712; ReLU² activation; router `sigmoid(logits) + e_score_correction_bias` picks the top 6, weights are the un-biased sigmoids normalised (+1e-20) times 2.5 |
| Attention | 32 query heads / 2 KV heads, head dim 128, **NoPE** (the HF model and llama.cpp apply no rotary embedding), causal, scale 128^-0.5, no Q/K norm, no bias |
| Mamba2 | expand 2 -> inner 4,096 (`64` heads x `64`), state 128, 8 groups, conv kernel 4, `dt = softplus(dt + dt_bias)` (`time_step_limit` is the default `(0, inf)`; no upper clamp), `A = -exp(A_log)` stored as `ssm_a`, D skip, gate-then-group-RMSNorm (`norm_before_gate=False`, group size 512) then `ssm_out` |
| Norms | plain RMSNorm `weight * x / sqrt(mean(x^2) + 1e-5)` (no `1 + w` offset) |
| Context | 1,048,576 native (config); served default on this branch 262,144 |
| Checkpoint | 63,174,498,737 bytes, 13 BF16/F32 safetensors shards, 6,243 tensors; OpenMDW-1.1 licence |
| Drafting / vision | No MTP layer in the checkpoint or config; text only |

Per-layer weight shapes (GGUF order, ne[0] first): Mamba `ssm_in.weight [2688, 10304]`,
`ssm_out.weight [4096, 2688]`, `ssm_conv1d.weight [4, 6144]`, `ssm_conv1d.bias [6144]`, `ssm_dt.bias [64]`,
`ssm_a [1, 64]`, `ssm_d [1, 64]`, `ssm_norm.weight [512, 8]`; attention `attn_q.weight [2688, 4096]`,
`attn_k.weight [2688, 256]`, `attn_v.weight [2688, 256]`, `attn_output.weight [4096, 2688]`; MoE
`ffn_gate_inp.weight [2688, 128]` F32, `exp_probs_b.bias [128]` F32, `ffn_up_exps.weight [2688, 1856, 128]`,
`ffn_down_exps.weight [1856, 2688, 128]`, `ffn_up_shexp.weight [2688, 3712]`,
`ffn_down_shexp.weight [3712, 2688]`. Every layer has `attn_norm.weight [2688]`. The GGUF output is
`output.weight [2688, 131072]`, `output_norm.weight [2688]`, `token_embd.weight [2688, 131072]`.

Memory: the public Cascade-2 IQ4_XS GGUF is 16.9 GiB class and uses IQ4_NL (block 32) for the 2,688-wide matrices,
Q8_0 for attention K/V, down/shared projections and head, IQ4_XS for 4,096-wide matrices and Q5_K where a row is a
multiple of 256. Q4_K_M is 24.7 GB and does NOT fit this all-VRAM branch on a 24 GB card; use an IQ4_XS-class pack.
The engine keeps every weight in VRAM (plus a 672 MiB BF16 embedding table, KV fp16 caches at 6,144 B/token, ~50 MB
of Mamba state per session, and ~160 MB of prompt scratch), so a 17-18 GiB pack leaves room at 262,144 tokens.

## 3. What Halocline needed

Halocline on `main` has two Qwen4-only stacks: `qwen35` dense (GDN + gated attention + dense SwiGLU) and `qwen4exp`
sparse (GDN + Qwen Sparse Attention + MoE with expert tiers). Neither has Mamba2 (conv + selective scan + gated group
RMSNorm), NoPE GQA with head width 128, or ReLU² top-6 MoE with a shared expert. The model therefore gets its own
adapter/runtime on the branch, reusing the engine's shared pieces:

- shared: `prefill::mmq` (`Product` grouped experts and prompt projections), `native_mmvq` (1..5-row decode GEMV),
  `rms_norm_rows`, `add_inplace`, `sampler`, `row_logprobs`, `dequant_bf16`, `ModelFile`/GGUF reader;
- new: Mamba2 and attention and MoE element-wise kernels, weight loader, session, CUDA graph decode, tokenizer pre,
  serve dialect, GGUF pack converter.

## 4. What the branch adds

| Path | What |
|---|---|
| `src/models/nemotron_h/adapter.cpp`, `model.hpp`, `model.cpp` | registers `nemotron_h_moe`; validates the pack's metadata against the Cascade 52-layer shape (23 Mamba / 6 attention / 23 MoE, hidden 2688, experts 128 top-6 / 1856 + shared 3712, Mamba 64x64 / state 128 / 8 groups / conv 4, eps 1e-5, scale 2.5, vocab 131072); loads every weight to VRAM (GGUF bytes as stored through MMQ/native mmvq; small vectors widened to F32; token embedding dequantized once to BF16); runs prefill chunks up to 512 rows, 1..8-row decode windows, 1-row CUDA graph decode once warmed, logits/logprobs/resample, running-state checkpoints (conv + SSM state); refuses `--vision`, non-fp16 `--kv`, and `--spec > 1` (no drafter) |
| `include/halo/models/nemotron_h/kernels.hpp`, `src/models/nemotron_h/kernels/{mamba,attn,ops}.cu` | Mamba2 conv+SiLU, selective scan (warp per head/dim, state in registers across a chunk), gated group RMSNorm; fp16 KV store + causal NoPE GQA warp-per-query attention (optional device position for graph capture); router matvec, top-6 sigmoid routing with bias selection, expert plan, ReLU² in place, weighted combine, BF16 embedding gather, row copy |
| `src/program/tokenizer/pretok_tekken.cpp`, `unicode_case.inc`, `unicode_flags.*` | the `tekken` pre-tokenizer (exact `tokenizer.json` Split regex; Unicode Lu/Lt/Ll flags added from Python 3.14 unicodedata Unicode 16.0.0) |
| `include/halo/program/nemotron_forms.hpp`, `serve/models/nemotron.py`, `serve/models/__init__.py` | ChatML token names (`<|im_end|>`, `</s>`, turn `<|im_start|>`, reply role `assistant`), Qwen-shaped `<tool_call><function=...>` tool form, `nemotron` dialect (same marked `think`/tool controls as Qwen, `truncate_history_thinking` mapping from `preserve_reasoning`, no reasoning-effort tail) |
| `tools/convert/gguf_nemotron_h.py`, `tools/convert/convert.py` | lossless pack from one llama.cpp `nemotron_h_moe` GGUF: every tensor copied as stored, metadata, tokenizer sections, SHA-256 per tensor and `verify`; requires `tokenizer.chat_template` in the GGUF |
| `tools/tokenizer.py` | `TEKKEN_PATTERN` and `PRE_PATTERNS["tekken"]`; architecture `nemotron_h_moe` forces `pre = tekken` |
| `branches/halo-nvidia/chat_template.jinja` | the HF chat template (used by the dialect test and reference when converting a GGUF that lacks one) |
| tests | `tests/models/nemotron_h/kernels_test.cpp` (GPU parity against CPU references), `tests/program/pretok_tekken_test.cpp`, `tools/convert/test_gguf_nemotron_h.py`, `serve/tests/test_nemotron_dialect.py`, tokenizer parity pre selection, model layering entry |
| `CMakeLists.txt`, `cmake/models.cmake`, `tools/check_model_layering.py` | `HALO_MODELS` entry `nemotron_h`, `model_nemotron_h` target with its 3 `.cu` files |

Isolation from `main`'s models is unchanged: the adapter is selected by `general.architecture`, shared code names no
model, and `HALO_MODELS=qwen4exp;qwen35` still builds without this model.

## 5. Long-context, state and limits of first light

- Attention KV is fp16 only: 6 layers x 2 KV heads x 128 dims x 2 bytes x 2 (K,V) = 6,144 B/token; 1.61 GB at 262,144;
  6.44 GB at 1,048,576 (not fitting beside the weights on 24 GB).
- Mamba state per session: 23 x 64 x 64 x 128 floats = 48.2 MB + 23 x 3 x 6,144 floats conv state = 1.7 MB. Included
  in `running_bytes`/`running_state`; `parks_cells` is false, so conversation parking falls back to re-reading.
- No prompt attention tensor-core path yet: each query head is a warp looping the cache keys (fine at short prompts,
  slower at long depth). This is the first prefill speed item.
- MoE decode always goes through the grouped MMQ `Product` over 128 experts for T=1 (one matrix per selected expert).
  It is correct and captures into the graph; a native/custom decode path is the first decode speed item after the
  graph is measured.
- CUDA graph capture may fail if a captured MMQ helper allocates; the session then logs the reason and decodes
  uncaptured (same pattern as Inkling 2).
- `--kv int8/k8v4/q4_0`, `--parallel > 1` slot batching identity, prompt attention tensor cores, and prefix-cache
  cell parking are not implemented.

## 6. Llama-swap fallback (only if the engine path fails or while waiting)

No Cascade-3 GGUF existed on HF at 2026-12-18 18:20 MST (only the BF16 safetensors). Do not add a llama-swap entry
whose file does not exist: `lsw.py validate` checks the path and `apply` promotes the repo file only when idle. When an
Unsloth/other `Nemotron-Labs-Cascade-3-30B-A3B-UD-IQ4_XS.gguf` lands on the model box, the reference fallback entry
is (measured later with `lsw.py bench` and `lsw.py smoke`):

```yaml
  "Nemotron-Cascade-3":
    aliases: ["cascade-3", "nemotron-cascade-3"]
    cmd: >
      ${server}
      -m ${ollama}/unsloth/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/Nemotron-Labs-Cascade-3-30B-A3B-UD-IQ4_XS.gguf
      -ngl 99 --jinja -fa on -ctk f8_e4m3 -ctv f8_e4m3 --parallel 1 --host 127.0.0.1 --port ${PORT}
      --ctx-size 262144 -ub 1024 --temp 1.0 --top-p 0.95 --top-k -1
    capabilities: {in: [text], out: [text], tools: true, context: 262144}
```

Put the GGUF on the model disk with at least 64 GB still free so NemoChonk 95B can be re-downloaded; edit only
`reference/llama-swap/config.yaml`, then `lsw.py validate`. The pinned llama.cpp b11115 already has `nemotron_h_moe`
support (verified against the Cascade-2 GGUF headers), so no update-runtimes step is needed first.

## 7. Build, convert, run

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DBUILD_TESTING=ON -DHALO_MODELS=nemotron_h
ninja -C build halocline

# lossless pack from a llama.cpp nemotron_h_moe GGUF (Cascade-2 IQ4_XS is the ready test shape until Cascade-3 GGUF exists)
python3 tools/convert/convert.py --gguf nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf --out Nemotron-Cascade-2-IQ4_XS.halo
python3 tools/convert/gguf_nemotron_h.py verify Nemotron-Cascade-2-IQ4_XS.halo nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf

build/bin/halocline serve Nemotron-Cascade-2-IQ4_XS.halo --host 127.0.0.1 --port 8095 --max-context 262144 --kv fp16
```

On omarchy the local CUDA 13.5 toolkit was at `/var/tmp/halo-cuda/p135/nvidia/cu13/bin/nvcc`; configure passed with
`-DCMAKE_CUDA_COMPILER` set to it and `-DPython3_EXECUTABLE=/home/tcrypt/.venvs/halo/bin/python`.

## 8. Checks run here (omarchy, 2026-12-18)

- `ninja -j 6 halocline` with `HALO_MODELS=nemotron_h` (Release, sm_89, CUDA 13.5): 158 targets, clean link;
  `model_nemotron_h` links `adapter.cpp`, `model.cpp`, `kernels/{ops,mamba,attn}.cu`.
- `./build/pretok_tekken_test`: PASS (fixed `tokenizer.json` Split cases incl. Unicode case/marks/emoji; the same
  rule matched Python `regex` over 1,027 fixed+random cases during development).
- `./build/tokenizer_test`: synthetic checks passed (qwen35 tokenizer unaffected; parity selector now maps `tekken`).
- `python -m unittest discover -s tools/convert -p 'test_gguf_nemotron_h.py'`: 4 tests OK (lossless copy, per-tensor
  SHA-256 verify, changed-byte detection, missing tensor name, missing chat template refusal).
- `ninja -j 6 halocline` links clean after the CUDA graph/device-position and default-context edits; `nemotron_h_kernels_test` compiles and links
  (it is a GPU test and was not run here).
- `python -m unittest serve.tests.test_nemotron_dialect serve.tests.test_qwen_token_dialect serve.tests.test_thinking_budget_dialects`:
  3 + 8 + 7 tests OK (dialect registration, template render, history switch, thinking budgets).
- Real Cascade-3 `tokenizer.json` sanity (Python `tools/tokenizer.py` with the 131,072-token vocab): round-trip on
  ASCII, code, apostrophes, CJK and ChatML specials; 0 missing tokens.
- Not run: GPU kernel parity, real pack load, greedy identity vs llama.cpp, KLD gate, `lsw.py smoke`, speed ABBA.
  Every kernel and the session path still need the first run on aphotic's 4090.

## 9. Next steps (ordered)

1. Boot aphotic, free space fault check (`df -h /mnt/models` >= ~64 GB after Cascade-3 GGUF/pack + keep NemoChonk room).
2. Convert `bartowski/...Cascade-2-IQ4_XS.gguf` (or a Cascade-3 GGUF when one appears) with `gguf_nemotron_h.py`,
   `halocline serve`, compare greedy tokens against `llama-server` on the same GGUF (the HF/llama.cpp math is the
   oracle; expect identical greedy output or document the first divergence).
3. Run `nemotron_h_kernels_test` with `ctest -L gpu` (it builds here) and fix any arithmetic/ordering mismatch before
   speed claims.
4. Quality: make a BF16 KLD base from a BF16 GGUF with `llama-perplexity --kl-divergence-base` (Cascade-2/3 base model
   alignment), score the pack with `halocline-bench --quality 100 --kld-base ...`.
5. Performance: measure decode/prefill ABBA against llama-server b11115 on Cascade-2 IQ4_XS at 8K and 64K; then
   attack the measured hot spots: grouped-MMQ T=1 expert path, prompt attention tiling/tensor cores, int8 KV, graph
   capture confirmation, and (if VRAM allows) expert/trunk prefetch. Target: decode faster than llama-server at the
   same pack and context.
6. Document the measured runs under `branches/halo-nvidia/evals/2026-12-18/` (do not delete bases or run logs) and
   append dated entries to the branch README; push only with the maintainer's approval.

## 10. 2026-12-19: aphotic validation, fixes and measured speed

Run record: `evals/2026-12-19/cascade2-iq4xs-first-light/` (raw JSON, logs, converter output, kernel test; RTX 4090,
350 W limit, driver 615.78.08, llama.cpp 0.9.0-dev build 266). Pack: Cascade-2 IQ4_XS 16.935 GiB, lossless verify
(401 tensors, 5 tokenizer files, 0 mismatches). Release on aphotic:
`/home/tcrypt/halocline/releases/halo-nvidia-de0bc00/`; the test server is stopped after the run.

Done in this pass:

- GPU kernel parity (`nemotron_h_kernels_test`) on the 4090: all checks pass (mamba conv/scan/norm, kv_store, NoPE
  attention, route/plan, ReLU^2, combine, f32 matvec, embed gather); added split-attention (71 cells, 8.94e-8),
  grouped expert GEMV IQ4_NL/Q8_0 (bitwise against `native_mmvq`) and fused route+plan (bitwise against
  `moe_route`+`moe_plan`) checks.
- Fixed new-session state: `prefill_chunk`/`decode_window` zero the Mamba conv/SSM state at `pos == 0`; sequential
  independent prompts now return identical first-token logprobs.
- Fixed tool-call grammar: `tool_call_gbnf` accepts trailing `[ \t\n]*` after the last call before EOS (a Nemotron
  reply ends `</tool_call>\n`); tool requests now finish `tool_calls` in 57 tokens with one call instead of looping.
- Decode speed: grouped expert GEMV for `T <= 5` (one launch per matrix, expert ids read on device), fused
  router+plan kernel, 64-split grouped-head decode attention, shared `q8_1` activations across q/k/v and the MoE
  shared expert, streaming Q8_0 head. Decode measured 273-276 t/s vs llama-server 246-249 t/s on 53/312/982/300-token
  prompts; prompt read 1.2-2.9x faster except a 982-token prompt (6381 vs 7837 t/s, llama reused 22 cached tokens).
- Honest limits: greedy is not bit-identical to llama.cpp on the short QA prompt (`16.7%` vs `16.67%`, 118 vs 106
  tokens) and top-1 first-token logprobs differ by ~0.02 nats; no BF16 KLD base yet; prompt attention is still the
  simple row kernel (slow beyond ~1k compared with tiled attention); SASS gates and ABBA run pending.

Next steps after this pass: a Cascade-3 GGUF (or direct HF->GGUF build) when published, then KLD against BF16,
prompt-attention tiling, int8 KV, tool-call/thinking tests, SASS record, ABBA timing at 8K/64K, and a decision on
adding the branch entry to the console fleet (currently loopback test release only).
