# `branches/halo-nvidia/`

NVIDIA NemotronH-MoE (Nemotron-Cascade-3 30B-A3B) on Halocline's own forward. **Research and unsupported.** First-light
engine, tokenizer, dialect and lossless GGUF pack converter are on the branch and compile on omarchy (sm_89, CUDA 13.5);
GPU validation and speed measurements are pending because the 4090 box was offline. `main` never writes in this folder.

## The model

Nemotron-Labs-Cascade-3-30B-A3B, NVIDIA, uploaded 2026-12-19 (revision `69f8b672dd`), 31.6B parameters, ~3B active per
token, OpenMDW-1.1. Source: <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B>.

| Property | Value |
|---|---|
| Architecture id | `nemotron_h_moe` (`NemotronHForCausalLM`) |
| Layers | 52: 23 Mamba2, 6 attention (indices 5, 12, 19, 26, 33, 42), 23 MoE |
| Hidden / vocab | 2,688 / 131,072 (untied head) |
| Experts | 128 routed, top-6 plus 1 shared; expert FF 1,856, shared 3,712; ReLU²; sigmoid router with selection bias, normalised, scale 2.5 |
| Attention | 32 query / 2 KV heads, head dim 128, NoPE, no bias |
| Mamba2 | inner 4,096 (64x64), state 128, 8 groups, conv 4, softplus dt, gated group RMSNorm |
| Context | 1,048,576 native; served default 262,144 |
| Drafting / vision | none / text only |

`PLAN.md` holds the full source list, tensor shapes, memory math, checks run and next steps. Cascade-2
(`bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF`, same base and exact GGUF metadata/tensor layout) is the ready
smoke-test pack until a Cascade-3 GGUF is published.

## What this branch adds

| Path | What |
|---|---|
| `src/models/nemotron_h/adapter.cpp`, `model.cpp`, `model.hpp` | registration/validation for the Cascade shape, VRAM weight loading on MMQ/native mmvq, forward, session, CUDA graph 1-row decode, checkpoints, sampling/logprobs |
| `include/halo/models/nemotron_h/kernels.hpp`, `src/models/nemotron_h/kernels/{mamba,attn,ops}.cu` | Mamba2 conv/scan/gated group norm, fp16 NoPE GQA, router/plan/ReLU²/combine, embedding gather |
| `src/program/tokenizer/pretok_tekken.cpp`, `unicode_case.inc`, `unicode_flags.*` | exact `tekken` pre-tokenizer (Unicode Lu/Lt/Ll added) |
| `include/halo/program/nemotron_forms.hpp`, `serve/models/nemotron.py`, `serve/models/__init__.py` | ChatML token names, Qwen-shaped tool form, `nemotron` dialect |
| `tools/convert/gguf_nemotron_h.py`, `tools/convert/convert.py`, `tools/tokenizer.py` | lossless `.halo` pack from a llama.cpp `nemotron_h_moe` GGUF with `verify`; tekken pre support |
| `branches/halo-nvidia/chat_template.jinja` | the model's HF chat template |
| tests | `nemotron_h_kernels_test` (GPU parity, builds), `pretok_tekken_test`, `test_gguf_nemotron_h.py`, `test_nemotron_dialect.py`, tokenizer parity pre |

## Build, convert, serve

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DBUILD_TESTING=ON -DHALO_MODELS=nemotron_h
ninja -C build halocline

# any llama.cpp nemotron_h_moe GGUF one file (Cascade-2 IQ4_XS is the ready 16.9 GiB-class test pack)
python3 tools/convert/convert.py --gguf nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf --out Nemotron-Cascade-2-IQ4_XS.halo
python3 tools/convert/gguf_nemotron_h.py verify Nemotron-Cascade-2-IQ4_XS.halo nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf

build/bin/halocline serve Nemotron-Cascade-2-IQ4_XS.halo --host 127.0.0.1 --port 8095 --max-context 262144 --kv fp16
```

- Use an IQ4_XS-class pack (Cascade-2 Q4_K_M is 24.7 GB and does not fit this all-VRAM branch on 24 GB).
- `--kv fp16` only for now; `--vision` and `--spec > 1` are refused (no drafter).
- Keep at least ~64 GB free on the model disk before downloading Cascade-3 or an extra pack, so NemoChonk 95B can be
  re-downloaded.

## Checks run (omarchy, 2026-12-18)

- `ninja -j 6 halocline` (`HALO_MODELS=nemotron_h`, Release, sm_89, CUDA 13.5): clean link; `nemotron_h_kernels_test`
  builds and links (not run: no card on omarchy).
- `pretok_tekken_test`: PASS; `tokenizer_test`: synthetic checks passed.
- Converter tests: 4 OK; Nemotron/Qwen dialect suites: 18 OK; real Cascade-3 tokenizer vocab round-trip sanity: OK.
- Not run: GPU parity, real pack load, greedy identity vs llama.cpp, KLD, speed ABBA, `lsw.py smoke`. The next session
  on aphotic runs those first; the llama-swap fallback entry is drafted in `PLAN.md` section 6 for the case that the
  engine path fails or a GGUF lands before validation.

## 2026-12-19: aphotic validation and speed

The branch is deployed on aphotic at `/home/tcrypt/halocline/releases/halo-nvidia-de0bc00/` and the Cascade-2 IQ4_XS
smoke pack is at `/mnt/models/halocline/packs/Nemotron-Cascade-2-30B-A3B-IQ4_XS.halo` (16.935 GiB, lossless verify
`c8ae3766...`). Eval: [`evals/2026-12-19/cascade2-iq4xs-first-light`](../../evals/2026-12-19/cascade2-iq4xs-first-light/)
(RTX 4090 24 GB, 350 W power limit, driver 615.78.08, llama.cpp 0.9.0-dev build 266; same GGUF, sequential runs, not
ABBA).

| Request (prompt tokens) | Halocline decode | llama-server decode | Halocline prompt | llama-server prompt |
|---|---:|---:|---:|---:|
| short (53) | 273.4 t/s | 247.6 t/s | 1554 t/s | 532 t/s |
| long (312) | 276.1 t/s | 249.1 t/s | 5235 t/s | 2923 t/s |
| ctx982 (982) | 273.5 t/s | 246.2 t/s | 6381 t/s | 7837 t/s (22 cached) |
| tool (300) | 276.2 t/s | 246.1 t/s | 5068 t/s | 4273 t/s |

Decode is 9-11% faster on all four requests; prompt reading is faster on short/medium prompts and slower at ctx982
(our prompt attention is still the simple row kernel). Tool calling now returns one `get_weather` call with the same
arguments in 57 tokens on both engines. The grammar now accepts a trailing newline after `</tool_call>` before EOS; the
earlier grammar state forced repeated calls. New-session state is zeroed at `pos == 0`, so independent prompts in one
server no longer inherit the previous prompt's Mamba conv/SSM state.

Engine changes for speed: grouped expert GEMV for small windows (one launch per matrix; bitwise equal to
`native_mmvq`), fused small-window router+plan (bitwise equal to `moe_route`+`moe_plan`), split-K/grouped-head fp16
decode attention (64 key splits, one K/V read per cell for all 16 query heads of a KV head), one `q8_1` quantization
reused across q/k/v and MoE shared-expert products, cache-streaming Q8_0 head GEMV. `kernels_test.txt` on the card:
all checks pass, including the split attention at 71 cells (8.94e-08) and grouped GEMV/route+plan bitwise checks.

Honest gaps: greedy output is not bit-identical to llama.cpp (short answer `16.7%` vs `16.67%`, 118 vs 106 tokens;
first-token top-1 logprobs agree within ~0.02 nats and tool-call output matches); KLD against a BF16 base, prompt
attention tiling for long prefill, int8 KV, SASS gates and an ABBA timing run remain. Cascade-3 still has no public
GGUF; use the same converter on it when one lands (keep >= ~64 GB free on the model disk for NemoChonk 95B).
