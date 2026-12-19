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
