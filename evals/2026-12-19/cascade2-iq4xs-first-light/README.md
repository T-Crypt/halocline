# Cascade-2 IQ4_XS first light on aphotic (branch `halo-nvidia`, 2026-12-19)

First GPU run of the NemotronH-MoE path and tokenizer on the RTX 4090, against llama.cpp's `llama-server` on the same
GGUF. The model here is the public Cascade-2 smoke pack, because Cascade-3 has no public GGUF yet; its metadata and
tensor layout match Cascade-3 (same shape, 52 layers, 128 experts top-6, vocab 131072; context 262,144 vs 1,048,576).

## Setup

- Hardware: aphotic, NVIDIA GeForce RTX 4090 24 GB, power limit 350.00 W, driver 615.78.08, CUDA runtime `/opt/cuda`
  `libcudart.so.13`.
- Pack: `/mnt/models/halocline/packs/Nemotron-Cascade-2-30B-A3B-IQ4_XS.halo` (16.935 GiB, SHA-256
  `c8ae3766ea3e10d847912337906d5d99a4a720ea3546f0ef0e3e10375079c5aa`), converted losslessly from
  `bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF` `nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf`
  (SHA-256 `871a80bfd682289f2efa1b4fdee899576b5a768681f2b2ad74a15b59af6a510e`). `verify.txt`: 401 tensors, 5 tokenizer
  files, 0 mismatches -> LOSSLESS. `convert.log` is the converter output.
- Halocline build: `HALO_MODELS=nemotron_h`, Release, sm_89, CUDA 13.5, branch commit with the first-light changes;
  `halocline serve PACK --host 127.0.0.1 --port 8095 --max-context 262144 --kv fp16 --no-api-key`.
- llama.cpp: `/usr/local/bin/llama-server`, version 0.9.0-dev (build 266, commit `2cbe0ec`), same GGUF,
  `-ngl 99 -c 262144 --jinja --no-webui`, port 8096.
- One GPU job at a time: Halocline ran the four requests, exited, then llama-server ran the same four requests. This is
  a sequential same-machine run, not an alternating ABBA run.

## Requests and results

`req_short.json`: 1 user turn, 53 prompt tokens, `max_tokens=200`, `temperature=0`, `reasoning_budget_tokens=-1`.
`req_long.json`: 4x repeated passage, 312 prompt tokens, `max_tokens=128`, `reasoning_budget_tokens=-1`.
`req_ctx982.json`: 14x repeated passage, 982 prompt tokens, `max_tokens=32`, `reasoning_budget_tokens=0`.
`req_tool.json`: one `get_weather(city)` tool, 300 prompt tokens, `max_tokens=128`, `reasoning_budget_tokens=-1`.

| Request | Engine | prompt tokens (read) | prompt tok/s | generated | decode tok/s | finish |
|---|---|---:|---:|---:|---:|---|
| short | Halocline | 53 (53) | 1554.3 | 118 | 273.4 | stop |
| short | llama-server | 53 (53) | 532.2 | 106 | 247.6 | stop |
| long | Halocline | 312 (312) | 5234.9 | 128 | 276.1 | length |
| long | llama-server | 312 (312) | 2923.2 | 128 | 249.1 | length |
| ctx982 | Halocline | 982 (982) | 6380.8 | 32 | 273.5 | length |
| ctx982 | llama-server | 982 (960; 22 cached) | 7837.0 | 32 | 246.2 | length |
| tool | Halocline | 300 (300) | 5067.6 | 57 | 276.2 | tool_calls |
| tool | llama-server | 300 (300) | 4273.4 | 57 | 246.1 | tool_calls |

Decode is 9-11% faster in Halocline on all four requests. Prompt reading is 1.2-2.9x faster on short/long/tool, and
slower on ctx982 (llama-server read 22 cached tokens there, and its prompt attention is tiled while the branch still
uses the simple per-row prompt-attention kernel).

The JSON files are the raw responses (`final_halo_*.json`, `final_llama_*.json`); `halo_server.log` and
`llama_server.log` are the server/engine logs. `run.sh` records the commands that produced them.

## Correctness notes

- Prompt tokenization on the tool prompt (300 tokens) is identical between the pack tokenizer and llama-server's
  tokenizer; the rendered prompt text is byte-identical (SHA-256 prefix `4684c0079bf10845` on both).
- First-token top-1 logprobs on the tool prompt: Halocline `The -0.0963` vs llama.cpp `The -0.1125` (top-5 tokens in
  the same order); on the short prompt: Halocline `We -0.4001` vs llama.cpp `We -0.4139`.
- Tool call: both engines return one `get_weather` call with `{"city":"Paris"}` and finish `tool_calls` in 57 tokens.
  Before the grammar fix, the trailing newline after `</tool_call>` put the tool grammar in a state that refused EOS
  and forced repeated calls; `grammar: accept whitespace after a tool call before the end token` fixes it (tests in
  `tests/program/grammar_schema_test.cpp`).
- Greedy output is not bit-identical to llama.cpp on every prompt. On `short`, Halocline answers `16.7%` and stops at
  118 tokens, llama.cpp answers `16.67%` and stops at 106; the answers agree semantically. The prompt path uses MMQ
  with a different reduction order than llama.cpp. The KLD gate against a BF16 base has not been run yet.
- Fresh-session state: a second independent prompt in the same server originally inherited the previous prompt's
  Mamba conv/SSM state; `Session::prefill_chunk` now zeroes that state when `pos == 0`. Repeated short prompts after
  long and tool requests return the same first-token logprobs (`We -0.4001`).
- `kernels_test.txt`: all nemotron_h kernel checks passed on the card, including the new split-K/grouped-head decode
  attention at 71 cells (`max_abs 8.94e-08`), grouped expert GEMV IQ4_NL/Q8_0 (bitwise equal to `native_mmvq`), and
  the fused route+plan kernel (bitwise equal to `moe_route` + `moe_plan`).

## Files

- `req_*.json`: request bodies; `final_halo_*.json`, `final_llama_*.json`: raw responses.
- `logprob_halo_tool.json`, `logprob_llama_tool.json`: first-token logprobs on the tool prompt (same-day check).
- `convert.log`, `verify.txt`: pack build and lossless verification.
- `kernels_test.txt`: GPU kernel parity run.
- `halo_server.log`, `llama_server.log`: server logs; `run.sh`: commands.
