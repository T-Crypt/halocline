# `--kv-resident` identity on Qwen4-35B-A3B, 2026-12-09

Question: does KV streaming change the A3B's output? `docs/longctx-gates.md` and the family report
(`docs/internal/research/qwen4-family-2026-12/README.md`, verdict 3) state that `--kv-resident` gives byte-identical
output. No run had shown that on the A3B; it was that report's pilot F3.

Answer: **streaming is arithmetic-neutral once the expert placement is fixed.** With `--expert-cache 4600
--adapt-swaps 0` in every arm, the logprobs of all 12 probes are byte-identical at R = 20,480, 65,536 and 131,072. With
the default placement they are not, because the VRAM that streaming leaves changes which experts the GPU computes.

## Setup

- Engine: main at `3ee64fa0`, installed as `releases/gates-3ee64fa0` (bin sha256
  `fe0c07e9c92744c084317654845522cb1dde6b0cf4b1c9bc43a693adf6a896a6`), RTX 4090 at 350 W.
- Pack: `Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo`. Server flags: `--spec 8 --prefill auto --max-context 262144 --kv int8
  --ple-io ram --vision off --ram-reserve-mib 2048 --draft-vocab ...n32768.bin`, plus `--kv-resident R` in the streamed
  arms.
- Probe: `kv_probe.py` from `evals/2026-12-04/qwen4-a3b-kv`, a 249,752-token document (15 copies of the bench prefill
  body) and 12 questions, one greedy token each with the top 20 logprobs. The prompts come from `local_bench/bench_prompts.json`
  (sha256 prefix `c72e86f5666f52f5`), read through the `PROMPTS` variable because the public tree has no `local_bench/`.
- Arms, one restart each, in this order: full-a, r20480, r65536, r131072, full-b. `identity.py` compares token, logprob
  and the top-20 list (tokens and logprobs, in order) of every probe with full-a's.

## Results

Run 1, default placement (`steps.sh`, files in this directory):

| Arm | Expert cache (slots) | Hit rate | Probes byte-identical to full-a |
|---|---|---|---|
| full-a | 5,697 | 88.5% | reference |
| r20480 | 5,647 | 91.0% | 0/12 |
| r65536 | 5,504 | 90.5% | 0/12 |
| r131072 | 5,296 | 90.0% | 0/12 |
| full-b | 5,697 | 88.5% | 12/12 |

Every probe keeps the same top-1 token; the logprobs move in the 2nd to 3rd decimal (for example -0.117235 against
-0.159227). The two fully resident runs agree exactly, so the engine repeats itself; the streamed arms differ.

Run 2, placement pinned (`steps-pinned.sh`, files in `pinned/`), `--expert-cache 4600 --adapt-swaps 0` in every arm:

| Arm | Expert cache (slots) | Hit rate | Probes byte-identical to full-a |
|---|---|---|---|
| full-a | 4,600 | 45.0% | reference |
| r20480 | 4,600 | 45.0% | 12/12 |
| r65536 | 4,600 | 45.0% | 12/12 |
| r131072 | 4,600 | 45.0% | 12/12 |
| full-b | 4,600 | 45.0% | 12/12 |

4,600 slots is sized to fit the fully resident arm with its K/V grown to 3.3 GiB at this length (run 1's elastic KV line),
so it fits every arm. Each arm's engine log (`pinned/engine-*.log`) shows `expert cache 4600 slots` and `adaptive swaps
off`.

## Reading

- The cause of run 1's drift is placement. Under `--expert-cache auto` each arm gets a different slot count, and the
  adaptive tier swaps differently per run. An expert the GPU computes and one the CPU pool computes (AVX2 here) round
  differently, so the logits move although the attention input is the same set of cells.
- With the GPU computing the same experts, the streamed arms read the same cells and produce the same bits. That is
  what `kv_stream_resolve` claims (`include/halo/models/qwen4exp/kernels/kv_stream.hpp`).
- An identity check of streaming on a sparse model therefore needs one fixed `--expert-cache N` for every arm, sized to
  the arm with the least free VRAM. `tools/longctx` `resident` now refuses a sparse profile without it.
- Not shown here: the dense 27B's streaming path (`resident_cells`, `src/dense/model.cpp`), the rows of the depth-KLD
  scoring path (this probe reads the server's top-20), fp16 and q4_0 K/V, and 500K or longer contexts.

## Files

| File | What |
|---|---|
| `steps.sh`, `steps-pinned.sh` | the two runs |
| `kv_probe.py`, `identity.py` | the probe (with the `PROMPTS` override) and the comparison |
| `run.log`, `identity.txt`, `*.json`, `serve-*.log` | run 1 |
| `engine-unpinned.log` | run 1's engine log, its five starts (slot counts, streaming lines) |
| `pinned/` | run 2, with each arm's engine log |
