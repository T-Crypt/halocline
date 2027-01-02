# Concurrent Qwen prompt reads

A is upstream `7556bf5b`. B admits text prompts before prefill and shares the row budget across active slots.
See [run-record.txt](run-record.txt) for build and model identities. All timings use one RTX 4090 at 450 W.

## Four slots

[requests.txt](requests.txt) records time from the group write to the first token and to completion.
[engine.txt](engine.txt) shows which slots shared a pass. `protocol.txt.xz` contains the timestamped engine replies.
Each process ran one burst, one mixed group and one solo control, in that order, with prompt caching off.
Only the burst was first after loading. Each model ran in A1, B1, B2, A2 order with fresh processes.

| Model | Input tokens per slot | Earliest (s) A/B | Median (s) A/B | Max (s) A/B | Input/s A/B | Output/s A/B |
|---|---|---:|---:|---:|---:|---:|
| Dense | 961, 993, 1025, 1089 | 0.330 / 1.198 | 1.176 / 1.205 | 1.212 / 1.267 | 3407.0 / 3358.9 | 101.70 / 102.65 |
| Dense | 641, 2051, 2413, 2761 | 0.190 / 1.094 | 2.170 / 2.677 | 2.176 / 2.678 | 3620.0 / 2938.1 | 87.44 / 88.29 |
| Dense | 1025 solo | 0.287 / 0.287 | 0.287 / 0.287 | 0.287 / 0.287 | 3576.1 / 3569.4 | 111.62 / 111.56 |
| Sparse | 961, 993, 1025, 1089 | 0.976 / 1.397 | 2.782 / 1.397 | 2.905 / 1.409 | 1430.7 / 2912.2 | 57.18 / 74.42 |
| Sparse | 641, 2051, 2413, 2761 | 0.507 / 1.060 | 3.200 / 2.729 | 3.201 / 2.730 | 2457.7 / 2881.7 | 55.61 / 60.47 |
| Sparse | 1025 solo | 0.610 / 0.611 | 0.610 / 0.611 | 0.612 / 0.616 | 1680.4 / 1677.0 | 53.82 / 53.94 |

Earliest averages the first response in each group. Median and maximum use all first-token times per build.
Input/s divides total prompt tokens by the sum of times to each group's last first token. This includes intervening decode work.
Output/s divides all output tokens, including stop tokens, by the sum of group completion times.
The sample has eight responses per concurrent cell and two per solo cell.

The first reply took longer in every concurrent case. The sparse burst finished faster, but dense mixed prompts had worse median latency.
These are pipelined `BGEN` requests, not HTTP arrival times. A request that arrives after a pass starts must wait for the next pass.
The solo control used `GEN`, not the server's cold single-request admission policy.

The expert placement stayed fixed. The startup probe selected a different PCIe share for sparse A2 (0.19 versus 0.55).
This can change how decode handles cache misses. With 0.55 on both sides, sparse burst output was 56.70 versus 74.87 tokens/s in A1/B1.
See [hosts.jsonl](hosts.jsonl) for placement and sampled memory. Do not interpret the differences as kernel speedups.

## Single-request decode

[decode.jsonl](decode.jsonl) contains the `halocline-bench` results with local paths removed. Each cold arm ran `conv`, `struct` and `prose` once.
Divide total decode time by the logged window count for ms/window. Divide window and token counts by total seconds for the rates.
All sparse decode arms used a PCIe share of 0.55. Sparse prose windows took 2.1% longer despite similar overall rates.

| Model | Fixture | ms/window A/B | Passes/s A/B | Tokens/s A/B |
|---|---|---:|---:|---:|
| Dense | conv | 26.963 / 26.960 | 37.088 / 37.092 | 106.47 / 105.60 |
| Dense | struct | 27.654 / 27.629 | 36.161 / 36.193 | 144.36 / 144.49 |
| Dense | prose | 26.791 / 26.567 | 37.326 / 37.641 | 90.76 / 90.61 |
| Dense | all | 27.391 / 27.332 | 36.508 / 36.587 | 129.13 / 129.01 |
| Sparse | conv | 20.993 / 20.926 | 47.635 / 47.787 | 99.14 / 99.46 |
| Sparse | struct | 54.707 / 54.497 | 18.279 / 18.350 | 69.48 / 69.75 |
| Sparse | prose | 21.525 / 21.981 | 46.457 / 45.494 | 98.50 / 96.45 |
| Sparse | all | 43.503 / 43.445 | 22.987 / 23.018 | 74.29 / 74.39 |

`struct` stopped at 7230 tokens on both models. Sparse `conv` stopped at 820. Other fixtures reached the 1200-token limit.

## Correctness

- All 72 greedy replies copied their own sequence of 32 integers and stopped after 128 tokens. The limit was 192.
- `requests.py` checks the expected token IDs. `requests.txt` hashes the JSON list of returned IDs with SHA-256.
- The BF16 gate used single-request teacher forcing, not packed reads. It cannot establish bitwise identity for arbitrary packed prompts.
- Both builds produced identical rows for all 100 chunks per model. Each `*-rows.tsv.xz` stores one copy of both results.

| Pack | PPL A/B | Mean KLD A/B | p99 KLD A/B | Top-1 agreement with BF16 A/B |
|---|---:|---:|---:|---:|
| [Dense](dense-quality.txt) | 6.7336 | 0.00582 | 0.0601 | 96.67% |
| [Sparse](sparse-quality.txt) | 3.2317 | 0.08225 | 0.9292 | 90.38% |

[host.txt](host.txt) includes the native and HTTP regression failures on A and their results on B.
[gpu.txt](gpu.txt) lists the GPU selection, skips and sanitizer output. [device.txt](device.txt) compares the affected object and linked device code.

## Reproduction

Use the repository root and a Python environment with the server dependencies. Run each command on an idle card.
Set `bin` to the chosen build's `build/bin` directory. Use a fresh output directory per command.
Use `dense` or `sparse` for `model`. Run each timing series in `A1 B1 B2 A2` order.
For quality, run once per build and model. The script does not manage services.

```bash
E=evals/2026-12-27/qwen-prompt-batches
bash "$E/steps.sh" batch "$model" "$arm" "$bin" "$pack" "$out/batch-$model-$arm"
bash "$E/steps.sh" bench "$model" "$arm" "$bin" "$pack" "$out/bench-$model-$arm"
bash "$E/steps.sh" quality "$model" "$build" "$bin" "$pack" "$out/quality-$model-$build" "$base"
python3 tools/ppl_gate.py --diff "$out/quality-$model-A/rows.tsv" "$out/quality-$model-B/rows.tsv"
python3 "$E/summary.py"
```

`summary.py` recomputes the tables from the recorded runs. The quality command runs all chunks without the time limits of the original jobs.
