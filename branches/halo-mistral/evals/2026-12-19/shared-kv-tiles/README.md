# Shared-KV tile decoding ABBA (2026-12-19, host RTX 4090 450 W)

REF base `20d1888` (`buildbase`, sha 299f7565) vs NEW head `ada006e` (`build145`, sha 4c513e63); Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows -- --spec 0 --expert-cache 500`; both arms 130 slots/layer (3640 slots); order A B B A.

| Run | Arm | decode tok/s | decode_ms | ms/window | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| 1A | REF | 46.6982 | 25696.9 | 21.4141 | 107.545 |
| 2B | NEW | 53.9605 | 22238.5 | 18.5321 | 138.619 |
| 3B | NEW | 53.9350 | 22249.0 | 18.5408 | 141.582 |
| 4A | REF | 52.2309 | 22974.9 | 19.1458 | 132.992 |

Decode means REF 49.46 (spread 5.53; 1A cold-cache outlier on the mapped expert file) vs NEW 53.95 (spread 0.03); warm REF 52.23 -> NEW +3.3%. Prefill means 120.27 vs 140.10 (+16.5%; warm REF 132.99 -> +5.3%). Row ranges are disjoint but the REF spread exceeds the delta because of the cold row. Two rows per arm, capped 1200-token generation, one fixture; screening only.

## Results recorded in PR #145 comments

- GPU parity (`4772193`): `mistral5_shared_kv_test` PASSED 218 checks, 0 failures; every sweep case reports tile vs frozen bitwise identical (0/4096 differ); CPU transcription worst drift max abs 1.311e-06, max rel(floor 0.01) 2.696e-05; dynamic shared 84480 B.
- Microbench (`a294430`): k=1 tile 13.93 us/call (2.94 GB/s) vs ref 16.59 us (2.96 GB/s); k=256 tile 54.85 us/call (38.83 GB/s) vs ref 144.57 us (29.24 GB/s); k=2048 tile 368.25 us/call (45.65 GB/s) vs ref 1091.46 us (30.77 GB/s).
- Greedy identity (`4772193`): `--spec 0 --expert-cache 500` GREEDY IDENTICAL 900/900 (130 slots/layer); `--spec 4 --expert-cache 500` GREEDY IDENTICAL 900/900 (124 slots/layer).

Full comment text is in PR #145 comments; this file records the ABBA rows and summarizes the parity, microbench and greedy rows.

## Corrections to the 2026-12-19 timing record

These are derived values for the original RTX 4090 screen at 450 W, not a rerun.
`1A.json`, `2B.json`, `3B.json` and `4A.json` each report 1,200 generated tokens, zero accepted drafts and one token per pass.
`--no-windows` omitted individual window records. With `--spec 0`, infer one pass per window from `tokens - accepted`.
Use `decode_ms / passes` for mean ms/window and `tok_s / tokens_per_pass` for passes/s.
The benchmark rounds the fields separately (`src/program/bench_main.cpp:566,1489-1505`).

| File | Arm | Derived ms/window | Derived passes/s |
|---|---|---:|---:|
| 1A.json | REF | 21.4141 | 46.6982 |
| 2B.json | NEW | 18.5321 | 53.9605 |
| 3B.json | NEW | 18.5408 | 53.9350 |
| 4A.json | REF | 19.1458 | 52.2309 |

The first control was slower. The JSON does not establish a cold expert file as the cause.
The reported +3.3% decode and +5.3% prefill compare the mean of 2B and 3B with 4A.
Both comparisons exclude 1A.
The +16.5% prefill comparison uses both control rows. Keep 1A in the record. This screen does not measure MTP throughput.

All four files name `4275fc5001`. That field identifies the benchmark build (`src/program/bench_main.cpp:1429`), not the engine executable.
The arm assignments and slots per layer come from the original report. The files show `--expert-cache 500` but do not prove identical placement.

### Kernel byte accounting

The [kernel timing report](https://github.com/T-Crypt/halocline/pull/145#issuecomment-7873926336) gives mean call times at `a294430`. This directory has no raw CUDA event samples.
`tests/models/mistral5/shared_kv_test.cpp:173-187,239-245` divides source bytes by `mean_us × 1000` for decimal GB/s.
Each call counts 32,768 B of query and output plus `blocks × k × 256 × 2 × 2` B for K and V.
The [launch calculation](../../../SHARED-KV-TILES.md) gives 8 tile blocks versus 16 reference blocks. This halves K/V source bytes, not total benchmark bytes.

| k | Tile B/call | Reference B/call | Tile GB/s | Reference GB/s |
|---:|---:|---:|---:|---:|
| 1 | 40,960 | 49,152 | 2.94 | 2.96 |
| 256 | 2,129,920 | 4,227,072 | 38.83 | 29.24 |
| 2048 | 16,809,984 | 33,587,200 | 45.65 | 30.77 |

These rates describe the source payload, not measured DRAM bandwidth. The identity and timing summaries above cover earlier builds, not fresh gates on the current head.
