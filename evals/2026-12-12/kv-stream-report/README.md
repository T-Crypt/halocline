# KV streaming report

From the repository root, with the Release build in `build/`:

```sh
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python -B evals/2026-12-12/kv-stream-report/kv_report.py
```

The CPU fixture substitutes 1024 misses in 2048 lookups for the device counters. It runs the report block from
`qfn_finish.cpp` with the native block-size function. The upstream multiplier of 4224 bytes reports 4.1 MiB for every
case. The output below is for two-head FP16, INT8 and Q4, then one-head FP16.
The fixture checks the report line. Throughput is untested.

```text
halo serve: KV streaming: 50.00% of 2048 block reads hit VRAM, 8.0 MiB read from RAM (primary session since reset)
halo serve: KV streaming: 50.00% of 2048 block reads hit VRAM, 4.1 MiB read from RAM (primary session since reset)
halo serve: KV streaming: 50.00% of 2048 block reads hit VRAM, 2.2 MiB read from RAM (primary session since reset)
halo serve: KV streaming: 50.00% of 2048 block reads hit VRAM, 4.0 MiB read from RAM (primary session since reset)
```
