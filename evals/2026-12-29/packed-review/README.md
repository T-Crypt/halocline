# Qwen prompt batches at `9372cf0b`

[Builds, inputs and machine](run-record.txt) · [Launch records](starts.jsonl) · [Reproduction](steps.sh) · [Timing tables](timings.txt) · [GPU tests](gpu.txt)

A is `7556bf5b`. B is `9372cf0b`, not the earlier mixed scheduler. Each series used A1, B1, B2, A2 on one RTX 4090 at 450 W. No timing includes a model load. All Flash-Next timings used 6,998 GPU expert slots, no adaptive swaps and no SSD expert spill. The PCIe probe selected 0.19 for sparse bench A2 and 0.55 for the other timed sparse runs. This can affect cache misses even at fixed placement. The tables include every arm.

## Timings

Use `python3 evals/2026-12-29/packed-review/analyze.py` to regenerate [timings.txt](timings.txt). Each directory under [runs](runs/) contains the records for one fresh process. `.xz` files use XZ compression.

- **Batch:** [workload.py](../../2026-12-27/qwen-mixed/workload.py) runs burst, mixed, native solo and staggered in that order. Only burst runs first. `trace.xz` contains timestamped protocol records. `rows.json.xz` contains output IDs, progress and times. All 104 answers matched the fixture through the stop token.
- **Input/s:** sum the prompt lengths and divide by the sum of times to the last first token in each group. This includes intervening decode work. First-token times start at the group write, or at the join for new staggered requests. Total time runs from the original write through the final completion. Output/s includes stop IDs.
- **Staggered:** three prompts join one active stream. Only the new prompts count toward input/s. Count the original stream’s tokens from the join through the last new first token. Divide by that interval. The longest gap spans consecutive output events that overlap the interval. This is not a bound for other prompts.
- **Server admission:** [solo.py](solo.py) exercises the real `ProcessEngine.generate` path with four slots, an empty cache and no other requests. It uses the same 1,025 input IDs as native solo. It measures Python admission, not HTTP framing. Each `trace.jsonl.xz` records the command and native responses. Every request returned the expected 128 tokens and stopped naturally.
- **Decode:** `halocline-bench` runs `conv`, `struct` and `prose` once per process. Divide total decode ms by windows for ms/window. Divide windows by elapsed decode seconds for passes/s. Compare equal fixtures. The tables distinguish natural stops from length limits.

In the sparse burst, mean group time fell from 8,894 to 6,799 ms. In the dense staggered run, it rose from 8,545 to 8,588 ms. The longest gaps on B were 1,978 ms dense and 2,045 ms sparse. The server sent `SGEN` on A and `BGEN` on B. Two samples per build do not establish a solo speedup. Sparse decode took longer on B, including both `struct` runs. These results do not settle the decode-first rule.

## Quality

[packed.py](packed.py) uses the unmodified serving executable. It pairs consecutive 512-token chunks from each frozen BF16 base. Each pair submits two 256-token prompts before the first read. The log must show a single 510-row packed pass. Each slot reads 255 rows and feeds its last input ID into the first batch window. The resulting pick is discarded. It is not part of the 256 cached inputs.

`SGEN` resumes that slot at 256 with the next original input ID. The gate then teacher-forces the remaining 255 targets through ordinary decode. Dense scores one row per window and Flash-Next scores up to three. This tests the effect of packed prompt reads on subsequent decode, not concurrent teacher-forced decode. It does not bypass the drafter.

Each pack ran 50 packed pairs with no previous prefix reuse, no respelling and exact resume lengths. All 25,500 target IDs matched the base in order. Each run directory contains the protocol trace and engine log for its pairs. The comparison uses the [previous serial rows](../../2026-12-27/qwen-prompt-batches/) from A. Those rows are not measurements of packed reads. `tools/ppl_gate.py --diff` compares matching rows and resamples whole chunks.

| Pack | PPL | Mean KLD | p99 KLD | Top-1 vs BF16 | Top-1 changes vs serial |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Dense](dense-quality.txt) | 6.7336 | 0.00584 | 0.0593 | 96.68% | 313 |
| [Flash-Next](sparse-quality.txt) | 3.2244 | 0.08159 | 0.9291 | 90.37% | 903 |

All four paired 95% intervals for mean and p99 KLD differences include zero. The token choices are not identical. The comparison measures the whole prompt and handoff path, not just the packed matrix operations.
