# Qwen: bounded reads with uneven arrivals

On dense Qwen, the 1,024-row policy shortened the longest pause for the running stream.
The worst wait for a new first token increased from 2.708 to 2.966 seconds on unequal prompts.
The same policy increased group time on Flash-Next.
These are experimental contributor runs on one RTX 4090 at 450 W. No scheduler or flag changed.

## Matched unequal prompts

[Results](results.csv), `unequal`: 16 dense groups and 14 Flash-Next groups per policy.
Group time and first-token delay include simultaneous and staggered arrivals.
The gap and running rate cover only staggered arrivals.

| Model and policy | Mean group (s) | Median first token (s) | Worst first token (s) | Longest gap (s) | Running stream (tokens/s) |
|---|---:|---:|---:|---:|---:|
| Dense, drain first | 8.739 | 2.047 | 2.708 | 2.532 | 2.10 |
| Dense, 1,024 rows / one window (PR) | 8.658 | 1.677 | 2.966 | 0.330 | 10.60 |
| Dense, 3,072 rows / one window | 8.630 | 1.709 | 2.746 | 0.863 | 4.80 |
| Flash-Next, drain first | 14.021 | 2.108 | 3.014 | 2.835 | 0.49 |
| Flash-Next, 1,024 rows / one window (PR) | 16.672 | 2.833 | 5.992 | 0.737 | 4.59 |
| Flash-Next, 4,096 rows / one window | 14.579 | 1.996 | 3.117 | 1.209 | 2.14 |
| Flash-Next, 4,096 rows / 12.5% | 14.708 | 2.108 | 3.224 | 1.203 | 4.53 |
| Flash-Next, 4,096 rows / 100% | 14.768 | 2.240 | 5.081 | 1.208 | 17.40 |

The Flash-Next 12.5% trial reduced group time by 11.8% versus the PR but increased the worst gap by 0.47 s.
It took 4.9% longer than drain. Equal time gave existing requests more throughput but delayed some new replies.
Small mean differences across two repetitions do not establish a general speed advantage.

### Length limits

The case number is the aggregate prefill row count for the three additional prompts.
Each leaves its last token for decode. The largest individual prompt was **3,841 tokens** with a 4,096-token context.
`u9216-late` submitted 2,305, 3,073 and 3,841 tokens after an existing stream reached 96 tokens.
It did not submit a single 9,216-token prompt.

| [Case](results.csv): `u9216-late` | Mean group (s) | Worst running gap (s) | Worst new first token (s) |
|---|---:|---:|---:|
| Dense, drain first | 9.301 | 2.532 | 2.547 |
| Dense, 1,024 rows / one window | 9.505 | 0.330 | 2.912 |
| Flash-Next, drain first | 15.320 | 2.835 | 2.835 |
| Flash-Next, 4,096 rows / 12.5% | 15.647 | 1.186 | 3.194 |

Both bounded schedules shortened the longest pause in the running stream.
Both increased group time and the worst delay for a new first token in this case.
These data cannot establish behavior at 32K or more per prompt.

## Method and limits

[Launches](starts.jsonl) record 54 fresh processes. Each suite ran in forward and reverse policy order.
Each process ran several cases in order with fixed draft costs and no prompt cache.
`rN` caps the total prompt rows per pass while a slot can decode. Otherwise the full budget applies.
`w1` means one decode window. `t125` and `t1000` target 12.5% and 100% of the preceding read duration.
Only an existing decoder can defer further reads beyond one window. Whole windows can exceed the target.

`e` and `u` denote equal and unequal new prompt lengths. A 540-token prompt produces 512 output tokens.
The three additional requests each produce 128. They start together or join after at least 96 output tokens.
Synthetic agent tasks start together or in waves at 24, 56 and 88 tokens.
These are CI, receipt and editing tasks, not live traffic.

Group time runs from the first native submission to the last completion receipt.
It excludes model loading, tokenization and HTTP queuing. First-token delays start at each new submission.
For simultaneous submissions, all requests count as new.
Overlap starts with the first late submission and ends at the last new first token or the original completion.
The gap is the longest interval between original output bursts that intersects this overlap.
The rate pools original tokens over the overlap intervals. Blank fields mean no original stream.

Per-case rows retain both runs. Suite rows omit the entire matched set for each entry in [exclusions.csv](exclusions.csv).
Three simultaneous submissions split across native passes. Two dense runs crossed the output triggers at different token counts.
One Flash-Next agent launch reported `pcie_frac` 0.19 instead of 0.55, affecting four cases.
The agent comparisons are too small to distinguish minor differences.

All 1,368 replies stopped naturally. Each case matched across policies and repeats, including the mistakes.
All 1,080 copy replies matched the key. Dense matched 128 of 128 agent answers and Flash-Next matched 80 of 160.
Flash-Next omitted a receipt or returned unwanted log fields or Markdown fences. This is not a general quality gate.

## Reproduction

Run `bash steps.sh` here to check the saved results without a GPU.
[Run settings](run-record.txt) identify the measured builds, packs and profile.
[Native records](runs.jsonl.xz) contain tokens, timing and finish reasons. [Trace](trace.xz) and [logs](engine.log.xz) use job IDs.
[Dense inputs](dense.json.xz) and [Flash-Next inputs](sparse.json.xz) contain synthetic token IDs and answer keys.
Use the [previous build script](../../2026-12-29/qwen-ratios/build.py) for the corresponding trial binaries.
For a new run, use an idle card and the matching pack. Supply the expert profile for Flash-Next.
Run each job from [starts.jsonl](starts.jsonl) with a new output directory. Dense ignores the profile argument.

```sh
taskset -c 2-7,10-15 python3 -B replay.py sparse-unequal-r4096t125-1 "$BINARY" "$PACK" "$PROFILE" "$OUT"
```
