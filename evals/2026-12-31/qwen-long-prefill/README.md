# Qwen long-context prefill trials

A short read protected dense decode without much change in group time.
Flash-Next took much longer to finish the group with that same schedule.
These native trials used one RTX 4090 at 450 W. They change no settings.

## 128K individual prompts

One 131,072-token prompt joined a stream after at least 96 output tokens.
[Results](results.csv) show medians of two runs per schedule. The gap is the longest pause in each run.
TTFT measures time to the new first token. Group time starts at the first submission or at the join, respectively.
The rate counts existing tokens over the target read, even when the existing stream finishes early.
`r1024w1` matches the PR binary. `drain` is an experimental control, not upstream `main`.
The timed variants target 12.5% of the preceding read duration in whole decode windows.

| Pack | Schedule | Worst gap (s) | Existing tokens/read s | New TTFT (s) | Group / after-join (s) |
|---|---|---:|---:|---:|---:|
| Dense | `drain` | 49.823 | 0 | 49.833 | 56.579 / 55.521 |
| Dense | `r1024w1`: 1,024 rows / one window | 0.487 | 7.905 | 52.812 | 55.759 / 54.607 |
| Dense | `r4096w1`: 4,096 rows / one window | 2.025 | 2.534 | 50.718 | 56.375 / 55.281 |
| Flash-Next | `drain` | 36.674 | 0 | 36.674 | 45.443 / 43.159 |
| Flash-Next | `r1024w1`: 1,024 rows / one window | 1.002 | 3.984 | 104.206 | 106.839 / 104.466 |
| Flash-Next | `r4096t125`: 4,096 rows / 12.5% | 1.654 | 7.726 | 53.738 | 56.284 / 53.999 |
| Flash-Next | `r8192t125`: 8,192 rows / 12.5% | 2.459 | 7.861 | 41.534 | 45.440 / 43.083 |

The existing stream finished during both 1,024-row trials on each pack and both 4,096-row timed trials on Flash-Next.
The 8,192-row trial nearly matched drain on group time but still paused decode for more than two seconds.
The [Flash-Next](starts.jsonl) 1,024-row runs came later. They were not interleaved with the three primary schedules.

## Appended and mixed cases

After a 128K prompt and its answer, the next turn required only 4,096 new rows.
The dense gap fell from 2.59 s with drain to 0.56 s with the PR policy.
Flash-Next went from 1.85 s with drain to 1.71 s with the 8,192-row trial.

With four streams running, a 4K prompt arrived alongside a 32K prompt.
On Flash-Next, the 4K request got its first token after 2.08 s with 8,192 rows versus 10.16 s with drain.
These six-slot trials have one run per schedule. The Flash-Next burst did not test the PR policy.

[Measurements](measurements.csv) flag a split 32K burst and an unmatched dense trial as excluded.
The dense 248K and six-slot comparisons used different KV settings from the primary tests and have one run each.
The [run record](run-record.txt) covers the failed trials, placement, metric definitions and reproduction.
Exact synthetic copy responses do not establish long-context quality or HTTP fairness.
