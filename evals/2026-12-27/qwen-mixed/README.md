# Decode time between Qwen prompt reads

A: `main` at `7556bf5b`. B: `7e229aca` before this change. C: this change.
One RTX 4090 at 450 W. These are cold native launches, not HTTP requests or reference-machine results.

The mixed group needed two reads with B and C. The first pass read 4,096 rows and finished one prompt.
No decoder waited through that pass. B still gave the first slot about half a second before reading the remaining 3,766 rows.
C ran one decode window instead. On dense Qwen, the last output before the second read moved from 530 to 22 ms after the first pass.

## Results

| Model and arrivals | Input tokens/s A / B / C | Median first token (s) A / B / C | Group output tokens/s A / B / C |
|---|---:|---:|---:|
| Dense, mixed | 3,618 / 2,942 / 3,629 | 2.173 / 2.673 / 2.167 | 86.97 / 84.70 / 86.76 |
| Flash-Next, mixed | 2,462 / 2,894 / 3,560 | 3.193 / 2.716 / 2.203 | 56.01 / 60.87 / 62.26 |
| Dense, staggered | 3,614 / 2,832 / 3,364 | 1.999 / 2.551 / 2.148 | 105.24 / 104.12 / 107.17 |
| Flash-Next, staggered | 2,713 / 2,806 / 3,247 | 2.663 / 2.581 / 2.224 | 59.59 / 62.56 / 62.38 |
| Dense, burst | 3,180 / 3,117 / 3,566 | 1.259 / 1.302 / 1.134 | 99.35 / 101.19 / 103.14 |
| Flash-Next, burst | 1,420 / 2,869 / 2,769 | 2.835 / 1.398 / 1.454 | 57.38 / 75.79 / 75.82 |
| Dense, solo | 3,580 / 3,571 / 3,578 | 0.286 / 0.287 / 0.286 | 111.62 / 111.59 / 111.56 |
| Flash-Next, solo | 1,693 / 1,683 / 1,692 | 0.606 / 0.606 / 0.605 | 53.74 / 53.98 / 52.52 |

Dense mixed throughput recovered to roughly the original rate. The earliest mixed reply still took 1.095 s versus 0.190 s on A.
On Flash-Next, the corresponding times were 1.065 and 0.505 s. The short prompt also finished later with C than B on both models.

For staggered arrivals, C let the three new prompts progress sooner than B. The original stream slowed during that interval.
Dense output fell from 34.50 to 13.04 tokens/s and Flash-Next from 13.20 to 5.84.
Dense staggered input remained 6.9% below A. Its longest gap fell from 1,988 to 1,113 ms versus A.

The first Flash-Next burst comparison favored B. The reverse-order follow-up favored C. Both used one 4,064-row pass without concurrent decode.
Across all runs, C had lower Flash-Next burst input and solo output than B. Neither control tests the new wait interval.
One Flash-Next startup selected a different PCIe share. Excluding C4 gives 3,560 mixed and 3,247 staggered input tokens/s for C.

## Method

- Run A1, B1, C1, C2, B2, A2 for each model. The Flash-Next follow-up ran C3, B3, B4, C4. Tables include all runs.
- Each process ran the [original](../qwen-prompt-batches/README.md) burst, mixed and solo cases, then staggered arrivals. The mixed prompts had 641, 2,051, 2,413 and 2,761 tokens.
- For staggered arrivals, the last three prompts joined a 540-token request after it emitted 96 to 99 tokens. Its reply had 512 tokens. Other replies had 128.
- Measure first tokens from the group write or the staggered join. Pool those times per model, case and build for the median.
- Divide total input tokens by the sum of times to each group's last first token. For staggered arrivals, count only the three new prompts.
- Count existing output from the join through the last new first token. Measure gaps between consecutive output records that overlap this interval.
- Divide all output tokens, including stop tokens, by pooled time from the initial write through final completion.
- All 208 replies matched the expected token IDs and stopped naturally. This checks synthetic copies, not general model quality.

## Reproduction

Use [run-record.txt](run-record.txt) for builds and placement. Use a fresh directory for each run and the same profile for both Flash-Next builds and the control.

```bash
E=evals/2026-12-27/qwen-mixed
taskset -c 2-7,10-15 python3 "$E/workload.py" dense BIN DENSE_PACK PROFILE OUT/dA1
taskset -c 2-7,10-15 python3 "$E/workload.py" sparse BIN SPARSE_PACK PROFILE OUT/sA1
python3 "$E/summary.py" OUT DENSE_PACK
python3 "$E/summary.py"
```

The first summary command emits per-run records from the completed runs. The second reads [metrics.jsonl](metrics.jsonl).
`protocol.txt.xz` holds the native replies and group markers with monotonic timestamps in nanoseconds.
[Starts](starts.jsonl) record UTC, host load, restart count, device and binary identity. [Engine logs](engine.txt) show placement and shared passes.
