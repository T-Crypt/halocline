# How much prefill between decode windows?

On Flash-Next, 4,096 rows with equal decode time came close to prefill priority for staggered arrivals.
Prefill priority finished sooner on Flash-Next when four unequal prompts arrived together.
On dense Qwen, none of the tested policies had a consistent group advantage across both workloads.
These trials do not change the PR scheduler or add an option.

[Screen](scores.csv) · [Confirmation](confirmation.csv) · [Builds](manifest.json) · [Launches](starts.jsonl) · [Placement](probes.csv) · [Machine](run-record.txt)

## Confirmation on one RTX 4090 at 450 W

Each mean below uses four new runs, separate from the screen.
Wall time covers the first submission to the last completion, including the original stream before the other requests join.
The gap is the longest observed pause in that stream during the overlap, not a guaranteed limit.
The first-token column gives the median delay from submission for the three late requests.

| Model and schedule | Staggered wall (s) | Together wall (s) | Worst gap (s) | Original tokens/s | Late first token (s) |
|---|---:|---:|---:|---:|---:|
| Flash-Next, drain | 14.780 | 7.569 | 2.098 | 0.48 | 2.084 |
| Flash-Next, 1,024/1 window (PR) | 17.832 | 9.963 | 0.739 | 5.58 | 4.604 |
| Flash-Next, 1,024/4 windows | 17.382 | 10.486 | 0.738 | 17.23 | 5.734 |
| Flash-Next, 2,048/4 windows | 15.816 | 8.832 | 0.919 | 12.66 | 3.849 |
| Flash-Next, 4,096/8 windows | 14.775 | 8.203 | 1.089 | 12.77 | 2.566 |
| Flash-Next, 4,096/100% | 14.736 | 8.170 | 1.109 | 22.34 | 3.134 |
| Dense, drain | 9.034 | 6.095 | 1.992 | 2.00 | 1.996 |
| Dense, 1,024/1 window (PR) | 9.056 | 6.069 | 0.331 | 12.70 | 2.271 |
| Dense, 1,024/12.5% | 9.111 | 5.962 | 0.333 | 21.21 | 2.428 |
| Dense, 1,024/100% | 8.935 | 6.057 | 0.333 | 66.26 | 3.911 |
| Dense, 4,096/100% | 8.890 | 6.041 | 1.119 | 54.27 | 3.096 |

**Flash-Next.** With staggered arrivals, 4,096/100% saved 3.10 s versus the PR but increased the worst gap by 0.37 s.
It finished only 0.04 s earlier than drain. The two policies split the four paired comparisons evenly.
The original stream emitted 69 tokens on average between prompt passes, versus none with drain.
The median late reply started 1.05 s later than with drain.

With unequal prompts together, drain finished first in every confirmation pair against 4,096/100%.
The first unrestricted pass read 4,096 of 7,862 rows and finished the shortest prompt.
The remaining 3,766 rows fit in the next pass at the largest cap.
That left only one intervening decode window, regardless of the requested cadence at that cap.
This workload distinguishes the row limits but cannot rank the longer intervals at 4,096 rows.

**Dense.** The 4,096/100% mean was 1.6% below drain on staggered arrivals, with overlapping run ranges.
Late requests waited 1.10 s longer for the first token. The mean for unequal prompts together was 0.9% below drain.
The 1,024/12.5% mean was lowest among the confirmed schedules for unequal prompts together, but not for staggered arrivals.
The results do not establish a universal ratio or support changing both models together.

## Schedule and timing definitions

- `drain` completes all pending prompt reads before running decode. It retains the PR's cancellation and memory checks.
- `rN` limits the total prompt rows per pass when a decoder already exists. The values are 512, 1024, 2048, 3072 and 4096.
- `w1`, `w2`, `w4` and `w8` count batch decode windows, not individual output tokens.
- `t125`, `t250`, `t500` and `t1000` target 12.5%, 25%, 50% and 100% of the preceding `read_prompts` duration.
  The 100% case gives roughly equal time to prefill and decode while both remain active.
  The scheduler counts whole decode windows and excludes idle time. The last window can exceed the target.
- Without an existing decoder, a pass can use the full model budget. A newly eligible slot can then start decoding immediately.
  Only a decoder present before the pass can delay further reads beyond the first window.

The [native workload](../../2026-12-27/qwen-mixed/workload.py) timestamps submissions immediately before writing the requests.
It measures completion when the client receives `BDONE`. It excludes model loading, tokenization and HTTP transport.
Each launch starts a new process, uses fixed draft costs and disables prompt caching.

1. `staggered`: a 540-token request produces 512 tokens. Three late prompts contain 2,051, 2,413 and 2,761 tokens.
   They join after 96 output tokens on dense Qwen and 97 on Flash-Next. Each produces 128 tokens.
2. `mixed`: four prompts of 641, 2,051, 2,413 and 2,761 tokens arrive together. Each produces 128 tokens.

Overlap runs from the late submission to the last new first token or the original completion, whichever comes first.
`r512w8` finished the original stream early on both models in the screen.
We count original output in that interval and use the full gaps between consecutive bursts that intersect it.
New input rate divides the new prompt tokens by the time until all new slots emit output.
Group output rate divides all output tokens by group wall time. Both rates pool counts and durations.

## Evidence and limits

We ran 41 schedules in [forward and reverse order](order.txt) on both packs, then [two more reversed pairs](confirmation-order.txt) for selected schedules.
The screen compared 164 launches. Confirmation added 44 launches.
All 1,664 replies matched their expected IDs through the stop token.
These are synthetic copy tasks, not a quality benchmark or a continuous arrival test.

All Flash-Next runs had 6,998 GPU expert slots, no adaptive swaps and no SSD spill.
The [PCIe probe](probes.csv) selected a fraction below 0.55 on 12 screening launches and two confirmation launches.
Both affected confirmations used 4,096/8 windows. Their inclusion makes that comparison less reliable.
The two normal-probe repetitions averaged 14.728 s staggered and 8.093 s together.
All four confirmations for drain, the PR and 4,096/100% had the same 0.55 fraction.

The [CPU tests](cpu.log.xz) check row limits, cancellation, slot reuse, timing and interval counts.
The one-window 1,024-row control reproduced the PR executable byte for byte.
The other schedules use isolated builds and one runtime per process. No production configuration selects them.
See the [protocol traces](trace.xz), [engine logs](engine.log.xz) and [per-slot records](runs/).

## Reproduction

Build `halocline` and `prompt_match_test` with Ninja in a separate clean checkout at `6176ea14`.
Use a Release `build/` with `BUILD_TESTING=ON`, `WERROR=ON` and CUDA architecture 89.
Run [steps.sh](steps.sh) from the PR root with an idle GPU. Use absolute paths.
The script checks the [replay inputs](inputs.sha256) in the PR checkout before building the variants.
Pass the clean checkout, dense pack, Flash-Next pack and a new output directory outside the clean checkout.
Use Python 3.11 or later without optimization and the repository's tokenizer dependencies.

To score the saved runs without a GPU, run these commands from this directory:

```sh
python3 -B score.py runs
python3 -B confirm.py runs
```
