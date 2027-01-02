# Packed Qwen prompts on Halocline 0.6.0

A is main at `31939a67`. C is the reviewed scheduler at `9372cf0b`. B is the shared scheduler with the Flash-Next fix below.
Tests used one RTX 4090 at 450 W. Each arm starts a new engine. The measurements exclude model loading.
The [run record](run-record.txt) identifies the builds. Dense group and quality runs preceded the Flash-Next fix.
Both dense libraries matched byte for byte after the rebuild. All Flash-Next results below use the corrected build for B.

## Active stream and simultaneous arrivals

[Native groups](batch.csv) ran in ACB then BCA order with fixed draft costs. Each arm had 13 requests in four groups.
All output IDs and natural stops matched the key. These runs do not measure HTTP fairness.

Three prompts join an active stream in the staggered group. The interval ends when the last new stream produces its first token.
The longest gap spans consecutive output events on the original stream that intersect this interval. The table takes the larger gap across runs.
Overlap rate divides the original stream's token count during both intervals by their combined time.
The wait column gives the mean time from arrival until all new streams have emitted a token.
Group times average both runs from initial submission to last completion. Burst and mixed start together with similar and unequal lengths respectively.

| Pack | Arm | Longest gap ms | Overlap tok/s | Wait ms | Staggered ms | Burst ms | Mixed ms | Solo ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | A | 177.52 | 35.03 | 3796.40 | 9340.09 | 5250.52 | 6342.14 | 1156.93 |
| Dense | C | 1976.14 | 2.01 | 1990.07 | 8998.91 | 5015.76 | 6123.30 | 1152.08 |
| Dense | B | 335.98 | 21.57 | 2527.07 | 9096.85 | 5032.89 | 6055.11 | 1154.87 |
| Flash-Next | A | 2755.62 | 0.36 | 2749.66 | 15863.03 | 8665.91 | 9319.19 | 2392.62 |
| Flash-Next | C | 2122.21 | 0.47 | 2119.72 | 15094.10 | 6433.31 | 7731.76 | 2416.20 |
| Flash-Next | B | 748.74 | 9.93 | 5335.25 | 18039.37 | 6405.55 | 10450.51 | 2431.67 |

B shortened the long pauses of C on both models. Dense main still had shorter pauses and a higher overlap rate than B.
Flash-Next gave more time to the existing stream but delayed the new replies and extended group time.
The 1,024-row limit bounds work between decoder turns, not elapsed time. The burst case has no active decoder initially.

## Input lifetime regression

The [original trace](before.jsonl.xz) on `5c911b88` failed the mixed group. Its [launches](before.jsonl) use the pre-fix executable for B.
The first pass read 640 rows for slot 0 and 1,152 rows for each other slot. Slot 1 stopped at 72 tokens instead of 128.
Slot 2 hit the 192-token limit. A and C finished all four answers correctly.

`mixed_bf` and `mixed_h` share storage with the FP32 output `bo`. Projecting one segment into `bo` overwrote later inputs.
The fix stores gated rows at their offsets in `attn_h` and projects once after every segment has read its inputs.
It uses the existing allocation. [Replay results](mixed-check.csv) include the failure and both corrected orders at the same cache budget.
For the regression alone, use the command below from `PR` with a fresh output path.
Run once with the original `ENGINE` and once with the corrected binary. Use a new `RESULT` path each time.
Only the original failed the mixed answer check here.

```sh
"$PYTHON" -B evals/2027-01-01/qwen-060-device/qrun.py case sparse "$ENGINE" "$SPARSE" "$PROFILE" "$RESULT"
```

[Fixture diagnostics](fixture.txt) show a separate problem. Arbitrary IDs ended the first stream after eight tokens at both output limits.
The revised CTest uses a copy request of the same length. It requires two intervening decoder windows and a natural stop.
The overlapping read still cannot exceed 1,024 rows between decoder windows.

## Decode and admission at 450 W

[Decode](bench.csv) and [solo admission](admit.csv) each ran in ABBA order. Window time divides total decode time by total windows.
Passes per second equal 1,000 divided by that time in milliseconds. The unchanged structured fixture dominates with 7,230 output tokens per run.
In a preliminary dense A run, the stock dialogue and prose both reached the 1,200-token limit.
The timed runs use [shorter requests](qfixture.py) for both and require natural stops.
Each solo request supplies 1,025 IDs through `ProcessEngine`. Both builds returned the same 128 tokens and stopped naturally.
First token and request times average two runs and include admission. The native group above bypasses this Python path.

| Pack | Arm | ms/window | passes/s | Admission | First token ms | Request ms |
|---|---|---:|---:|---:|---:|---:|
| Dense | A | 27.30 | 36.63 | SGEN | 465.60 | 1328.19 |
| Dense | B | 27.32 | 36.60 | BGEN | 499.64 | 1362.28 |
| Flash-Next | A | 53.27 | 18.77 | SGEN | 964.71 | 2714.29 |
| Flash-Next | B | 53.26 | 18.78 | BGEN | 994.21 | 2868.32 |

[Placement](placement.csv) records the PCIe probe. The sparse tests requested 5,600 cache slots. The engine reported 6,529 GPU slots and no SSD spill.
All used the bundled profile with adaptive swaps disabled. An [excluded trial](excluded.jsonl.xz) requested 6,000 slots and produced unequal placements.
C reported 50 MiB free at readiness and then returned cuBLAS status 14. The archive also contains the capped dense trial.
The first sparse A group probe measured 6.8 GB/s. The first sparse B decode probe measured 13.8 GB/s.
Probe differences can change offload costs. Two runs do not establish small speed differences.

## Teacher-forced decode

[Scores and paired intervals](quality.txt) use the frozen BF16 bases and INT8 KV. Each arm scored 100 chunks of 512 IDs per model.
All 25,500 target IDs per model matched in order. A uses [serial generation](serial.py) without prompt caching.
B reads two prompts together and resumes each at 256 cached tokens. Each packed pass reads 510 rows.
The engine then scores each continuation separately with the original tokens. This measures prompt processing and handoff, not simultaneous teacher forcing.

The dense run used `packed.py` at `5c911b88`. In an [excluded sparse run](unpaired.jsonl.xz), slot 0 started reading before admission of slot 1.
The reader queues individual commands, even when the client writes both together. The fixture now prepares the next handles earlier.
It sends each subsequent pair behind the preceding continuation. All original assertions remain, including the check for one packed pass per pair.
The corrected sparse run started again at chunk 0. Its first 5,100 scores matched the partial file exactly.
The table uses only the completed run. The replay script uses the new command order for both models.

| Pack | Arm | PPL | Mean KLD | p99 KLD | Same top-1 |
|---|---|---:|---:|---:|---:|
| Dense | A | 6.7336 | 0.00582 | 0.0601 | 96.67% |
| Dense | B | 6.7334 | 0.00583 | 0.0593 | 96.67% |
| Flash-Next | A | 3.2327 | 0.08170 | 0.9231 | 90.50% |
| Flash-Next | B | 3.2314 | 0.08185 | 0.9451 | 90.45% |

See the paired differences for changed predictions. This comparison does not establish bitwise identity or deep-context quality.
[Sanitizer results](sanitizers.txt) cover segmented GDN and QSA top-k. A separate full-model memcheck timed out without a verdict.
The corrected build reran the four CTest groups containing changed executables. The other test executables had identical digests.

## Reproduction

[Run record](run-record.txt) lists revisions, SHA-256 values, build settings and exclusions.
[Starts](starts.jsonl) records each command, load, GPU state and service recovery. Times use UTC except for the labeled service timestamps.
Each lease ended with a service restart and a successful smoke request. The service did not answer any benchmark request.
Host load and paging can affect timings. They do not enter the score calculation.

[CTest results](gpu.csv) include fixture setup. The two skipped tests need another GPU or a missing NVFP4 pack.
Each line in `gpu.jsonl.xz` and `runs.jsonl.xz` is a JSON pair of relative name and output text.
Path labels replace local directories. The `.tsv.xz` files contain the scored rows in chunk order.
Use `tools/ppl_gate.py --report FILE` or `tools/ppl_gate.py --diff A B` on those files.

Build `PR` and `BASE` in separate checkouts as shown below. Use the revisions and inputs in the run record.
For B, use the commit that adds this directory to `5c911b88`. Build C separately from the `REVIEW` commit.
The benchmark driver recorded the parent commit before the fix was committed. Check the source digests in the run record.
Export absolute paths for `PR`, `BASE`, `PYTHON`, the `REVIEW` executable and a new `OUT` directory.
Export `DENSE`, `SPARSE`, `ISTA`, `BASE_D` and `BASE_S` for the packs and KLD inputs.
Set `PROFILE` to the absolute path of `PR/data/profiles/qwen4exp-48x512.prof` with `export`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PYTHON"
cmake --build build --parallel 4
```

Use a free card with Compute Sanitizer on `PATH`. Run `bash steps.sh` from this directory.
The script replays each command in time order and saves raw outputs. It does not manage services.
