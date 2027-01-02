# Mixed MXFP4 and IQ on NemoChonk

A uses main with ISTA-DASLab IQ3_S. B uses the PR with the same pack. C uses the PR with Xylolabs IQ3_XXS.
Main cannot load the mixed pack. Only A versus B isolates the code change. The order was ABCCBA for decode and eight-slot tests.

## Single-card comparison at 450 W

Each arm starts a new process on one RTX 4090. The benchmark uses FP8 KV, `--spec 3` and `--draft-window 3`.
No expert spills to SSD. All arms start with the same profile and 5,400 GPU slots.
[Placement](placement.csv) includes the PCIe probe and resident RAM for each process.

For [decode](bench.csv), divide total decode milliseconds by total windows across the two runs of three prompts.
Passes per second equal 1,000 divided by that result. The benchmark disables adaptive swaps.
The three [eight-slot rates](batch.csv) average two runs in tokens/s. Each counts only the interval with all eight streams active.
Prime measures the mean read time for 16,490 prompt tokens. The [answer scores](answers.csv) count exact matches after case and whitespace normalization.

| Arm | ms/window | passes/s | Short 8 | Prose 8 | Mixed 8 | Prime ms | Solo | Batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 16.0416 | 62.338 | 354.34 | 320.06 | 331.39 | 5619.00 | 20/24 | 20/24 |
| B | 16.0985 | 62.118 | 356.15 | 321.34 | 332.54 | 5583.45 | 20/24 | 20/24 |
| C | 17.2347 | 58.022 | 327.95 | 295.64 | 321.64 | 5814.00 | 19/24 | 20/24 |

All eight-slot tests disable adaptive swaps. The first A decode probe reported 6.8 GB/s. The last A eight-slot probe reported 14.2 GB/s.
The other timing probes reported 26.8 GB/s. C took longer per window than B and generated different lengths for dialogue and prose.
These are short local measurements, not a throughput improvement or a default recommendation.

## Native up projection

[CUDA event timings](product.txt) cover 512 repetitions with a warm cache on the same 450 W card.
[The probe](product.cpp) checks grouped and MMQ products against double accumulation at 768 by 4,096.
Maximum absolute error was below 4.87e-7. The relative denominator has a floor of 0.01.
There is no mixed MXFP4 up kernel on the base to time. This comparison does not measure the entire expert.
[The sanitizer logs](sanitizers.txt) include the 13 prompt pairs, native device plan, fused parity and column-major down path.

## Fixed placement and quality

[A and B](quality.txt) have identical scores on all 6,300 rows. All 48 answer sequences also match between A and B.
The answer check uses 24 tasks alone and the same tasks in batches. It tests a small key, not general capability.
Each quality run uses BF16 KV without drafting. Two halves cover 100 chunks of 128 tokens at temperature 1.
Each chunk contributes positions 64 through 126. The second half starts at chunk 50 in the combined tables.
The local reference uses a BF16 trunk and MXFP4 experts. It is neither a full BF16 model nor the release WikiText reference.

| Pack | PPL | Mean KLD | p99 KLD | Same top-1 |
|---|---:|---:|---:|---:|
| A, B: ISTA-DASLab | 13.4069 | 0.06139 | 0.3851 | 87.51% |
| C: Xylolabs | 13.2196 | 0.03918 | 0.2362 | 90.60% |

C was closer to this reference but missed one more solo answer. Different pack contents prevent attributing that difference to one format.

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
Export absolute paths for both roots, `PYTHON`, `PROFILE` and a new `OUT` directory.
Set the pack paths in `DENSE`, `SPARSE`, `ISTA` and `XYLO` with `export`.
Also export `FIXTURES`, `IDS`, `BASE_0` and `BASE_1`. Set `FIXTURES` to the [fixture checkout](https://github.com/Bacongineer/halocline/tree/7e491bc7df18c5f1d6f7835fc13b46f50845bfc9/evals/2027-01-01/mistral5-mixed-gguf) root.
Its measurement commands generate `IDS` and both local KLD files. Use the same frozen placement profile for each arm.
The profile, model files and KLD inputs are external. Other inputs can change rounding and speed.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PYTHON"
cmake --build build --parallel 4
```

Use a free card with Compute Sanitizer on `PATH`. Run `bash steps.sh` from this directory.
The script replays each command in time order and saves raw outputs. It does not manage services.
