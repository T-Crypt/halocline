# Q8_0 CPU expert rows with fewer cores

The microbenchmark measures the CPU pool. Serving numbers are untested. On a Ryzen 9 7950X3D the largest relative
gains on the three main workloads came with four physical cores. Four cores still took longer than sixteen.
The pool timer excludes decode, prefill, KV depth and end-to-end quality.

## Layer time

[Raw ABBA output](timings.txt), one block per mask. The table shows the mean of the two arm medians for skew,
then the change in median time for each main workload. Negative means faster. Effective GB/s counts one copy of
each distinct expert per call (14 × 3,342,336 bytes), not measured DRAM traffic.

| Cores | Workers | Skew A / B (µs) | Skew A / B (GB/s) | Skew | Reverse | Even |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 15 | 556.95 / 509.80 | 84.02 / 91.79 | -8.47% | -8.82% | -3.21% |
| 12 | 11 | 590.55 / 527.60 | 79.24 / 88.69 | -10.66% | -11.34% | -6.70% |
| 8 | 7 | 736.10 / 634.25 | 63.57 / 73.78 | -13.84% | -13.96% | -5.89% |
| 6 | 5 | 851.85 / 705.30 | 54.93 / 66.34 | -17.20% | -17.28% | -19.78% |
| 4 | 3 | 1127.30 / 880.15 | 41.51 / 53.16 | -21.92% | -22.60% | -26.06% |

Each main workload assigns 38 token-expert pairs to 14 jobs. Skew starts with eight tokens on one expert,
reverse flips the order, and even has ten triples and four pairs. The inputs are constructed. No routing trace went in.
The controls cover sparse, single-token, mixed, paired, eight-token and single-expert work. The single-token
control stayed within 0.65% at p50. Tails did not always improve: on 16 cores, even rose 2.17% at p95 and 7.53%
at p99. Two samples per build cannot establish tail stability.

[screen.cpp](screen.cpp) reads 112 blobs across 40 layers of `Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo`, rotates
eight synthetic inputs and compares every result with single-token calls. `gu quant down` are serial µs per 14
skewed jobs, separate from the pool timer. On four cores the control spent 2.621 ms (63.3%) in gate/up and
1.516 ms (36.6%) in down. The candidate took 2.013 and 1.113 ms respectively. These are not parallel phase times.

The remaining columns give p50/p95/p99 in µs around `run_split_multi_native` only, after 48 warmups and over 384
calls per shape. [compare.py](compare.py) starts a new process per arm and reports `100 × (mean B / mean A - 1)`
for each percentile. The screen requires >2% lower p50 on all three main shapes, ≤3% higher p50 on controls and
≤5% higher p95 anywhere. All five masks passed. `load1` is the one-minute load before each arm. The host stayed
in service. CPUs 0 through N-1 are distinct cores here. Masks above eight span two L3 caches, so across-mask
differences do not isolate core count. The caller drains jobs alongside the workers.

## Parity and reproduction

[Run record](run-record.txt) includes hashes, gate results and negative controls. [parity.cpp](parity.cpp) checks
gate/up and down at 2048/512, 2560/640, 5760/2304 and 96/32. It rotates random, zero and extreme inputs through
widths 1–8, 9 and 16, including partial and empty row ranges. Max absolute and relative errors against single-token
ggml were zero. The reported nonzero errors compare those same outputs with dequantized double accumulation.
The hash covers the last full output per projection and geometry. An extra block must fail before any output write.

Start at `4de8705fd41afe78f46cfb2faa240445eb1656ea` with this eval directory added. Run from the repository
root. Set `pack` to the pack above and `python` to an interpreter with `requirements-test.txt` installed.
Check `lscpu -e=CPU,CORE,CACHE` before using these masks. The screen requires both CPU feature probes to pass.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc -DPython3_EXECUTABLE="$python" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel 4 --target kernels_cpu model_file pool_affinity_test pool_stress
evaldir=evals/2026-12-12/q8-pool
link_arm() {
    c++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -Iinclude "$evaldir/screen.cpp" \
        -Lbuild -lmodel_file -lkernels_cpu -lplatform -lggml_quants -ldl -o "build/screen-$1"
    c++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -Iinclude "$evaldir/parity.cpp" \
        -Lbuild -lkernels_cpu -lplatform -lggml_quants -ldl -o "build/parity-$1"
}
link_arm A
build/parity-A  # same hash, then exit 1: base accepts the oversized row
```

Apply the candidate source and test changes. Keep the statically linked A executables.

```sh
cmake --build build --parallel 4 --target kernels_cpu pool_native_test pool_stress pool_affinity_test
link_arm B
build/parity-B
ctest --test-dir build -R '^pool_' -L cpu -V --no-tests=error
python3 -Bu "$evaldir/compare.py" build/screen-A build/screen-B "$pack"
cmake --build build --parallel 4
PYTHON="$python" tools/verify.sh build
```

## Solo decode profile

Separate run on `3548c2f3bab490ab4ec254e1844245591fa6e1d8`, Release sm_89, RTX 4090 at 450 W.
One engine ran all three fixtures with the pack above, FP16 KV, 15 pool workers and 4096 fixed expert slots.
The engine reported zero spill bytes. The one-minute load was 3.93 before launch and 13.86 after exit.
This single run has no control arm. It does not measure a speed change or concurrent serving.

```sh
build/bin/halocline-bench --engine build/bin/halocline --model "$pack" --fixtures data/bench \
    -t conv,struct,prose -r 1 --seed 7 --logs logs -o json -- --kv fp16 --max-context 16384 --spec 7 \
    --resident-experts --expert-profile data/profiles/qwen4exp-40x256.prof --expert-cache 4096 \
    --adapt-swaps 0 --resident-budget-gib 25
```

Selected fields from `results` in fixture order, followed by the executable hashes:

```text
test       tokens  finish  decode_ms  windows  ms_per_window  passes_per_s
tg conv      1128  stop      13461.6      459        29.3281       34.097
tg struct    7230  stop      59282.3     1060        55.9267       17.8805
tg prose     1176  stop      14769.3      554        26.6594       37.5102

SHA-256                                                           executable
8ba5f54ace946f67a68da91fc1497655ee2871540df1a8f2962188d449521be5  halocline
1aff7a0906401fb04c197dcae1526663c60c27810f202ab059593e37347b9351  halocline-bench
```
