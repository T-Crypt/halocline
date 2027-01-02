# GDP prefill record initialization

On `107ff0c6`, `src/models/mistral5/kernels/gdp_tc.cu:409` stores a single float at the end of `PackedPre`.
Stage B copies a full vector there at line 466. The last three floats were unwritten padding.
The [base report](base-initcheck.txt) shows the first read and 27,072 errors. The base test binary also ran unchanged in #284.

Stage A now writes the gate and three zeroes in one vector. The record size and gate position do not change.
The [SASS record](../../../gates/gdp-prefill-tail/) shows that both producer specializations changed and the consumer did not.
This fixes an uninitialized read, not a demonstrated output error.

## Reproduction

Build main and the candidate with the same options. For the negative control, link the new test object against the base libraries.
The original test object linked with those libraries reproduced the base test binary byte for byte.
[Build inputs](run-record.txt) include the binary digests, pack, expert profile, CPU affinity and load averages.

The [new test against main](against-main.txt) fails only the packed strip comparison. Two different byte patterns remain visible in scratch.
The [candidate](parity.txt) produces identical packed bytes and output for both fills.
The earlier scan cases still use fresh memory for [initcheck](initcheck.txt) and [memcheck](memcheck.txt).
The [pinned greedy comparison](greedy.txt) matched all 900 tokens. There is no new precision mode or arithmetic change.

Run the following from the candidate root on an idle RTX 4090 with the test dependencies installed.
Use absolute paths for the two build directories, the IQ3_S pack, a fixed expert profile and a new output directory.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build -j3
taskset -c 2-7,10-15 evals/2027-01-02/gdp-prefill-tail/steps.sh BASE_BUILD NEW_BUILD PACK PROFILE OUT
```

## Profile

These are contributor measurements on an RTX 4090 at 450 W with a Ryzen 9 7950X3D.
The [scan microbenchmark](parity.txt) times both stages with CUDA events after 10 warmups, over 200 calls.
Each call processes 1,024 rows. The reported rate counts only the 64 × 24 × 21,264 bytes of packed writes per call.
It is not a measurement of total device traffic.

The [benchmark results](profile.json) contain two cold ABBA comparisons. A stands for main and B for the candidate.
`profile` used temporary logs, so it has no PCIe samples. The `retained` repeat kept the logs with `--logs`.
All four repeat probes reported 26.8 GB/s. Each launch loaded the same 6,300 expert slots with swaps disabled.
Each structured reply stopped naturally at 2,445 tokens. `pp16384` processed 16,676 prompt tokens without reuse.

Arithmetic means of the two launches per build in each series:

| Series | Build | Decode ms/window | Passes/s | Prefill tokens/s |
|---|---|---:|---:|---:|
| profile | A | 16.381 | 61.046 | 3502.34 |
| profile | B | 16.477 | 60.693 | 3485.31 |
| retained | A | 16.404 | 60.960 | 3487.47 |
| retained | B | 16.396 | 60.990 | 3497.67 |

The small differences change sign. They do not establish a speedup.

## Suites

- [Host](host.txt): `tools/verify.sh build` passed except for the same [telemetry platform check](base-boundary.txt) as main.
- [GPU](gpu.csv): 156 passed, two skipped. Thirteen cases ran here. The other 145 matched earlier commands, executable bytes and inputs.
  The skips require another GPU and the Qwen3.8-FN-NVFP4 pack.
- With the pack variables set, run `ctest --test-dir build -L gpu -j1 --no-tests=error --output-on-failure` on an idle card.
