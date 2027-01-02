# Mistral 5 paired decoding

`SessionRuntime::next_batch_window` disables drafting for multiple decoders at `107ff0c6:src/program/serve/session_engine.cpp:1201`.
The candidate reserves one target row per decoder and at most one draft chain for a pair.
It counts unused predictions against the slot that generated them. See the [scheduling rule](../../../docs/configuration/index.md#drafting).

## Cold comparisons

The [first run](first.csv) and [second run](second.csv) report aggregate output tokens/s during concurrent decode.
A is the base. B is the candidate. The order in each run is A1, B1, B2, A2.
Each cell is the arithmetic mean of the two launches of that build in the indicated run.
Each run used one RTX 4090 at 450 W, a Ryzen 9 7950X3D and the ISTA-DASLab NemoChonk Nano IQ3_S pack.
These are contributor measurements, not reference-machine results. Main cannot load the mixed Xylolabs pack from #277.

| Workload | First base | First candidate | Second base | Second candidate |
|---|---:|---:|---:|---:|
| Two lists | 216.92 | 247.78 | 217.27 | 242.94 |
| Two explanations | 253.15 | 251.25 | 253.85 | 252.27 |
| Explanation and list | 189.70 | 220.52 | 189.75 | 221.33 |
| Single list | 201.05 | 198.74 | 202.29 | 202.03 |
| Three lists | 287.29 | 286.42 | 286.66 | 285.90 |

The two-list case produced identical token IDs across all launches. Both builds also matched on the single and triple controls.
Prose differed between builds, including in the mixed case. Those rates describe different completions, not identical work.
Each build repeated its outputs. All requests reached a natural stop. There was no long-context or sampled quality comparison.

The [run record](run-record.txt) gives the source, executable, profile and pack digests, load averages, placement and PCIe probes.
One probe per run differed: first B1 and second A1. This changed the transfer fraction, so neither run isolates scheduling perfectly.
At the common 26.8 GB/s probe, the three launches per build averaged 217.01 and 244.46 tokens/s for two lists.
The other probes remain in the tables. The candidate did not improve prose. Compare `total_ns` for the cost through both stops.

Each launch starts a new process. Expert placement stays fixed at 6,300 GPU slots without swaps or prompt reuse.
The timer starts after the first complete round. It excludes the last complete round before the first stop.
`slot_tokens` counts progress in that interval. Divide the sum by `ns` in seconds for `tokens_s`.
`total_*` covers the whole group, including admission and any single-decoder tail. Only the tail can draft on the base for a pair.

## Reproduction

Run `./steps.sh` here to verify both tables from the [raw streams](raw.tar.gz) without a GPU.
For a new run, use an idle card and the same input files for both engines.
Run `taskset -c 2-7,10-15 ./steps.sh BASE NEW PACK PROFILE OUT` with absolute paths and a new output directory.
The profile is a local expert ranking, not a shipped file. Another ranking changes placement and can change results.

Build both trees with the same settings. Run the following commands at the candidate root with the test dependencies installed.
`BASE` and `NEW` below name the engine binaries. `PACK` and `PROFILE` name the same files as above.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build -j3
ctest --test-dir build -R '^paired_draft_test$' -V --no-tests=error
tools/verify.sh build
HALO_MISTRAL5_PACK="$PACK" ctest --test-dir build -L gpu -j1 --output-on-failure --no-tests=error
for tool in memcheck initcheck; do
    for test in mistral5_mtp_history_rows_parity_test mistral5_gdp_window_test; do
        compute-sanitizer --tool "$tool" --error-exitcode 99 "build/$test"
    done
done
set -- --expert-profile "$PROFILE" --expert-cache 6300 --resident-experts --spec 4 --adapt-swaps 0 \
    --trunk bf16 --kv bf16 --suffix-draft 0 --draft-window 4 --short-read 0 --prefill 512 --prompt-cache 0
python3 tools/greedy_identity.py "$BASE" "$NEW" --model "$PACK" --tokens 300 -- "$@" --max-context 8192
build/bin/halocline-bench --model "$PACK" --engine "$NEW" --fixtures data/bench -t struct -o json --seed 7 -- "$@"
```

## Checks

- [Regression](regression.txt): the same native fixture failed on main and passed on the candidate.
- [Host](host.txt): the platform check failed on both trees with identical telemetry diagnostics. The other steps passed.
- [GPU](gpu.csv): 156 passed and two skipped. `window_gemm_two_gpu` requires two cards. `generate_prompt_test` needs the NVFP4 pack.
  `fresh` marks 32 cases run here, including every Mistral case. The other 126 used matching commands, executable bytes and inputs from the same host.
- [Sanitizers](sanitizers.txt): MTP history passed both tools. GDP passed memcheck, but initcheck reported an uninitialized read in prefill.
  The base and candidate GDP binaries are byte-identical. Stage A writes only `g_end` in the final vector of `PackedPre`.
  Stage B copies the entire vector, including three unwritten padding floats. The scheduler does not change this kernel.
- [Greedy identity](greedy.txt) covers a fixed solo window, not the width change in a pair.
  The [standard bench](bench.json) records solo passes per second and milliseconds per window at 450 W.
  An initial explicit 8,192-token context left no room for the prompt. The recorded run uses the benchmark's automatic size.
