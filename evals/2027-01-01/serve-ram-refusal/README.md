# Request recovery after a RAM refusal

Base: `107ff0c6954ec1885970a2fda50bfec1cc302f5d`.
The allocator reports the reserve refusal as `false` (`src/core/expert_source.cpp:1248-1249,1418`).
The scheduler terminates on a failed read or decode (`src/program/serve/session_engine.cpp:1173,1186,1281,1289`).

[Native replay](session.txt) compiles `session.cpp` with the production scheduler and the libraries from each build.
A model fixture refuses a request before the forward pass. It does not exhaust system RAM.
`--base` changes only the injected result to the old generic error with the same message and no batch index.
The wrapper requires five recovery failures on the base. All nine cases must pass on the candidate.

| Case | Input | Expected on the candidate |
| --- | --- | --- |
| 0, 3 | Packed or single prompt | `BDONE` with `ram` for the refused slot. An independent decoder finishes. |
| 4 | Decode group | No output from the refused pass. The other slots finish on subsequent passes. |
| 6, 7 | Inline prompt or decode | `ERR` for this request. The next request completes. |
| 1, 5, 8 | Execution error with the same text | Fatal error. |
| 2 | Invalid batch index | Fatal error. |

The batch cases also check slot reuse. The printed times come from a stub model and do not measure performance.
`file_expert_homes_test` separately forces a reserve refusal in the real allocator. It checks that invalid input remains an error.

## Reproduce

Build both the base and the candidate with Ninja. Set `BASE` to the absolute path of the base checkout.
Run from the candidate root. Both wrapper commands must exit successfully.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON -DWERROR=OFF
cmake --build build
E="$PWD/evals/2027-01-01/serve-ram-refusal"
(cd "$BASE" && python3 "$E/replay.py" --base)
python3 "$E/replay.py"
ctest --test-dir build -R '^(file_expert_homes_test|prompt_match_test)$' --no-tests=error --output-on-failure
```

Use a free Ada GPU for the allocator test. See [build and device results](run-record.txt) for the other checks and skips.
