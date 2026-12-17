# Answer capacity at prompt restore

Run from the candidate root with the test requirements installed. Supply a clean, separate checkout of `4fdc1a95a4178218e38a416318157bb71f43d1f8` as `BASE_CHECKOUT`. The script loads the candidate fixtures with each tree's server in a fresh interpreter. It expects assertion failures on the base and passes on the candidate. Import errors and skips are not evidence.

```sh
python3 -B evals/2026-12-14/prompt-capacity/replay.py "$BASE_CHECKOUT"
cmake --build build --target prompt_match_test
build/prompt_match_test
```

[Wire stdout](wire.txt) uses a fake engine. In the solo-slot case, the base reserves 16 tokens from the announced length of 1000. The held spelling takes 1002 tokens, leaving 14 after the 8-token margin in a 1024-token context. The test checks the command, settled allowance and slot occupancy separately.

[Native stdout](native.txt) comes from `tests/program/prompt_match_test.cpp`, which calls the real matcher and restore path with synthetic IDs and no device state. `PT` reports canonical length, pass cap, physical length and remaining request cap. `RESUME` counts held tokens. Compare the adjacent short passes: both allow 3 tokens now. A strict request keeps 48 and resumes at the 2-token checkpoint. A flexible request accepts 47 and resumes at 4. In both cases the full request and physical prompt fit with the margin. No user prompts, throughput, output quality or production hit rate are measured.

See [run record](run-record.txt) for the build and suite results. Use the engine and server from the same checkout: both `PMATCH` and `PT` changed.
