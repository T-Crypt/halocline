# Prefix turn boundary

`prompt_match_test` checks that a scanned turn boundary remains the checkpoint when `turn_checkpoint_at_last_token()`
is set, and that a template with no turn token still falls back to the token before the generation prompt. It failed
one assertion on the base `request_prefill.cpp` and passes with the branch change. `test-runs.txt` holds both runs; the
source tree is `9f29493c`. The test is CPU-only and reads no model, pack, GPU, or power limit.

`build.txt` is the `-DWERROR=ON` Release build of 713 targets, exit 0. `verify.txt` is `tools/verify.sh build` under
`PYTHON=/home/sam/projects/halocline/.venv/bin/python`, all 12 steps passed. `cpu-suite.txt` is
`ctest --test-dir build -L cpu -j 4 --output-on-failure --no-tests=error`: 113 of 113 passed.
