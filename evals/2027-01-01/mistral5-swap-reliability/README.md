# Mistral 5 adaptive swap reliability

Base: `6bc28489` (origin/main after #279 and #281). Branch: `fix/m5-reliability`.
Sam's #276 commits (`4506d08a` through `4fa1066a`) are followed by `ab82528e`, `c27d1ac3`, `83210dde`, `ac7e849d`,
`bdbb89d8`, `7cf5e402`, `70ac4060`, `d0a7ff12` and the origin/main merges `49f49358`, `26b9cf6c` and `c1612010` (origin/main `25b88c58`).
The [model diff](model-fix.diff) is `git diff 107ff0c6..ac7e849d -- src/models/mistral5/model.cpp`.

`m5-gpu` reproduced the live failure on v0.6.0: request 3, a 31670-token prompt, `mistral5: adaptive expert swap failed:
cannot keep an evicted expert in RAM`. With `--adapt-swaps 0`, 10 of 10 requests passed. GPU results on the
`ac7e849d` binary are in [GPU results](#gpu-results).

## Cause

`Model::shrink_expert_cache` calls `expert_cache.shrink`, which clears residency for every unmapped slot
(`src/core/expert_cache.cpp:260`). On `107ff0c6` the loop after it asks `slot_of` for each evicted expert, gets `-1`,
and skips the reverse-map cleanup. `slot_expert` and `slot_layer` keep the old IDs.

After regrowth the slot is backed again:

- `find_free_slot` (`model.cpp:7334` on main) accepts only slots with `slot_expert == -1`, so normal admission cannot use
  the stale slots; only an adaptive swap can. The usable cache loses those slots after each shrink that unmaps them.
- `queue_proactive_swaps` can pick two slots naming the same expert, or a slot whose remapped backing holds unrelated
  bytes. A save copies slot bytes into a RAM place; `spare_land` sets the expert to read those bytes.
- Two saves for one expert make the second `spare_land` fail with the live error.

The branch clears the reverse mapping for every unbacked slot, restores only layer ownership on lazy regrowth, treats
an evicted expert in flight as pending, requires `slot_of(l, e) == s` for a victim, and makes swap and exchange failure
paths leave a consistent cache and file fallback.

## Host evidence

Run from the repository root:

```sh
python3 tests/models/mistral5/adapt_swap_test.py c++
python3 tests/models/mistral5/adapt_swap_test.py c++ --base --resize-model /tmp/main-model.cpp
python3 evals/2027-01-01/mistral5-expert-placement/resize_host.py /var/tmp/halo-cuda/p135/nvidia/cu13/include
```

- [Head](host/head.txt): passes. It covers shrink, lazy regrow, re-admission, swap, the duplicate-save error, failed
  placement with and without an old RAM copy, failed transfers in `admit_exchanged_slot`, and repeated shrink/regrow
  usable-slot counts.
- [Main](host/main.txt): fails. The swap sequence reports `cannot keep an evicted expert in RAM`; the stale-slot byte
  check fails `equals_file` because `0xEE` remapped backing was landed as expert bytes while `finish_adapt_swaps`
  returned true; `find_free_slot` usable slots stay zero after regrowth.
- [Resize fixture](host/resize.txt): the #276 shrink/regrowth checks still pass.
- [Main probe](main-probe.txt): the same failing server and converter modules fail identically on `107ff0c6` because
  this Python lacks `regex` and `pypdf`.

## CPU suite and server suite

Commands: `ctest --test-dir /mnt/build/m5-fix -L cpu -j 8 --output-on-failure` with
`TMPDIR=/mnt/build/m5-fix/verify-tmp`, and `python3 -m unittest discover -s serve/tests -t . -q`.

- [CPU ctest](ctest-cpu.txt) (old run, environment failure): 144 of 146 passed. `convert_tests` failed with four
  import errors for the missing `regex` module; `mistral5_conversation_store_test` hit its 180 s timeout writing to
  the shared disk. The same test passes alone in 49 s with `TMPDIR` on `/dev/shm` and passes on the origin/main build;
  see [conversation store](conversation-store.txt). A temporary timeout raise in `a7b61e82` was reverted by
  `d0a7ff12` so the engine and server sources stay identical to the measured binary.
- [Server suite](server-suite.txt) (old run, environment failure): 1266 tests, 6 failures and 24 errors, all missing
  `regex` or `pypdf` (plus `test_quoted_tool_tags` import). Invalid evidence: that Python lacked the test packages.
  Identical failures occurred on the origin/main source; see [main probe](main-probe.txt).

Valid rerun on `7cf5e402` with `/home/tcrypt/.venvs/halo/bin/python3` and `TMPDIR=/var/tmp`:

```sh
TMPDIR=/var/tmp /home/tcrypt/.venvs/halo/bin/python3 -m unittest discover -s serve/tests -t . -q
TMPDIR=/var/tmp /home/tcrypt/.venvs/halo/bin/python3 -m unittest discover -s tools/convert -p 'test_*.py' -q
```

- [Server suite (venv)](server-suite-venv.txt): 1275 tests, OK (skipped=8), 0 failures.
- [Converter tests (venv)](convert-tests-venv.txt): 258 tests, OK (skipped=1), 0 failures.

## GPU results

Run on aphotic with the RTX 4090 at 350 W, NemoChonk Nano 95B, binary commit `ac7e849d`, sha256
`80339c241d918b393c8ed40317d0d415907cdf5d0a40969074fe42f762ee69f1`. Raw files are in [gpu/](gpu/).

- Crash test, fixed binary ([crash-new.json](gpu/crash-new.json), [server-crash-new.log](gpu/server-crash-new.log)):
  requests 0-26 complete, 27 long prompts of 31.5-32.1k tokens, no error. Requests 27 to 29 were cut by a Berth drain
  at 23:35:50; request 27 returned 0 tokens with `length`, requests 28-29 got no response.
- Crash control, v0.6.0 ([crash-old.json](gpu/crash-old.json)): request 0 passed, request 1 failed with
  `cannot keep an evicted expert in RAM`.
- Two slots ([two-slots.log](gpu/two-slots.log), [two-slots-fix.json](gpu/two-slots-fix.json)): fixed binary 20 of 20
  rounds and 80 of 80 requests, both slots active in every round. v0.6.0 default (`two-slots-old.json`) passed 1 of 5
  rounds; v0.6.0 `--adapt-swaps 0` (`two-slots-old-adapt0.json`) passed 5 of 5 rounds (20 of 20 requests).
- Correctness ([correct-summary.txt](gpu/correct-summary.txt)): greedy token IDs on a fixed prompt, `--spec 0`,
  `--kv bf16`, 3 repeats fresh and post for fix-on, fix-adapt0 and old-adapt0: 0 token differences in every repeat and
  cross-arm pair, including after the same long prompts.
- Speed ([abccba-result.md](gpu/abccba-result.md), [abccba.log](gpu/abccba.log)): ABCCBA, fresh server per session,
  fixed placement, 640 output tokens. Medians before/after long prompts, tok/s: old v0.6.0 `--adapt-swaps 0` 31.0 /
  29.3; fixed default 75.2 / 80.6; fixed `--adapt-swaps 0` 30.4 / 31.1.

Limits: one card, one pack, one fixed prompt and spec-0 correctness comparison; no KLD quality run. The crash-new run
ended with a Berth drain, not a natural stop for requests 27-29. Requests 12-15 of the earlier parallel test failed on
an older mid-run binary and are not counted here.

Later branch commits after `ac7e849d` through `d0a7ff12` changed only tests and evals; the proof is
`git diff --stat ac7e849d..d0a7ff12 -- src include serve` (empty). Merging origin/main afterwards adds only commits
already on origin/main: serve #279, #280, #281 and the GDP kernel fix #285 (origin/main `25b88c58`). The swap-fix
source and the measured model/swapper code are unchanged from the `ac7e849d` binary.
