# Mistral 5 adaptive swap reliability

Base: `107ff0c6954ec1885970a2fda50bfec1cc302f5d` (v0.6.1). Branch: `fix/m5-reliability`.
The fix spans commits `ab82528e`, `c27d1ac3`, `83210dde`, `ac7e849d`, `a7b61e82`, `bdbb89d8`.
The [model diff](model-fix.diff) is `git diff 107ff0c6..HEAD -- src/models/mistral5/model.cpp`.

`m5-gpu` reproduced the live failure on v0.6.0: request 3, a 31670-token prompt, `mistral5: adaptive expert swap failed:
cannot keep an evicted expert in RAM`. With `--adapt-swaps 0`, 10 of 10 requests passed. This eval is host evidence only;
the [GPU result is pending](#gpu-result-pending).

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
  see [conversation store](conversation-store.txt). The fixture timeout was raised to 180 s in `a7b61e82`.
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

## GPU result pending

The GPU repro on the built binary has not run; the operator has the card. The binary and hashes are in
`/mnt/build/m5-fix/READY.txt` (commit `ac7e849d`; later commits change only tests, CMake test timeout, and this eval).
