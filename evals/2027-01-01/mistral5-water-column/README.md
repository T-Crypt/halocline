# Mistral 5 glass-box water column

Branch `rel/0.6.2` at `7b4c3c04`. Relevant commits: `686c1725` (writer and page fields), `e823ba58` (mutex snapshot
and platform mapping), `8935e933` (idle sampler under `run_mu`, `Session::init` lock), merged from
`feat/m5-water-column`. The version string stays 0.6.1; see [the 0.6.2 draft changelog](../../../docs/changelog/0.6.2.md).

The Mistral 5 writer shares the telemetry page mapping, viewer gate, rate limit and sampler thread through
`include/halo/core/telemetry_writer.hpp`. It publishes a fixed 29 x 512 snapshot at a decode boundary under `run_mu`
with 28 target MoE layers plus MTP ordinal 28. Page fields `flags` bit 0, `mtp_layer`, `slots_inflight` and
`inflight_cell[252]` use the old header padding without moving offsets. Cells come from VRAM slots, `has_resident`
RAM copies and `expert_usage`; fields without Mistral 5 meaning stay zero. The console deck marks in-flight cells,
labels the MTP layer and shows non-exported fields as not available.

## Swap fix interaction (review)

The merged swap fix and telemetry code share `slot_expert`, `slot_layer`, `adapt_jobs_` and `vrefill_pending`.
- Telemetry snapshots and `telem_fill_start_mask` run under `run_mu`; the sampler reads only the finished snapshot.
  There is no data race with a swap, shrink or regrow.
- `telem_fill_start_mask` requires `slot_of(l, e) == slot`; `telem_capture_snapshot` fills `sn.res` from a backed
  slot without that check. Current state after the swap fix is consistent, but the extra check would match the start
  mask and the victim guard.
- `slots_inflight` counts `slot_expert == kPendingExpertSlot` (swap victims and refill slots). `inflight_cell` adds
  the incoming `job.layer/job.expert` and `vrefill_pending` entries, but not the evicted `job.old_layer/job.old_expert`
  while `save_old` copies it to RAM. After the swap fix that old expert is pending and absent from VRAM/RAM during the
  flight, so it is shown neither resident nor in flight. A follow-up should add it when `job.save_old` is set.

## Host evidence

Run from the repository root with `/home/tcrypt/.venvs/halo/bin/python3` and `TMPDIR=/var/tmp`:

```sh
/mnt/build/rc062/telemetry_m5_test
/mnt/build/rc062/telemetry_shm_test
tools/check_platform_boundary.sh
/home/tcrypt/.venvs/halo/bin/python3 -m unittest console.tests.test_console -q
/home/tcrypt/.venvs/halo/bin/python3 -m unittest discover -s tools/convert -p 'test_*.py' -q
/home/tcrypt/.venvs/halo/bin/python3 -m unittest discover -s serve/tests -t . -q
ctest --test-dir /mnt/build/rc062 -L cpu -j 6 --output-on-failure
PYTHON=/home/tcrypt/.venvs/halo/bin/python3 tools/verify.sh /mnt/build/rc062
```

| Check | Result | Log |
| --- | --- | --- |
| `telemetry_m5_test` | ok; capture cost median 47 us, p99 80 us, max 86 us | [host/telemetry_m5_test.txt](host/telemetry_m5_test.txt) |
| `telemetry_shm_test` | ok | [host/telemetry_shm_test.txt](host/telemetry_shm_test.txt) |
| platform boundary | ok | [host/platform-boundary.txt](host/platform-boundary.txt) |
| server suite | 1277 tests, OK (skipped=8), 0 failures | [server-suite.txt](server-suite.txt) |
| converter tests | 258 tests, OK (skipped=1), 0 failures, 119 s | [converter-tests.txt](converter-tests.txt) |
| console tests | 61 tests, 1 failure under load; the failed test passes alone | [console-tests.txt](console-tests.txt), [host/console-single.txt](host/console-single.txt) |
| CPU ctest | 147 tests, 145 passed; `mistral5_conversation_store_test` and `convert_tests` timed out under shared load | [ctest-cpu.txt](ctest-cpu.txt) |
| `tools/verify.sh` | all checks pass except `cpu suite (ctest -L cpu)`: `mistral5_conversation_store_test` timed out under load; see [verify.txt](verify.txt) | [verify.txt](verify.txt) |

Build: `/mnt/build/rc062/build.log` and `build-resume.log` (exit 0, 419 and 146 targets), test build
`/mnt/build/rc062/build-tests.log` (536 targets, exit 0). Binary:
`/mnt/build/rc062/bin/halocline` sha256 `b8fc2bd4480dddf5c8fbab7abcc1c025cfd1ba97fae37802c7817aee17f493b6`.

The console failure under load was `FailedStartCase.test_the_card_names_the_engines_reason` waiting for a failed
start (`exited with code None` instead of code 78); the test passes alone on this branch and on origin/main
`107ff0c6`. The converter failure in ctest was a 300 s timeout; the same tests pass alone in 119 s, and the converter
source is unchanged from origin/main `107ff0c6`; the same tests pass on origin/main source in 69 s
([converter-main.txt](converter-main.txt)). The conversation store timeout was `mistral5_conversation_store_test`;
it passes alone with 1924 checks and the test source is unchanged from origin/main (`107ff0c6`); the previous
origin/main run passed in [mistral5-swap-reliability/conversation-store.txt](../mistral5-swap-reliability/conversation-store.txt).
Logs: [conversation-store.txt](conversation-store.txt), [ctest-cpu.txt](ctest-cpu.txt).

## GPU result, 2027-01-02

RTX 4090 at 350 W, release candidate `de37a54c`, binary sha256
`ddac86970cc7e3c0454f6317befd8948d928d899672bad885cd7b1268915c641`. Script: [gpu-run.py](gpu-run.py). Raw values:
[gpu-results.json](gpu-results.json), [gpu-page-mistral5.json](gpu-page-mistral5.json),
[gpu-page-qwen.json](gpu-page-qwen.json).

| Check | Mistral 5 | Qwen3.8-Flash-Next |
|---|---|---|
| Resident cells against `slots_live` | 4,296 of 4,296 | 7,260 of 7,260 |
| Most experts in flight | 32 | not written by this engine |
| Torn reads in two minutes | 0 of 1,197 | 0 of 1,197 |

The raw file marks `resident_cells_equal_slots` as false for both models, and `all_pass` as false. That check compared the
page with the slot count at load (4,918 for Mistral 5). The KV cache took slots after that, so `slots_live` is the correct
reference. `inflight_above_0` is also false for Qwen, because the Qwen writer has no in-flight cells.

Decode for 640 tokens in the order no viewer, viewer, viewer, no viewer: 42.0, 73.1, 74.2, 69.8 tok/s. The first run had a
cold expert placement. The two gaps in the host review above (`inflight_cell` without the evicted expert, and the missing
slot check) are corrected in this branch and have host tests. Not checked: the drawing in a browser.
