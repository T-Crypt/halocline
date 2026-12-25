# Saturated draft queues

This checks repeatability on `9ad547b`, not identity against another build. Both processes used the same Flash-Next pack and profile. The SSD supplied some experts. These runs do not measure a speed gain.

The [first](first.txt) and [second](repeat.txt) transcripts contain the complete stdout through the final `BDONE`. Both processes admitted slots 0 through 7 in order before the first `BT`. Slot 0 emitted one `T` during admission. Each of the next 40 windows emitted one token per slot. Slots 6 and 7 finished in window 40.

`src/models/qwen4exp/serve/batch.cpp` emits one `BT` per active slot per window. The first 39 windows left all eight slots active. That reaches the stagger condition with MTP enabled. The trace does not count individual flush calls. `tests/program/batch_draft_budget_test.py` checks those decisions separately with simulated device calls.

Each process accepted 30 of 41 offered drafts. The two processes produced the same 464 tokens by slot and the same batch row sizes. Each reported 575 GPU slots, a 32767 MiB host arena and 9995 spilled experts. This does not rule out variation on other prompts or on the previous build.

The same prompt did **not** produce identical replies across slots. In each run, slot 0 differed from slots 1 through 5 at positions 61 and 63 (one-based). The earlier position had token 19060 versus 8649. The later position had 77895 versus 46578. Slots 6 and 7 stopped before those positions. Slot 0 starts with a solo token, so these slots did not follow identical schedules.

## Replay

Run `sh steps.sh` in this directory. It checks the saved traces without a model. See [run-record.txt](run-record.txt) for the launch and [device.txt](device.txt) for the segmented tests. The device tests check GDN and attention separately, not the scheduler.
