# Four-slot turn routing

The CPU replay checks slot choice near the context limit. The [GPU screen](#four-client-gpu-screen-run-260) measures shorter retries on a combined local build. It is not a benchmark of this change in isolation.

## Reproduce from the repository root

Run the historical control block in a checkout of `4fdc1a95a4178218e38a416318157bb71f43d1f8`. It uses the previous `slot_meets` signature. Run the candidate block in the current checkout. Use a separate configured Release build with `BUILD_TESTING=ON` in each checkout. The replay links the shared serving library. Its synthetic IDs need no model, tokenizer or GPU. Compile the two control translation units from upstream ahead of the archive. The control replay must exit 1 on the matching and checkpoint assertions. The candidate must exit 0.

```sh
d=evals/2026-12-12/four-slot-routing
base=4de8705fd41afe78f46cfb2faa240445eb1656ea
cmake --build build --target halocline -j 2
{ git show "$base:src/program/serve/prompt_handles.cpp" && git show "$base:src/program/serve/runtime.cpp"; } | \
  c++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -Isrc/program/serve -Iinclude -isystem /opt/cuda/targets/x86_64-linux/include \
  "$d/replay.cpp" -x c++ - -Lbuild -L/opt/cuda/targets/x86_64-linux/lib -lserve_shared -lgrammar -ltokenizer \
  -ltiers -lcore -lmodel_file -lplatform -lcudart -o build/slot-replay-red
build/slot-replay-red
```

```sh
d=evals/2026-12-12/four-slot-routing
c++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -Iinclude -isystem /opt/cuda/targets/x86_64-linux/include \
  "$d/replay.cpp" -Lbuild -L/opt/cuda/targets/x86_64-linux/lib -lserve_shared -lgrammar -ltokenizer \
  -ltiers -lcore -lmodel_file -lplatform -lcudart -o build/slot-replay
build/slot-replay
.venv/bin/python -B "$d/route.py" build/slot-replay
```

Control stdout:

```text
PMATCH 1 0:261775 0:261775 0:261775 0:261775
PMATCH 2 0:261775 0:261775 0:261775 0:261775
PMATCH 3 0:261775 0:261775 0:261775 0:261775
PMATCH 4 0:261775 0:261775 0:261775 0:261775
```

Candidate stdout, then `route.py` with the zero matrix as control:

```text
PMATCH 1 250271:261775 0:261775 0:261775 0:261775
PMATCH 2 0:261775 250271:261775 0:261775 0:261775
PMATCH 3 0:261775 0:261775 250271:261775 0:261775
PMATCH 4 0:261775 0:261775 0:261775 250271:261775
zero control unbound 24 bound 96 out of 96
replay unbound 96 bound 96 out of 96
```

Each row represents a 250276-token prompt with a changed tail. Each pair is matched:held. `ProcessEngine.pick_slot` sees all 24 arrival orders, with each chosen slot busy for the rest of the order. The count measures selection of the original slot, not reused tokens. Restore can also copy another slot's checkpoint. Session ownership still takes priority. The replay exercises a turn and a periodic save at the same position. The replay tests `touch_check`. It does not measure how often collisions happen in traffic.

## Isolated routing check

Runs 422 and 423 used `4de8705` and `e8d9796f` respectively. Only the routing patch differed between engines.
Both used the A3B pack and profile below on an RTX 4090 at 450 W. The worker called `screen.exercise` against
each server with the same four unbound retries in reverse order. The following settings were common to both:

```text
--parallel 4 --slot-full-context --vision off --kv int8 --max-context 262144 --kv-resident 20480
--prompt-cache 2 --prompt-cache-every 8192 --prefill auto:32768 --prefill-cpu-share 0.6 --spec 8
--resident-experts --expert-profile data/profiles/qwen4exp-40x256.prof --expert-cache 4096
--adapt-swaps 0 --resident-budget-gib 25
```

Selected `report` fields in prompt order. Unique retained depths identify slots. Fresh input is the sum of
`prompt_tokens - reused` for prompts of 24462, 24497, 24532 and 24567 tokens.

```text
run  slots    reuse                    fresh  engine SHA-256
422  3,2,1,0  0,0,24527,24562          48969  7f757afadeafeabedc38953622b5568e36df29724cbf2efb6236a65894e0320a
423  0,1,2,3  24457,24492,24527,24562     20  0568d17321e2cd66838d1948b830c21eef2add38154d0095f2d1810a01653642
```

All four replies matched the output hashes below and stopped naturally in both runs. This checks routing only.
The timings below belong to the combined build comparison.

## Four-client GPU screen, run 260

One control launch followed by one candidate launch in an exclusive lease on an RTX 4090 at a 450 W limit. Both used `Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo` and the same Python server. The control was the installed executable. The candidate combined the routing change with local FP16 batch support and reporting changes. This screen predates the Python slot attribution fix. Slot IDs below come from unique retained depths, not history labels.

```text
SHA-256                                                           input
65c865d5cf6857de1f6f4c1c216cdbb71317308ec79079872d252f96c4737663  control
3677e9ccc4df6027e8e59bf73f787c3d12819d3fa6dc8cd5d0833baef39fac65  candidate
3eaaef621e81c024a6896a0db44ffe1778c1b2716fc46b2a5324d1b522e71ead  data/profiles/qwen4exp-40x256.prof
```

The private worker ran `python -B -m serve.server --engine-bin BIN --config halo_config.json --host 127.0.0.1 --port 19931 --expert-profile PROFILE --expert-cache 4096 --adapt-swaps 0 --resident-budget-gib 25` per arm. It called `screen.exercise` only on the isolated endpoint. To test the HTTP client without a GPU, run `CUDA_VISIBLE_DEVICES=-1 .venv/bin/python -B -m evals.2026-12-12.four-slot-routing.screen`. The fake engine replies `ok, done.` instead of numbers, so `valid: false` is expected there.

Both launches delivered four 262144-token FP16 slots, 20480 resident cells per QSA layer, spec 8, prompt cache 2, interval 8192, 4096 expert slots, 25598 MiB host arena and 15 pool workers. Both PCIe probes reported 26.8 GB/s. No expert capacity changes or final SSD spill occurred.

`screen.py` primed slots 0 to 3 serially with distinct sessions and five output tokens each (`length`, excluded). Four clients retried without session IDs, in reverse order at 80 ms intervals. Depths include the template. Each timed reply copied its 100 numbers exactly, used 400 tokens and ended with `stop` before the 640-token cap. Text hashes matched across arms.

```text
prompt  slot A/B  reused A/B   prompt_ms A/B  ttft_s A/B   output SHA-256
24462   3/0       0/24457      5532.5/122.7   11.11/0.40   7ef5184311916c83724c6be34bbc270e8893309186330026b478974c87e34a4a
24497   2/1       0/24492      5168.2/106.0    5.50/0.31   7e55bc5be2772331cc41e05b58075fbff40958f4b4f0bcd2c2d7b528e603c597
24532   1/2       24527/24527   162.0/106.2    0.32/0.22   fc4e1760d902c1da903ffe6e5962110806710cdd2b116d458ac3490802a1cc55
24567   0/3       24562/24562    57.5/3.0      0.11/0.05   ff0367554b659c5fe4c41b36405ee37141057ca1f666316871f783a4afc59b78
```

Selected stdout from `260.log`, A then B:

```text
report {"wall": 16.314086747006513, "total": 1600, "last_first": 11.350468309014104, "common": null, "order": [3, 2, 1, 0], "slots": [3, 2, 1, 0], "reuse": [0, 0, 24527, 24562], "valid": true}
halo batch: slot 3 gave back 24562 tokens of this conversation (its turn checkpoint) in 57.3 ms
halo batch: slot 2 gave back 24527 tokens of this conversation (its turn checkpoint) in 57.1 ms
halo batch: overlapped prompt read: 51 windows (89.3 ms avg, 157 ms max) beside 2 chunk jobs run between windows (10.8 ms avg, 12 ms max)
halo batch: overlapped prompt read: 63 windows (85.8 ms avg, 184 ms max) beside 2 chunk jobs run between windows (10.8 ms avg, 12 ms max)
report {"wall": 11.470791216008365, "total": 1600, "last_first": 0.640354939037934, "common": {"first": [417463.771889729, [1, 5, 11, 24]], "last": [417474.047812565, [374, 379, 386, 398]], "n": 197, "seconds": 10.275922835979145, "advances": [373, 374, 375, 374]}, "order": [3, 2, 1, 0], "slots": [0, 1, 2, 3], "reuse": [24457, 24492, 24527, 24562], "valid": true}
halo batch: 201 windows, avg 7.96 rows, 55.12 ms/window = run 50.40 (CUDA0 GPU-reach wait 17.81 + CPU experts 31.97) + commit 0.01 + emit 0.01; per layer-window: CPU experts 13.73, VRAM hits 25.54, PCIe 0.00; 140.9 rows/s over 11349 ms of wall time (admissions included)
halo batch spec: 2.03 tokens/window/slot (3.91 slots/window, 7.96 rows/window), drafts 805 accepted of 814, draft 4.70 ms/window (1.20 ms/slot-window), 140.1 tokens/s
```

Arm A recovered two checkpoints across slots but reread two prompts. Arm B kept all four local. Fresh input (`prompt_tokens - reused`, excluding internal readmissions) fell from 48969 to 20. Group wall fell 4.843 s (29.7%). The 1600 outputs divided by client wall give 98.1 and 139.5 tokens/s, including admission. Only arm B showed simultaneous four-slot progress: 1496 tokens over 10.276 s, or 145.6 tokens/s.

Host VM deltas cover replay to settle. `read_bytes` is for the native process. RAM minima are sampled MemAvailable in MiB.

```text
pswpin pswpout pgscan_direct pgscan_kswapd read_bytes  load_min primes_min           replay_min max_gap_s
54     0       0             297166        3579904     6940     6900/6964/6963/6964  6797       0.202
142    523     0             856           1585152     6976     6990/7029/7028/7087  6944       0.203
GPU C before/after   one-minute load before/after
45.05/57.24          0.52/4.94
51.50/55.73          4.55/7.16
```

The screen is one synthetic run at about 24.5K tokens per slot, with one launch order.
