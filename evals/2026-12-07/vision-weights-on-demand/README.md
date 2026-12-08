# The image encoder's pinned copy, staged per request (`--vision-weights`)

Qwen3.8-Flash-Next UD-IQ3_XXS (`QFN-UD-IQ3_XXS-draft64.halo`) with its Qwen3-VL projector, RTX 4090 at 450 W, 62 GiB
host. `resident` is what `--vision` did before this change: the start makes the projector's page-locked copy once and
keeps it for the life of the process. `on-demand` has each `ENC` request open the model's `vision/mmproj` range, stage
its own pinned copy, upload, and end that copy once `attach` has returned. The projector is 869 MiB on this pack, which
the engine's `image encoder ready:` line reports. Both arms start the same unit with the same arguments; the
`vision-weights` key of the served config is the only difference.

## The alternating run, 2026-12-08

`steps.sh` ran the four phases in the order CONTRIBUTING §6 asks for, `resident`, `on-demand`, `on-demand`,
`resident`, one restart per arm, minutes apart. The engine is this branch's own build: `c14697a`, `bin/halocline`
sha256 `b53f483cef93abbd01abf9451330f014cf9a7eaab91d7faab96bea7e0179258f`, Release and sm_89, built by
`cmake --build build --parallel 8` and started by the usual user unit. Each phase's raw `measure.py` output is the file
named after it, and `abba-run-record.txt` holds the restart-to-ready time, the engine's own line naming the arm, the
engine's digest, the power limit and the load average of every phase.

```
resident   image encoder ready: 869 MiB of weights (held in pinned memory), an image borrows up to 1.55 GiB of expert-cache slots while it is read (1.3 s)
on-demand  image encoder ready: 869 MiB of weights (pinned per image, none between them), an image borrows up to 1.55 GiB of expert-cache slots while it is read (0.9 s)
```

### The process

`/proc/<pid>/status` and `/proc/meminfo` at idle, before any image of the phase. `abba-1-resident.txt` and
`abba-4-resident.txt` are the same arm on two restarts, and their idle RSS is 1,784 kB apart, which is what makes the
saving readable. Load average is the one-minute figure of the `before` snapshot.

| phase | arm | VmRSS at idle | RssAnon at idle | VmHWM at idle | MemAvailable at idle | load |
|---|---|---|---|---|---|---|
| 1 | `resident` | 50,193,424 kB | 44,178,696 kB | 50,193,424 kB | 11,071,784 kB | 10.47 |
| 2 | `on-demand` | 49,301,464 kB | 44,176,372 kB | 49,301,464 kB | 11,793,944 kB | 8.42 |
| 3 | `on-demand`, 20 images, same process as 2 | 49,540,940 kB | 44,388,212 kB | 51,315,056 kB | 11,517,396 kB | 7.83 |
| 4 | `resident` | 50,191,640 kB | 44,176,956 kB | 50,191,640 kB | 10,438,504 kB | 5.19 |

The idle saving is the projector: 891,960 kB, 871.1 MiB, between phases 1 and 2, and 890,176 kB, 869.3 MiB, between
phases 4 and 2. It is not anonymous heap that comes back: the two arms' `RssAnon` are 2,324 kB apart, while the rest of
RSS is 889,636 kB apart, 6,014,728 kB against 5,125,092 kB, which is the projector to within a MiB. The page-locked
copy is counted with the driver's mapping, not as heap. MemAvailable is the noisier of the two idle figures: the two
`resident` phases are themselves 618 MiB apart, because the page cache and the conversation traffic of the host differ
between them.

### The peak

VmHWM is a high-water mark, so the figure that matters is where it sits against the resting RSS of its own phase.

| phase | VmHWM after the encodes | above its own idle VmRSS |
|---|---|---|
| 1 `resident` | 50,432,668 kB | 233.6 MiB |
| 2 `on-demand` | 51,315,056 kB | 1,966.4 MiB |
| 3 `on-demand` | 51,321,892 kB | 1,739.2 MiB |
| 4 `resident` | 50,430,356 kB | 233.1 MiB |

Both `resident` phases rose 233 MiB during their two encodes, and `resident` allocates nothing for an image: its
`stage` and `unpin` read 0 ms. That rise is the rest of what the engine was doing at the time, and it is the same in
both phases, so it is the baseline to read the `on-demand` rows against. Subtracting it, staging the projector put
about 1.7 GiB on top of the resting RSS for the length of an image: the 869 MiB pinned copy plus roughly the same
again in the pack's file pages touched while reading the `vision/mmproj` range.

Against the other arm's peak, which is what decides an OOM: `on-demand` reached 51,315,056 kB where `resident`
reached 50,432,668 kB, 861.7 MiB higher; phases 3 and 4 give 870.6 MiB. So the flag gives 869 MiB back between images
and takes about the same again at the top of an image. This host had 10.3 to 11.8 GB MemAvailable throughout, so the
peak was never the limit here. On a host that is short, it is the moment to look at, and it is why `resident` is the
default.

Phase 3 is the check that the peak is not held: 20 fresh images on the process phase 2 had left running moved VmRSS
from 49,540,940 kB to 49,547,504 kB, 6.4 MiB, and VmHWM by 6.7 MiB. Nothing accumulates across requests.

### One image

One 448x448 PNG per request (the engine's line: 1 image up to 196 tokens; 253 tokens in the request per
`usage.prompt_tokens`), `max_tokens=1`, `temperature 0`, timing measured client-side against `/v1/chat/completions`.
Fresh images per phase: one that has already been encoded is answered from the encoded-image disk cache and never
reaches the encoder.

| phase | image 1 | image 2 |
|---|---|---|
| 1 `resident` | 564 ms | 481 ms |
| 2 `on-demand` | 938 ms | 852 ms |
| 4 `resident` | 723 ms | 604 ms |

Phases 1 and 2 are the adjacent pair, so they carry the arm difference: +374 and +371 ms. Those are the engine's own
`stage` and `unpin`, and nothing else in the line moves:

```
resident   decode 3 ms, stage 0 ms,   lend 0 ms, weights 34 ms, unpin 0 ms,  encode 7 ms,  refill 37 ms
resident   decode 3 ms, stage 0 ms,   lend 0 ms, weights 34 ms, unpin 0 ms,  encode 7 ms,  refill 37 ms
on-demand  decode 3 ms, stage 311 ms, lend 0 ms, weights 34 ms, unpin 63 ms, encode 8 ms,  refill 37 ms
on-demand  decode 3 ms, stage 301 ms, lend 0 ms, weights 34 ms, unpin 63 ms, encode 7 ms,  refill 37 ms
```

Phase 4 is the same arm as phase 1 and 123 to 159 ms slower, and every field of its line is slower too (`weights 43`
to `44`, `encode 10` to `11`, `refill 48`), not only the two new ones: the card was busy. Client-side timings carry
that, which is why the arm difference is best read from `stage` plus `unpin`: 364 and 374 ms in phase 2, 363 to 588 ms
across the 20 images of phase 3, whose first twelve ran at 363 to 368 ms and whose last eight ran with the engine
answering other traffic. `stage` is a read of the `vision/mmproj` range into a fresh pinned allocation and `unpin` is
the end of that allocation: file-backed pages and a `cudaHostAlloc`, not a kernel.

## The first run, 2026-12-07, and why it was measured again

`on-demand.txt` and `on-demand-20-images.txt` are the two `on-demand` phases of the first pass. They are kept as they
are. The pass also had two `resident` phases, and their raw output was not saved, so the numbers the pull request first
quoted had no file behind them; the tables above replace them. The build citation was wrong too: it named `45bd309` as
this branch's second commit, and that sha is not on the branch. It is local `main`, whose tree also carries the
staged-share verifier work (`include/halo/models/qwen4exp/decode/stage_rates.hpp` and the verifier files around it)
that is not on this branch, so that run measured a binary that is not this pull request's. That is worth more than the
sha being stale, and it is the second reason for the re-run above.

One more correction, of the same kind. The first commit's message says the host "sits under 1 GiB free at idle". That
is wrong for the machine measured here: MemAvailable is 10.3 to 11.8 GB across the four phases, and the file that
records the first run shows 9.5 to 10.4 GB while it ran. Nothing here supports a figure under 1 GiB, and it should not
have been written. The case for `on-demand` is the 869 MiB the projector costs between images, which is what the tables
measure.

## Reproducing

`steps.sh` runs the four phases and then the cpu suite with the engine down, and restores the served config and the
engine binary on any exit path. `python3 measure.py <seed-base> [count]` is one phase: the two `/proc` snapshots, the
client timing of each image, and the engine's encoder lines read from `GET /api/logs`. The arm is whatever the live
engine's config says, so a phase is one restart. The two `cpu-suite-*.txt` files are `ctest --test-dir build -L cpu`
(103 tests) twice, once while the engine serves and once with it stopped, and both are 103 of 103. The second is in the
record because the same command had failed an hour earlier against an engine that had been up since the previous
evening, on `file_expert_source_test` and its `cudaHostAlloc` staging buffer (`cannot allocate pinned memory`). A
freshly started engine answers it, `tools/verify.sh build` passes end to end with the engine serving, and the suite
passes with the engine stopped too, so nothing here depends on the engine being down.
