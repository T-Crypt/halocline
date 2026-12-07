# Cross-size expert placement, ABBA on the live 3-slot config

Measured 2026-12-06, 09:37 to 09:49 EST, on the host this engine serves from: one RTX 4090 at its 450 W limit
(`power.limit` 450.00 W, PCIe Gen4 x16: `max_link_speed` 16.0 GT/s, `max_link_width` 16), AMD Ryzen 9 7950X3D
(16 physical cores / 32 logical, SMT on, AVX-512), 62.4 GiB RAM. 23,462 to 23,464 MiB of 24,564 MiB in use through
every run. This is not the reference machine of `docs/internal/SPECS.md` (an i9-14900K at 350 W, no AVX-512): none of
its figures transfer here, and none of these figures transfer to it.

The candidate added a room rule (an adaptive swap may take a slot with room for its blob) and a cross-size `rank_fit`
pass after the equal-size pass; both were measured here and then dropped, so no commit of theirs is on `main` and the
candidate exists only as the binary in the table below. The control is the build that was serving before this
test.

| build | sha256 | where |
| --- | --- | --- |
| control | `f0c6da113fd560d7c8debebd15f3d61bc8fd7988f63762af94965cdf11b621ca` | `bin/halocline`, mtime 2026-12-05 15:47, kept as `/var/tmp/halocline-control-dec5.bin` |
| candidate | `3a51523bd6fcd34e1f8bb5e6667988019556632a89f9e27db00b17d9ed6311d5` | `build/upstream-stage/bin/halocline`, built 2026-12-06 09:18 from the tree with the room rule and the cross-size `rank_fit` pass |

## Config

The unit `halocline.service` as it normally runs, unchanged by this test: pack `models/QFN-UD-IQ3_XXS-draft64.halo`
(Flash-Next UD-IQ3_XXS with the 65,536-token draft head), `parallel: 3` from `halo_config.json` with
`slot-full-context: true`, `--max-context 262144`, `--kv int8`, `--kv-resident 32768`, `--spec 8`,
`--resident-experts`, `--prefill-cpu-share 0`, `--vram-reserve-mib 1000`, `--ram-reserve-mib 0`, `--prompt-cache 3`,
`--prompt-cache-every 8192`, `--short-read 64`, `--prefill auto:4096`, `--vision`, `--grammar on`, GPU 0.
Adaptive defaults: `adapt-every 1`, `adapt-swaps 96`, `adapt-decay 0.85`.

## Command

Each run is a fresh engine launch of one build, then the community workload once:

```sh
bash scripts/halo_swap.sh <build>            # stop halocline.service, install that build, start it, wait for a completion
python tools/bench/engine_bench.py --url http://127.0.0.1:9931 --tests community --out <run>.json
```

Order was control, candidate, candidate, control. `scripts/halo_swap.sh` starts the unit on every exit path, and
readiness means a one-token `POST /v1/chat/completions` answered (20.5 to 21.8 s after each `systemctl --user start`).
`scripts/halo_gpu_tests.sh` is how the three gpu-labelled cache tests were run before the ABBA, on the same lease:
`expert_cache_per_layer_test`, `file_expert_homes_test` and `file_expert_repin_test` all passed (1.23 s of tests).

## Result

| run | build | conv tok/s | struct tok/s | prose tok/s | decode_tps | prefill 16K | prefill 64K |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control-1 | control | 129.1 | 255.7 | 144.8 | 211.4 | 2956 | 4213 |
| candidate-1 | candidate | 145.6 | 221.1 | 143.8 | 196.2 | 3035 | 4209 |
| candidate-2 | candidate | 141.2 | 224.5 | 139.5 | 196.9 | 3023 | 4210 |
| control-2 | control | 146.4 | 252.4 | 153.8 | 216.5 | 2983 | 4215 |

Decode fell 8.1% (means 213.95 to 196.55 tok/s), and every candidate run is below every control run. The loss is in the
long generation: struct, the same 7,230 tokens each run, went 255.7 and 252.4 down to 221.1 and 224.5, a 12.3% fall,
with the two runs of each build one point apart. Prose fell 5.1%. conv is not a signal here: the control's own two runs
are 129.1 and 146.4 apart. Prefill at 16K rose 2.0% and at 64K did not move.

## Why, from the engine's own lines

The `struct` request of each run, quoted from `/home/sam/.cache/halo/16caf27b2465431f/engine.log`:

| run | decode | hit rate | swaps into VRAM | deferred (no free RAM place) |
| --- | ---: | --- | ---: | ---: |
| control-1 | 255.2 | 88.8% (3360160 / 3785760) | 32028 | 2 |
| candidate-1 | 220.7 | 85.6% (3244650 / 3792000) | 25898 | 29993 |
| candidate-2 | 224.1 | 86.3% (3321046 / 3850080) | 26742 | 29773 |
| control-2 | 251.9 | 88.5% (3361008 / 3795840) | 33044 | 12 |

The candidate plans far more swaps than the swap machinery can carry out and defers almost all of the difference, so
fewer swaps land (32028 and 33044 down to 25898 and 26742) and the VRAM hit rate is 2 to 3 points lower. The prose and
conv requests show the same shape (26521 and 26267 deferred for the candidate against 7 and 21 for the control).

Two code limits meet there, and only one of them is about the plan's length. A round executes at most `--adapt-swaps`
swaps, or `kSatBoost` times that when the previous round was saturated (serve/tiers.cpp `xq_round`), and the RAM copy
holds `--adapt-swaps * kSatBoost` free places for them (load/resident_load.cpp `set_spares`): 96 and 384 at this unit's
setting, matching the start-up line "384 free places for the adaptive swaps (4 blob sizes, 749 MiB)". The places are
split by blob size in proportion to the number of layers of each size, floor 8, and `FileExpertSource::spare_take`
matches a place by exact size, because a swap of one blob size takes a place of that size and gives one of the same size
back. Cross-size pairing breaks that balance: the victim it evicts is of the roomier slot's size, so the round's demand
concentrates in size classes the pool under-provisions, and `spare_take` returns nullptr for the rest. That is what the
deferred column is. The uncapped extra pass (serve/rank_swaps.inc `rank_swaps` calls `rank_fit` with `kAnyRoom`) plans
past even the corrected demand, so the round truncates it at the cap.

## Not measured here

No KLD or greedy-identity run. Placement changes which experts the GPU holds, and the output of a held expert is the
same either way, but a different placement means a different CPU and GPU mix, so with adaptation on, output is not
bit-identical run to run in either build (`docs/configuration/adaptive.md` says so already).

## Caveats

The agent session driving this test is itself served by this engine, so its own traffic shares the card and routes
experts between each fresh launch and the bench run. That happens in every run, of both builds, and it is why the
struct request, repeated within 3.4 tok/s, carries the comparison rather than conv.

`evals/2026-12-03/compatible-expert-placement/` measured slot sharing on this pack at +6.17% and +4.99% for about 62K
and about 259K prompt tokens per slot, on engine revision `5a4c144b`. That is not this build and not this config; it
does not predict the numbers above.

## What was serving when this record closed

The control build `f0c6da11`, since the last run of this test left it in place: `/proc/217652/exe` hashes to it and the
engine's argv is the unchanged 3-slot config above. The candidate is not deployed.
