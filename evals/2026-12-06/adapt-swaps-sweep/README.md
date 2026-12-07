# adapt-swaps 48, 96 and 192 on the live 3-slot config

Measured 2026-12-06, 10:41 to 11:12 EST, on the host this engine serves from: one RTX 4090 at its 450 W limit
(`power.limit` 450.00 W, PCIe Gen4 x16: `max_link_speed` 16.0 GT/s, `max_link_width` 16), AMD Ryzen 9 7950X3D
(16 physical cores / 32 logical, SMT on, AVX-512), 62.4 GiB RAM. 23,432 to 23,434 MiB of 24,564 MiB in use through
every run. This is not the reference machine of `docs/internal/SPECS.md` (an i9-14900K at 350 W, no AVX-512).

## Question

The adaptive tier moves at most `--adapt-swaps` experts a round, or `kSatBoost` (4) times that when the previous round
was saturated (serve/tiers.cpp `xq_round`), and it holds `--adapt-swaps * kSatBoost` free places in the RAM copy to
receive the experts those moves evict (load/resident_load.cpp `set_spares`). One setting therefore sets the swap volume
and the staging RAM together. The serving engine's own lines had shown rounds of 205 to 281 swaps under load at the
default 96, so the question is whether moving more experts per round buys throughput. This follows
`evals/2026-12-06/cross-size-placement-abba`, which dropped cross-size placement: the alternative to placing experts
better is to move more of them.

## Config and command

The binary is `bin/halocline` sha256 `f0c6da113fd560d7c8debebd15f3d61bc8fd7988f63762af94965cdf11b621ca`, the build of
the repository's own code as it stood the previous afternoon (mtime 2026-12-05 15:47), with no local change in it. The
cross-size placement experiment in `../cross-size-placement-abba` added a room rule to this tree that same morning and
reverted it before these runs, and that record shows the revert left `src`, `include` and `tests` byte-identical to this
build. Each run is one fresh engine launch of the unit's own command line, started from a copy of `halo_config.json`
(recorded under `configs/`) that differs in two things only: the model path made absolute (the copy lives outside the
repo), and `"adapt-swaps"` added to the `engine` block as 48, 96 or 192. The unit itself is never edited. Order was 96,
96, 192, 192, 96, 48, 48, 96.

`scripts/halo_adapt_run.sh` takes the card from `halocline.service` under the same berth lease, the same CPU mask
(0-7) and the same state directories, waits for the RAM the unit let go of to return (a launch taken at once sizes a
smaller cache and measures a different thing), refuses to bench unless the engine reports the same `expert cache N
slots` as the other arms, runs `tools/bench/engine_bench.py --url http://127.0.0.1:9931 --tests community` once, and
starts the unit again on every exit path. It asks for a one-token completion through `halo_ready.py`, which it looks for
at `/var/tmp/halo_ready.py`; the file is in `scripts/` here.

Every measured launch reported `expert cache 6967 slots, 13.29 GiB of VRAM`. The RAM copy reads `resident 37.20 GiB`
at 48, `37.56 GiB` at 96 and `38.29 GiB` at 192: the same experts in all three, with the free places on top. The place
counts are 196, 384 and 768 - `adapt-swaps * kSatBoost` split by blob size in proportion to the layers of each size,
floor 8 per size, which is why 48 gives 196 rather than 192.

## Result

| run | adapt-swaps | conv tok/s | struct tok/s | prose tok/s | decode_tps | prefill 16K | prefill 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48-1 | 48 | 149.2 | 247.5 | 154.8 | 217.1 | 3104 | 4166 |
| 48-2 | 48 | 145.2 | 246.4 | 157.5 | 215.0 | 3069 | 4163 |
| 96-2 | 96 | 146.6 | 253.5 | 161.6 | 221.4 | 3047 | 4162 |
| 96-3 | 96 | 147.0 | 253.1 | 161.2 | 221.2 | 3026 | 4162 |
| 96-4 | 96 | 147.1 | 252.3 | 152.6 | 218.4 | 2886 | 4163 |
| 192-1 | 192 | 145.9 | 249.2 | 160.0 | 216.7 | 3000 | 4157 |
| 192-2 | 192 | 146.1 | 245.4 | 152.9 | 212.2 | 2919 | 4161 |

| setting | decode_tps | struct | prose | conv | prefill 16K | prefill 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 (2 runs) | 216.05 | 246.93 | 156.14 | 147.21 | 3086.6 | 4164.5 |
| 96 (3 runs) | 220.31 | 252.98 | 158.48 | 146.89 | 2986.6 | 4162.3 |
| 192 (2 runs) | 214.46 | 247.29 | 156.46 | 145.98 | 2959.3 | 4158.8 |

Against the default, decode fell 1.9% at 48 and 2.7% at 192, and every run of both arms is below every 96 run. The
struct request, the same 7,230 tokens in every run, gives the tightest reading: 246.4 to 247.5 at 48, 252.3 to 253.5 at
96, 245.4 to 249.2 at 192. The three 96 runs sit within 3.0 tok/s of each other, so the spread between settings is
larger than the spread within one.

One run at 96 is excluded: `halo-adapt-96-1.json`, the first of the day at 10:41, came in at 102.1 decode with conv
66.1 and struct 104.0 while its own prose (155.7) and both prefill sizes were normal. The identical repeat four minutes
later gave 221.4. No cause was found for it; the raw file is kept here rather than dropped.

## What the extra swaps bought

The `struct` request of each run, from the engine's own lines:

| run | free places | hit rate | swaps into VRAM | deferred (no free RAM place) |
| --- | ---: | --- | ---: | ---: |
| 48-1 | 196 | 88.0% (3333916 / 3790560) | 28701 | 21 |
| 48-2 | 196 | 87.9% (3340712 / 3801600) | 28941 | 20 |
| 96-2 | 384 | 88.5% (3346046 / 3781920) | 32677 | 2 |
| 96-3 | 384 | 88.4% (3344164 / 3782400) | 32850 | 2 |
| 192-1 | 768 | 88.6% (3426696 / 3866880) | 35519 | 0 |
| 192-2 | 768 | 88.5% (3456866 / 3905760) | 35605 | 0 |

The volume follows the setting: 28.9k, 32.8k, 35.6k swaps, +23% from 48 to 192, and the deferrals move as the pool
predicts (21 and 20 at 196 places, 2 at 384, 0 at 768). The hit rate does not: 87.95%, 88.45%, 88.55%, less than a
point apart while decode at both ends is about 2% below the middle. Above the default the extra copies are churn -
serve/rank_swaps.inc breaks the equal-size pass at the first pair whose gain falls under `kMainBar` (1.5), so what a
round moves is decided by that floor, and a larger ceiling does not find better candidates, only more of the same
marginal ones. Below the default the pool starts refusing places, which is why the 48 runs defer about twenty swaps a
request the other settings land.

## Not measured

No 64, 128 or 256 point. The curve is flat and negative on both sides of 96 by 2 to 3%, so a finer sweep was not run.
No KLD or greedy-identity run: placement decides which experts the GPU holds, and with adaptation on, output is not
bit-identical run to run at any setting (`docs/configuration/adaptive.md`). The 0.26 to 0.36 ms per window the swap
rounds cost (the engine's `halo batch adapt` line, against windows of 45 to 60 ms) is host time only; the copy time on
the link was not measured.

## Caveat

The agent session driving this test is itself served by this engine, so its traffic shares the card. During a bench run
the session is blocked waiting on the tool call and generates nothing; what it does generate falls between runs, and
the conversation it carries is restored into a slot at each fresh launch. That is the same for every run of every arm,
and it is why the repeated struct request carries the comparison.

## What was serving when this record closed

`halocline.service` unchanged: the flag absent, so the engine's default 96, with the `f0c6da11` binary (unit active with
0 restarts, the engine's `argv` holding no `--adapt-swaps`). Nothing in this test changes configuration: the three arm
configs are recorded under `configs/` beside this file and were never installed.
