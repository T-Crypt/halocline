# Decode routing headroom, 2026-12-06

What the decode expert cache could reach at the capacity it already has, measured on a real routing trace, and the
proposal that follows. Every figure names where it came from. The host this engine serves from throughout: RTX 4090 at
its 450 W limit (PCIe Gen4 x16, `max_link_speed` 16.0 GT/s, `max_link_width` 16), AMD Ryzen 9 7950X3D (16 physical
cores / 32 logical, SMT on, AVX-512), 62.4 GiB RAM. Not the reference machine of `docs/internal/SPECS.md`, which is an
i9-14900K at 350 W with no AVX-512.

## What was captured

- `scripts/halo_route_trace.sh` ran `halocline-bench -t conv,struct,prose --seed 7` against the engine with
  `--dump-routing`, engine flags copied from the live engine's `/proc/<MainPID>/cmdline`. The engine came up with
  `expert cache 8013 slots, 15.26 GiB of VRAM` and reported per fixture `decode expert cache hit rate`: 88.8%
  (558,200 / 628,320 lookups), 91.9% (3,479,542 / 3,787,200), 91.9% (670,897 / 730,080) - combined 91.5%.
  Its rows: conv 186.3 tok/s (accept 70.1%, draft 2.15), struct 348.9 (90.5%, 6.81), prose 180.5 (64.5%, 1.99).
- The trace: `scripts/halo_trace_scan.py` reports 516,624 records, k = 10, all 48 layers with 10,763 token-rows each,
  5,166,240 routed lookups. The counters above cover 5,145,600 of them; the trace carries 43 more token-rows.
- Distinct (layer, expert) pairs routed in the trace: 23,468 of the model's 24,576.
- The artifact is `build/upstream-stage/bin/halocline`, sha256 4291436aacb0fbb024b30a3d77e8413fe4474d08b1e86bbc55d88c167149ee04,
  built from the tree whose startup probe drives the link before timing it (`probe_pcie_h2d_gbps` in
  `src/models/qwen4exp/load/helpers.cpp`); its own stamp reads `build f9bde41571` because the build ran before that
  change was committed.

## The replay, and what validates it

`scripts/halo_headroom.py TRACE data/profiles/qwen4exp-48x512.prof 4096,6696,8013,12000,16384,24576`, one global
slot cache keyed by (layer, expert), denominator all routed lookups.

| slots | profile seed, static | LRU from that seed | Belady from that seed |
| ----: | -------------------: | -----------------: | --------------------: |
|  4096 |              25.00 % |            65.55 % |               85.00 % |
|  6696 |              36.51 % |            80.41 % |               94.08 % |
|  8013 |              41.89 % |            90.94 % |               96.35 % |
| 12000 |              57.94 % |            97.91 % |               99.13 % |
| 16384 |              74.41 % |            99.39 % |               99.71 % |
| 24576 |             100.00 % |           100.00 % |              100.00 % |

- Validation: at that run's 8013 slots LRU gives 90.94% where the same run's engine measured 91.5% combined, so the
  replay reads the sequence the way the engine does, about half a point pessimistic.
- At the live capacity (6696 slots, `expert cache 6696 slots, 12.78 GiB of VRAM` in the serving log) the engine
  measures 81.5% (571,237 / 701,280) and 81.3%; the replay's LRU at 6696 gives 80.41%.
- The profile seed is worth nothing to a policy that moves freely: LRU from empty 80.38% against 80.41% from the seed.
  It matters only because moves are budgeted.

## Where the loss is

`scripts/halo_thrash.py TRACE data/profiles/qwen4exp-48x512.prof 6696`:

- Winnable at the same 6696 slots: 706,428 lookups, 13.67% of all routed work, 69.8% of LRU's misses.
- 97.0% of those were pairs last used 8k - 65k lookups earlier, that is 17 - 137 tokens back at 480 lookups per
  token; 2.6% were 65k - 524k lookups back and 0.5% never used before.
- So the loss is short-horizon eviction choice, not capacity and not a cold tail: an optimal victim at the capacity
  the engine already has reaches 94.08%, while LRU only passes that between 9,000 slots (93.20%) and 10,000 (95.55%).
- Capacity is not available: the live launch reports 989 MiB free (`hardware.gpus[0].mem_used` 25,059,590,144 of
  25,757,220,864 in `/metrics`), and 1,317 slots cost 2.5 GiB at this pack's 1.953 MiB per slot.
- What the misses cost, in the engine's own words, from the serving log's busiest decode
  (`353 windows, avg 4.92 rows, 46.99 ms/window = run 44.31 (CUDA0 GPU-reach wait 16.75 + CPU experts 25.75)`):
  25.75 ms of the 46.99 ms window is the CPU-expert term, carrying 9.05 CPU experts against 38.10 VRAM hits per
  layer-window and `PCIe 0.00`.

## The PCIe route is closed on this pack, whatever pcie_frac says

- The staged (PCIe-executed) share is built only when every layer's first format has one byte count:
  `for (int64_t l = 1; stage && l < g.n_layers; ++l) stage = lay.fmt[l].bytes == lay.fmt[0].bytes` in
  `src/models/qwen4exp/decode/verify/expert_resources.cpp`.
- The serving pack has 25 of 48 layers differing: 1,971,200 bytes at layer 0 against 1,510,400 and 2,176,000
  elsewhere in `experts.layout` (read with `tools/model_file.py`).
- Measured live, once the startup probe drove the link and pcie_frac came up at the native 0.55: `per layer-window:
  CPU experts 9.05, VRAM hits 38.10, PCIe 0.00` and `pcie_share 0.0` on all 12 requests `/metrics` listed. The share
  number is now right and inert here.
- The staged share's balance table also assumes the link at 18 GB/s (`kLinkBytesPerUs = 18e3` in the same file) while
  the driven link measures 26.8 GB/s (the probe line, and `/metrics` `hardware.gpus[0].pcie_gen 4`, `pcie_width 16`).

## Proposal, for approval

Change the adaptive tier's victim choice, not the cache size and not pcie_frac.

- Target: the 13.67 points of routed work that an optimal victim keeps at 6696 slots, whose measured shape is a reuse
  horizon of 17 - 135 tokens (97% of the winnable lookups). `serve/rank_swaps.inc` decides today what to move and, at
  its gain floor, what to leave; a victim rule that protects pairs reused inside that horizon is the change.
- Proof measurement, before any code: `scripts/halo_thrash.py` on a fresh trace from the arm's own build, requiring
  the winnable set to shrink and the arm's measured hit rate to move from 81.5% toward the 94.08% Belady bound, with
  the winnable reuse histogram unchanged in shape (so a win cannot come from chasing a different tail).
- Acceptance, on the live unit: ABBA at the same placement and the same 6696 slots, cold first runs,
  `halocline-bench -t conv,struct,prose --seed 7` (the row format above), the 450 W limit stated, decode_tps and the
  engine's `per layer-window: CPU experts` count from the log for both arms. No claim without the CPU-expert count
  moving with the hit rate.
- Out of scope here: mixed-size staging (the uniform-size loop above, the staging stride and slot count, and
  `PROBE adapt`'s "profile= needs one blob size" refusal). It is the only route that turns misses into PCIe work on
  this pack, and it needs its own design and ABBA.
