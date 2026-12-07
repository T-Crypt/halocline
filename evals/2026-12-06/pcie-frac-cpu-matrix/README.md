# pcie_frac, the CPU pool and the host: where each one moves decode

2026-12-06, one RTX 4090 at 350 W (`gpu.txt`), Intel Core i9-14900K (8P+16E, SMT on, AVX2 and AVX-VNNI, no AVX-512),
62 GiB RAM, driver 615.78.08. Engine: `main` at 9add9a34 with one scratch line (below). Pack: QFN-UD-IQ4_XS v3.1.
Every run is `halocline-bench --model PACK -t conv,struct,prose --seed 1 -- --kv int8 [ARGS]`, a cold engine each.

Bacongineer (Ryzen 9 7950X3D) reported the startup probe reading 6.8 GB/s on his 4090, which sets pcie_frac 0.19
instead of 0.55, and asked whether that pushes decode onto the CPU. This directory answers it on the reference machine.

## Findings

1. **pcie_frac does not reach decode on the shipped sparse pack.** Decode runs the device-planned MoE tail
   (`decode device-planned tail` on every layer in each `engine.log`), and that path takes each entry's tier from the
   GPU's plan: 0 CUDA0, -1 the CPU (`include/halo/core/expert_source.hpp`, `ext_kind`). `pcie_num` is read only on the
   host-planned branch of `src/models/qwen4exp/decode/expert_dispatch.cpp`. `--decode-timing` counted 0.00 PCIe experts
   per layer-window in every timed run, at every pcie_frac from 0 to 1, in every arm.
2. **Decode stays inside run-to-run noise across pcie_frac** at the auto cache (table 1) and in each arm (table 2).
3. **When the cache is small, decode follows the CPU pool and the link sits idle.** With `--expert-cache 1500` the pool
   takes 79 ms of a 97 ms struct window and the GPU waits under 10 ms; PCIe still carries nothing.
4. **The pool reads RAM at about the platform's read rate on AVX2.** Struct at the auto cache: 6.26 CPU experts per
   layer-window over 48 layers in 10.78 ms. Taking an expert as the mean of the page-locked complement (43.18 GiB over
   the 17,045 experts outside VRAM), that is about 76 GB/s against 73.7 GB/s from `halocline-bench --hardware` today
   (`hardware.txt`; 76.6 GB/s in the 2026-11-17 community row). The mean-size step overshoots: the 262K arm computes to
   84 GB/s, above the RAM figure, so read these as approximate. They put the pool at the RAM's rate, not short of it.
5. **The auto worker count is the fastest measured**, and `halocline-probe` agrees within its margin (`probe.txt`:
   16 workers, 35 us per expert, best 35 us). The engine starts 23 workers because every CPU reports
   `cpu_capacity` 1024 with SMT on, so the hybrid rule never applies and `--pool-affinity p-cores` starts the same 23
   (`runs/affinity-pcores`). Workers matter more as the hit rate falls: 8 workers lose 1.7% of struct at the auto cache
   and 7.6% with `--expert-cache 1500` (table 5).
6. **The probe is not fooled by an idle link here.** The link idles at Gen1; the startup probe's bursts read
   23.9 GB/s each (four 256 MiB bursts on the build that ran; the probe now drives 64 MiB bursts until the link reports
   its device maximum in sysfs, three more after that, and the 32-burst bound otherwise), `halocline-probe`'s 64 MiB
   bursts read the same, and a cold 1 MiB copy reads above 20 GB/s
   (`probe_idle_link.txt`). 6.8 GB/s is the figure for a link that carries about 8 GB/s: Gen4 x4, Gen3 x8 or Gen2 x16.

## Tables

Table 1: auto cache (7,531 slots), 23 workers, pcie_frac set by the scratch line (`runs/frac-*`).

| pcie_frac | runs | conv tok/s | struct tok/s | prose tok/s |
|---|---|---|---|---|
| 0.00 | 2 | 144.6 | 274.1 | 144.5 |
| 0.19 | 2 | 144.6 | 273.9 | 144.6 |
| 0.37 | 2 | 144.6 | 274.3 | 144.4 |
| 0.55 | 2 | 144.8 | 274.3 | 144.5 |
| 0.75 | 2 | 144.4 | 273.5 | 144.6 |
| 1.00 | 2 | 144.3 | 274.5 | 144.1 |

The two `frac-auto` runs (probe 23.9 GB/s, pcie_frac 0.55) read conv 144.7 and 144.5, struct 273.4 and 274.5.

Table 2: arms, struct fixture, `--decode-timing`, 23 workers; values at pcie_frac 0.55, tok/s over the four fractions.

| arm | expert slots | struct hits | CPU experts per layer-window | pool CPU ms per window | GPU-reach wait ms | struct tok/s over pcie_frac 0 to 1 | PCIe experts |
|---|---|---|---|---|---|---|---|
| auto cache, 8K context | 7531 | 91.3% | 6.26 | 10.78 | 10.15 | 273.8 to 274.9 | 0.00 |
| 262K context | 7340 | 91.2% | 6.37 | 10.99 | 10.10 | 271.5 to 273.5 | 0.00 |
| --expert-cache 3000 | 3487 | 17.1% | 45.90 | 74.97 | 9.91 | 83.7 to 84.3 | 0.00 |
| --expert-cache 1500 | 1739 | 13.4% | 47.82 | 79.34 | 9.86 | 79.8 to 80.3 | 0.00 |

The `--expert-cache` arms are a stress test of the CPU path, not a model of a smaller card. Halving the slots took the
struct hit rate from 91% to 17%, a cliff where a slope was expected; the prompt path still borrows 1,446 slots and the
start profile was built for the full cache, either of which could cause it. A 16 GB card's real hit rate needs a row
from one.

Table 3: pool workers at the auto cache with `--decode-timing`, pcie_frac 0.55.

| pool workers | conv tok/s | struct tok/s | prose tok/s | struct pool CPU ms | source |
|---|---|---|---|---|---|
| 4 | 133.1 | 246.4 | 131.7 | 14.56 | `timing/workers-4-frac-0.55` |
| 8 | 142.9 | 269.6 | 143.0 | 11.45 | `timing/workers-8-frac-0.55` |
| 15 | 143.7 | 272.5 | 143.6 | 11.05 | `timing/workers-15-frac-0.55` |
| 23 | 144.8 | 274.3 | 144.5 | 10.78 | `timing/frac-0.55` |

Table 4: pool workers at the auto cache without timing (`runs/workers-*`).

| pool workers | conv tok/s | struct tok/s | prose tok/s |
|---|---|---|---|
| 8 | 142.8 | 269.1 | 143.0 |
| 12 | 143.5 | 271.5 | 143.5 |
| 16 | 144.0 | 273.2 | 143.7 |
| 20 | 144.1 | 274.3 | 144.1 |
| 23 | 144.5 | 273.9 | 144.5 |

Table 5: 23 against 8 workers where the hit rate is low.

| arm | workers | struct tok/s | struct pool CPU ms |
|---|---|---|---|
| --expert-cache 1500 | 23 | 79.8 | 79.34 |
| --expert-cache 1500 | 8 | 73.7 | 87.76 |
| 262K context | 23 | 272.8 | 10.99 |
| 262K context | 8 | 268.9 | 11.70 |

## Odd numbers

- The `--expert-cache` cliff above.
- conv and prose spread 2.6 to 6.2% across pcie_frac in the two cache arms, against under 0.8% for struct. The engine
  read zero PCIe experts in all of them, so the spread is the sampled fixtures at low speed, not pcie_frac.
- `halocline-probe`'s adaptive test failed: `ERR PROBE adapt: no free RAM place for an evicted expert` (`probe.txt`).
- Batch windows (`--parallel`) stage a share of misses over PCIe on the device-planned tail, balanced from fixed rates
  (45 GB/s pool, 18 GB/s link, `src/models/qwen4exp/decode/verify/expert_resources.cpp`), not from the probe. Not
  measured here.

## Open

- A PCIe share for single-sequence decode on the device-planned tail. With the link idle while the pool takes 79 ms,
  splitting misses by rate (23.9 GB/s link, ~74 GB/s pool) would move about a quarter of them; an estimate only. It needs
  a kernel change, a parity test and an ABBA run, and it does nothing at the 4090's 90% hits.
- The batch windows' fixed rates against the probed link and the measured pool.
- The `--expert-cache` cliff.
- Rows from other CPUs, Bacongineer's 7950X3D first: `halocline-bench --hardware`, `halocline-probe`, one
  `--decode-timing` run, and `probe_idle_link.sh`.

## Files

| File | What |
|---|---|
| `sweep.sh` | tables 1 and 4, affinity: `runs/` |
| `timing.sh` | table 3 and the timed pcie_frac runs: `timing/` |
| `lowhit.sh` | table 2 and 5: `lowhit/` |
| `analyze.py` | reads every run into `summary.json` and prints the tables' numbers |
| `scratch.patch` | the local line that set pcie_frac from `HALO_SCRATCH_PCIE_FRAC`; not part of the engine |
| `probe.cu`, `probe_idle_link.sh`, `probe_idle_link.txt` | the probe's bursts and a cold-burst sweep from an idle link |
| `hardware.txt`, `probe.txt`, `probe-logs/` | `halocline-bench --hardware` and `halocline-probe` on the same build |
| `gpu.txt` | the card, power limit and link |

Paths to the pack read `PACKS/`. The scripts take the pack in `PACK` and run from the repository root under the card
to themselves.
