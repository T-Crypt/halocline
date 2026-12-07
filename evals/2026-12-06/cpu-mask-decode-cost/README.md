# The serving unit's 8-core CPU mask costs decode 14.0 %

Measured 2026-12-06, 14:53 to 14:59 EST, on the host this engine serves from (RTX 4090 at its 450 W limit;
`power_limit` 450 W in every arm's JSON; PCIe Gen4 x16: `max_link_speed` 16.0 GT/s, `max_link_width` 16; 62.4 GiB RAM).
This is not the reference machine of `docs/internal/SPECS.md` (an i9-14900K at 350 W, no AVX-512).
CPU: AMD Ryzen 9 7950X3D, 16 physical cores / 32 logical, SMT sibling of
cpuN is cpuN+16, and two L3 domains: `0-7,16-23` and `8-15,24-31` (`/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list`
and the same file for cpu8). Engine: `build/upstream-stage/bin/halocline`, sha256
4291436aacb0fbb024b30a3d77e8413fe4474d08b1e86bbc55d88c167149ee04, the build whose startup probe drives the link before
timing it (`probe_pcie_h2d_gbps` in `src/models/qwen4exp/load/helpers.cpp`). Nothing in the unit,
`halo_config.json` or any other configuration was changed to measure this.

## Question

`~/.config/systemd/user/halocline.service` line 11 reads `CPUAffinity=0-7`, and the live engine confirms it
(`systemctl --user show halocline.service -p CPUAffinity` → `0-7`). That is 8 of the machine's 16 physical cores. What
does that restriction cost decode?

## Where the mask takes effect

The expert-pool size comes from the mask, not from the machine:

- `detect_cpu_topology()` (`src/platform/cpu.cpp`) builds its CPU list from `detail::get_thread_affinity()`, i.e. this
  process's allowed CPUs, keeps one logical CPU per physical core, and drops the first as the host core.
- `auto_pool_workers()` (`src/program/auto_plan.cpp`) sizes the pool from that list, and `--pool-workers` is not given
  in the live argv (`/proc/<MainPID>/cmdline`).
- So the mask alone sets the worker count, and the engine says so at startup: the live unit logs
  `7 expert-pool workers + the host thread`, and the 0-15 arm logged `15 expert-pool workers + the host thread`.

The mask also leaves most of the machine idle while the decode runs. `scripts/halo_live_cpu.py` on the live unit
(engine pid 476373, 276 threads, unit mask `0-7`), over the 15 s window two concurrent 1800-token completions spent
decoding: cpu0 99.6 %, cpu1-cpu6 98.8 % to 99.7 %, cpu7 63.9 %, and every other logical CPU at or under 0.5 % - the
other half of the eight allowed cores' SMT siblings (cpu16-cpu23) and all eight cores of the second L3 domain
(cpu8-cpu15).

Four of the 276 threads carry the single-core mask `0` instead of `0-7`, the main thread among them
(`tid 476373`, name `halocline`). `OMP_PLACES=cores` and `OMP_PROC_BIND=true` are in the engine's environment
(`/proc/<pid>/environ`) while the unit's own `Environment=` lines are only `TMPDIR`, `XDG_CACHE_HOME` and
`CUDA_CACHE_PATH`, and the engine only ever reads affinity (`pthread_getaffinity_np` in
`src/platform/affinity_linux.hpp`, the sole affinity call in `src`), so that pinning is the OpenMP runtime placing its
master thread, not engine code. Both arms of the measurement carry those two variables, so they are not what differs.

## The price

`scripts/halo_aff_abba.sh` runs `halocline-bench -t conv,struct,prose --seed 7 -o json` with the engine pinned to
`0-7` then `0-15` then `0-15` then `0-7`, the engine flags copied from the live argv (`--max-context` and `--gpu` left
to the bench, which sizes them), `TMPDIR`, `XDG_CACHE_HOME`, `CUDA_CACHE_PATH`, `OMP_PLACES` and `OMP_PROC_BIND`
matching the unit's environment, and only `taskset` differing. `scripts/halo_aff_rows.py` prints this table:

| arm | mask | pool | conv tok/s | struct tok/s | prose tok/s | weighted |
| --- | ---- | ---: | ---------: | -----------: | ----------: | -------: |
| a1  | 0-7  |  7 |      159.6 |        302.4 |       166.0 |   249.4 |
| b1  | 0-15 | 15 |      172.4 |        346.1 |       179.2 |   284.7 |
| b2  | 0-15 | 15 |      172.5 |        346.7 |       177.4 |   284.6 |
| a2  | 0-7  |  7 |      155.1 |        305.0 |       165.3 |   250.0 |

- Weighted is tokens / decode_ms over the three fixtures, as `--community` defines `decode_tps`.
- `+14.0 %` (0-15 over 0-7, both arms). Within one mask the two arms differ by 0.21 % (0-7) and 0.05 % (0-15), so the
  step is not run noise.
- struct is the clean row: temperature 0, so its 7230 tokens are the same text in all four arms. It gives
  `+14.4 %` (a1 to b1) and `+13.7 %` (a2 to b2). conv and prose are sampled, and their output length drifts between
  runs even at the same seed and mask (conv 1185 tokens in a1 against 1134 in a2), so they corroborate rather than
  carry the number.
- All four arms: `expert_slots` 8066 (15.36 GiB), `pcie_frac` 0.55, `sm_mhz_after` 2730.

## Mechanism: host-side expert compute, not routing

- The hit rate is the same under both masks, so the win is not a different routing path. struct: 91.83 % (a1) and
  92.03 % (a2) against 91.90 % and 91.90 %.
- Where the time moved, in the engine's own per-window numbers (`scripts/halo_aff_verify.py`): struct's window mean
  23.77 / 23.61 ms at `0-7` against 20.73 / 20.69 ms at `0-15`, and at the window width that carries 86 % of struct's
  windows (t = 8) 20.29 / 20.30 ms against 17.74 / 17.71 ms, `-12.7 %`.
- The CPU-expert term is the part of the window that runs on those cores. The busiest decode in the serving log spends
  25.75 ms of its 46.99 ms window there, quoted in `../decode-routing-headroom/README.md` from the same build. The
  arms' own engine logs contain no `halo batch:` line (that accounting is the serving loop's), so the arms are timed by
  the bench's per-window numbers above.

## Proposal, for approval

`CPUAffinity=0-15` in `~/.config/systemd/user/halocline.service` (that unit owns the mask; the change is the
operator's). No engine flag or config entry goes with it: the pool grows from 7 to 15 workers by itself, because it is
sized from the mask. Proof after the change, on the live unit:

- the startup line reads `15 expert-pool workers + the host thread`, and `halo_aff_abba.sh`'s `pool` column matches;
- `scripts/halo_live_cpu.py` shows cpu8-cpu15 busy during decode instead of the 0.0 % to 0.5 % recorded above;
- a live rows check with the same fixtures before and after, since the arms here measured the pinned engine process
  outside the unit.

## Not measured here

- Prefill, and decode under concurrent real traffic. Every arm ran the three decode fixtures in one request stream.
- Whether the second L3 domain is the right half to add: `0-15` crosses into the non-V-Cache domain and still won by
  14.0 %, but `8-15` alone, or `0-7,16-23` (one domain with SMT, which the pool would still size to 7 workers), were
  not run.
- Any interaction with other berth lease holders, which the mask is plausibly there to leave room for. Nothing else
  was running on cpu8-cpu31 during the sampler above, so this measurement says nothing about a busier machine.
