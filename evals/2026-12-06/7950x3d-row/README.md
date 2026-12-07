# This host's row for the pcie_frac question: 7950X3D, RTX 4090 at 450 W

2026-12-06, measured at 19:15-19:25 EST. One RTX 4090 at its own 450 W limit (`gpu.txt`: `power.limit` 450.00 W
against a 480.00 W `power.max_limit`; `pcie.link.gen.max` 4, `pcie.link.width.max` 16), AMD Ryzen 9 7950X3D (16
cores / 32 logical, SMT on, AVX-512 present), 62.4 GiB RAM, driver 620.85.02, CUDA 13.5.37 (`bench.json`). This is
not the machine of `docs/internal/SPECS.md` and not the i9-14900K of `../pcie-frac-cpu-matrix/`, which is 8P+16E,
no AVX-512, at 350 W. Pack: `models/QFN-UD-IQ3_XXS-draft64.halo`, 87,610,473,963 bytes, IQ3_XXS, four blob-size
classes (`../cross-size-placement-abba/README.md` reads them from the pack's `experts.layout`).

The maintainer asked for `halocline-bench --hardware`, `halocline-probe`, one run with `--decode-timing`,
`probe_idle_link.sh`, and the link width under load with `nvidia-smi` while a request is running. All four run in one
window (`scripts/host_row.sh`, then `scripts/host_row_inner.sh`): the serving unit is stopped, the same berth lease
it uses is taken under its own `CPUAffinity=0-7` mask, and the unit is brought back and polled for a completion on
every exit path. The binaries and the window's conditions are in `runs.txt`.

## The link, which is the question asked

| state | `nvidia-smi` | sysfs (`current_link_speed`, `current_link_width`) |
| --- | --- | --- |
| serving engine up, no request in flight, 200 s quiet | gen 4, width 16, util 100 %, 209 W then 316 W | 16.0 GT/s, x16 |
| one 2500-token completion in flight | gen 4, width 16, util 96-100 % (median 99), 144-320 W (median 194) | 16.0 GT/s, x16 |
| no process on the card, idle between probe cases | gen 1, width 16 | not sampled by that script |
| serve start, beside each burst of the engine's own probe | - | 2.5 GT/s for the first bursts, then 5.0, then 16.0 (`serve_start_probe_lines.txt`) |

`link_width_under_load.txt` is that check, sampled once a second across a quiet 200 s and then across one 2500-token
completion (`curl exit=0`, usage `111 prompt / 2500 completion`): 63 samples during the request, generation and width
constant in every one of them. `gpu.txt` is a busy sample of the same fields. The two idle rows are not the same idle
state and that is the finding: with the serving engine holding the card the link stays Gen4 x16 through 200 s of quiet
and the device reports 100 % utilisation while nothing runs, and generation 1 appears only with no process on the card
at all, which is how `probe_idle_link.sh` ran (the unit stopped, each case a fresh process). A serve start is a third
state again, and it is the one that matters for `pcie_frac`: the link is at 2.5 GT/s while the model loads and only
climbs under the probe's own traffic. Width is 16 in every state and the device maximum is Gen4 x16, so
the suggested reading of a low figure - "Gen4 x4, Gen3 x8 or Gen2 x16" - does not apply to this host. This host's
`nvidia-smi` also reports `pci.bus_id` as `00000000:01:00.0`, which is not the name the kernel lists the device by, so
the sysfs directory is found by globbing the slot.

## An idle link still copies at full rate here

Every case of `probe_idle_link.sh` (the reference row's script, byte-identical, each case a fresh process) ran with
`idle_gen=1` and still copied at full rate from its first burst. The two burst shapes the engine's own probes use,
`startup 256MiB x4` and `probe 64MiB x6`, read 26.8 GB/s every time, and so does a cold `256MiB x4` with no warm-up
copy at all, which is the case that would show a link still climbing. Smaller bursts pay for their own setup, not for
the link: cold `1MiB` 22.9-25.3 GB/s, `4MiB` 25.5-26.4, `16MiB` 26.5-26.8, `64MiB` 26.8. Pageable memory, which the
engine does not use, is the one case that sits clearly under: 21.8-23.4 GB/s (`probe_idle_link.txt`). After 200 s of
quiet it is the same: first burst 26.8, in all three cases (`probe_idle_link_long.txt`). So the generation
`nvidia-smi` reports after a few seconds of quiet is not a bandwidth reading on this host, and a standalone burst that
starts there is not slowed by it - which is the surprise, because the engine's own first bursts at that same state are
slowed (next section). The reference row reached the same conclusion on its own machine, where the idle bursts read
23.9 GB/s.

What the serving unit's own log settles is what the old low figures were. `serve_start_probe_lines.txt` is three of
its starts, burst by burst, and every low burst carries a low link with it: 3.4 GB/s at 2.5 GT/s, 6.8 at 5.0, 26.8 at
16.0. Those were low-link bursts, 3.4 being most of what a Gen1 x16 link carries, and the share the fraction uses is
taken after the training finished. What that log leaves open is why training takes 9, 11 or 28 of the probe's own
bursts during a serve start when a standalone copy of the same burst shape reaches 26.8 on its first burst from the
same parked state. What a serve start has and the standalone copy does not is the model load in flight, some 30 GiB of
pinned RAM allocated and faulted around the probe. That is untested. The measurement that would settle it is the
probe's own burst pattern run while the RAM tier is being pinned, and the fix does not wait on the answer: the probe
drives the link to the speed the slot reports and takes the best of the bursts taken there, so the serving unit's own
starts now end `26.8[16.0x16] 26.8[16.0x16] 26.8[16.0x16]) -> pcie_frac 0.55 (default 0.55)`
(`serve_start_probe_lines.txt`).

## `halocline-bench --hardware`

`hardware.txt`: CPU `AMD Ryzen 9 7950X3D, 16 cores`; `RAM read 62.1 GB/s`; `RTX 4090 24 GiB sm_89 16384 CUDA cores
power 450 W PCIe 4.0 x16 host-to-device 26.8 GB/s`. Against the reference row's 70.7 GB/s of RAM read and
23.9 GB/s host-to-device, this host reads less RAM and drives the link a little harder.

## `halocline-probe`

`probe.txt`: `4090 905 GB/s | PCIe 26.8 GB/s | RAM 63 GB/s`, `experts 4090 8603 / RAM rest`, cold decode
`prose 144 conv 160 struct 207 tok/s`, 21.2 s wall. Its adapt arm refuses on this pack,
`PROBE adapt: no free RAM place for an evicted expert`, the same mixed-size ground `serve/tier_profile.cpp:65`
stands on for `profile=`.

## One run with `--decode-timing`

The reference form (`halocline-bench --model PACK -t conv,struct,prose --seed 1 -o json --logs DIR -- --kv int8
--decode-timing`), the share left to the startup probe, one repetition: `timing/frac-auto/`. The engine came up with
`pcie_frac 0.55`, `pool_workers 7`, 8,655 expert slots in 16,868 MiB, a 34,932 MiB arena, `kv int8`, ctx 8,306, and a
92.5 % decode expert cache hit rate over the run (695,563 hits / 752,160 lookups).

| request | windows | ms/window | verify | GPU-reach wait | per-layer host | CPU experts | VRAM hits | PCIe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| conv | 438 | 14.54 | 13.10 | 6.87 | 5.76 | 2.60 | 29.11 | 0.00 |
| struct | 1009 | 21.83 | 19.72 | 8.98 | 10.17 | 4.70 | 72.96 | 0.00 |
| prose | 542 | 12.73 | 11.77 | 7.20 | 4.13 | 1.78 | 26.74 | 0.00 |

`per layer-window` figures, ms or counts as the line gives them. Generation: conv 167.5, struct 328.2, prose
173.9 tok/s. As on the reference machine, the link carries nothing during decode: `PCIe 0.00` in all three. Decode
runs the device-planned MoE tail (`decode device-planned tail + grouped kernels, prefill MMQ, CPU tier dot`), and on
this pack the staged share is refused before it can be sized: `Verifier::dm_init` in
`src/models/qwen4exp/decode/verify/expert_resources.cpp` requires one blob byte count for every layer before it sizes
the share, and this pack has four.

## What this row is not

The run is not the serving configuration. The unit serves the same pack with `--resident-experts --batch 3
--max-context 262144 --kv-resident 32768 --spec 8 --vision` and the 8-core mask; this row ran the reference bench
form, with the engine's own defaults, under the same mask. The tok/s here describe the machine and the pack, not
what the unit serves: `../cross-size-placement-abba/README.md` records the serving figures for the same pack.
