# Serve latency and fairness measurements

Status: planned (2026-12-29). This page is a measurement plan. It holds no measured claim.

## Purpose and scope

The serve layer cannot answer three questions today: whether parking or restoring a conversation disturbs active
decodes, whether a disk restore beats re-prefilling the prefix, and how queued requests share first-token time.
This plan sets the workloads, the metrics and the drivers that measure them.

- One sm_89 card, the reference machine in [`../SPECS.md`](../SPECS.md) (RTX 4090, 24,564 MiB). Every run records the
  GPU power limit; the reference card runs at 350 W.
- Both served profiles, dense and sparse: the dense UD-Q4_K_XL pack and the sparse UD-IQ4_XS pack, with the quick
  start flags in the README and `docs/models/`.
- No engine code change in this task. No new flags or runtime knobs. The drivers use existing server flags only.
- The answers go into `docs/running.md` as dated lines with a link to the eval directory. Any later policy or default
  change needs its own eval with the checks that change carries.

## Question A: cache isolation

Does parking a conversation to RAM or disk, or restoring one, slow down active decodes?

Hyperflare sets thresholds in `docs/prefix-cache-offload.md` (the isolation thresholds table in Section 4) and gates
derived host defaults on passing them on the target hardware (Section 6, "Derived host defaults"). Its thresholds:

- Decode latency under copy-out: concurrency 4, continuous short exchanges of 256-token prompts and 64-token answers
  for ten minutes; per-token latency p50 and p99 and tokens per second within 2% of baseline.
- Decode latency under inbound restore: three requests decoding at 64K context while a fourth restores a 100K-token
  prefix from disk; the same metrics within 2% of baseline.
- Prefill throughput under copy-out: 32K-token prompts admitted back to back; prefill tokens per second within 2% of
  baseline.
- Speculative round time: the first workload; round GPU time within noise.
- Host defaults stay off until these pass on the target hardware.

Its GB10 (sm_121) table reports memory-tier decode p50 79.11 to 79.16 ms within those bounds, but its decode under
NVMe inbound run raised p99 by 41.59%. That host is unified-memory; it is not sm_89 evidence.

Halocline today: `docs/running.md` "Conversations on disk" gives the LRU budget and tier rules and no isolation
numbers. Restore cost appears in two engine log lines in `src/program/serve/request_restore.cpp`:

- `halo serve: conversation cache: read <N> tokens from disk in <ms> ms (<GB> GB of state)`
- `halo serve: conversation cache: restored <N> tokens (live|checkpoint) in <ms> ms; parked=<n> bytes=<n>`

The disk tier writes conversations of at least 8,192 tokens on the sparse path
(`disk_min_tokens` in `src/models/qwen4exp/serve/qfn_state.hpp`) and 4,096 on the dense path
(`disk_min_tokens` in `src/dense/session.cpp`). `docs/running.md` states both. The defaults are in
`docs/configuration/index.md`: `conversation-cache-disk-mib` 0 (off), `conversation-cache-dir` the model cache folder.

Run on the real server, both profiles:

1. Baseline: 4 concurrent streams decoding at 64K context, no park and no restore.
2. Copy-out: the baseline while another conversation of 32K tokens parks to RAM, then to disk.
3. Inbound restore: three streams decoding at 64K context while a fourth restores from RAM, then from disk the longest prefix the slot context allows (100K where the profile fits it).
4. Prefill under copy-out: 32K prompts admitted back to back while a conversation parks.
5. Speculative round time: decode round mean and count on the sparse profile while a conversation parks, if the profile drafts.

Report p50, p99, tokens per second and their delta to baseline for each condition, plus copy-out bytes and restore milliseconds. Compare against the 2% bar as the Hyperflare reference; the bar Halocline adopts is an open question below.

## Question B: restore break-even

Does a restored prefix finish sooner than a cold re-prefill of the same tokens?

For each restored prefix length (4,096, 8,192, 16,384, 32,768 tokens, and 100K where the profile fits) on both
profiles:

- Restore arm: seed a conversation with the prefix, let it park to disk, then send a request that continues it. Record
  the read line and the restored line above. Restore cost is read milliseconds plus restore milliseconds. The request
  `pp=` line gives the remaining prompt read.
- Cold arm: send the same request on a fresh server with no matching conversation or prompt state. Record the prompt
  read time and the re-prefill throughput.
- Report restore milliseconds, cold prefill milliseconds, the ratio, and the throughput of each arm. Disk type and
  free space go with the run.

Notes on the lengths:

- The disk tier holds nothing under 8,192 tokens on the sparse path and 4,096 on the dense path, so the 4,096 case is RAM on both or disk on the dense path. List the tier that supplied each restore.
- `request_restore.cpp` picks the disk restore by longest stored prefix (`from_disk = on_disk.tokens > max(resume, slot_tokens, parked.tokens)`) and the RAM restore by longest match. It compares no time. If a short restore loses to re-prefill, a later change could add a break-even check before restoring, like Hyperflare's restore price. This plan proposes no such change.

Log lines and metrics that supply both numbers:

- `read <N> tokens from disk in <ms> ms (<GB> GB of state)` and
  `restored <N> tokens (<source>) in <ms> ms; parked=<n> bytes=<n>` from the engine log.
- `[server] s<N> done pp=<N>/<cached>c <s>s <t/s>t/s ... ttft=<s>s` from the server log, and the same request in
  `/metrics` history with `prompt_ms`, `ttft_s` and `reused`.
- `pp` read time and rate count only newly read tokens (`docs/running.md`, "The console log"), so the cold arm's `pp`
  rate is the re-prefill throughput.

## Question C: first-token fairness after PR #251

Do short prompts that arrive during longer work wait too long for their first token?

Hyperflare prices first-token waiting in `PolicyConfig` (`docs/scheduling-runtime-design.md`, "Policy preferences";
`helios/src/scheduler/policy.rs`): `ttft_target_ms` (0 default, 50 in `interactive`), `ttft_max_chunk` (0),
`ttft_decode_interleave` (1), and `ttft_order` (`oldest`). A request that waits past the target for its first token is
overdue. `ttft_overdue` and `ttft_oldest_overdue` select it, and it forces the next guarded round.

Halocline today: `serve/engine/process.py` sets `YIELDS_MAX = 2`; `_shorter_waiting` yields a prompt read at a chunk
boundary to a waiting prompt under half its length, at most twice per read. `serve/engine/slots.py` sets
`OVERTAKE_MAX = 4` for a cache-hit waiter at slot admission. `_take_control` keeps the control queue in arrival order.
No first-token target exists.

PR #251 changes prompt scheduling (branch `pr-251`: shared prompt rows across slots, prefill-first prompt batches,
decode time reserved for waiting streams, per-request prompt read reports). This question waits for #251 to merge;
the plan measures main and #251 in the same session.

Two recorded burst traces, replayed with fixed arrival offsets on both builds:

1. One long decode running, with short prompts arriving during it.
2. One long prompt reading, with short prompts arriving during it.

Each trace repeats enough times for a tail estimate, and each request uses a distinct prompt prefix so the cache does not hide the arrival times. Report for both builds:

- p50 and p99 time to first token, from `/metrics` history `ttft_s` (2-decimal seconds; the `done` line rounds to 0.1 s) and client first-token timestamps.
- Decode tokens per second, from `decode_tok_s` or the done line `tg=` rate.
- Per-request latency, from `duration_s` and the client clock, plus `queue_s` and `load_s` from `/metrics`.

A policy change waits for #251 to merge and needs its own eval.

## Method

The runs follow `CONTRIBUTING.md` benchmark hygiene and the `evals/README.md` layout.

- One card. The host holds a GPU lease; nothing else holds VRAM or the PCIe link. Check free VRAM, RAM and the power
  limit before each run, as `tools/abba_gate.py` does in its host checks.
- ABBA alternation of the two builds or conditions in the same session, in the order REF, NEW, NEW, REF. For
  conditions (baseline against copy-out or restore), alternate baseline, condition, condition, baseline.
- Pin expert placement on the sparse profile (`--expert-cache <count>`, `--adapt-swaps 0`) to the same placement in
  both arms. The dense profile has no expert cache to pin.
- Cold first runs of the real engine. A cold arm starts a fresh server; a restore arm starts a server with the
  conversation seeded and parked.
- State the GPU power limit, the disk model (reference machine: TEAM NVMe, PCIe 3.0 x4) and free space with every
  result.
- Reuse what exists: `tools/serve_soak.py` stream and request helpers for concurrent streams and failure checks, the
  `topics` mode for the baseline decode load, and `tools/bench/engine_bench.py` for prefill prompts. None reports
  latency percentiles or first-token percentiles, so add one driver per question under `tools/`:
  `tools/serve_cache_isolation.py`, `tools/serve_restore_break_even.py` and `tools/serve_ttft_traces.py`. Each
  driver starts or drains no engine state it did not start, and writes raw JSON and logs.
- Raw logs (server, engine, client), the driver script and a README with commands and summary go in
  `evals/<date>/<name>/`.

Summary lines each driver must print (one per arm, numbers filled in):

```
A decode baseline     p50=<ms> p99=<ms> tok_s=<t/s>
A decode copy-out ram p50=<ms> p99=<ms> tok_s=<t/s> d_p50=<%> d_p99=<%> d_tok_s=<%>
A decode copy-out disk p50=<ms> p99=<ms> tok_s=<t/s> d_p50=<%> d_p99=<%> d_tok_s=<%> parked=<n> bytes=<n>
A decode inbound ram  p50=<ms> p99=<ms> tok_s=<t/s> d_p50=<%> d_p99=<%> d_tok_s=<%>
A decode inbound disk p50=<ms> p99=<ms> tok_s=<t/s> d_p50=<%> d_p99=<%> d_tok_s=<%> restored=<n> ms=<ms>
A prefill copy-out    baseline_tok_s=<t/s> copyout_tok_s=<t/s> delta=<%>
A spec round          baseline_ms=<ms> copyout_ms=<ms> rounds=<n> delta=<%>
B restore prefix=<n> tier=<ram|disk> profile=<dense|sparse> restore_ms=<ms> cold_prefill_ms=<ms> ratio=<x> winner=<restore|cold|tie>
C build=<main|pr251> trace=<decode|prefill> ttft_p50_ms=<ms> ttft_p99_ms=<ms> decode_tok_s=<t/s> latency_p50_ms=<ms> latency_p99_ms=<ms> n=<n>
```

## Risks and limits

- Timing flakes on a busy host. The desktop, earlyoom and background services share the CPU, RAM and disk. Repeat each arm, keep pairs in one session, and drop a run whose host check reports low memory, VRAM in use, a changed power limit, or two baseline runs that disagree by more than the comparison tolerance.
- Disk speed decides Question B. The reference machine has a PCIe 3.0 x4 NVMe pack disk and a SATA system disk; a result names the disk the conversation folder sits on and its free space. A cold page cache changes the cold arm; say whether the pack and prompt files were warm.
- Run-to-run ranges. A baseline repeat sets the noise band of the session. No difference means the delta stays
  inside the 2% threshold, or inside the baseline spread when the spread exceeds 2%; the eval README states which
  rule applied. p99 values need enough rounds to be stable; report the round count.
- A restore or park may not happen if the RAM guard or the physical RAM admission refuses it. The engine logs
  `conversation cache: ... not parked` or `... not read`; a run with that line is invalid for isolation and the
  driver says so.
- A speculative round time needs the sparse profile's drafter; if drafting is off in the served profile, the row is
  omitted, not filled with zero.

## Open questions for the maintainer

1. Are Hyperflare's 2% thresholds the bar Halocline adopts for isolation, on each profile, or should the bar follow Halocline's own run-to-run range?
2. Is the disk tier on by default or opt-in? It ships off (`conversation-cache-disk-mib` 0); this plan keeps that default until a measured run and a maintainer decision say otherwise.
3. If a short restore loses to re-prefill (Question B) or the tail TTFT is bad after #251 (Question C), is a later break-even check or a first-token target wanted? Each needs its own eval and PR.
