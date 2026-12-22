# Cross-chunk scratch reuse versus the per-chunk baseline

The targeted comparison remains open. The generic prompts below do not show a consistent reduction in uploads.
See [scratch reuse](../../../LAYERWISE-PREFILL.md) for the scope of one grouped step.

## Protocol

Use the same source and instrumentation for both arms. For control A, construct `ExpertSlotCache` inside the chunk loop instead of before it.
For reuse B, keep the cache for one `run_grouped_moe` call. Enable `--diag-mistral-timing` on both arms.
The uninstrumented base cannot serve as the counter control.

Run three cold ABBA sequences per configuration on the RTX 4090. Start a fresh session for each arm.
Record the command, source, control patch, binary and pack hashes, load and power limit for each arm.
Keep power and input tokens fixed. Save the actual slot counts, resident sets, ordered uses and chunk boundaries for each layer and step.
Free memory affects capacity and heat affects placement. A fixed `--expert-profile` alone does not establish identical placement.

1. Split one nonresident group across a boundary. Expect one fewer upload for that split.
2. Split different nonresident groups at successive boundaries. Only one group can span any given boundary.
3. Use disjoint chunks. Expect equal upload counts.
4. Disable the cache and use single rows. Check direct dispatch explicitly. The engine omits the scratch line at zero uploads.

Stop on any mismatch in placement, routing, logits, state or greedy continuation. Compare only successful sessions because counters advance before copy success.
Count distinct nonresident experts per chunk for A and per step for B. Multiply by `kBlobBytes` before rounding to MiB.
Check the totals against `halo mistral5: scratch reuse:` at teardown. Rebinds count replacements within uploads, not additional transfers.
Expect zero rebinds for A. For B, sum `max(0, distinct nonresidents - kGroupScratchBlobs)` over steps.

Record time to first token, prefill and steady decode rates, milliseconds per window and passes per second.
Reject the change if the split cases lack savings, disjoint traffic changes or timing regresses.

## Historical timing screen

The RTX 4090 ran at 450 W. [A1n](A1n.json), [A2n](A2n.json), [B1](B1.json) and [B2](B2.json) all report commit `4275fc5001`.
Only B includes the diagnostic flag. The files support the timing columns, not the scratch counters or binary identities.
The original report labels REF as `f9c74ba` (`buildbase135`, `02eaa56b`) and NEW as `cda0ba01` (`build135`, `d1e9f256`).
Treat those labels and the scratch column as reported values only.

Reported NEW command: `halocline-bench -p 8192 -t conv --seed 7 -r 1 -o json --no-windows -- --spec 0 --expert-cache 500 --diag-mistral-timing`.
REF omitted the diagnostic flag. Do not use these B rows for the instrumented control comparison.

| Run | Arm | decode tok/s | decode_ms | prefill engine tok/s | prompt ms | scratch reuse |
|---|---|---:|---:|---:|---:|---|
| B1 | NEW | 52.3213 | 22935.2 | 116.315 | 71813.7 | uploads=16563 bytes=52794.6 MiB rebinds=12895 |
| B2 | NEW | 52.2805 | 22953.1 | 118.944 | 70226.2 | uploads=16518 bytes=52651.1 MiB rebinds=12795 |
| A1n | REF | 52.3074 | 22941.3 | 118.762 | 70333.7 | no counters on base |
| A2n | REF | 52.3072 | 22941.4 | 119.065 | 70154.9 | no counters on base |

## Historical instrumented comparison

The [struct and prose report](https://github.com/T-Crypt/halocline/pull/135#issuecomment-7876137796) compares `build135ctl` (`8277c2b0`) with `build135` (`d1e9f256`).
It reports ABBA at 450 W with `-p 8192 --spec 0 --expert-cache 500 --diag-mistral-timing` on the RTX 4090.
The table transcribes the report. This directory lacks raw counter logs for that comparison.

| Fixture | Arm | uploads | upload bytes (MiB) | rebinds | prefill engine tok/s | decode tok/s |
|---|---|---:|---:|---:|---:|---:|
| struct | control | 17276 / 17699 | 55067.2 / 56415.6 | 0 / 0 | 117.11 | 39.37 |
| struct | reuse | 17268 / 17136 | 55041.8 / 54621.0 | 13427 / 13324 | 118.39 | 39.76 |
| prose | control | 16554 / 16827 | 52765.9 / 53636.1 | 0 / 0 | 117.81 | fixture stops at 3 tokens |
| prose | reuse | 16807 / 16667 | 53572.3 / 53126.1 | 13121 / 13060 | 118.34 | fixture stops at 3 tokens |

The [separate conv report](https://github.com/T-Crypt/halocline/pull/135#issuecomment-7874961575) at 450 W gives these uploads:

- Control: 16,973 and 16,946.
- Reuse: 17,027 and 16,708.

The reuse runs bracket both controls. The struct control spread exceeds the difference between arm means. Prose stops too early to measure steady decode.
Without matched traces and placement, the counters do not explain the differences. They do not establish an eviction penalty.
