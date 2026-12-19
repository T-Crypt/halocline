# Cross-chunk scratch reuse versus the per-chunk baseline (pending the GPU window)

Protocol for branches/halo-mistral/LAYERWISE-PREFILL.md. Not run yet: the GPU is occupied by the serving engine.

Card: NVIDIA RTX 6000 Ada. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

ABBA order per pair (control C: `--transfer-overlap` only, scratch slots restart per chunk; reuse R:
`--transfer-overlap` with the persistent slot cache), one fresh session per pair, three pairs per
configuration. Expert placement is pinned (`--expert-profile` fixed) so the arms see identical routing. The
control build is the `--transfer-overlap` head without the slot cache; the reuse build is the current head.

Configurations, each exercising a different cross-chunk expert pattern:

1. Repeated experts across the boundary: a prompt engineered (by router trace) so one scratch expert is used
   by consecutive chunks. This is the reuse target; the upload counter must fall.
2. Boundary-straddling sets: a prompt whose consecutive chunks share several scratch experts. The reuse win
   and the rebind wait both grow here.
3. Disjoint sets: consecutive chunks route to different scratch experts. Reuse must change nothing; the
   counters must match the control.
4. Cache-off single rows: the flag must not alter the direct stage path (control invariant from
   transfer-overlap configuration 4).

## Measured per row

1. Greedy token equality against the control build, same prompt, same placement. Any divergence stops the
   evaluation.
2. The teardown counters (`HALO_MISTRAL_TIMING`): "halo mistral5: scratch reuse: uploads=... bytes=... rebinds=..." (a `halo::log::info` line)
   per session, against the staged-upload counter the control prints. Uploads, not routing selections, per
   the design doc.
3. Exposed rebind waits: the host time inside the rebind consumed/ready-event waits, timed around prefill
   chunk calls.
4. End to end: time to first token (prompt) and steady-state generation tokens/s, per arm.

## Results

| Arm | config | power limit (W) | greedy equal | uploads C/R | upload bytes C/R (MiB) | rebind waits ms R | TTFT C/R | tok/s C/R |
|---|---|---|---|---|---|---|---|---|
| pending | | | | | | | | |

Decision criteria per the design doc: adopt where the upload-byte drop survives the counter audit with equal
greedy output and no TTFT regression; reject where the rebind waits erase the saved bytes.
