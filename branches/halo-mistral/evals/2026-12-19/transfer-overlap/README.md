# Transfer overlap: banked uploads versus the control (pending the GPU window)

Protocol for branches/halo-mistral/TRANSFER-OVERLAP.md. Not run yet: the GPU is occupied by the serving engine.

Card: NVIDIA RTX 6000 Ada. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

ABBA order per pair (control C: no flag; overlap O: `--transfer-overlap`): C O O C, one fresh session per pair,
three pairs per configuration. Expert placement is pinned (`--expert-profile` fixed) so the arms see identical
routing and identical scratch misses.

Configurations, each exercising a different chunk content across bank boundaries:

1. Empty chunks: a prompt whose rows route only to resident experts (upload count 0; the flag must cost
   nothing beyond counters).
2. Resident-only warm path: the same prompt twice; the second pass runs with a warm cache.
3. Mixed chunks: a long prompt where each block mixes resident and scratch experts.
4. Repeated-expert chunks: a prompt engineered (by router trace) so one expert is used above the chunk limit,
   forcing cross-chunk re-staging.

## Measured per row

1. Greedy token equality against the control build, same prompt, same placement. Any divergence stops the
   evaluation.
2. The teardown counters (`HALO_MISTRAL_TIMING`, `halo::log::info` lines prefixed `halo mistral5:`): grouped chunks (the extra launches), staged uploads and
   staged bytes per session.
3. Exposed copy waits: the host time inside the bank consumed-event waits, timed around `decode_window` and
   prefill chunk calls.
4. CPU staging time: the `std::memcpy` staging total per session.
5. End to end: time to first token (prompt) and steady-state generation tokens/s, per arm.

## Results

| Arm | config | power limit (W) | greedy equal | chunks C/O | uploads O (bytes) | wait ms C/O | tok/s C/O | TTFT C/O |
|---|---|---|---|---|---|---|---|---|
| pending | | | | | | | | |

Decision criteria per the design doc: reject if the extra copies or the smaller chunks erase the gain; adopt
per-session only where the wait reduction survives the counter audit.
