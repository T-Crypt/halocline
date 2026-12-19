# GDP single-token graph replay: direct versus replay (pending the GPU window)

Protocol for branches/halo-mistral/GDP-GRAPH.md. Not run yet: the GPU is occupied by the serving engine. Every
row below records the `HALO_MISTRAL_TC` state and the `kv_fp8` state of the run, because both change the kernels
baked into the capture (the projection path switches with `HALO_MISTRAL_TC`).

Card: NVIDIA GeForce RTX 4090, 24564 MiB. The serving engine holds about 23.4 GiB of it, so the window must free
the slot first. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

ABBA order per pair (direct D, graph G): D G G D, one fresh session per pair, three pairs per configuration.

1. Greedy-token equality: 256 consecutive decoded tokens, identical prompt, `HALO_MISTRAL_TC` off and on. The
   token streams must be byte-identical; any divergence stops the evaluation (a capture would be reusing state
   the audit says is fixed).
2. State reset and fresh session: reset mid-stream and restart the session; streams must still match direct.
3. Steady-state latency: tokens 64..256 of each stream, ms/token per run; the pair median is the pair result.
4. Capture cost: the `gdp graph capture` log lines give the per-capture count; measure wall time of the first
   decoded token (the capture row) against the steady-state median.
5. Graph memory: `nvidia-smi --query-gpu=memory.used` before and after the captures, same process, no other work.

## Results

| Arm | TC | kv_fp8 | power limit (W) | tokens equal | ms/tok D | ms/tok G | capture cost (ms) | graph memory (MiB) |
|---|---|---|---|---|---|---|---|---|
| pending | | | | | | | | |

Decision criteria per the design doc: reject if graph launches, or expert-cache capacity lost to graph memory,
offset the savings.
