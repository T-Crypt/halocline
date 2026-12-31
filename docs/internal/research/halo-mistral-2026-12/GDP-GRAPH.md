# Capture the single-token GDP mixer

The Mistral session uses CUDA graphs to replay the Gated DeltaProduct mixer during single-token decode.
The direct path and capture share `Session::gdp_sequence` in `src/models/mistral5/model.cpp`.

## Eligibility and lifetime

Only `decode_window` sets `is_decode`. Text and image prefill stay direct, even for one row.
`graph_plan_decision` requires one row and logits. Profiling, hidden output and row checkpoints exclude replay.
`--diag-no-gdp-graphs` disables graphs for the session.

The first eligible `forward_rows` call records every GDP layer before it computes the row.
The session caches each executable by GDP layer, KV format and `bf16_tc_on()` setting.
Split-BF16 prefill does not change the single-token projection path. The KV flag separates cache formats.

Capture includes the projections, convolution updates, recurrence, gated normalization and output projection.
The residual write, router transfers, expert selection and position-dependent sparse attention stay outside the graph.
The graph uses the existing compute stream.

| Captured argument | Why replay can reuse it |
|---|---|
| Layer weights | The model keeps the mapped weights at fixed addresses. |
| Projection, convolution and normalization buffers | `Session::init` allocates the working buffers for the session. |
| Recurrent state and convolution history | Each layer uses fixed offsets. Reset clears the contents in place. |
| Row and checkpoint arguments | The single row has index zero. Capture excludes checkpoint copies. |
| Position | The GDP sequence does not use it. |

## Failures and teardown

If capture returns an error, `disable_graphs()` destroys existing executables and clears the CUDA last-error slot.
The session disables graphs and computes the row directly. This path cannot recover from a kernel check that aborts the process.
A launch error fails the row and disables graphs. The session does not retry the update or undo earlier layers.
The destructor destroys graph executables before it frees the buffers and destroys the stream.

## Evidence and decision criteria

`mistral5_graph_plan_test` checks eligibility, poisoning and key uniqueness across 32 layers and both KV and TC settings.
It does not run the session or test GPU dispatch.

The [evaluation](evals/2026-12-19/gdp-graph/README.md) compares direct execution and replay with BF16 KV.
Greedy tokens matched for consecutive decoding, cancellation followed by reset, and a new session.
This does not establish identical recurrent state, convolution history or logits. The recorded run did not test FP8 KV.

Compare those values directly before concluding that the paths are equivalent.
Measure capture time separately from steady latency. Check whether graph memory reduces expert capacity at fixed placement.
Reject the change if launch overhead or lost capacity offsets the savings. The recorded results do not establish a speed improvement.
