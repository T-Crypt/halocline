# Capture the single-token GDP mixer

Design draft for `halo-mistral`. This proposal targets launch overhead in the Gated DeltaProduct mixer. It adds no runtime code or performance claim.

### Implementation plan

- Extract the `mixer_kind == 0` sequence from `Session::forward_rows` in `src/models/mistral5/model.cpp`. Reuse the same launch function for direct execution and capture.
- Limit the experiment to single-token BF16 decode without profiling, image overrides or row checkpoints. Keep multi-row verification and prefill unchanged.
- Capture the input projections, convolution updates, `gdp_recurrence`, gated normalization and output projection. Stop before the residual write. Keep router copies, host waits, expert selection and position-dependent sparse attention outside the graph.
- Bind each executable graph to its session and layer. Use the layer's actual state and history addresses. Launch on the existing compute stream after the router event, preserving overlap with host work.
- Execute each state update exactly once. Never replay a failed launch as a direct call. Report capture errors and destroy graph resources before releasing any referenced buffer.

### Decision criteria

Compare direct execution and replay for consecutive tokens, a state reset and a new session. Check recurrent state, convolution history, logits and greedy tokens. Measure capture cost, graph memory and steady-state latency separately. Reject the change if graph launches or lost expert cache capacity offset the savings.

This experiment does not require either read-ahead draft. Keep placement fixed when comparing it with the workspace proposal in #130.

## State: implemented, GPU validation pending

`forward_rows` takes an explicit `is_decode` flag; only `decode_window` passes it. Prefill's last chunk and
`prefill_embeddings` run one row with the flag false, so single-row alone never gates the graph (review point 1).
`src/models/mistral5/graph_plan.hpp` holds the decision: single-row, decode-window, logits-producing calls with
profiling, hidden-state export and row checkpoints excluded; the first such call per key captures, later calls
replay. The key (`graph_plan_key`) packs the GDP layer index, `kv_fp8_` and `tc_enabled_`: HALO_MISTRAL_TC
switches the projection path for small `n_tok` (`model.cpp:1574-1578`; `include/halo/kernels/bf16_proj.hpp:5-7`
documents it as the lossy BF16 `mma.sync` path), so it changes the baked kernels and belongs in the key (review
point 2). The capture wraps the existing launch sequence in one
lambda, so capture records exactly what the direct path runs. One failed capture or launch poisons graphs for the
session; a failed graph launch is never re-run as a direct sequence. Capture counts log once per capture via
`halo::log::info`.

Per-row-argument audit (single-row decode-window call; evidence lines at 2942769): every argument baked into the
capture is fixed for the session.

| Argument | Varies per row? | Evidence |
|---|---|---|
| `b.gdp_*` weight pointers | no | mapped model weights (`model.cpp:517-529`), never reallocated |
| `norm_`, `qraw_`, `kraw_`, `vraw_`, `gdp_gate_`, `decay_`, `beta_`, `qconv_`, `kconv_`, `vconv_`, `gdp_raw_`, `gdp_gated_`, `update_` | no | fixed session buffers, allocated once in `ensure_capacity`, freed only in the destructor |
| `state`, `qhist`, `khist`, `vhist` | no | `gdp_state_`/`conv_state_` plus the layer's fixed offset; contents change, addresses do not |
| `t` (the row loop) | no | `T == 1` forces `t = 0` |
| settle copies (`gdp_slots_`, `conv_slots_`, slot index) | not captured | guarded by `save_state_rows && t < T - 1`, never true when `T == 1` |
| `pos` | not used | the GDP sequence reads no position; sparse attention and the indexer, which do, stay outside the graph |
| `T`, `kGdpHeads`, `kGdpK`, `kGdpV`, `kHouse`, `kEps` | no | constants for the gated call |

Destruction order (review point 3): the destructor destroys the graph execs first, then frees the owned buffers,
then destroys the stream, because each capture bakes pointers into every owned buffer.

Host tests: `mistral5_graph_plan_test` covers the state machine, the exclusions, poisoning and the key; its
control shows that a key omitting the layer collapses two layers onto one graph, which the real key keeps apart.
The comparison table for the GPU window records `HALO_MISTRAL_TC` and `kv_fp8` state per run
(`branches/halo-mistral/evals/2026-12-19/gdp-graph/README.md`): direct versus replay, consecutive tokens, state
reset and a fresh session, with greedy-token equality, capture cost, graph memory and steady-state latency as
separate rows. The mistral host suite passes 6/6 without a card; graph parity, latency and capture counts are
pending the GPU window. No speed claim.
