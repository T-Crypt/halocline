# Start draft routing before Mistral attention

Design only for `halo-mistral` at `20d1888`. This proposal changes scheduling, not the draft count in #134 or the history calculations in #138.

### Why this can work

In `src/models/mistral5/model.cpp`, compare `Session::mtp_step` with `Session::forward_rows`. The target already schedules the shortcut router before attention. The draft step waits until after `d.shared_w2`, although its router consumes `mtp_x_`, not `mtp_res_`.

### Implementation plan

1. Add the draft-wait counter described under "Measuring the wait" below. Record a baseline trace of `mtp_step` with drafting enabled. Stop if this wait has no measurable cost.
2. In `mtp_step`, locate `proj(d.linear, ...)`. Immediately after this projection, normalize `mtp_x_` with `d.shortcut_norm` into `mtp_routed_in_`.
3. Move the `d.gate` projection, `router_topk`, device-to-host ID copy and event recording together. Preserve the existing error checks and stream. Remove the original copies of those calls.
4. Keep attention, KV writes and the shared branch in their current order. Keep `d.down` before the host wait. Wait on the recorded event immediately before `prepare_experts(kMtpLayer, ...)`.
5. Confirm that no intervening operation overwrites `expert_w_dev_`, `mtp_routed_in_` or the ID buffers. Keep routing, cache mutation and expert execution in draft order. Do not introduce a second stream or move the target router.

### Measuring the wait

The draft step's wait is the `cudaEventSynchronize(router_event_)` in `mtp_step`, immediately before `prepare_experts(kMtpLayer, ...)`.
`router_event_` is created with `cudaEventDisableTiming` (`model.cpp:924`), so the event answers ordering only. It cannot time itself.

Measure it with two `std::chrono::steady_clock::now()` reads around that one wait, and sum the deltas into a session member
`timing_draft_wait_ms_`. Report it in the existing `mistral5 timing:` line the destructor writes when `--diag-mistral-timing` is
set (`model.cpp:892-899`). No new environment variable and no new flag: the counter rides the line the branch already prints.
The draft step runs once per drafted token, so the line reports it per token beside `sparse_sync` and `router_sync`.

`timing_router_sync_ms_` cannot serve as a proxy. `forward_rows` increments it only for the target router's wait
(`model.cpp:2071-2073`), so a delta read across a draft step is always zero.

### Validation and rejection

Build `halocline`, `mistral5_router_test` and `mistral5_verify_state_test` with `BUILD_TESTING=ON`. The existing tests
alone cannot detect a stale event. No Mistral 5 test calls `mtp_step`, `draft_begin` or `decode_window`, so no host test
reaches the draft step.

Add the two-step fixture as a card test in `tests/models/mistral5/draft_router_test.cpp`, registered with `halo_gpu_test`
as the repo's other card tests are (`CMakeLists.txt:40`). It runs in the card window. Give the two steps distinct
consecutive router selections. Require ordered IDs and weights to match the original sequence at both steps. Force the
second step to reuse the first selection, and require that control to fail the second check.

Compare `--spec 2` and `--spec 4` separately against their own baselines. Include rejection and continuation. Use `--spec 0` as an unaffected control. Check draft IDs, acceptance counts, final tokens and cache placement. Reject a shorter wait that does not improve time per committed token.
