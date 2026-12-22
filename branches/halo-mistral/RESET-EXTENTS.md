# Clear written cache rows instead of the entire context

Implemented for `halo-mistral` at `20d1888` (branch `m5-reset-extents`). See [research item 9](RESEARCH-speed-quality-attention-vision.md#L905). Focus on repeated short requests with a large configured context. This does not reduce allocated VRAM.

### Starting point

In `src/models/mistral5/model.cpp`, `Session::init` calls `clear_state_gpu`. The first position-zero request calls it again through `reset_state`. Every new sequence clears the maximum capacity of every sparse layer, regardless of the previous sequence length.

### Implementation plan

1. Start with a host test for an exclusive dirty end. Write a verification window, reject its last rows, then reset. The cleared interval must include the rejected rows. A tracker based on committed length must fail this test.
2. Keep the full initialization clear. Track separate target and drafter high-water marks. Advance before enqueueing writes so partial failures cannot hide dirty cells.
3. Cover `forward_rows`, `mtp_step`, `update_mtp_history`, `mtp_history_row` and `mtp_history_row_embed`. Include restored cache ranges. Never lower either bound during rollback or a shorter checkpoint restore.
4. Extract the range calculations from `clear_state_gpu`. Keep full clears for GDP and convolution state. Preserve all host resets in `reset_state`.
5. For BF16, clear K and V separately at their original capacity strides in each sparse layer. Clear index keys separately. FP8 uses `kKvRowBytes` and `kIndexerRowBytes`. Draft KV stays BF16 even with FP8 index keys.
6. Queue clears on `stream_`. Reset bounds only after successful submission. Propagate errors and prevent reuse after an incomplete reset.

### Completion criteria

Extend `mistral5_verify_state_test` with empty, full, aborted and repeatedly reset prefixes. Poison the written rows in a GPU fixture. Require zeroes throughout each dirty interval and intact guards outside it. Compare the next response against a fresh session, including draft rejection and image-to-text transitions.

Measure reset time and request latency across fixed and varying context sizes. Reject any stale read or cross-request difference. Do not trade isolation for speed.

### Implemented state on `m5-reset-extents` (2026-12-18)

`Session` keeps two high-water marks and clears only the rows they cover. The marks and the interval walk are host
code in `src/models/mistral5/reset_extents.hpp`; `Session::clear_state_gpu` and `Session::reset_state` in
`src/models/mistral5/model.cpp` use them. Plan point 6 is implemented stricter than written: the bounds drop after
the stream reports success, not after submission alone, so a queued `cudaMemsetAsync` that fails at the sync cannot
leave the session calling stale rows clean.

### The marks and the span walk

`CacheMarks` holds the exclusive end of the rows written since the last full clear. `raise(row_end)` moves it up and
clamps to the cache capacity. Nothing lowers it. Only `cleared()` does, and only `reset_state` calls it, after the
clears ran on the card.

`Session` holds two: `dirty_target_` for the target's 8 sparse layers, `dirty_drafter_` for the drafter's MTP KV and
indexer caches. `CacheBuffer` carries one class's geometry: base pointer, layer count, capacity stride, row size.
`for_each_clear_span(buffers, count, rows, visit)` calls `visit(span_start, bytes)` once per layer, in buffer order,
and stops at the first visit that fails. It names no CUDA call, so `mistral5_verify_state_test` drives the same walk
over host bytes. A null base is a class the session does not allocate: no drafter, or the other cache format.

### Where the marks rise

Each mark rises before the kernel that writes sparse KV or indexer rows is enqueued. A kernel that then fails to
enqueue cannot hide a written row from the next reset.

| write path | raises | to |
|---|---|---|
| `forward_rows`, inside the sparse layer branch | `dirty_target_` | `pos + T` |
| `mtp_step` | `dirty_drafter_` | `cell + 1` |
| `update_mtp_history`, before the first tile store | `dirty_drafter_` | `cell + n` |
| `mtp_history_row` | `dirty_drafter_` | `cell + 1` |
| `mtp_history_row_embed` | `dirty_drafter_` | `cell + 1` |
| `raise_dirty_bounds`, the restore hook | both marks | `row_end` |

A rejected verify window, a rolled-back draft and a restore of a shorter conversation all leave the rows they wrote
inside a mark, so a reset clears them. `mistral5_verify_state_test` holds the rejected-tail case as its first check,
and the case beside it shows the same caches cleared to the committed length leaving those rows written: a tracker
keyed on committed length fails it.

### What a reset clears

`init` keeps the full clear, `clear_state_gpu(max_ctx_, max_ctx_)`, and a failed clear or a failed sync after it now
refuses to bring the session up.

`reset_state` keeps every host reset it had (`pend_T_`, `pend_pos_`, `tail_cell_`, `n_draft_`, `state_capture_T_`)
and then clears:

- the GDP and convolution state in full, as before;
- rows `[0, dirty_target_.end())` of the target's classes;
- rows `[0, dirty_drafter_.end())` of the drafter's classes.

Each class keeps the capacity stride it was allocated with, so a short clear never reaches another layer's rows.
BF16 clears K and V as separate classes inside one stride, and the index keys as a class of their own. FP8 clears one
packed span per layer with `f8::kKvRowBytes` and `f8::kIndexerRowBytes`. The drafter's KV stays BF16 in both modes;
only its indexer rows follow `--kv fp8`.

### The incomplete-reset guard

`reset_state` queues the clears on `stream_` and then synchronizes the stream. Both marks drop to zero only after
that sync reports success. An enqueue that fails, and an enqueue that fails later at this sync, both set
`reset_incomplete_` and leave both marks where they were, so the rows the failed reset was to clear stay covered.

Nothing in the model layer clears `reset_incomplete_` except a `reset_state` that completes. While it is set the
session refuses work with `mistral5: the session reset is incomplete, so its caches may hold stale cells; start a
new session`, from `refuse_incomplete_reset()`. The checks sit in `settle`, `running_state` and `running_restored`:

- `settle` is the check behind `decode_window`, `prefill_chunk`, `prefill_embeddings` and `draft_begin`, so all four
  refuse before a window or a draft starts;
- `running_state` checks at its top, so it also refuses `save == false`, which does not settle;
- `running_restored` checks at its top.

`resample_row`, `copy_logits` and `row_logprobs` also refuse while the flag is set: `reset_incomplete_` checks at
`model.cpp:1262`, `model.cpp:1282` and `model.cpp:1291`. `draft_end` reads what the last window left; after a refused
window there is no new window to read, and `reset_state` already zeroed `n_draft_`, so `draft_end` returns no drafts.

A request at `pos == 0` calls `reset_state` first, which is the recovery path: if that reset completes, the flag
clears and the session serves again; if it fails again, the request fails and both marks keep their rows. The bounds
therefore never drop to zero while a reset is incomplete, and the only state that starts at zero bounds is a new
`Session` from `make_session`, after its own full clear. The added `cudaStreamSynchronize` runs once per new
sequence, at position zero, where the same request synchronizes on `stream_` later in any case (at sampling, or per
prompt chunk), so the wait moves earlier rather than being added.

### The hook PR #142 calls

`void raise_dirty_bounds(int64_t row_end)` in `Session` (model.cpp:1493). It raises both the target and the drafter
mark and never lowers one, so `restore_cells` may call it once per restored layer or once in total. It takes no layer
argument: a mark covers a class of cache, not one layer, so a layer argument would be unread. The call takes one past
the last row the restore writes back, so the bounds carry the restored range into the next reset, including a restore
of a shorter conversation than the one before it.

This branch adds the hook, and PR #142's `restore_cells` calls `raise_dirty_bounds(positions)` once it has validated
the image and before it writes any layer. To let #142 compile before this branch lands, #142 also adds a default no-op
`ModelSession::raise_dirty_bounds(int64_t)`; when both changes are present, this Session method overrides it. Until
both merge, #142 without #141 marks nothing because the base hook is a no-op; when #141 is present the call raises
both marks and a later reset clears the restored rows.

### Host checks that ran

`mistral5_verify_state_test` covers empty, full, aborted and repeatedly reset prefixes, a rollback and a shorter
restore, the capacity clamp, both cache modes' row sizes, a session with no drafter, a refused span and its retry,
the mark behaviour, and the committed-length control the review asked for. The host cases drive
`for_each_clear_span` and `CacheMarks` over one byte per cache byte, with the classes laid out at the capacity
strides `clear_state_gpu` gives them.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 \
      -DBUILD_TESTING=ON -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build --target mistral5_verify_state_test mistral5_reset_extents_gpu_test -j3
ctest --test-dir build -R 'mistral5_verify_state_test' --output-on-failure                    # Passed, 1/1
ctest --test-dir build -R 'mistral5_(verify_state|fp8_cache|draft_vocab|expert_group|topk_key)_test$' \
      --output-on-failure                                                                     # Passed, 5/5
```

`mistral5_reset_extents_gpu_test` is built and registered with the `gpu` label
(`ctest --test-dir build -N -L gpu -R reset_extents` lists it). The maintainer's 21:29 card run passed it: the
poisoned-rows fixture requires the dirty interval zero and the guard rows intact.

### Session checks

The [text replay](evals/2026-12-19/reset-text/) covers draft rejection and repeated resets.
The [image replay and timer](evals/2026-12-19/reset-image/) cover the transition from image to text and two context capacities.
The timer measures the current implementation, not a speedup over the parent.

### Correction to reset recovery and timing (2026-12-20)

A failed reset preserves both incoming bounds, even if they were zero.
A successful position-zero retry clears the flag and both bounds in the same session.
The reset adds a stream synchronization. The later sampling or prompt synchronization still runs.
The [timing record](evals/2026-12-19/reset-image/) does not isolate the cost of this extra wait.

This branch defines `Session::raise_dirty_bounds` but has no restore caller.
The host test checks the marks, not dispatch from `restore_cells` in a combined build with #142.
