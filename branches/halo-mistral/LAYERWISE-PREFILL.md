# Reuse expert uploads across adjacent prefill blocks

Design only. [llama.cpp draft #33946](https://github.com/ggml-org/llama.cpp/pull/33946) groups layers across microbatches. In Halocline, `prefill_chunk` runs `forward_rows` separately for each block. An expert streamed through scratch can require another upload in the next block.

### Implementation plan

- Start with adjacent text blocks, without drafting. Bound the group by a separate memory estimate for F32 residuals, routing records and expert partials.
- Process each layer across the group in causal order. Keep GDP history, convolution state and sparse KV writes in token order.
- Collect each block's routed uses before the grouped expert step. Map each expert to its consumer rows across blocks. Preserve the original selection index for combination.
- In `run_grouped_moe`, schedule each scratch upload before its consumers. Process all queued rows for that expert before reusing the slot. Do not assume the union fits in VRAM.
- Cancellation rule: `r.stop` (`model.cpp:1256`) is read between blocks, and every wait inside a grouped step is an
  unconditional `cudaEventSynchronize`, never a cancellation point. A dropped block is dropped before that step's
  first upload, so no layer state runs ahead of the reported prefix and there is nothing to roll back.
- Memory estimate: the shipped change adds no per-block buffers. `streams_` is `R * 3 * kH * 2` (model.cpp:1031)
  and `expert_partials_` is `R * kTopK * kMoeLatent * 4` (model.cpp:1074). At `R = 16` those are 294,912 B and
  491,520 B. The per-row and per-block totals stay in `prefill_row_vram_bytes` and `prefill_scratch_vram_bytes`
  (model.cpp:102, 125), so a grouped estimate is compared against them in code. The reuse window adds one int per
  expert and one per slot, sized by `scratch_cap`.
- Keep single-block requests unchanged.

### Checks

Count actual upload bytes, not routing selections. Compare repeated and disjoint expert sets across boundaries. Check logits, state and greedy continuation. Report memory cost, time to first token and decode speed. Reject the policy if residual storage displaces enough cached experts to erase the gain.

### State

Implemented inside `run_grouped_moe` (`src/models/mistral5/model.cpp`) on top of `--transfer-overlap`. No speed or byte result is available yet: the GPU arms in `branches/halo-mistral/evals/2026-12-19/layerwise-prefill/` wait for an exclusive GPU window.

What the change does: the scratch slot assignment persists across the grouped chunks of one grouped expert step instead of restarting per chunk. `src/models/mistral5/expert_slot_cache.hpp` holds the policy as pure host code - expert to slot stays bound across chunks, a hit skips the upload, and a full cache evicts the slot with the oldest use stamp. The host test `mistral5_expert_slot_cache_test` pins the hit, eviction, remap and tie rules.

Safety, which the chunk loop enforces:
- The reuse window is one grouped expert step. `slot_expert_`, `expert_slot_` and `slot_stamp_` are session members (`src/models/mistral5/model.hpp`); `ExpertSlotCache` is built per step (`model.cpp:1732`). A slot bound inside a step stays bound across that step's chunks; nothing is promised between steps, so an expert with more consumers than slots keeps its upload only while the consumers are inside one step.
- A slot's bytes live in the bank that uploaded them. A hit points at that bank; a rebind uploads into the current bank and records it. A hit also waits the current bank's ready event before its grouped kernel reads.
- Before a rebind overwrites a slot's bytes, the compute waits that bank's consumed event. The rebind also waits the bank's ready event, which proves the previous upload of the same staging bytes left host memory.
- Within one chunk the chunk planner still limits distinct scratch experts to one bank's blobs, so a chunk never needs more slot writes than the bank holds.
- Arithmetic is unchanged: the combine step reads the same pointer table, and each expert's bytes are identical.

Cancellation rule: cancellation is checked only at block and group boundaries, and every wait is bounded. A rebind's event waits cannot be cancelled mid-wait; they finish, then the next boundary check stops the request. `drain_streams()` runs on every error path, so no queued upload survives its buffers.

Layer-major grouping across blocks is the measured follow-up, not this change: it needs the separate memory estimate the plan asks for, `R * 3 * kH * 2` bytes of residual streams and `R * kTopK * kMoeLatent * 4` bytes of expert partials per extra block. This change removes the repeated upload those blocks would pay while adding no device allocation: the slot cache reuses the same scratch blobs, and its host table is `kExperts` ints.
