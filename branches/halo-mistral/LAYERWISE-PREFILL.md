# Scratch reuse within a grouped expert step

`run_grouped_moe` shares scratch slots across chunks of one call. It does not share them across layers or prefill blocks.
A single block can contain many chunks. The [screening results](evals/2026-12-19/layerwise-prefill/README.md) do not show consistent savings on generic prompts.

## State

`src/models/mistral5/model.cpp` selects resident experts before it assigns scratch slots. The session maps `slot_expert_`, `expert_slot_` and `slot_stamp_` track residents.
`ExpertSlotCache` tracks nonresident experts only. The function creates it before the chunk loop and discards it on return.

`expert_group.hpp` keeps each expert's uses contiguous and preserves each selection index.
The planner limits both entries and distinct scratch experts per chunk. Only an entry limit can split one expert's uses.
The next chunk consumes the rest of that group first, before another expert can evict its slot.
This also works when the group exceeds `kGroupEntries` more than once.

A hit refreshes the slot's timestamp and skips the copy. A miss uses a free slot or replaces the least recently used slot.
The session halves each layer's usage counts before every sixteenth grouped update. This reduces the influence of earlier prompts.

- Blocks with more than four rows process experts in file order. Each chunk needs at most 16 uploads, including new cache admissions.
- The 32 scratch slots hold two adjacent chunks. Before uploading chunk `n + 1`, the upload stream waits for chunk `n - 1` to finish.
- Shorter blocks process retained hits while misses transfer. Later misses reuse scratch on the compute stream.
- The combine kernel reads partials in the original selection order.

## Tensor prefill

With split-BF16 prefill, groups in blocks of at least 512 rows run on a separate stream after the router event.
Each group unpacks both MXFP4 matrices into BF16. Both products accumulate in FP32.
The inverse selection map restores the original top-k order. The compute stream waits for the expert result before normalization.
The expert stream has independent weights, activations and partials because the mixer still uses its own buffers.

Each pinned registration covers one expert layer. A single blob transfer must not cross a CUDA registration boundary.

## Cancellation and memory

`prefill_chunk` finishes `forward_rows`, updates optional draft history, synchronizes the stream and reports progress.
It checks `r.stop` only if another block remains. No layer advances into that block before the check.
This differs from [layer-major scheduling](https://github.com/ggml-org/llama.cpp/pull/33946), which would need a separate cancellation rule.

The change reuses the existing device blobs. For each additional block of `R` rows, layer-major scheduling would need at least these buffers:

- BF16 residual streams: `R * 3 * kH * 2` bytes (`streams_`).
- F32 expert partials: `R * kTopK * kMoeLatent * 4` bytes (`expert_partials_`).

This implementation adds neither buffer. The host vectors contain `kExperts` integers, `kGroupScratchBlobs` integers and `kGroupScratchBlobs` timestamps of type `uint64_t`.
The cache also stores a `uint64_t` clock.

## Checks

`mistral5_expert_group_test` checks cache aging, hit ordering and ownership across adjacent chunks.
`mistral5_expert_slot_cache_test` exercises the planner and cache together. It checks split and disjoint groups, selection indices, slot ownership, eviction counts and direct dispatch conditions.
It models upload decisions, not CUDA traffic. The [evaluation protocol](evals/2026-12-19/layerwise-prefill/README.md) requires matching traces, state, logits and greedy output before timing.
