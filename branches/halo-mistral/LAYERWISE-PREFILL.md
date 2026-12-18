# Reuse expert uploads across adjacent prefill blocks

Design only. [llama.cpp draft #33946](https://github.com/ggml-org/llama.cpp/pull/33946) groups layers across microbatches. In Halocline, `prefill_chunk` runs `forward_rows` separately for each block. An expert streamed through scratch can require another upload in the next block.

### Implementation plan

- Start with adjacent text blocks, without drafting. Bound the group by a separate memory estimate for F32 residuals, routing records and expert partials.
- Process each layer across the group in causal order. Keep GDP history, convolution state and sparse KV writes in token order.
- Collect each block's routed uses before the grouped expert step. Map each expert to its consumer rows across blocks. Preserve the original selection index for combination.
- In `run_grouped_moe`, schedule each scratch upload before its consumers. Process all queued rows for that expert before reusing the slot. Do not assume the union fits in VRAM.
- Check cancellation between blocks. Report completed tokens only after the final layer. Keep single-block requests unchanged.

### Checks

Count actual upload bytes, not routing selections. Compare repeated and disjoint expert sets across boundaries. Check logits, state and greedy continuation. Report memory cost, time to first token and decode speed. Reject the policy if residual storage displaces enough cached experts to erase the gain.
