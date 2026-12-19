# Restore Mistral sparse cells when a conversation returns

`halo-mistral` at `20d1888`. Target alternating conversations that otherwise repeat prefill. Start with text, BF16 KV and `--spec 0`. `lreq.draft` requires `o.spec >= 2` (`src/program/generate/adapter.cpp:363`), so `--spec 0` and `--spec 1` both run with `lreq.draft = false`. The first version therefore expects no draft layer. Do not change cache defaults or introduce a new persistence format implicitly.

### First failing control

Park conversation A. Process B on the same slot. Resume A. Require a successful cell capture and restore before checking the continuation. Matching text alone can hide a full prompt replay.

### State at this branch

`parks_cells`, `cells_bytes`, `save_cells` and `restore_cells` are implemented (`4f5e28e`) for the BF16 layout with no draft layer. `--kv fp8` and a draft layer report no image, so those conversations are read again. The engine and the host test read the layout rules from `src/models/mistral5/parked_cells.hpp`, so neither carries its own copy of the numbers. The Mistral path never sets `ConversationKvReuse::unchanged_tokens`, so no image is trimmed to an unchanged prefix here; that is the Qwen4exp snapshot path (`src/models/qwen4exp/conversation/conversation_snapshot.cpp:154-176`). The card gates in Completion criteria are pending.

### Implementation plan

1. Trace `capture`, `park_current` and `restore_image` in `src/program/serve/session_engine.cpp`. The defaults in `include/halo/model/adapter.hpp` estimate zero cell bytes but return `NotImplemented` for cell transfers.
2. Implement `parks_cells`, `cells_bytes`, `save_cells` and `restore_cells` together in the Mistral `Session`. Advertise support only for validated layouts. Keep GDP, convolution and tail ownership in `running_state` and `running_restored`.
3. Define a checked per-layer layout for K, V and index keys. Use the sparse layer ordinal and the original capacity strides in `forward_rows`. Save only the committed prefix. Use the same layout for admission estimates and copies.
4. `ConversationKv` mapping, pinned (`include/halo/core/conversation_cache.hpp:191-198`). One entry per sparse layer. `k` holds the layer's `[K | V]` rows: 2 * 256 BF16 per position, written as `heads = 1` and `head_dim = 256`, because the store's per-cell rate is a buffer's bytes divided by `cells`, and that must equal `heads * head_dim * 2` (`src/core/conversation_store.cpp:1270-1273`). The indexer K rows, 128 values and 256 bytes per position, go in `k_scale`: it is the fourth per-cell buffer in the same rule. `v_scale` stays empty; no field is reinterpreted. `pooled` is not used for them. It is a per-pooled-row buffer of float elements (`src/core/conversation_store.cpp:703-708`, `kv_part_bytes`), and the store gives it no bytes at all when `pooled_rows` is 0, so rows put there are not written; the blocky rule also rejects a `pooled` buffer with `pooled_rows` 0 (`src/core/conversation_store.cpp:1277-1278`). The image therefore reports `pooled_rows = 0` with an empty `pooled`, and the store derives `pooled_rows` from its own `row_cells_` on load (`conversation_store.cpp:802,936`), never from the parked image. `format` is the store's KV format id for the unrounded 16-bit layout: `kv_format_id` gives it 1 (`include/halo/dense/model.hpp:126-129`), and 0 is the struct's unset value. `page_size` is 1: one position per cell. `idx_dim = 128` is the indexer K width. No scores or selection metadata are saved.
5. Validate the entire image before any device write. Check model identity, format, layer count, extents and byte lengths. Synchronize copies before releasing host storage. Never adopt a partial restore.

### Completion criteria

Done in this branch: the host test `tests/models/mistral5/parked_cells_test.cpp` runs the engine's own layout code and checks the sizes, the store's block rule (`src/core/conversation_store.cpp:1270-1281`), the refusals (another format, a truncated buffer, an index block put in `pooled`, `pooled_rows` above zero, a scale block, a page size above one, a split head, another row width) and that a store cut keeps a row in place. Existing coverage nearby: `tests/core/conversation_store_test.cpp` writes an image with `format` 1 and reads it back cut at the match, and refuses a changed shared block; `tests/core/conversation_validation_test.cpp:142` rejects a corrupted indexer pooled row. The store's file tests do not run the Mistral image itself: only the card run below reads a real `save_cells` buffer back.

Pending: gate a parked resume against fresh prefill on the complete greedy token stream through decode, at the same `--seed`, not only the next logits, and verify the captured byte estimate. Test distinct prefixes, cancellation and eviction. Record restored tokens, RAM use and switch latency. Reject a design that bypasses memory admission or only improves same-slot reuse.
