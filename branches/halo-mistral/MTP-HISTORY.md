# Batch draft history projections during text prefill

`halo-mistral`. [llama.cpp #35052](https://github.com/ggml-org/llama.cpp/pull/35052) covers built-in NemoChonk MTP weights, not this optimization. Halocline already loads them. The local opportunity is in `Session::update_mtp_history`, which calls `mtp_history_row` repeatedly.

### State at this branch

`update_mtp_history_batched` runs the whole tile in one pass and is the path text prefill takes (`prefill_chunk`, before the per-row `update_mtp_history` fallback). Tile size: `kMtpHistoryTile` = 8 rows, one constant for the `mtp_hist_*` buffer sizes in `init` and for the loop. Eight is `bf16_proj_rows`' own token tile: the kernel processes `kNT` = 8 rows per block (`src/models/mistral5/kernels/proj_rows.cu:26,141`), so a tile of eight fills one token block and the projection computes no padding row. Below eight the kernel's `t < n_tok` guard skips the missing rows, so an uneven last tile is valid. The norm and store kernels put one row per block, so their row count only adds blocks. The tile reads the chunk's hidden rows from the session `hid_` buffer, which `forward_rows` fills for every row when `need_hidden` is set, so callers pass no hidden pointer. It keeps the pending tail row from the previous chunk and writes the new tail, so the order matches the per-row path row for row.

Excluded, each returning false before any tile work, so those rows keep the per-row kernels:

- `--kv fp8`: the FP8 sparse and indexer caches keep their per-row stores.
- An MXFP8 pack on any tile projection (`mtp_weights_are_bf16`): those weights route to `mxfp8_proj`, which the tile does not call.
- Image embeddings: `prefill_embeddings` keeps `update_mtp_history_embed`.
- Single-token drafting and verification settlement: unchanged.

The tile calls the bf16 row kernels directly for `d.linear`, `d.wk`, `d.wv` and `d.idx_wk`. `proj()` and its tensor-core path are excluded, so `HALO_MISTRAL_TC=1` cannot round tile activations.

### Implementation plan

- Start with BF16 text prefill. Leave single-token drafting, verification settlement and image embeddings unchanged.
- Collect consecutive token and hidden-state pairs in bounded tiles. Handle a pending tail from the previous chunk first. Pair each remaining hidden row with the following token, never its own token.
- Use the existing multi-column BF16 projection path for the MTP input projection and key, value and index projections. Preserve normalization and cache write order. Do not introduce tensor-core activation rounding.
- Retain the final hidden row as the next tail. Include the temporary buffer cost in session sizing before allocating expert slots.

### Checks

Written, pending the GPU window (the repo rule: a parity test for every new kernel, random inputs plus the real geometry, against the kernel it replaces and the plain CPU reference, CONTRIBUTING "What every change must include" 1):

- A GPU parity test for `embed_rmsnorm2_rows`, `rmsnorm_rows`, `layernorm_rows`, `store_sparse_kv_rows` and `store_indexer_k_rows`: compare each against the per-row kernel it replaces and a double-precision CPU reference, and report max absolute and relative error. Include a single-row tile, an uneven last tile and a continuation, so the tile width and the row's position in it cannot change a value.
- Cache bytes, tail position and subsequent draft IDs against the per-row history path.
- A profile line per kernel, an end-to-end prefill number from `halocline-bench`, draft acceptance and expert cache capacity measured separately, and the power limit for every number.
- Numerics: the tile runs `d.linear`, `d.wk`, `d.wv` and `d.idx_wk` through `kernels::bf16_proj_rows`, while the per-row path reaches the same shapes through `hk::bf16_proj`, because `proj()` only takes the row kernel above eight tokens (`model.cpp:1581-1590`). Two kernels, so the tile is not bitwise equal to the per-row history: the KLD gate against the frozen BF16 base is part of the acceptance, next to greedy identity with the expert tiers pinned.

No test covers this path yet: the tile calls CUDA kernels, and the card is serving. Keep the original behavior if workspace costs outweigh projection reuse.
