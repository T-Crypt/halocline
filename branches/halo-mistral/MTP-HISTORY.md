# Batch draft history projections during text prefill

`Session::update_mtp_history` completes the pending tail first. It pairs each hidden row with the next staged BF16 embedding.
It saves the last hidden row for the next block. The session checks eligibility once.

Eligible blocks process at least `kMinHistoryRows` (four) cells together. Shorter blocks use `mtp_history_row`.
The batch reuses mixer scratch after the target finishes. `dirty_drafter_` covers the entire batch before the first cache write.

These paths do not use the batch:

- `hk::bf16_tc_on()` is true. Split-BF16 prefill does not enable this global decode setting.
- `--kv fp8`: the MTP sparse K/V cache stays BF16. The MTP indexer uses FP8. Both keep their per-row stores.
- An MXFP8 pack on any tile projection (`mtp_weights_are_bf16`): those weights route to `mxfp8_proj`, which the batch does not call.
- Image embeddings: `prefill_embeddings` keeps `update_mtp_history_embed`.
- Single-token drafting and verification settlement: unchanged.

The batch calls `bf16_proj_rows` directly for `d.linear`, `d.wk`, `d.wv` and `d.idx_wk`. It keeps FP32 activations. The `n_tok > 8` condition applies only to `tc_proj()` in `model.cpp`. With tensor cores enabled, `hk::bf16_proj` can call `bf16_tc_mm` even for one row. That kernel rounds activations to BF16.

### Checks

The kernel parity test is written and ran on the card (`ca76bb7`): `tests/models/mistral5/mtp_history_rows_parity_test.cpp`, registered as `mistral5_mtp_history_rows_parity_test` under the gpu label. It runs `rmsnorm_rows`, `layernorm_rows`, `embed_rmsnorm2_rows`, `store_sparse_kv_rows` and `store_indexer_k_rows` at the real geometry, random inputs:

- Result on the card: each rows kernel is bitwise equal to the per-row kernel it replaces (`rmsnorm_vec`, `layernorm_vec`, `embed_row` + `rmsnorm_vec` on both halves, `store_sparse_kv`, `store_indexer_k`). Against a double-precision CPU reference: max abs 9.722e-07, max rel 6.187e-06. `rmsnorm_rows` run on row 3 alone gives the same bits as row 3 of the eight-row tile. The store case writes a tile at `p0 = 3`, continues with two more rows at `3 + 8`, and checks the stored cells are the bf16 rounding of k and v.
- Row counts in the fixture: the rows kernels run a full eight-row tile, and `rmsnorm_rows` also runs a single-row tile, which serves as the position check. No tile of two to seven rows runs. The store kernels run full eight-row tiles, and `store_sparse_kv_rows` also runs a two-row continuation at `p0 = 3 + 8`.

The [kernel report](https://github.com/T-Crypt/halocline/pull/138#issuecomment-7873593149) predates the cache initialization and index epsilon fixes. The [ABBA files](evals/2026-12-19/mtp-history/) cover only `--spec 0`. Neither that control nor the greedy check below exercises the tile.

- Microbench (mean of 500 calls after 20 warmup, CUDA events): `rmsnorm_rows` 4.62 us/call, 43.9 GB/s (per-row path 35.36 us); `layernorm_rows` 4.02 us/call, 2.2 GB/s (31.15 us); `embed_rmsnorm2_rows` 7.80 us/call, 45.7 GB/s (88.97 us); `store_sparse_kv_rows` 2.44 us/call, 10.1 GB/s (19.43 us); `store_indexer_k_rows` 2.33 us/call, 2.6 GB/s (17.85 us).
- Greedy identity old against new (`--spec 0 --expert-cache 500`, 300 tokens): `GREEDY IDENTICAL`, 900/900; slot lines match, both arms 130 slots per layer (3640 slots, 11.33 GiB).
- ABBA decode: REF 52.274 vs NEW 52.278 tok/s (spreads 0.068% / 0.040%); prefill 134.04 vs 134.67 engine tok/s (+0.47%, overlapping spread). No difference beyond spread. Rows under `branches/halo-mistral/evals/2026-12-19/mtp-history/`.
- KLD: blocked on this host; the frozen mistral5 KLD base (`mistral5-bf16-trunk-base.kld`) is absent (staged on aphotic).
- [History arithmetic](evals/2026-12-21/history-arithmetic/): the previous tile changed the input projection and stored keys and values with tensor cores enabled. In each mode, the corrected dispatch matched the single-row reference bitwise for 32 prefix lengths and 31 splits. The comparison includes seven FP32 tensors, both caches, the pending tail and a reset after the last split.

The [active comparison](evals/2026-12-19/history-active/) matched greedy tokens but not draft counts. The [drafting run](evals/2026-12-20/history-draft/) had a cold opening control. Neither record proves tile execution or a speed gain. The Mistral quality adapter forces `--spec 0`. The frozen-base gate measures trunk quality, not draft history.

The [session check](evals/2026-12-21/history-session/) matched all 144 greedy IDs at 124 slots per layer. The control accepted 71 of 83 drafts. The candidate accepted 85 of 103. The policy uses confidence and measured window cost. The totals do not isolate a numerical difference.

In a separate diagnostic, the first text prefill used twelve eight-row tiles. Each path used the same sequence of eleven hidden rows. Both the full and split updates matched the per-row K, V and indexer keys through cell 9. The pending tail and the next three draft IDs matched. This checks one prefix, not an entire draft stream. The frozen-base gate remains open.

## Integrated comparison (2026-12-21)

The [integrated comparison](evals/2026-12-21/integrated-history/) uses upstream window logging and `--spec 4`. At 450 W, the five row kernels matched their per-row controls bitwise. Maximum errors against double were 1.079e-06 absolute and 7.931e-06 relative. See `gpu1/log` for the kernel timings. They exclude the projection chain.

The [earlier all-tile update](evals/2026-12-21/history-chain/) matched the per-row BF16 caches at 12 prefix lengths on one prompt. At 450 W, eight cells took 117.928 µs instead of 263.472 µs. One cell took 101.605 µs instead of 34.167 µs. These are isolated timings, not total prefill times.

All 900 greedy IDs matched, but draft counts differed on two prompts. The separate cold ABBA averaged 56.05035 versus 52.74320 ms/window and 17.96165 versus 18.96805 passes/s. Windows, expert lookups and host paging varied. The last control was fastest. This does not establish a speed gain.

The GPU selection had four skips and one failure. Both builds failed the adapter count. See `registry.inc`, `registry/log` and `gpu1/log`. The frozen BF16 gate remains open. It forces `--spec 0`, so it cannot check active history.
