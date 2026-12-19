# Trade prefill workspace for expert cache capacity

Design draft for `halo-mistral`. The current session allocates row buffers before it sizes the GPU expert cache. Short prompts may leave much of that workspace unused during decode.

### Implementation plan

- Extract the row selection in `Session::init` into a host helper in `src/models/mistral5`. Keep the current policy as the control.
- Use `prefill_row_vram_bytes` and `session_fixed_vram_bytes` to predict the remaining slots per layer for each candidate. Reconcile estimates against the actual allocations. Do not charge memory twice if the free-memory sample already excludes it.
- First test smaller blocks using the existing diagnostic override. Do not infer future prompt length at session creation.
- Compare a cache-biased policy against the control at the same context. Preserve the reserve, minimum verification width and cache-off behavior. Choose a smaller block only if it buys complete slots across layers.
- Retain `prefill_rows_` as the common allocation bound, chunk limit and pointer stride. Do not resize live buffers during a request.

### Decision criteria

Check memory thresholds on both sides of each step. Compare estimated and actual slot counts with and without the draft layer. Check greedy identity across chunk boundaries. Record cache hits, time to first token and generation speed separately on short and long requests.

Extra chunks can slow long prompts. Reject a default change without workload evidence. This proposal does not depend on the read-ahead drafts.

### State

Implemented; the default policy is the control, and no performance claim is made before the GPU arms in
`branches/halo-mistral/evals/2026-12-19/prefill-budget/` are recorded.

- The choice rule is pure host code in `src/models/mistral5/prefill_budget.hpp`: `pick_prefill_rows` and
  `predicted_slots_per_layer`. The host test `mistral5_prefill_rows_test` pins both sides of the fit boundary,
  the strictly-more rule, the tie rule and the fallback.
- Baseline (control, the default): the ladder `{2048, 1024, 512, 256}` rows (`kMaxPrefillRows`, 1024, 512,
  `kMinPrefillRows`), tried largest first. A block fits when `free >= fixed + rows * row_bytes + reserve +
  min_cache`, with `reserve = 700 MiB` and the unchanged automatic cache floor
  `min_cache = min(kExperts, 96) * cache_layers * kBlobBytes` (96 blobs per layer at 3342336 bytes). When no
  block fits, the choice stays at the smallest block, as before.
- Cache-biased policy (`--prefill-cache-bias`, off by default): for every fitting block it predicts
  `floor((free - fixed - rows * row_bytes - reserve) / kBlobBytes / cache_layers)`, capped at `kExperts`, and
  takes a smaller block only when that prediction is strictly more slots per layer than the control choice.
  A tie keeps the larger block. The cache itself is still built only when slots per layer reach the minimum
  verification width `kTopK` (session cache sizing unchanged); `min_rows` stays the common allocation bound,
  chunk limit and pointer stride, and no live buffer resizes during a request.
- `--prefill-rows N` (off by default) pins the block: 8 to 4096, validated at startup as a named error. It
  replaces the `HALO_MISTRAL_PREFILL_ROWS` environment knob, so the diagnostic is a flag as CONTRIBUTING
  requires (review point 2).
