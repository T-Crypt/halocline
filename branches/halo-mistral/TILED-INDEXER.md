# Share index keys across verification rows

Design only. [llama.cpp #33993](https://github.com/ggml-org/llama.cpp/pull/33993) proposes a small-batch tile for the four-head lightning indexer. Halocline groups top-k selection but still launches one score kernel per query row in `Session::forward_rows`.

### Implementation plan

- Add a BF16 multi-row scorer in `src/models/mistral5/kernels/indexer.cu`. Start with adjacent rows of one verification window.
- Load each key tile once. Reuse it across queries while retaining independent weights and accumulators for each row.
- Enforce the causal limit `pos + row + 1` per query. Write into the existing score layout using `max_ctx_` as the stride. Leave top-k and tie ordering unchanged.
- Preserve the existing reduction tree. Keep BF16 keys in their original format until conversion to float. [llama.cpp #35101](https://github.com/ggml-org/llama.cpp/pull/35101) explains why narrowing through half can reverse close scores.

### Acceptance checks

Compare every valid score and ordered index against the current kernel. Include partial tiles, cutoff ties and large finite keys. Check long-prefix verification time and register pressure. Reject a tile that slows single-row decode. No performance claim.

### Implementation (branch m5-tiled-indexer on 20d1888)

Shipped:

- `indexer_scores_rows_kernel` + `indexer_scores_rows` in `src/models/mistral5/kernels/indexer.cu`, declared in
  `include/halo/models/mistral5/kernels.hpp`. One block scores a tile of up to 8 adjacent rows against the same BF16
  key cache; each warp owns one position, reads and converts the key once, and runs `indexer_scores_kernel`'s
  arithmetic per row unchanged, so scores are bit-identical to the single-row kernel on the same inputs. Row r's
  causal length is `n_base + r * n_inc`, the `indexer_topk_kernel` row convention; keys stay BF16 until the existing
  float conversion; scores use the existing `max_ctx_` pitch.
- `model.cpp` `forward_rows`: the BF16 chunk loop scores a whole `kScoreRows` chunk in one launch when the chunk has
  more than one row. Single-row decode keeps the single-row kernel. The FP8 path is untouched.
- `tests/models/mistral5/indexer_rows_gpu_test.cpp` (`halo_gpu_test`): rows {1,2,5,8} over causal starts {1,17,300}
  and strides {1,2}, every valid score compared bit for bit against per-row `indexer_scores`, nothing written beyond
  each row's causal length (sentinel check), and duplicated keys plus bf16-max-finite keys reaching the unchanged
  top-k with identical ordered indices.

Pending the GPU window (no card ran in this change's build):

- the parity test run above; long-prefix verification time and register pressure (`ptxas -v` for the new kernel);
  the single-row-decode timing control that decides whether the tile stays on by default. No performance claim is
  made anywhere in this branch until those numbers exist.
- The review's measurement set, armed as commands, tiers pinned, the box's power limit recorded at run time, ABBA of
  the previous build against this one, output under `branches/halo-mistral/results/tiled-indexer/`:
  1. microbench line: us per call and achieved GB/s for `indexer_scores_rows` at `C = 8` against eight per-row
     `indexer_scores` calls, at `n = 4096` (verification window) and `n = 256` (late decode chunk);
  2. `halocline-bench` rows for long-prefix verification decode and for prefill - the scorer loop also runs in
     prefill chunks of up to `kScoreRows = 8` rows, and the tile is sized for exactly that width (hard cap in the
     launcher, 16 KB shared memory), which is the answer to the review's "limit it or size it" point;
  3. decode ABBA as the single-row control: the wiring keeps the single-row kernel for one-row chunks, so single-row
     decode must be within run-to-run range with the tile in;
  4. greedy identity against the previous build with the expert tiers pinned - the scorer claims unchanged bits, so
     the check is required.
