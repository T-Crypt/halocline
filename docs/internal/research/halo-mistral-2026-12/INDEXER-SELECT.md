# Indexer top-k selection: fewer global reads

Design only, no code in this PR. `indexer.cu` is src/models/mistral5/kernels/indexer.cu, `model.cpp` is src/models/mistral5/model.cpp, and `kernels.hpp` is include/halo/models/mistral5/kernels.hpp.

## Objective

`indexer_topk_kernel` reads each score nine times. Cut that to about one read at long context. Change no selected index and no score bit.

## What is true today

- `kSparseTopK = 2048` (model.cpp:85), `kScoreRows = 8` (model.cpp:67).
- Prefill writes row c at `scores_ + c * max_ctx_` (model.cpp:2009-2011) and selects at model.cpp:2013. MTP selects one row at stride 0 (model.cpp:1818). The contract `n_base + r * n_inc` is at kernels.hpp:54-56.
- Eight radix passes (indexer.cu:117-141) and one collect pass (indexer.cu:144-150) both load `sc[i]` from global memory (indexer.cu:122 and indexer.cu:145). Nine loads per score. The `n <= k` branch reads once (indexer.cu:101-113).
- `topk_order_key` (`src/models/mistral5/topk_key.hpp:18`) orders by descending score, then ascending index. It maps -0.0 to the +0.0 key. Row keys are therefore unique.
- indexer_test.cpp:85-117 checks selection against a CPU sort at `n_rows = 1` and stride 0.

## Correctness contract

Each row must return the index set that `indexer_topk` returns for the same scores. An exact tie at the k-th boundary goes to the lower index, -0.0 and +0.0 included. Positions past `min(k, n)` stay untouched. Descending order stays, as indexer_test.cpp:110 asserts.

### Implementation plan

Build option 1 first, then option 2 after a numerics review. Option 3 lives inside both.

1. `indexer.cu`, `indexer_topk_kernel`: move indexer.cu:114-157 into a `__device__` `radix_select` that takes `const float* src`.
2. Add `indexer_topk_stage1_kernel` and its wrapper in `indexer.cu`. Use one block per chunk and row. Copy p = 16384 scores into dynamic shared memory once. Select there, then write `min(k, chunk_len)` keys with a count. Request 80 KB with `cudaFuncSetAttribute`, as `src/kernels/cuda/window_gemm.cu:154` does. Check the return.
3. `indexer.cu`, new `indexer_topk_stage2_kernel`, a `uint64_t` `radix_select` overload, and its wrapper: one block per row over that row's keys, no score re-read, writing `min(k, n)` indices at `out_idx + row * k`.
4. `model.cpp`, `Session::forward_rows` (model.cpp:1854) at model.cpp:1999-2013 and model.cpp:1816-1818: `n <= k` keeps today's call, `n` up to p uses stage 1 alone, and larger `n` adds stage 2.
5. `model.cpp`, `prefill_scratch_vram_bytes` and `session_fixed_vram_bytes` (model.cpp:124 and model.cpp:134) plus the checks at model.cpp:1020-1021: add the winner buffer, its count array and the frees, sized `kScoreRows * ceil(max_ctx / p) * kSparseTopK * 8` bytes, 2 MB at max_ctx = 262144.
6. Option 3 defines the key rule for both stages. Stage 1 keeps its chunk's largest keys under the same key. A global winner cannot have k larger keys inside its own chunk. The chunk winners therefore cover the global top-k. Stage 2 breaks the boundary tie by index over that union. Store keys, not indices.
7. Option 2: one kernel in `indexer.cu` computes a chunk's scores in shared memory and selects there. Keep one warp per position and the segment, head and scale order of indexer.cu:33-59, so values stay bit-identical. Leave `indexer_scores` untouched.

Launches and bytes follow from the layout, not from measurement. A C-row chunk costs C + 1 launches today and C + 2 for long rows. One score costs 36 read bytes now. Stage 1 reads 4 and stage 2 reads 9 more at p = 16384.

Errors keep the current shape, `halo::log::error` then abort (indexer.cu:14-20). Validate rows, k as a power of two up to 2048, winner capacity and the chunk count. Also check `cudaFuncSetAttribute`. Add one `check` after each launch. Add no fallback, retry or silent skip.

## Test to write first

Add tests/models/mistral5/indexer_select_test.cpp, registered like CMakeLists.txt:196-200, and reuse the CPU sort at indexer_test.cpp:92-98. Set k = 2048, p = 16384.

- ties_at_boundary: n = 32768, indices 0 to 16383 score 1.0f, the rest 0.5f. Only 0 to 2047 may win.
- ties_across_chunks: the first 16384 score 0.5f, indices 16384 to 24575 score 1.0f. Winners are 16384 to 20479.
- signed_zero: -0.0f, then +0.0f, then 1.0f across a chunk edge.
- multi_row: 8 rows, `n_base = 16380`, `n_inc = 1`, stride 40000, the shape at model.cpp:2013.

Run it before any kernel change. It must pass there, because today's kernel defines the contract. A failure there is a reference defect: stop and report. The predicted behaviour failure is stage 1 without the index tie-break.

## Build and test

```
cmake -S . -B build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
ninja -C build-89
ctest --test-dir build-89 -R '^mistral5_indexer_test$' --output-on-failure
ctest --test-dir build-89 -R '^mistral5_indexer_select_test$' --output-on-failure
```

## Acceptance criteria

- The new test passes with mistral5_indexer_test, mistral5_topk_key_test and mistral5_fp8_cache_test.
- Each case matches the CPU reference index for index.
- The `n <= k` path still calls the unchanged kernel.
- The change touches only `indexer.cu`, `model.cpp`, `CMakeLists.txt` and the new test. It stays on sm_89. Add no new flags or environment variables. Leave other models alone.

## Stop conditions

- A pinned case fails on unchanged code.
- Shared memory will not fit 512 threads. sm_89 caps one block at 100 KB and has no thread-block clusters.
- A score byte differs. A fused kernel changes summation order, so it needs its own numerics decision. That includes tensor-core scoring.
- Work reaches another architecture or another model.

## Difference from PR #132 and PR #133

PR #132 skips short prefixes and PR #133 tiles score rows. This plan changes how one row is read during selection. It overlaps PR #133 in `indexer.cu`, `model.cpp` and `CMakeLists.txt`.

## 2026-12-20: staged selection only

These corrections supersede conflicting instructions above. Keep both score producers unchanged. Exclude fusion. Use `k = 2048` and `p = 16384` in the examples.

### Dispatch and storage

Declare the scratch interface in `kernels.hpp:54-57`. Update `mtp_step`, `forward_rows` and test callers (`model.cpp:1818,2013`, `indexer_test.cpp:107`). Dispatch each row by `n = n_base + row * n_inc`.

- For `n <= k`, call the unchanged selector.
- For `k < n <= p`, stage 1 writes sorted winners' indices directly at `out_idx + row*k`.
- For `n > p`, skip empty chunks. Keep each chunk's best `min(k, chunk_len)` keys using `topk_order_key(score, chunk_start + i)`. Every discarded key has k larger keys within its chunk. Stage 2 selects and sorts the global winners by descending key before decoding indices.

Reserve k slots per chunk. Only the last nonempty chunk can contribute fewer than k keys. Each stage 2 pass scans `M = floor(n/p)*k + min(k,n%p)` keys per long row. Omit the count array.

Check ceiling division, products and sums for overflow before allocation in both VRAM estimates and session setup (`model.cpp:120-135,981-1002,1020-1021`). Use `owned_` cleanup (`model.cpp:908`). At `max_ctx = 262144`, keys need `8*16*2048*8 = 2097152` bytes.

Request `16384*4 = 65536` dynamic bytes for scores. The separate static scratch totals 17424 bytes before padding (`indexer.cu:90-94`). Check the attribute result. Compare actual combined usage with the device's opt-in block limit. Stop if occupancy at 512 threads is zero.

For `n > p`, logical reads total `4*n + 72*M` bytes across both stages. Intermediate writes add `8*M` bytes. The estimate of nine extra read bytes per score assumes full chunks. A separate short-row launch adds one launch to a mixed batch. These are not measurements.

### Reference cases and negative controls

Ranges `[a,b)` start at zero-based position a and exclude b. Expect increasing positions within ties.

- Original `ties_across_chunks`: at `n = 24576`, expect `[16384,18432)`. Only one chunk supplies winners.
- Cross-chunk tie: at `n = 32768`, score `[15360,19456)` as 1 and everything else as 0. Expect `[15360,17408)`.
- Signed zero: at `n = 16386`, score `[0,2047)` as 1 and the remainder as -1. Set positions 16383 and 16384 to -0.0 and +0.0 respectively. Expect `[0,2047)` then 16383, even after swapping signs.
- Repeat `multi_row` with both `n_base = 16380` and `n_base = 2044`. Give each row's last valid position score 1, earlier positions 0 and padding 2. Expect `n-1` then `[0,min(k,n)-1)`. Check untouched output suffixes and unchanged score bytes.

Compare ordered indices against the CPU sort before and after implementation (`indexer_test.cpp:93-98,112`). Stop on any baseline mismatch. Check both the test and the selector. Require each registered test to pass without skips using `--no-tests=error`.

Apply these faults separately in test copies. Require each comparison to fail:

- Favor higher indices during local truncation. `ties_at_boundary` then retains `[14336,16384)` instead of `[0,2048)`.
- Break stage 2 ties by chunk-local position instead of full position. In `signed_zero`, position 16384 then beats 16383.
- Dispatch every row using the first row's length. The first row longer than p then loses its last position.
