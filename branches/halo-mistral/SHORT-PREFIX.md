# Skip sparse selection when the whole prefix fits

Design only. [NemoChonk in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/87a9305f08205364d0b1c3fcee77ef72f6477501/src/models/nemochonk.cpp#L321-L351) stores each index key but skips ranking when every key fits. Halocline still sorts these keys in `indexer_topk_kernel`. The selected set is identical, but the reduction order may differ.

### Implementation plan

- In `src/models/mistral5/model.cpp`, classify each row by its causal length, not the allocated context. Split a mixed block where that length exceeds `kSparseTopK`.
- Keep key projection, normalization and cache writes for every row. Later queries still need those keys.
- For eligible rows, omit index query and weight projections, scoring and sorting. Let the attention kernel visit consecutive positions without an index table.
- Preserve the existing ranked path beyond the cutoff. Start with BF16 target attention. Treat the drafter and FP8 as separate follow-ups.

### Acceptance checks

Test immediately below, at and above the cutoff, including a block that crosses it. Check later retrieval after an early bypass. Compare logits and greedy output against score-ordered attention. Require a quality gate for any numerical drift. Measure short prompt and decode latency separately. No speed claim or default change.

### Implementation (2026-12-18, branch m5-short-prefix on 20d1888)

Line numbers are as at base 20d1888. This section is the shipped truth; where it differs from the design
text above, this section wins.

What ships:

- `src/models/mistral5/sparse_bypass.hpp`: `SparseForceMode {Auto, Full, Bypass, Invalid}`,
  `parse_sparse_force`, and `skip_sparse_selection(pos, n, threshold)`. A `forward_rows` window covers
  positions `[pos, pos+n)` and its last row attends `[0, pos+n)`, so the window's largest causal context
  is `pos+n`. The predicate is true when that length does not exceed `threshold`: at `pos+n == threshold`
  the selection still selects every position and only reorders them.
- `forward_rows` starts at `model.cpp:1854`. The sparse mixer is the `mixer_kind != 0` branch,
  1945-2031 in the base: `store_sparse_kv` / `store_sparse_kv_fp8` per row at 1967-1972, `store_indexer_k`
  / `store_indexer_k_norm_fp8` per row at 1983-1996, then the chunk loop at 1999-2027 with
  `indexer_scores` / `indexer_scores_fp8` at 2004-2011, `indexer_topk` at 2013 and `sparse_attn` /
  `sparse_attn_fp8` at 2016-2025.
- The real skip path: with `Auto` and `skip_sparse_selection(pos, T, kSparseTopK)`, or with force
  `Bypass` on BF16 caches, the window runs no `indexer_scores`, no `indexer_scores_fp8` and no
  `indexer_topk`, and calls `sparse_attn` with `idx == nullptr`: `sparse_attn_kernel`
  (`kernels/ops.cu:301`) visits cache positions `0..nk-1` in order instead of an index table
  (`kernels.hpp:63-66`). Everything else in the mixer runs unchanged, including the `sa_wq/sa_wk/sa_wv`
  and `idx_wqb/idx_wk/idx_wproj` projections and every per-row cache write. The threshold is
  `kSparseTopK = 2048` (`model.cpp:85`); there is no 64 constant in this path.
- The claim, narrowed honestly: the bypass skips the selection kernels and the index-table reads. It does
  not skip attention, and it never did: the mixer's output needs an attention result, and feeding a zeroed
  scores row instead would select the first `k` cells, which is not the dense set above `k` cells. This is
  a numerics change (visit order), not bitwise-neutral, so the gates below decide it.
- Prefill is in scope and its semantics do not change: the window's rows are stored into the sparse K/V
  and indexer caches before the chunk loop reads them, so a multi-row window's intra-prompt context comes
  from the cache and the contiguous read covers exactly the same set. There is no mixed-block split: the
  gate is per window, all rows or none. That keeps every `n_tok` and the `proj` kernel choice
  (`model.cpp:1566-1574`) untouched, which is the review's "keep the row set unchanged".
- `--kv fp8` keeps selection (the FP8 kernels have no contiguous mode yet); the MTP drafter path
  (1816-1821) keeps selection. Force `Bypass` with `--kv fp8` warns and runs `Full`.
- `HALO_MISTRAL5_FORCE`: unset = `Auto` (the shipped predicate); `full` = selection on every window;
  `bypass` = the contiguous path on every window, which is wrong past the threshold and is a test mode,
  not a setting; any other value warns and runs `Auto`. The name takes the `5` from `src/models/mistral5`;
  the older engine variables in this file are `HALO_MISTRAL_*`.

### Host checks (ran 2026-12-18)

- `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON` with the ccache launchers.
- `cmake --build build --target model_mistral5 halocline mistral5_sparse_bypass_test mistral5_sparse_bypass_gpu_test mistral5_prefill_parity_test -j 3` — exit 0.
- `ctest --test-dir build -R '^mistral5_sparse_bypass_test$' --output-on-failure` — 1/1 passed
  (`tests/models/mistral5/sparse_bypass_test.cpp`: parse rows and the predicate rows at thresholds 64 and 2048).
- The two `-L gpu` tests compiled and were not run: the worker host must not touch the GPU.

### Pending GPU gates (none has run; exact commands)

The GPU host runs these in order. Nothing here claims a speed or quality number; the change ships behind
`Auto` with no measured gain claimed.

1. Kernel and engine fixture (needs a card; the engine part needs a pack as argument or `HALO_MISTRAL5_PACK`):

   ```sh
   ctest --test-dir build -R '^mistral5_sparse_bypass_gpu_test$' -L gpu --output-on-failure
   ./build/mistral5_sparse_bypass_gpu_test PACK.halo
   ```

   The kernel section asserts the contiguous mode is bitwise the identity index table and matches a double
   CPU reference. The engine section runs one fixed 12-token prompt through the real engine with
   `HALO_MISTRAL5_FORCE=full` and `=bypass` and prints the two greedy chains; the comparison is printed,
   not asserted.
2. Greedy identity, full against bypass (the review's "state the quality gate"). `tools/greedy_identity.py`
   takes two binaries, so wrap the same binary with the two forced modes; the tool pins `--adapt-swaps 0`
   and `--max-context 8192` itself:

   ```sh
   printf '#!/bin/sh\nexec env HALO_MISTRAL5_FORCE=full %s "$@"\n'  "$PWD/build/bin/halocline" > run-full.sh
   printf '#!/bin/sh\nexec env HALO_MISTRAL5_FORCE=bypass %s "$@"\n' "$PWD/build/bin/halocline" > run-bypass.sh
   chmod +x run-full.sh run-bypass.sh
   python3 tools/greedy_identity.py ./run-full.sh ./run-bypass.sh --model PACK.halo --tokens 300 -- --spec 0
   ```

   Point `--fixtures DIR` at the operator's corpus to widen past the bench fixtures (conv, struct, prose).
   `--spec 0` keeps the target path only; the drafter is a follow-up. TC: the change never alters `n_tok`,
   so the `n_tok > 8` kernel switch and the `HALO_MISTRAL_TC` rounding see the same row sets in both
   modes; one identity run with `HALO_MISTRAL_TC=1` in both wrappers records that.
3. KLD against the frozen BF16 base, through the decode path:

   ```sh
   python3 tools/ppl_gate.py --model PACK.halo --base BASE.kld --chunks 100 --t 3 --out kld-full   -- --spec 0
   HALO_MISTRAL5_FORCE=bypass python3 tools/ppl_gate.py --model PACK.halo --base BASE.kld --chunks 100 --t 3 --out kld-bypass -- --spec 0
   python3 tools/ppl_gate.py --diff kld-full/rows.tsv kld-bypass/rows.tsv
   ```

   Threshold: no numeric KLD limit for mistral5 exists in this repository, so the acceptance is
   operator-set; the mechanism is `ppl_gate.py --diff`'s paired interval (`docs/precision/quality.md`).
   If the numbers move, `docs/precision/` gains a mistral5 page in the same commit.
4. Timing before any merge (the review's ABBA demand): ABBA the previous build against this one with
   `halocline-bench`, expert tier pinned to the same placement in both arms, short-prompt prefill and
   decode timed separately, the GPU power limit recorded from `nvidia-smi`, and the raw logs and command
   lines kept in `evals/<date>/m5-short-prefix/`. No speed claim exists until that directory does.
5. SASS record (`sparse_attn_kernel` changed, so per-function hashes, not the whole object):

   ```sh
   cuobjdump -sass build/CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels/ops.cu.o | python3 -c '
import hashlib, re, sys
fn, h = None, {}
for line in sys.stdin:
    m = re.search(r"Function : (\S+)", line)
    if m: fn = m.group(1); h[fn] = hashlib.sha256()
    elif fn: h[fn].update(line.encode())
for fn, d in sorted(h.items()): print(fn, d.hexdigest())
'
   ```

   Run it on the previous build and this one under the same nvcc, keep the outputs in `gates/`, and check
   that only `sparse_attn_kernel`'s line changes. `cuobjdump` ships with the CUDA toolkit
   (`/opt/cuda/bin/cuobjdump` on this host); verified against this tree's `ops.cu.o`.
