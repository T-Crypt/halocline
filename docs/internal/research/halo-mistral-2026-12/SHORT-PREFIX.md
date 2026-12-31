# Skip sparse selection when the whole prefix fits

Implemented (branch `m5-short-prefix`); the implementation and card results below are the shipped state. [NemoChonk in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/87a9305f08205364d0b1c3fcee77ef72f6477501/src/models/nemochonk.cpp#L321-L351) stores each index key but skips ranking when every key fits. Halocline sorted these keys in `indexer_topk_kernel`; the shipped window skips that ranking when the whole prefix fits `kSparseTopK`. The selected set is identical, but the reduction order may differ.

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
  (`kernels.hpp:63-66`). The kernel ends the shared-memory probability write with a block barrier before
  any thread reads a probability written by another warp. Everything else in the mixer runs unchanged,
  including the `sa_wq/sa_wk/sa_wv` and `idx_wqb/idx_wk/idx_wproj` projections and every per-row cache
  write. The threshold is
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
- `--diag-sparse-force`: unset = `Auto` (the shipped predicate); `full` = selection on every window;
  `bypass` = the contiguous path on every window, which is wrong past the threshold and is a test mode,
  not a setting; any other value warns and runs `Auto`. It is a diagnostic flag, off by default. The
  older engine variables in this file are `HALO_MISTRAL_*`.

### Host checks (2026-12-20)

- `cmake -S . -B /tmp/p132-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON`
  with the ccache launchers.
- `cmake --build /tmp/p132-build --target mistral5_sparse_bypass_test mistral5_sparse_bypass_gpu_test -j 6` — exit 0.
  With `-DWERROR=ON` the build stops on the existing `vision.cpp` STB unused-function and `mxfp4.cu`
  `kBlobBytes` warnings that prerequisite #223 fixes separately.
- `ctest --test-dir /tmp/p132-build -R '^mistral5_sparse_bypass_test$' --no-tests=error --output-on-failure` — 1/1 passed
  (`tests/models/mistral5/sparse_bypass_test.cpp`: parse rows and the predicate rows at thresholds 64 and 2048,
  including context 2047, the two-row window crossing at 2047 and the nine-row window crossing at 2040).
- `mistral5_sparse_bypass_gpu_test` compiled and was not run: the worker host must not touch the GPU.

### Card gates (partially run; exact commands)

The GPU host runs these in order. Recorded card results and the still-open gates are below.

1. Kernel and engine fixture (needs a card; the engine part needs a pack as argument or `HALO_MISTRAL5_PACK`):

   ```sh
   ctest --test-dir build -R '^mistral5_sparse_bypass_gpu_test$' -L gpu --output-on-failure
   ./build/mistral5_sparse_bypass_gpu_test PACK.halo
   ```

   The kernel section runs at `kPositions` 1, 37, 257, 2047 and 2048. At each it checks the CUDA API
   returns, finite outputs, bitwise equality of the contiguous mode with the identity index table,
   `indexer_topk` returning the reverse score order for strictly increasing scores, and agreement of
   contiguous and ranked attention within 1e-4 abs/rel against a double CPU reference. The engine
   section runs one fixed 12-token prompt through the real engine with `--diag-sparse-force full` and
   `bypass` and prints the two greedy chains; the comparison is printed, not asserted. The recorded
   card run was at 37 positions before the block barrier: section 1 passed (`sparse_attn` contiguous
   against the double CPU reference: max abs 3.4e-8, max rel 1.355e-5). The barrier and the expanded
   positions are not yet run on the card.
2. Greedy identity, full against bypass (the review's "state the quality gate"). `tools/greedy_identity.py`
   takes two binaries, so wrap the same binary with the two forced modes; the tool pins `--adapt-swaps 0`
   and `--max-context 8192` itself:

   ```sh
   printf '#!/bin/sh\nexec %s --diag-sparse-force full "$@"\n'  "$PWD/build/bin/halocline" > run-full.sh
   printf '#!/bin/sh\nexec %s --diag-sparse-force bypass "$@"\n' "$PWD/build/bin/halocline" > run-bypass.sh
   chmod +x run-full.sh run-bypass.sh
   python3 tools/greedy_identity.py ./run-full.sh ./run-bypass.sh --model PACK.halo --tokens 300 -- --spec 0
   ```

   Point `--fixtures DIR` at the operator's corpus to widen past the bench fixtures (conv, struct, prose).
   `--spec 0` tests the target alone. Compare the same block sizes in both modes.
   Test exact and fast prefill separately because they use different projection precision paths.
   Status: open, not run on the card.
3. KLD against the frozen BF16 base, through the decode path:

   ```sh
   python3 tools/ppl_gate.py --model PACK.halo --base BASE.kld --chunks 100 --t 3 --out kld-full   -- --spec 0
   python3 tools/ppl_gate.py --model PACK.halo --base BASE.kld --chunks 100 --t 3 --out kld-bypass -- --spec 0 --diag-sparse-force bypass
   python3 tools/ppl_gate.py --diff kld-full/rows.tsv kld-bypass/rows.tsv
   ```

   Threshold: no numeric KLD limit for mistral5 exists in this repository, so the acceptance is
   operator-set; the mechanism is `ppl_gate.py --diff`'s paired interval (`docs/precision/quality.md`).
   If the numbers move, `docs/precision/` gains a mistral5 page in the same commit.
   Status: blocked; the frozen mistral5 KLD base is absent on this host (recorded in the eval README).
4. Timing before any merge (the review's ABBA demand): ABBA the previous build against this one with
   `halocline-bench`, expert tier pinned to the same placement in both arms, short-prompt prefill and
   decode timed separately, the GPU power limit recorded from `nvidia-smi`, and the raw logs and command
   lines kept in `branches/halo-mistral/evals/2026-12-19/short-prefix/`. Recorded screening run on the
   card (one fixture, host RAM/SSD tier not pinned, 450 W, both arms 3640 slots, `--diag-sparse-force
   full` against `bypass`): decode means 49.53 vs 54.05 tok/s (full spread 5.52, A1 cold; bypass spread
   0.07); warm full 52.29 -> bypass +3.4%. Prefill warm flat: 135.2 vs 135.1 engine tok/s. Rows and
   README are in that eval directory. The ABBA of the previous build against this one with expert tiers
   pinned is still open.
5. SASS record (CPU only, recorded in `gates/m5-short-prefix/`): per-object and per-function hashes from
   `tools/halocline/sass_gate.py` over the nine `model_mistral5` CUDA objects, base 20d1888 (`buildbase`)
   against the branch head with the block barrier (`/tmp/p132-build`), CUDA 13.5, sm_89, Release.
   `sass-object-compare.txt` reports `8 identical, 1 differ, 0 gone, 0 new`: only `ops.cu.o` changes
   (`04a551c1bd95ef59 -> 8b5e6c4ea460fa37`).
   `sass-compare.txt` reports `49 identical, 1 differ, 0 gone, 0 new`: only `sparse_attn_kernel` in
   `ops.cu.o` changes (`59d880219aff21d2 -> b6a67428c7157947`); the other eight objects hash the same
   as at the base.

### Gate corrections for PR #132 (2026-12-20)

The [greedy screen](https://github.com/T-Crypt/halocline/pull/132#issuecomment-7876398841) on `034faac0` failed on `struct`. Only `conv` matched before the failure. Do not claim identity.
`tools/greedy_identity.py` omits `--adapt-swaps` for Mistral. Check expert placement in both logs.

Use these commands instead of step 3. The earlier `kld-full` command selects Auto, not Full.
Auto already bypasses ranking on short BF16 windows. For this comparison, require a frozen Mistral base with 100 chunks.
Check that every scored context fits the selection limit before forcing bypass. Use fresh output directories.

```sh
python3 tools/ppl_gate.py --engine-bin "$ENGINE" --model "$PACK" --base "$BASE" --chunks 100 --t 1 --out kld-full -- --spec 0 --expert-cache 500 --diag-sparse-force full
python3 tools/ppl_gate.py --engine-bin "$ENGINE" --model "$PACK" --base "$BASE" --chunks 100 --t 1 --out kld-bypass -- --spec 0 --expert-cache 500 --diag-sparse-force bypass
python3 tools/ppl_gate.py --diff kld-full/rows.tsv kld-bypass/rows.tsv
```

Check each engine log for the requested mode. Require complete, unique, matching chunk, position and target rows before the diff.
Report PPL, mean and p99 KLD and top-1 for both arms. The paired interval from `--diff` covers the mean difference, not p99.
Repeat the comparison with the previous binary and the candidate defaults before any release decision.
The [timing rows](evals/2026-12-19/short-prefix/) compare forced modes only. Their JSON commit identifies the benchmark, not the engine wrapper.
