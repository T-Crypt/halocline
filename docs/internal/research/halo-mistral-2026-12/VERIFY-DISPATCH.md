# Prove grouped MoE parity on Mistral 5 verify windows

Tests and fixtures only. Scope: `src/models/mistral5` and its tests. Base: commit 20d1888 on `halo-mistral`, branch
`m5-verify-dispatch`. The tree must be clean at that commit.

The design pass asked for tests. The implementation pass wrote them. This file now records what the tests do and what
they measured. Section 11 lists the decisions this work still needs.

Rules for the whole PR:

- Do not change any default.
- Do not add an env var or a flag.
- Do not add a second validator.
- Do not make or report speed claims. Report parity results only.
- Run Mistral suites only. Do not touch other models or their tests.

## 1. Result this PR produces

The suite proves these statements. Parity means: same input bytes give same output bits.

1. The grouped expert path and the per-row expert path produce bitwise equal `moe_latent_out_` rows on verify windows
   of 2, 3 and 4 rows.
2. The result does not depend on prefill. The new fixtures run no prefill-shape kernel. `prefill_parity_test.cpp`
   stays unchanged and keeps the prefill arms.
3. The cache policy difference changes placement only. It changes no output bit. Section 5.
4. No unsafe slot eviction and no pointer aliasing. Section 6.
5. Parity also holds from warm cache state, under cache churn and across the production chunk split. Section 7.

The branch claims bitwise equality at `src/models/mistral5/expert_group.hpp:1-9`. The comment at `model.cpp:1577-1580`
repeats it. This PR tests that claim on the window sizes the claim covers today: T in 2..4.

Coverage, stated narrowly:

- The fixtures call host helpers and CUDA kernels and build their own pointer table. They do not execute the
  production cache updates in `run_grouped_moe` (`model.cpp:1604-1631`, `1651-1674`) or `prepare_experts`
  (`model.cpp:1688-1737`). A defect in those loops cannot fail a mirror test unless the mirror copy is already wrong.
- The host suite proves the helpers, the two placement rules as the mirror copies them, the four invariants that a
  mirror can check, the four cache-policy arms and the chunk split. It runs no CUDA code.
- The GPU suite puts the mirror's placement on the card and runs the grouped kernels against the per-row kernel.
  It is written and it builds. The maintainer's 21:29 card run passed it. Section 10.
- The one prefill-shape case in the host suite is the chunker probe at 256 rows. It calls
  `chunk_expert_group_plan` only. It runs no kernel. Kernel coverage at that shape belongs to
  `prefill_parity_test.cpp`, unchanged.

## 2. What landed

- `src/models/mistral5/expert_cache_mirror.hpp` (new). `ExpertCacheMirror` holds `slot_expert_`, `expert_slot_`,
  `slot_stamp_`, `expert_heat_` and one clock, and replays both placement rules. `mirror_chunk_table` builds a
  chunk's per-entry pointer table the way the engine builds its host table. `mirror_provenance_violation` recomputes
  that table from the plan and the mirror state and reports the first entry that does not match.
  `kMirrorGroupEntries` and `kMirrorGroupScratchBlobs` copy the production chunk limits.
- `tests/models/mistral5/grouped_moe_parity_test.cpp` (new). The host suite: the helpers, arms A to D, invariants
  I1, I2, I4 and I5, and W1 to W6. Ctest name `mistral5_grouped_moe_parity_test`, label `cpu`, `TIMEOUT 60`
  (`CMakeLists.txt:185-189`).
- `tests/models/mistral5/grouped_moe_parity_gpu_test.cpp` (new). The GPU fixture: the same arms against the grouped
  kernels `mxfp4_expert_w1_group`, `mxfp4_expert_w2_group` and `mxfp4_expert_combine`, with the per-row
  `mxfp4_expert_ffn` as reference. Ctest name `mistral5_grouped_moe_parity_gpu_test`, label `gpu`, `TIMEOUT 180`
  (`CMakeLists.txt:219-223`).
- `CMakeLists.txt`. Two registration blocks, beside `mistral5_expert_group_test` and `mistral5_prefill_parity_test`.
- No change to `model.cpp`, `expert_group.hpp`, any kernel, any existing test, any default, flag or env var.

The host suite uses a 32-byte expert payload, an 8-float latent and a 16-byte poison gap. The GPU fixture uses the
production widths: `kBlobBytes` 3342336, `kMoeLatent` 768, `kMoeHidden` 4096, and a 4096-byte poison gap. The
comparison is the `same_bits` bit compare of `prefill_parity_test.cpp:29-34`.

## 3. Current code anchors

Line numbers match commit 20d1888. Re-check each line before you rely on it.

Path choice, in `src/models/mistral5/model.cpp`:

- `decode_window`: model.cpp:1137, window size check at model.cpp:1139-1140.
- `forward_rows`: model.cpp:1854, guard at model.cpp:1858.
- Branch point: model.cpp:2067-2075. `use_grouped_moe(slots_per_layer_, T)` at model.cpp:2067 selects grouped, the
  grouped call is at model.cpp:2068 and the per-row loop is at model.cpp:2070-2075.
- Rule: `use_grouped_moe` at `src/models/mistral5/expert_group.hpp:174`. Grouped runs when
  `slots_per_layer > 0 && rows > 1`. Windows of 2..4 rows take the grouped path. Single-row decode keeps the per-row
  path.
- Window size cap: `kMaxWindow = 4` at model.cpp:70. `max_window()` clamps `spec_` at model.cpp:1206-1208. The
  adapter rejects `--spec` above 4 at `src/models/mistral5/adapter.cpp:104`.
- Prefill block size: `kMinPrefillRows = 256` at model.cpp:64 sets the default block, not the size of every chunk.
  `prefill_chunk` (model.cpp:1189) and `prefill_embeddings` (model.cpp:1322) pass `n = std::min(prefill_rows_,
  remaining)` at model.cpp:1194 and model.cpp:1328. A tail chunk can have 2..4 rows, and it does take the grouped
  path. The window arms in this suite still keep their inputs out of prefill shapes.

Grouped path, `run_grouped_moe`, model.cpp:1581:

- Geometry guard: model.cpp:1582.
- Plan build, heat add, resident pick: model.cpp:1583-1593.
- Hit counters, from the cache contents before the block's loads: model.cpp:1595-1600.
- Evict cached experts the block leaves out: model.cpp:1604-1612.
- Admit the missing residents: free-slot scan and the refuse on a full layer at model.cpp:1619-1620, map write at
  model.cpp:1622-1623, blob copy at model.cpp:1625-1626, admit stamp at model.cpp:1629, resident pointer at
  model.cpp:1630.
- Reorder for cache, entry staging, plan uploads: model.cpp:1633-1646.
- Chunk plan call: model.cpp:1648-1649 with `kGroupEntries` and `kGroupScratchBlobs`.
- Chunk loop: model.cpp:1651-1682. The scratch map resets per chunk at model.cpp:1653. The scratch copy guard is at
  model.cpp:1663. The scratch blob copy is at model.cpp:1667-1668. The per-entry blob pointer is at model.cpp:1673.
  The table upload is at model.cpp:1675-1676. `mxfp4_expert_w1_group` is at model.cpp:1678-1679 and
  `mxfp4_expert_w2_group` at model.cpp:1680-1681.
- Combine in selection order: `mxfp4_expert_combine` at model.cpp:1683.

Per-row path, `model.cpp`:

- `prepare_experts`: model.cpp:1688. The cached-hit stamp is at model.cpp:1696. Free-slot scan at model.cpp:1699-1704.
  LRU eviction at model.cpp:1705-1714. Map write and admit stamp at model.cpp:1715-1717. Blob copy at
  model.cpp:1719-1722. Pointer write at model.cpp:1724. The no-cache branch at model.cpp:1726-1733 streams `kTopK`
  blobs through `expert_blobs_`. The counter is at model.cpp:1735.
- `run_routed_ffn`: model.cpp:1739. Pointer copy at model.cpp:1742. Kernel at model.cpp:1745.

Cache state, members at model.cpp:2176-2184: `expert_cache_` 2176, `slots_per_layer_` 2177, `expert_ptrs_dev_` 2178,
`host_ptrs_` 2179, `slot_expert_` and `expert_slot_` 2180, `slot_stamp_` 2181, `expert_heat_` 2182, `use_clock_` 2183,
`hits_` and `lookups_` 2184.

- The slot and heat arrays are assigned at model.cpp:1095-1098. The slot count comes from free VRAM at
  model.cpp:1079-1104, and a session keeps the cache only when slots per layer reach `kTopK` (model.cpp:1088-1092).
  `slots_per_layer_ = kTopK = 10` is therefore a reachable shape and is the shape W4b uses.
- Buffers: `expert_blobs_` scratch at model.cpp:1039, `expert_ptrs_dev_` at model.cpp:1041, `expert_partials_` at
  model.cpp:1042, `host_ptrs_` at model.cpp:1047, group host arrays at model.cpp:1049-1051. `R` is
  `prefill_rows_` at model.cpp:1003.
- One stream: `stream_` is created at model.cpp:913 and declared at model.cpp:2119. No second stream exists in the
  file.
- Constants: `kMoeLayers = 28` (model.cpp:60), `kMaxRows = 8` (model.cpp:63), `kMinPrefillRows = 256`
  (model.cpp:64), `kMaxWindow = 4` (model.cpp:70), `kMoeLatent = 768` (model.cpp:73), `kMoeHidden = 4096`
  (model.cpp:74), `kExperts = 512` (model.cpp:76), `kTopK = 10` (model.cpp:77), `kBlobBytes = 3342336`
  (model.cpp:93), `kGroupEntries = 2048` (model.cpp:68), `kGroupScratchBlobs = 32` (model.cpp:69).

Host helpers, `src/models/mistral5/expert_group.hpp`: `build_expert_group_plan` :39, `add_expert_group_heat` :70,
`select_resident_experts` :82-103, `reorder_expert_group_plan_for_cache` :107, `chunk_expert_group_plan` :139-171,
`use_grouped_moe` :174, `combine_expert_partials_ref` :177. All are pure host code. They need no GPU.

Existing tests, unchanged: `mistral5_expert_group_test` (`tests/models/mistral5/expert_group_test.cpp`) covers plan
order, the fallback rule, combine order, heat, resident choice, reorder and chunk bounds on its own fixtures.
`mistral5_prefill_parity_test` (`tests/models/mistral5/prefill_parity_test.cpp`) keeps the prefill-shape kernel arms.

## 4. The mirror and what it does not cover

`ExpertCacheMirror` is a copy of the engine's bookkeeping for one layer. It replays the two rules in the engine's
order:

- `grouped_block`: heat first, then the LFU resident set, then evict the cached experts the block leaves out, then
  admit the missing residents by the free-slot scan and stamp every resident expert (`model.cpp:1591-1631`).
- `per_row_block`: a cached expert only moves its stamp, otherwise the free-slot scan admits it, and a full layer
  evicts the least recently used slot (`model.cpp:1696-1722`). This rule never touches heat.

The mirror is a test copy. It is not the production loop. The engine updates its own cache inside `run_grouped_moe`
and `prepare_experts`, so a defect in those loops cannot fail a mirror test unless this copy is already wrong. The
mirror checks that the rules as copied keep the invariants and leave the answer alone. It does not check that the
engine runs them that way.

The GPU fixture narrows that gap but does not close it. It copies the mirror's placement onto the card: each blob
lands in the resident slot or the scratch index the mirror named, and the grouped kernels read the mirror's pointer
table. The kernels and the arithmetic are production. The cache update is still the mirror's.

The mirror holds no blob bytes. Its caller owns the resident and scratch regions and answers four questions:
`resident_blob(slot)`, `scratch_blob(index)`, `in_resident_region(ptr)` and `in_scratch_region(ptr)`. The host suite
answers with byte arenas. The GPU fixture answers with device addresses.

A later PR may move this bookkeeping out of `model.cpp` into `expert_group.hpp`. That same fixture would then drive
the extracted code. That extraction touches shared code and is outside this PR.

## 5. Cache-policy isolation, arms A to D

The grouped path picks residents with LFU heat. The per-row path evicts by LRU stamp. The two rules leave the cache
in different shapes after the same blocks. That is expected. It is not a defect. The defect would be an output that
depends on cache shape.

The suite isolates it this way:

1. Fix the arithmetic inputs. Every arm uses the same expert ids, the same weights and one seeded expert byte
   pattern.
2. Change only the cache history and the placement of the same blobs.
3. Require one bitwise answer across arms, against a per-row reference computed from the same bytes.
4. Keep counters out of the contract. Model.cpp:1595-1600 counts a grouped block before its loads. Model.cpp:1735
   counts each per-row use. Their meaning differs per path.

Arms, on a 16-slot layer, for each T in 2, 3 and 4:

- A, cold. An empty mirror, then the measured block. It admits `min(16, T * 10)` residents.
- B, warm per-row. Two one-row blocks over the same ids run first, so the layer the LRU rule filled is what the
  grouped block finds. All 16 residents are already placed. The measured block's slot numbers differ from arm A's.
- C, warm grouped. Two grouped blocks over other ids run first, so heat has grown across blocks. The second block
  reused all 16 residents. The measured block admitted and evicted nothing and streamed every one of its experts.
- D, churn. Section 7, W4.

Measured: every arm's output equals the per-row reference bit for bit, at every T. The placements differ across arms,
which is what makes the equality worth reading. The suite also pins the entry condition at the production values:
`use_grouped_moe(16, 1)` is false, `use_grouped_moe(0, 4)` is false, and `use_grouped_moe(16, T)` is true for T in
2..4.

## 6. The invariants, as tested

- I1, bijection: `bijection_ok()` checks that every occupied slot names one expert whose slot is that slot, that no
  two slots name one expert, and that every cached expert names a slot that names it back. The suite calls it after
  every block of every arm, including the two per-row blocks in arm B. `occupied_slots()` equals `cached_experts()`
  at the same points.
- I2, provenance: `mirror_provenance_violation` recomputes the expected pointer table from the ordered plan and the
  mirror's slot map, walking the plan's expert groups in order, and returns the index inside the chunk of the first
  entry whose pointer is not the expected one. The suite calls it on every chunk of every arm and requires -1. Its
  control is in section 8. The check reads the plan and the cache state. It is not the engine's table build at
  `model.cpp:1655-1673`.
- I3, no mid-block overwrite: source inspection, no test. `grep -n -A1 cudaMemcpyAsync src/models/mistral5/model.cpp`
  gives 28 hits. The four that name `expert_cache_` or `expert_blobs_` are at model.cpp:1625-1626, 1667-1668,
  1720-1721 and 1729-1730. Each one names `stream_`. Every other hit names `stream_` too. `stream_` is created once,
  at model.cpp:913, and no second stream exists in the file. Every grouped and per-row kernel call in
  `run_grouped_moe` and `run_routed_ffn` takes `stream_`. Conclusion: one stream writes and reads both regions, so no
  second stream can overwrite a blob mid-block.
- I4, scratch reuse across chunks: W5 in section 7.
- I5, region disjointness: the resident and scratch regions are separate allocations with a poison gap after every
  blob. After every arm the suite checks that every pointer of every chunk lies in exactly one region and that no
  byte in a gap changed. W6 adds the two-base check.
- I6, eviction order across mixed paths: arm B runs two per-row blocks and then a grouped block, and I1 holds after
  each step.

## 7. Warm state, churn and the chunk split (W1 to W6)

Warm state means: blocks ran first, so the cache shape differs at the first measured block.

- W1, cold. The measured block is the first block, T in 2, 3, 4. Bitwise equal to the reference.
- W2, warm per-row. Per-row blocks first, then the measured grouped block, same ids. Bitwise equal. This is also I6.
- W3, warm grouped. Grouped blocks first, then the measured block. Bitwise equal.
- W4, churn. A 12-slot layer, two id tiers at different selection rates: 10 anchor ids in 2-row blocks (+2 heat
  each) and 10 contender ids in 4-row blocks (+4 heat each), in the order anchor, contender, contender, anchor,
  anchor, anchor, anchor. The run admits 28 experts and evicts 16 over 2 evicting blocks. The measured block then
  sits in different slots and is bitwise equal. The resident selector prefers an already-cached expert at equal
  heat, so tiers of equal rate never evict; the run changes rates to force the two crossings.
- W4b, ten slots. `slots_per_layer_ = kTopK = 10`, T = 4, 40 distinct ids.
  The design pass claimed the chunker then returns two chunks with bypass counts 32 and 8. That claim was wrong. On a
  cold mirror `select_resident_experts` keeps the 10 hottest of the 40 (`expert_group.hpp:82-103`), so 30 experts
  stream and `chunk_expert_group_plan` returns one chunk of 40 entries with 30 scratch blobs. The suite asserts that
  one-chunk result, and it is bitwise equal too.
  The two-chunk premise needs at least 33 bypass experts. Build it with heat: two grouped blocks over 10 other ids
  fill all 10 slots, and those experts are hotter than any expert of the measured block. The measured block then
  streams all 40 of its experts and the chunker splits at the scratch limit: two chunks of 32 and 8 entries, with 32
  and 8 bypass experts and 32 and 8 scratch blobs bound. The guard at `model.cpp:1663` therefore never refuses. The
  10 hotter cached experts keep every slot. The answer stays bitwise equal.
  Calling the chunker with an all-zero resident mask on the same ordered plan also gives 32 and 8. The suite keeps
  that as a chunker bound probe only. It is not a production arm: `select_resident_experts` never hands the chunker a
  mask with no resident expert while the layer has slots.
- W5, stale scratch across chunks. In the W4b two-chunk run, chunk 2 binds scratch index 0 to an expert different
  from the one chunk 1 had there. Replaying the correct tables is deterministic. Filling the scratch area with the
  previous chunk's bytes instead makes every entry of chunk 2 read the wrong expert, and the answer changes. So a
  stale `hb[i]` cannot cross a chunk boundary unnoticed.
- W6, placement. The same expert blob read at a second base gives the same bits. A valid pointer to another expert's
  blob changes the answer, and the suite sees it. No gap byte changed.

The 256-row chunker probe, in the host suite: at the production pair (2048 entries, 32 scratch blobs) a 2560-entry
block with everything resident splits into 2048 and 512. The chunks are contiguous, none passes the entry bound, and
every entry is covered once. With nothing resident the same block splits at exactly 32 distinct bypass experts and
its widest chunk stays below 2048 entries. So the blob limit, not the entry bound, is what cuts a streamed block.

Note on end-to-end churn: the real `slots_per_layer_` comes from free VRAM at load time
(model.cpp:1079-1104). A test cannot set it. Do not claim controlled churn end to end. Controlled churn lives in the
host mirror and the GPU fixture. An optional observation run may serve greedy with `--spec 4` and compare accepted
tokens with `--spec 0` on a fixed prompt set. Report it as observation. Keep it out of any pass claim.

## 8. Negative controls

The suite reports only failed checks. A green run prints one line: `all grouped MoE parity tests passed`. The three
controls below are built to fail, and the suite asserts that they do:

- I2 alias control: one entry of one expert is aliased to another expert's scratch index inside one chunk.
  `mirror_provenance_violation` reports that entry index, and the aliased blob also changes the output bits. The same
  table without the alias reports no violation.
- W5 stale-scratch control: the wrong bytes in the scratch area are caught on every entry of chunk 2 and change the
  answer.
- W6 wrong-base control: a valid pointer to another expert's blob changes the answer. A copy of the same bytes at a
  second base does not.

These are the falsification evidence for the suite. A silent control would mean the checker is broken, not the cache.

## 9. Build and run, with results

`CMakeLists.txt:16` defaults `BUILD_TESTING` to OFF. Without the flag the new targets and ctest names do not exist.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
```

On this host `nvcc` is not on PATH, so add `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc`.

Host suite:

```sh
cmake --build build --target mistral5_grouped_moe_parity_test -j3
ctest --test-dir build -R "^mistral5_grouped_moe_parity_test$" --output-on-failure
```

Result:

```
    Start 5: mistral5_grouped_moe_parity_test
1/1 Test #5: mistral5_grouped_moe_parity_test ...   Passed    0.00 sec

100% tests passed out of 1
```

Existing Mistral host suites, in the same build tree:

```sh
ctest --test-dir build -L cpu -R "^mistral5" -E "_prefill_parity_" --output-on-failure
```

Result: 6 of 6 passed (`mistral5_fp8_cache_test`, `mistral5_draft_vocab_test`, `mistral5_verify_state_test`,
`mistral5_expert_group_test`, `mistral5_grouped_moe_parity_test`, `mistral5_topk_key_test`).

GPU fixture, built and passed in the maintainer's 21:29 card run:

```sh
cmake --build build --target mistral5_grouped_moe_parity_gpu_test -j3
```

Result: the target compiled and linked, `[77/77] Linking CXX executable mistral5_grouped_moe_parity_gpu_test`, and
`mistral5_grouped_moe_parity_gpu_test` passed in the maintainer's 21:29 card run. Check the ctest selection is
non-empty: a green run of zero selected tests is a failure. This PR changes no kernel object, so no microbench is
owed; report parity results only.

## 10. GPU gate

The maintainer's 21:29 card run passed `mistral5_grouped_moe_parity_gpu_test`. Its arms W1 to W6 state the same
churn, chunk and warm numbers the host suite measured.

The card run used a free RTX 4090. The serving engine holds 23.4 GiB of VRAM; see `branches/halo-mistral/README.md`.

```sh
ctest --test-dir build -R "^mistral5_(grouped_moe_parity_gpu|prefill_parity)_test$" --output-on-failure
```

The card command pairs `mistral5_prefill_parity_test` with the grouped fixture, so a grouped mismatch cannot be read
as a new defect when the prefill arms already show it.

## 11. Decisions still open

- GPU gate: passed in the maintainer's 21:29 card run (`mistral5_grouped_moe_parity_gpu_test` PASS); verbatim output
  is not recorded here.
- Decide whether to extract the cache bookkeeping from `run_grouped_moe` and `prepare_experts` into
  `expert_group.hpp`, so this fixture drives production code instead of a copy of it. That touches shared code and
  needs its own decision.
- Stop and report to the issue tracker when: a production arm shows a bit mismatch; an invariant fails on a
  production arm; a change to `model.cpp`, a new flag or a default change is needed to continue; or an existing
  assertion in `prefill_parity_test.cpp` or `expert_group_test.cpp` must be edited.
- Stop and hand back when: the unmodified tree at 20d1888 does not build; the GPU is busy or free VRAM is below the
  fit note in `branches/halo-mistral/README.md`; a path here overlaps an open PR; or the work grows past the files in
  section 2.

Residual risks: end-to-end churn is uncontrolled; the cache counters are outside the contract; and the mirror is a
fixture copy, not the production state machine.

## 12. Paired parity check, 2026-12-20

Use the [run record and reproduction steps](evals/2026-12-20/verify-dispatch/README.md) instead of the partial build in section 9.
Build both GPU targets before the paired check. Both passed on the same tree without skips.
The [earlier combined run](https://github.com/T-Crypt/halocline/pull/143#issuecomment-7875026881) reported only the grouped test for this PR.

The 256-row case checks host planning only. The grouped MXFP4 comparison in `prefill_parity_test.cpp:101-175` uses four rows.
The host fixture covers both W4b layouts. The GPU fixture covers the hot split.
Both reject an unexpected chunk count before indexing the tables.
The GPU alias control requires different bits after successful synchronization and both output copies.
A CUDA error now fails the test.
