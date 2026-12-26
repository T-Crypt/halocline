# Shared K/V tiles for Mistral 5 sparse MQA

Base commit: `20d1888afd9c0c69c34e468a9e3f4bffd538ec54`, branch `halo-mistral`. The design and the
implementation live in this PR: the tile kernel, the single-path launcher, the gpu parity test and the header
constants are in the tree. The gpu measurement gates ran on the card; recorded results are under Status and in
`branches/halo-mistral/evals/2026-12-19/shared-kv-tiles/`. The SASS per-function record is under
`gates/m5-shared-kv-tiles/`.

Subject kernel: `sparse_attn_kernel` (`src/models/mistral5/kernels/ops.cu:301`), launched by
`sparse_attn` (`src/models/mistral5/kernels/ops.cu:461`).

## Problem

The kernel launches one block per query head (`ops.cu:467`). Mistral 5 sparse MQA has 16 query heads and one
K/V head. Constants: `kSparseHeads = 16`, `kSparseHeadDim = 256`, `kSparseTopK = 2048`
(`src/models/mistral5/model.cpp:83-85`), `kSparseLayers = 8` (`model.cpp:59`).

The K and V cache arguments carry no head index (`include/halo/models/mistral5/kernels.hpp:63-66`). Every head
block reads the same gathered rows. Each selected row is therefore read 16 times per launch, once per head.

Reuse one gathered row for several heads inside one block. That is the whole change.

## Scope

In scope:

- The BF16 path `sparse_attn` and `sparse_attn_kernel` only.
- `src/models/mistral5/kernels/ops.cu`, one new test file, its `CMakeLists.txt` registration, and the SASS
  gate hashes for the one affected object.

Out of scope:

- The FP8 sibling `sparse_attn_fp8` (`src/models/mistral5/kernels/fp8_cache.cu:106`). Its rows are interleaved
  528-byte `[K e4m3 | V e4m3 | 4 scales]` blocks and its dot uses two 128-element accumulators with per-group
  scales. That is a different tile shape and a different reduction order. It gets its own PR.
- Thread-block clusters and distributed shared memory. The build is sm_89 only and the engine refuses other
  compute capabilities (`docs/platforms.md:3-4`). Clusters are not available there. This design stays
  intra-block. No `__cluster_dims__`, no cluster launch attribute, no cooperative launch, no grid sync.
- Multi-query-row softmax state. This change keeps one softmax state per block, as today.

## Boundary with #133 (DSA indexer)

The assignment names `#133` as the indexer item. That plan is "share index keys across verification rows". The
`halo-mistral` tree holds no reference to it.

The DSA indexer is a different subsystem. It has 4 heads of 128 dimensions and its own cache
(`model.cpp:86-87`, `ik_cache_`). It runs `indexer_scores` then `indexer_topk` before attention
(`model.cpp:2013`), and writes the `idx` array that attention consumes.

The split:

- #133 owns score computation and top-k selection. It may change the selected set, the tie rule, and the order
  of `idx`.
- This PR owns only what a block does with a fixed `idx` array. It changes no score, no selection, and no order.
- The parity test in this PR fixes `idx` on the host and feeds it to both paths. It therefore stays valid after
  #133 lands, whatever `idx` holds.
- If #133 changes the order of `idx`, bit-identity against the frozen base is lost by #133, not here. The V
  accumulation walks `idx` in order, so a new order is a new sum. That change needs the KLD route. It does not
  change this design.

## Baseline arithmetic (source counts, not traffic)

Per launch means one query row in one sparse layer. Block = 256 threads, grid = 16 blocks.

- Static shared memory per block: 17,444 B. `sq[256]` 1,024 B, `ss[2048]` 8,192 B, `probs[2048]` 8,192 B,
  `red[8]` 32 B, `sval` 4 B.
- Guard: `head_dim != 256 || k <= 0 || k > 2048` aborts (`ops.cu:463-466`).
- K elements read per launch at k = 2048: 16 x 2048 x 256 = 8,388,608, which is 16,777,216 B.
- V elements read per launch: the same. K plus V: 16,777,216 elements, which is 33,554,432 B, exactly 32 MiB.
- One token runs 8 sparse layers: 268,435,456 B of source reads.
- Global load instructions at k = 2048: 33,554,432, because each load moves one 2-byte value.
- The score phase reads a row with 256 scalar 2-byte loads by one thread. Lanes in one warp read rows 512 B
  apart, so lane addresses differ by 512 B. Address arithmetic alone shows each lane lands in a different
  32-byte sector. This PR draws no conclusion beyond that.

## Design

One block serves `G` query heads and walks the selected rows in tiles of `C` rows. A tile holds the gathered K
rows, then the gathered V rows, in the same shared-memory buffer.

Recommended shape: `G = 2`, `C = 128`, block = 256 threads, grid = 8 blocks.

### Shared-memory layout for G = 2

`C = 128` follows from the thread map, not from the memory limit. `C = 256 / G` gives one dot per thread.
The memory limit would allow `C = 160`.

The shared part is dynamic only:

- Score and probability array. `G * 2048` float. 16,384 bytes.
- Query copy. `G * 256` float. 2,048 bytes.
- Row tile. 128 rows at 516 B pitch. 66,048 bytes.
- Dynamic total. 84,480 bytes.

Static arrays stay out of the table: `red[8]`, `mx`, and `inv`, 40 B.

- The dynamic part exceeds the 49,152 B default. The launcher must opt in with
  `cudaFuncAttributeMaxDynamicSharedMemorySize`, as many kernels here already do, for example
  `src/models/qwen4exp/kernels/qsa_dec_attn.cu:718`.
- sm_89 allows 101,376 B per block, and 102,400 B is 1 KiB over that maximum
  (`evals/2026-11-17/halocline-d8-kv/README.md:59-60`). 84,480 B fits, with 16,896 B spare.
- Expect one block per SM, because two blocks need 168,960 B. T4 reads the real figure from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

Row pitch in the tile: 258 BF16 elements, 516 B, that is 129 four-byte words. The extra 2 elements are padding.

### Thread map

Phase 1, scores, per tile:

- `g = tid % G`, `j = tile_base + tid / G`.
- `G x C = 256` equals the block size, so every thread runs exactly one dot.
- Threads with `j >= k` skip the phase work and reach every barrier. Skipping never returns a thread before a
  later barrier. The staged `idx[j]` reads are guarded by `j < nt` (`nt` is the rows in the tile, so `j < nt`
  implies `base + j < kk`), which also covers the partial final tile.
- Each dot keeps today's shape: one accumulator, `d` from 0 to 255 ascending, `q_[g][d] * bf_to_f(row[d])`,
  then one multiply by `scale`.

Phase 2, softmax, per head in ascending `g`:

- Read `s_ + g * 2048` with today's map `j = tid, tid + 256, tid + 512, ...` ascending.
- Run the same max, exp, sum, and reciprocal code as today, in the same order.
- Add a `__syncthreads()` between heads. `red[8]` and `inv` are shared.
- Rescale in place: `s_[g * 2048 + j] = s_[g * 2048 + j] * inv`. The `probs[2048]` array goes away. The stored
  value is the same rounded product the current kernel writes to `probs`, so the value is unchanged.

Phase 3, values, per tile:

- Thread `tid` owns output dimension `tid` for all `G` heads, with `G` accumulators in registers.
- Walk tiles in ascending base order. Inside a tile walk rows in ascending order.
- `acc[g] += s_[g * 2048 + j] * bf_to_f(tile[row][tid])`.
- Write `out[(h_base + g) * 256 + tid] = acc[g]`.

The tile staging loop:

- Warp `w` stages rows `w, w + 8, w + 16, ...` of the tile. Staging covers the rows in the tile (`r < nt`), so a
  partial final tile stages fewer rows and no thread reads `idx` past `kk`. At `C = 128` the 256 staging slots
  (`j < nt` pairs of `j = tid / G`) land on exactly 8 warps x 8 rows.
- Each row takes 4 passes of 32 four-byte loads, 64 loads per thread per tile.
- One warp instruction reads 128 contiguous bytes of one gathered row. The loads are coalesced in the usual
  sense.

### Bank and alignment arithmetic

These numbers decide the layout. They are address arithmetic, not measurements.

- Score phase: consecutive lanes share a row and split by head. A warp touches 16 rows. Word address
  `row * 129 + (d >> 1)`. `129 mod 32 = 1`, so the 16 rows hit 16 distinct banks. Each word serves two lanes
  from the same row, which is a multicast of one word. No conflict.
- Value phase: 32 lanes read 32 consecutive dimensions of one row. That is 16 words, two lanes per word.
  No conflict.
- Softmax phase: 32 lanes read 32 consecutive words. No conflict.
- Query copy: row-major `q_[g][d]`. The two head lanes for one row read addresses 256 words apart, which map
  to the same bank on every `d`. This is a recorded 2-way conflict. A `q_[d][g]` transpose is deferred: it
  trades a load conflict in the score phase for a store conflict in staging, and the score phase is not the
  measured bottleneck until an arm says otherwise.
- Staging: warp-per-row word passes write 32 consecutive words. No conflict.
- A 16-byte aligned pitch, that is a pitch that is a multiple of 4 words, cannot be odd. The 16-row patterns
  then lose conflict freedom. `pitch = 520 B` keeps 16 distinct banks but breaks `uint4` stores. `pitch = 528 B`
  gives only 8 distinct banks for 16 rows, so it adds a 2-way conflict. The odd 516 B pitch is why staging uses
  four-byte stores and not `uint4`.

### Launch and resource math

Shape: `G = 2` at `k = 2048`. The grid is 8 blocks. The block is 256 threads. A launch has 2,048 threads,
down from 4,096.
- Tiles per phase: 2048 / 128 = 16. Tile loadings per block: 32, because K and V reuse one buffer.
- K read from global: 4 x 2048 x 256 = 2,097,152 elements, 4,194,304 B. V the same. K plus V: 8,388,608 B.
  That is a quarter of the corrected baseline source read, 33,554,432 B.
- One token, 8 sparse layers: 67,108,864 B of source reads, a quarter of 268,435,456 B.
- Global load instructions: 2,097,152, against 33,554,432 in the baseline. Sixteen times fewer. Three factors:
  each row serves `G = 2` heads, and K and V together are read once per head pair, so a row is read `2 x 2` fewer
  times, and 4-byte loads replace 2-byte loads.
- Staging stores to shared memory per thread per tile: 64.
- New shared-memory word loads per launch: 4,194,304 in the dot phase (one K word per lane; the two head lanes
  of a word issue the same access, which is a multicast of one bank cycle). The value phase is 12,582,912 word
  accesses per launch: the V tile is read by both head lanes of the block, so 4,194,304 tile words are 8,388,608
  lane accesses, plus 4,194,304 `probs` word reads. Per head: 6,291,456 word reads for K and V together, and
  2,097,152 for `probs`; K plus V per head is 12,582,912 B of tile reads, the same bytes the current kernel
  gathers from global per head.
- Shared-memory loads that stay the same: 8,388,608 for `q_` reads.
- FMA count per launch is unchanged: 16,777,216 FMAs, 8,388,608 in the score dots and 8,388,608 in the value
  accumulation, from 16 heads x 2048 rows x 256 dimensions. The tile change moves where the operands live; it
  moves no FMA.
- Register accumulators per thread: 2, plus the working set of the active phase.
- Blocks per SM: expect 1, read back by T4.
- Occupied SMs per launch: at most 8, down from at most 16. The design trades block count for reuse.

For `G = 4`, `C = 64`: this layout costs `G x 8,704 B + C x 516 B` dynamic, so `G = 4, C = 64` needs 135,488 B,
over the 101,376 B sm_89 limit. The 69,888 B figure (128 score/probability floats, 1,024 B, 2,048 B of query and
65,792 B of tile) is the per-head-group share of the layout, not a launchable block request. A launchable `G = 4`
variant needs its score array shrunk to the rows a block owns, which is a different kernel. Not this PR.

For `G = 1`, `C = 256`: this is the current kernel plus staging. Shared memory would be 8,192 + 1,024 +
256 x 516 = 141,312 B, above the sm_89 limit. Rejected. It buys nothing anyway.

## Numerics contract

The primary route must be bitwise neutral. Four invariants hold it:

1. One dot is one thread, one accumulator, ascending `d` from 0 to 255, then one multiply by `scale`.
2. The per-head max and sum keep the current map `j = tid + 256 * i`. It runs ascending per thread. Keep the
   warp butterfly with offsets 16 down to 1. Keep lane 0 writing `red[warp]`. Keep the `tid == 0` pass over
   `red[0..7]` ascending.
3. Each output dimension has one accumulator that walks all `j` from 0 to `k - 1` ascending. Tile splits do not
   change that sequence, because tile bases ascend and rows within a tile ascend.
4. `probs` stays an explicit rounded fp32 value that the value phase reads. Do not fold `inv` into the
   accumulator or into `scale`.

Consequences:

- The primary route needs no KLD run, because no arithmetic step changes. Greedy identity is the cheap
  end-to-end confirmation (`tools/greedy_identity.py REF NEW --model PACK`, see `docs/testing.md`).
- Any variant that changes one of the four invariants must run the KLD gate. The frozen base is in
  `branches/halo-mistral/scripts/KLD_BASE.md`. That includes online softmax with rescaling, per-tile partial
  sums, and any cross-block sum.
- A bitwise kernel change also means `--kv fp8` output cannot change, since the fp8 variant is untouched. The
  FP8 label misses one path though: `mtp_step` calls `sparse_attn` with its BF16 MTP KV cache even under
  `--kv fp8` (`model.cpp:1820`); only the target sparse layer switches to `sparse_attn_fp8` (`model.cpp:2023`). So
  the tile path does run for MTP rows under fp8, and the bitwise change covers that path; it is not untouched.

## Alternatives and why this PR does not take them

- Online softmax, flash style rescaling. Rejected for the primary route. It changes invariants 2 and 4, so the
  output changes, so KLD becomes the acceptance gate. Revisit only if the isolated arm needs it.
- Split rows across blocks, then combine partial max and sum. Rejected. The combine changes the sum tree. It
  also needs atomics or a second pass, and atomics are unordered by design.
- Split scores and values into two kernels with a `probs` array in global memory. Deferred. It restores 16
  blocks in each pass and allows a dim split. It needs a new per-row scratch. That scratch is
  16 x 2048 x 4 = 131,072 bytes per row. With `kScoreRows = 8` rows in flight it is 1,048,576 bytes permanent.
  Add it to the two accounting functions
  `prefill_scratch_vram_bytes` (`model.cpp:120`) and `session_fixed_vram_bytes` (`model.cpp:130`). Update their
  tests too. Do not bundle it here.
- `uint4` staging loads. Deferred. Row starts are not 16-byte aligned at the 516 B pitch. It needs a
  shuffle-transpose or a worse bank pattern.
- cp.async double buffering. Deferred to a follow-up. It is pure staging, so it cannot change values, and it
  needs its own measurement window.
- Thread-block clusters, distributed shared memory, cooperative launch, grid sync. Not available on sm_89.
  Out of scope.

## Delivery

### Implementation plan

Order matters. Step 3 must not start before step 2 is green.

**Exact launch and resource math to implement.** Template the kernel on `G` and `C`, in the style of
`decode_mma_window_kernel<HD, R, Q4>` (`src/kernels/cuda/gqa_attn.cu:601`). Ship `G = 2, C = 128` as the one
fast path for every k the model runs: 1..2048. Its
launch is 8 blocks of 256 threads. It uses 84,480 B of dynamic shared memory. Expect one block per SM. At
k = 2048 each phase runs 16 tiles. There is no per-call branch between kernels and no operator knob: the
launcher serves the model geometry and refuses excluded geometry at launch (CONTRIBUTING, "One fast path"). The
old single-head kernel stays in the object, byte-identical. The gpu parity test reaches it through the
test-only `sparse_attn_ref_for_test` entry in `ops.cu`, which launches `sparse_attn_kernel` directly (its
name differs from every `__global__` name, because CUDA 13.5 breaks a kernel's own launch when a host
function shares a kernel's name). The launcher keeps the guard and adds:
`heads % G == 0`, `256 % G == 0`, and `C == 256 / G`. The signature of `sparse_attn` does not change, so
`model.cpp:1820` and `model.cpp:2023` need no edit.

1. Register the test before writing the kernel. Add
   `tests/models/mistral5/sparse_attn_shared_kv_test.cpp` to `CMakeLists.txt`, in the shape its siblings use at
   `CMakeLists.txt:191-195`: `add_executable`, `target_include_directories`,
   `target_link_libraries(... model_mistral5 ${_gpu_runtime_target})`, `halo_gpu_test(NAME ...)`, then
   `set_tests_properties(... PROPERTIES TIMEOUT 120)`. It is a `gpu` label test, so it needs a GPU lease.
2. Write Control 0 and run it on unchanged code. Control 0 pins today's `sparse_attn` with two references. The
   bitwise reference is the frozen per-head GPU kernel itself through `sparse_attn_ref_for_test`: the test
   compares the tile path against it with `memcmp` on every fixture shape and requires zero differing
   elements. That is the primary contract: the tile path preserves the four invariants, so both GPU paths
   execute the same arithmetic sequence (both SASS listings contract the score dot and value accumulate
   with FFMA) and must be bitwise equal. A CPU transcription of the four invariants runs as a supplementary
   double-precision reference (CONTRIBUTING): it cannot be bitwise equal to CUDA output, so the test
   compares it with an absolute error bound of 1e-5 and a relative bound of 1e-3 against `max(|cpu|, 1e-2)`.

   The earlier 16 ULP bound and the recorded 898,926 ULP / 5.71% worst case at k = 2048 came from a metric
   that divides by the output element. Each output here is a zero-mean weighted average of v in [-2, 2]
   (RMS about 0.06 at k = 2048), so an output near zero has an unbounded relative error and a bit-pattern
   ULP distance that spans many exponents. The underlying absolute drift is about 5e-7 and is not a kernel
   difference: the transcription follows the kernel's reduction order (dot ascending d, max and sum over
   the same j map, value sum ascending j, partial tile guard j < nt matching j < kk) and differs only in
   arithmetic mode (host mul+add vs CUDA FMA, expf up to 2 ULP, softmax sum tree vs sequential, divide vs
   reciprocal multiply, double vs fp32 value accumulate). Offline emulation of the kernel arithmetic over
   this fixture (both contraction modes, plus or minus 2 ULP expf perturbation, k = 1..2048 and the
   duplicate and sorted arms) bounds the absolute error at 1.4e-6 and the floored relative error at 3e-5;
   the test bounds keep about 7x headroom. No KLD gate is required: the GPU path is bitwise identical to
   the frozen kernel and no invariant changes. If the card run exceeds the bound, identify the cause
   before changing either the bound or the kernel.
3. Write Control 1, the discriminating control: the same fixture must give bitwise equal output from
   `sparse_attn` (current path) and the new grouped path. State its status honestly: it is written, not
   observed to fail. Its first run is a build failure, because the grouped entry does not exist yet. Do not
   report that as a failing assertion.
4. Implement the grouped kernel with `G = 2, C = 128`. Fix the cause at the kernel, not at one call site.
5. Run Control 1, then Control 0 again, then `ctest -L gpu -R mistral5` under a GPU lease. The gpu arm
   prints per-k tile-vs-frozen bitwise status and tile-vs-cpu max abs and max rel; record those numbers.
   Run the cpu code-control arm (`mistral5_shared_kv_cpu_test`) with `HALO_MISTRAL_TIMING` set; the arm
   skips (exit 0, named skip) without the flag so CI stays green.
6. Run Control 2, the poison control, in a scratch copy: change the tile row guard to drop the last selected
   row. Require Control 1 to go red. Revert the poison. This proves Control 1 can fail, so its green state
   means something.
7. Run the standard gates. Build for sm_89 with `-DWERROR=ON`. Run `tools/halocline/sass_gate.py` and record
   per-function `cuobjdump -sass` hashes for `ops.cu` under `gates/`: the old kernel's functions stay
   byte-identical, and only the tile kernel's functions may differ. Run the CPU
   suite and the GPU suite. Run greedy identity REF against NEW with default BF16 KV. `greedy_identity.py`
   forces `--spec 0` for mistral5 and never calls the MTP `sparse_attn` path, so add an old-vs-new run with
   `-- --spec 4` to cover it.
8. Record the isolated decode arms in `branches/halo-mistral/evals/<date>/shared-kv-tiles/`, with the
   `kProfSparseAttn` bucket as the isolated hook. A/B arms run ABBA in one session with power limit, expert
   tiers pinned in both arms, and the card's power limit recorded. Report each kernel as a microbench line: µs
   per call and achieved GB/s against the staged bytes (8,388,608 B per launch at k = 2048), and `halocline-bench`
   decode as ms per window and passes per second, not tok/s. This document states no result. The implementer
   records what the card says.

**First failing control.** Control 1, as defined above. It is the control that decides the change. It is red at
the moment it is added, and the reason is a missing symbol. Step 2 is the control that runs on unchanged code.
Step 6 is the control that proves Control 1 discriminates. No assertion has been
observed to fail in this pass, because nothing ran.

**Tests.**

- T1, bitwise parity across `k`. Test 1, 2, 63, 64, 127, 128, 129, 255, 256, 257, 511, 513, 1023, 1024, 1025,
  2047 and 2048. The partial-tile cases are 63, 127, 129, 255, 257, 511, 513, 1025, 2047: each runs a final tile
  with `nt < C`.
- T2, position shapes: unsorted positions, duplicate positions, positions with a gap, and the highest position
  allowed by `max_ctx`. Duplicate positions must each contribute. A de-duplicating implementation must fail
  here.
- T3, group boundaries: head groups {0,1}, {2,3} and so on, then shifted groups starting at head 1, then one
  group alone. Every head must still match its single-head baseline. This catches a leak across a group.
- T4, resource readback: the launcher exposes its tile layout size through a small `constexpr` helper. Assert
  that the helper returns 84,480 for `G = 2, C = 128`, and that the value is at most 101,376. Assert
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` with that size and 256 threads returns at least 1. Assert
  `cudaFuncGetAttributes` reports a static shared size below 64 B, so the tile and the score arrays are dynamic.
- T5, guard cases. The guard must refuse `k = 0`, `k = 2049`, `head_dim = 128` and `heads = 15`. Keep the
  current message style. Reject before any launch.
- T6, spills: the build must show zero spill stores for the new kernel. Read `ptxas` output for the object.
- T7, both call sites: one case with the target cache shape at `model.cpp:2023` and one with the MTP cache
  shape at `model.cpp:1820`. The launcher is shared, so this only has to pass once. It stays, because the two
  sites differ in `nk`.
- T8, greedy identity REF against NEW, text pack, no `--kv` flag, so the BF16 default path.

**Rejection criteria.** Any one of these stops the change.

1. T1, T2, T3, or T8 shows any byte difference. Reject and find the cause. Do not widen a tolerance.
2. Control 2 does not turn Control 1 red. The test cannot fail, so it proves nothing. Rewrite the test first.
3. The requested shared memory exceeds 101,376 B, or `cudaFuncSetAttribute` fails, or the first launch fails.
   Reject.
4. `ptxas` reports a spill in the new kernel. Reject. A spill pays back the saved loads.
5. The SASS gate reports a change in any function outside the new grouped kernels and the mistral5 ops object.
   Reject until the cause is named.
6. The sm_89 build with `-DWERROR=ON` reports any warning. Reject.
7. The isolated decode arm at k = 2048 regresses against the control and no arm improves. Drop the change. If
   one isolated arm improves while end-to-end stays flat, keep it and report both separately. This PR sets no
   threshold number.
8. The work needs a second shared-memory buffer, a new allocation, or a change to a VRAM accounting function to
   pass. Reject the mixed change. That is the two-kernel route, and it is a separate PR.
9. A regression tempts a per-call branch on `k`. Rejected: that is the two-path design CONTRIBUTING refuses.
   Keep one fast path, record the arm numbers, and open the threshold question as a separate decision with
   measurements attached.

## Claims this PR does not make

- No claim about DRAM bytes, DRAM traffic, or bandwidth. The counts above are source elements, bytes of those
  elements, and instruction counts.
- No claim about L1, L2, or TLB hit rates, or about achieved occupancy on a card.
- No design-time claim about tokens per second, or about any speed change in any direction; the card screening rows are recorded under Status.
- No claim that occupancy improves. Blocks per launch fall from 16 to 8.
- No measured result is claimed by this design text; the card results are in the eval README and PR comments.
- No quality claim beyond bitwise equality, and that claim is carried by tests, not by this document.

## Decisions

1. Which `k` values use the grouped path: every `k` the model runs, 1..2048. One fast path; excluded geometry
   is refused at launch. The old kernel stays only as the parity test's reference.
2. `G = 2, C = 128` ships. `G = 4, C = 64` is not launchable in this layout (135,488 B dynamic), so it needs a
   different kernel, not just another template instantiation.
3. The SASS re-baseline for the mistral5 ops object lands in the same commit as the kernel, with the
   per-function hashes recorded in `gates/`.

## Status of this pass

- Implemented: the tile kernel, the launcher with the single fast path, the test-only reference entry, the gpu
  parity test, and the header constants. `SHARED-KV-TILES.md` arithmetic follows the constants in the tree.
- SASS record: `gates/m5-shared-kv-tiles/sass-compare.txt` line 2 reports `50 identical, 0 differ, 0 gone,
  1 new`; the one new function is `sparse_attn_tile_kernel` in `ops.cu.o` (line 1), and `sass-new.funcs.txt`
  was refreshed at `ade026c`.
- Card gates ran on the card (2026-12-19, RTX 4090 450 W; rows and README under
  `branches/halo-mistral/evals/2026-12-19/shared-kv-tiles/`):
  - GPU parity: `mistral5_shared_kv_test` PASSED 218 checks, 0 failures; every sweep round reports tile vs
    frozen bitwise identical (0/4096 differ).
  - Microbench: k=2048 tile 368.25 us/call (45.65 GB/s) vs ref 1091.46 us/call (30.77 GB/s); k=256 tile
    54.85 us/call (38.83 GB/s) vs ref 144.57 us/call (29.24 GB/s); k=1 tile 13.93 us vs ref 16.59 us.
  - Greedy identity old against new: `GREEDY IDENTICAL`, 900/900 at both `--spec 0` and `--spec 4`; `--spec 4`
    reaches the MTP call site.
  - ABBA decode: REF 49.46 tok/s (spread 5.53; 1A cold-cache outlier) vs NEW 53.95 tok/s (spread 0.03); warm
    REF 52.23 -> NEW +3.3%. Prefill means 120.27 vs 140.10 (+16.5%; warm REF 132.99 -> +5.3%). Screening: two
    rows per arm, one fixture.
  - KLD: not run (the frozen mistral5 KLD base is absent on this host); the claim that it is not required for
    the primary route rests on bitwise identity with the frozen kernel and is a maintainer ruling still pending.
  - `kProfSparseAttn` is the isolated hook; `greedy_identity.py` used the added `-- --spec 4` run to reach the
    MTP call site.
- New engine log lines go through `halo::log`, not `std::fprintf(stderr)`.

## Card verification commands

These ran on the Ada card under a GPU lease (in the PR worktree use its configured build directory, for
example `--test-dir /home/sam/halopr2-notes/build145`):

```sh
ctest --test-dir build -L gpu -R '^mistral5_shared_kv_test$' --output-on-failure
ctest --test-dir build -L gpu -R mistral5 --output-on-failure
HALO_MISTRAL_TIMING=1 ctest --test-dir build -R '^mistral5_shared_kv_cpu_test$' --output-on-failure
ctest --test-dir build -L cpu -R mistral5 --output-on-failure
python3 tools/greedy_identity.py REF_BIN NEW_BIN --model PACK
python3 tools/greedy_identity.py REF_BIN NEW_BIN --model PACK -- --spec 4
```

The first command reported `tile vs frozen bitwise identical` for every k and `0` failures, with the
tile-vs-CPU max abs below 1e-5 and max rel below 1e-3 on every arm.

## Corrections to the 2026-12-19 shared K/V record

These source counts supersede the design estimates above. They do not measure DRAM traffic, bank transactions or SASS instructions.

### Launch and reads at k = 2048

`src/models/mistral5/model.cpp:59,83-85` gives the model dimensions. `src/models/mistral5/kernels/ops.cu:584-603` launches `heads / G` blocks of 256 threads.
With 16 heads and G = 2, the grid has 8 blocks and 2,048 threads. The reference uses 16 blocks and 4,096 threads.
Each block processes 16 tiles per phase. Each of 8 warps stages 16 rows per full tile, not 8 rows.
Each lane stages 4 words per row, or 64 words per full tile per phase. Only `r < nt` stages a partial tile.

| Source quantity per launch | Per-head reference | Tile |
|---|---:|---:|
| K elements | 8,388,608 | 4,194,304 |
| K bytes | 16,777,216 | 8,388,608 |
| K plus V bytes | 33,554,432 | 16,777,216 |
| K plus V source loads | 16,777,216 × 2 B | 4,194,304 × 4 B |
| K plus V bytes across 8 sparse layers per token | 268,435,456 | 134,217,728 |
| Benchmark bytes including query and output | 33,587,200 | 16,809,984 |

K and V each require `blocks × k × head_dim` BF16 elements (`ops.cu:302-362,395-419,464-482`). Each block gathers them separately.
Grouping halves the source bytes. Packing two elements per word also halves the source load count per byte. The combined load count falls fourfold, not sixteenfold.
`tests/models/mistral5/shared_kv_test.cpp:173-187` adds 32,768 B for FP32 query and output. It excludes indices and tile padding.

The dot loop reads 8,388,608 staged K elements and 8,388,608 query floats. Both head lanes read the same K element for a row and dimension.
The value loop reads V before the head loop and probabilities inside it (`ops.cu:475-479`).
The value phase therefore has 4,194,304 V reads plus 8,388,608 probability reads, or 12,582,912 source accesses.
Each phase performs 8,388,608 FMAs, or 16,777,216 in total.

### Shared memory per block

`include/halo/models/mistral5/kernels.hpp:79-83` gives `G × (2048 + 256) × 4 + C × 516` dynamic bytes.
The row pitch includes one padding word. A single buffer serves K and then V.

| G | C | Dynamic bytes |
|---:|---:|---:|
| 2 | 128 | 84,480 |
| 4 | 64 | 69,888 |
| 1 | 256 | 141,312 |

Only (2, 128) ships. Capacity alone does not exclude (4, 64). These are block requests, not fractions of a grid allocation.
`ops.cu:371-378,436-455` declares only `red[8]` as static shared storage. It uses 32 B. The maximum uses `q_[0]` and each thread computes its reciprocal.
The declared total is 84,512 B. Subtracting it from the cited 101,376 B limit leaves 16,864 B before allocation rounding.
`shared_kv_test.cpp:152-163` checks the dynamic request and device limit, not static usage or occupancy.

### Timing scope

The [2026-12-19 evaluation](evals/2026-12-19/shared-kv-tiles/README.md) distinguishes the historical kernel means from derived decode rates.
The reported GB/s uses the benchmark bytes above, not K/V alone. The ABBA run disabled window logging and drafting.
Its mean window times and passes/s are estimates from aggregate data. Neither the cause of the slow first row nor an MTP speedup follows from those files.

## Integrated comparison (2026-12-21)

The [integrated run](evals/2026-12-21/integrated-attention/) used `9fba0bb` as the control. The strict build passed. The only new SASS function is the tile kernel. All 19 uninstrumented cases matched the frozen kernel. The [instrumented race](evals/2026-12-21/probability-barrier/) still invalidates that kernel as an unconditional correctness reference. No frozen BF16 KLD result is available.

Greedy identity passed at `--spec 0` and `--spec 4`. The 450 W profile used active drafting and 124 expert slots per layer. The memory guard stopped the first lease after A1 and B1. Only B2 and A2 ran after recovery. The four arms took 61.7762, 52.0048, 50.3667 and 51.0634 ms/window. Work differed in the first pair. This was not an uninterrupted ABBA comparison.

The GPU selection had four skips and one failure. Both builds failed the adapter count. See `registry.inc`, `registry/log` and `gpu1/log` in the archive.
