# Expert cache: one eviction decision

## Objective

Two rules pick cache residents today. A decode token can evict an expert that the block rule keeps. Single-row traffic never updates `expert_heat_`, so heat misses decode use. This design-only draft PR for `halo-mistral` at 20d1888 proposes one eviction rule for both paths.

## Current behaviour

- `add_expert_group_heat` (expert_group.hpp:70) adds block use counts per expert.
- `select_resident_experts` (expert_group.hpp:82) keeps the hottest cached-or-used experts. Ties prefer cached, then the lower id. Others stream through scratch blobs and never evict a hotter cached entry.
- `prepare_experts` (model.cpp:1688) takes a free slot, else evicts the lowest `slot_stamp_`, and never reads `expert_heat_`.
- `use_grouped_moe` (expert_group.hpp:174) routes one-row decode to `prepare_experts`.

## Correctness contract

Eviction changes placement only. Routing and kernels stay untouched. Output bits must not change. This PR needs no KLD gate.

Invariants stay: bijection between `slot_expert_` and `expert_slot_`, `-1` for empty. Pointer rows name an owned cache slot or blob. Copies queue on `stream_` before their kernels.

Extend the host-only `tests/models/mistral5/expert_group_test.cpp`. Follow its cache-aware block. A companion design PR adds the grouped-versus-per-row parity fixtures. Reuse that fixture style. The GPU bitwise check stays in `prefill_parity_test.cpp`.

### Implementation plan

1. Add pure `choose_eviction_slot` to expert_group.hpp, below `select_resident_experts`. Owner: expert_group.hpp. Its contract is:

- Inputs: `cached` map, `slot_expert` ids, `slot_stamp` per slot, `heat` per expert, `candidate` and `slots_per_layer`.
- Return: the victim slot, or `-1` when nothing may be evicted.
- Rule: skip free slots and the candidate slot. Evict the lowest heat.
- Tie order: lower heat, then lower stamp, then lower slot index.
- Purity: reads only. Writes nothing.

2. Both call sites are in model.cpp. `run_grouped_moe` (model.cpp:1581) calls it when a resident expert finds no free slot. `prepare_experts` calls it in the `slots_per_layer_ > 0` branch, in place of the stamp scan.
3. model.cpp keeps the slot and expert bijection and every pointer update.
4. Heat for single-row use: in `prepare_experts`, same branch, before the hit test, `expert_heat_[layer * kExperts + e]` grows by one per top-k id, once per row.
5. Updates stay monotonic and bounded. `use_clock_` only increments. Heat only grows, by the use count. No decay or reset.
6. First host test to write: "a decode candidate cannot evict the hottest cached expert". Make it fail against the stamp rule first.

The unit cases are:

- Free slot: that slot, no eviction.
- Equal heat and stamps: the lowest slot index.
- Hot victim kept: the hottest cached expert keeps its slot.
- Cold victim evicted: the lowest stamp among the cold slots.
- Grouped block, then one decode row: the hot expert stays resident.

## Acceptance criteria

`mistral5_expert_group_test` passes with no GPU. Both paths call the one helper. Bijection holds after every case. Existing resident-set checks still pass. No new flags or environment variables, no routing, kernel or other-model change.

## Relation to open PRs

PR #143 supplies the grouped-versus-per-row parity fixtures and the cache mirror. Reuse that fixture. This design edits `model.cpp` and `expert_group_test.cpp`. Other open Mistral PRs also touch those files.

## Stop conditions

Stop if the helper needs plan arithmetic or a kernel edit. Stop if output bits differ. Stop if a case needs a flag or a relaxed invariant.

## Commands

- Configure with `cmake -S . -B build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON`.
- Add `-DHALO_MODELS=mistral5` to that configure command.
- Build with `ninja -C build-89 mistral5_expert_group_test`.
- Run `ctest --test-dir build-89 -R '^mistral5_expert_group_test$' --output-on-failure`.

## 2026-12-20: Select residents before assigning pointers

This design replaces the victim scan, its tests and the dependency on #143. This PR changes only this proposal.

The grouped path already frees enough slots for all selected residents (`model.cpp:1602-1629`). A second eviction would indicate inconsistent maps.

For each cached layer, use one placement step per block or row, including MTP rows:

1. Save initial membership for hit counts and ties. Count every selection once before ranking, including misses. Saturate heat at `UINT64_MAX` on both paths without overflow.
2. Call `select_resident_experts` on the complete block or row. Prefer higher heat, then cached experts, then lower expert IDs. Remove the stamps and clock.
3. Clear both mappings for departing experts. Keep retained experts in place. Assign newcomers in ascending ID order to the lowest free slots. Update both maps.
4. Assign pointers only after placement. For single rows, preserve selection order and use separate scratch blobs for nonresident selections. Queue copies on `stream_` before use. Preserve grouped chunking and the uncached path.

### Two consecutive misses

Fill a ten-slot cache with IDs 0 through 9 in matching slots at heat 100 with increasing stamps. Start IDs 10 and 11 at zero. Request `[10,11,2,3,4,5,6,7,8,9]`.

The stamp rule evicts 0 and 1. The proposed per-miss scan evicts 0, then overwrites 10 with 11 before dispatch. Both maps can still agree.

Require unchanged residents and distinct scratch blobs for 10 and 11. At dispatch, check that each pointer still names the requested expert. Expect heat 1 for both misses, 101 for IDs 2 through 9 and 100 for IDs 0 and 1.

### Implementation checks

Exercise shared placement in `mistral5_expert_group_test`. Check both maps, free slots, ties and mixed block and row traffic. Start at `UINT64_MAX - 1`. Count two uses in a block, then one in a single row. Require `UINT64_MAX` after each update. Add `--no-tests=error` to the host command above.

`prefill_parity_test.cpp` checks kernels, not placement. Require identical output bits through actual cache updates and greedy identity against the previous build. Measure decode and prefill costs at fixed placement before adoption.
