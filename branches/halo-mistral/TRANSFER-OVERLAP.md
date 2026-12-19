# Overlap grouped expert transfers with computation

Design draft for `halo-mistral`. This change adds no runtime path. The goal is to hide transfer waits without pinning the entire expert mapping.

### Implementation plan

- In `src/models/mistral5/model.cpp`, keep the resident selection and `chunk_expert_group_plan` order in `Session::run_grouped_moe`.
- Divide the existing device scratch budget into alternating banks. Recalculate the chunk limit from the capacity of one bank. Do not reduce the resident cache.
- Allocate bounded pinned host staging buffers during session setup. Copy each distinct scratch miss once per chunk. Leave resident pointers alone.
- Queue transfers on a copy stream. Record a ready event after each upload. Make the compute stream wait before it consumes that bank.
- Record a consumed event after `mxfp4_expert_w2_group`. Wait for it before overwriting device storage. Wait for upload completion before reusing host memory.
- Keep the pointer table and row indices valid until their last consumer. Preserve the combine order. Drain both streams on errors and teardown before freeing either bank.

### Decision criteria

Check empty, resident-only, mixed and repeated-expert chunks across bank boundaries. Compare greedy tokens with the original build at fixed placement. Measure exposed copy waits, CPU staging time and total prompt and decode time. Reject the design if extra copies or smaller chunks erase the gain.

This design targets device transfers, not the file reads in #127 and #128. Test independently before combining changes.

### State

Implemented behind `--transfer-overlap` (off by default). No performance result yet: the GPU arms in
`branches/halo-mistral/evals/2026-12-19/transfer-overlap/` wait for an exclusive GPU window.

- The scratch budget (32 blobs) splits into `kTransferBanks = 2` alternating banks of 16 blobs; a
  `static_assert` keeps each bank at least `kTopK` blobs. The grouped chunk limit becomes one bank's capacity
  (32 to 16 distinct scratch experts per chunk), which raises the chunk count; the session counts chunks and
  logs the counter on teardown under `HALO_MISTRAL_TIMING`, through `halo::log::info` (2026-12-19: the counters moved from a raw write to the logging layer, so `tools/check_stderr_logging.sh` sees no new `stderr` reference).
- One bounded pinned staging bank (16 blobs, 51.0 MiB per session) is allocated at session setup when the flag
  is on. Each scratch miss is staged once and DMA'd once on the copy stream. The init log line states the bank
  count, the chunk limit and the staging bytes.
- Resident admission copies ride the copy stream too (review point 1): they are blocking transfers as well, and
  one ready event gates the first grouped kernel.
- Per bank: a ready event (recorded on the copy stream after its uploads) gates the compute stream; a consumed
  event (recorded on the compute stream after `mxfp4_expert_w2_group`) gates the next overwrite of that bank's
  device slots and host staging bytes. A bank's second use waits its consumed event before staging again, so
  upload completion always precedes staging reuse.
- Cache-off invariant (review point 2): with the cache off, grouped chunks never run; `prepare_experts` stages
  `kTopK` blobs directly, and `expert_blobs_` still holds all 32 blobs, so any single row's stage set fits one
  bank with room to spare. The overlap path leaves that flow untouched.
- One upload across chunks (review point 3): `reorder_expert_group_plan_for_cache` groups uses of one expert
  contiguously, and the scratch map dedups within a chunk, so all uses of an expert in a chunk share one
  upload. Across chunks the design chooses bounded banks over unbounded residency: an expert used by more than
  the chunk limit is uploaded once per bank rotation (its slot belongs to the bank and is replaced only when
  the bank is re-staged). Keeping a slot across rotations would require assuming the union fits VRAM, which the
  plan forbids.
- Errors and teardown drain the copy stream and the compute stream before freeing either bank (helper
  `drain_streams`); a failed copy, event or upload drains both streams before returning.
