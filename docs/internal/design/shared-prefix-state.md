# Shared cached prefix state: parked conversations and parallel slots

Date: 2026-12-29.
Status: planned (written down, not built). No line here is a measured claim.
Baseline: `origin/main` at `9017090a` (release 0.5.5).
Hyperflare reference: clone `/var/tmp/hf-ref/repo` at commit `0ee7748`. Hyperflare paths below are relative to that clone.

## 1. Claim and scope

Two places in the serving path keep a cached prefix to one owner: a parked conversation in the RAM cache, and the
KV cache of one parallel slot. The proposal shares that state in phase 1, measures in phase 2, and sketches a shared
slot KV pool in phase 3. It measures before touching the slot KV.

Phase 1 shares parked images in RAM: one immutable image can serve more than one session. It changes host code only,
on one sm_89 Ada card and the Qwen4 family, with no kernel change in phase 1, no SASS change and no output math
change.

Phase 2 is measurement only. Phase 3 is a design sketch for one aggregate KV pool across slots, and it is not chosen
before the phase 2 numbers exist.

### Cost today (a): a RAM restore consumes the parked entry

`Request::restore` in `src/program/serve/request_restore.cpp` picks the longest match from the RAM tier and calls
`runtime_.conversations->take(parked.index)`. `ConversationCache::take` in `include/halo/core/conversation_cache.hpp`
moves the `SavedConversation` out of `entries_`, erases the entry and calls `forget`, which returns its bytes to the
budget. The entry comes back only when the request parks its conversation again.

A second session with the same prefix then finds no RAM entry. A live slot checkpoint or the disk tier can still
supply the prefix, but neither is guaranteed: the solo session is gone, the disk tier may be off, and the dense path
has no slot copy (section 1(b)). The second session reads the prefix cold.

### Cost today (b): each parallel slot has a fixed cap and its own K/V copy

`serve/config.py` turns `--parallel N` into the engine's `--batch N` and, unless `--slot-full-context` is set, divides
`--max-context` by N (`slot_share`, minimum `MIN_SLOT_CONTEXT`) and passes the divided value as the engine's
`--max-context`. `docs/running.md` states the same rule and says a longer request gets a 400.

The dense path (`src/program/serve/session_engine.cpp`) builds one session per slot with `--max-context` as each
session's context, and `slot_context` returns `o.max_context`. The sparse path (`src/models/qwen4exp/load/sessions.cpp`)
sets `slot_cap` from `o.max_context`, and `QfnRuntime::slot_context` returns `slot_cap[slot]`.

The dense 262K profile (`--long-context`) uses `q4_0` K/V, `max-context 262144` and the drafter's int8 ring over
32,768 cells. The planner puts 262,144 cells at 7,032 MiB, about 1,152 bytes a cell for the main K/V plus the ring and
state (`docs/roadmap.md`, D8 and W7; planner figure from `tests/kernels/dense_kv_planner_test.cpp`, not measured on the
card). `q4_0` has no streamed form (`docs/configuration/index.md`), so that KV stays in VRAM. Under
`--parallel 4 --max-context 262144` each dense slot holds 65,536 tokens, so a 131K request is refused with 400 while
three slots are idle. `--slot-full-context` gives every slot the whole `--max-context` at N times the KV: four dense
slots of 262,144 would need about 4 x 7,032 MiB, near 28 GiB of KV, state and workspace, which does not fit a 24 GB
card.

The sparse path already grows its K/V cells elastically from one ceiling (`QfnRuntime::kv_ceiling`, `kv_fit`, the KV
arena in `src/models/qwen4exp/decode/kv_arena.cpp`), and batch decode backs cells ahead of its windows
(`src/models/qwen4exp/serve/batch.cpp`).
Its admission cap is still `slot_cap[slot]`, the divided `--max-context`.

Each slot keeps its own copy of K/V. `copy_to_slot` (sparse, `src/models/qwen4exp/serve/slots.cpp`) copies state and
K/V into another slot, so both slots hold the prefix bytes. The dense path has no slot copy: `copy_from_slot` returns
"this model's slots copy no cells" and `slots_share_cells()` is false, so a second dense slot reads a shared system
prompt again into its own K/V. The 7,032 MiB planner figure averages about 27 KiB a token, so a 32K shared prompt
costs about 0.86 GiB of slot KV and state per copy. `docs/running.md` names the workload: Claude Code sends one
`x-claude-code-session-id` for a session and its parallel subagents, so overlapping requests land on several slots.

## 2. What Hyperflare does

Checked in `/var/tmp/hf-ref/repo` at `0ee7748`.

- Checkpoints are immutable and content-addressed at exact consumed token endpoints. Equal endpoints share one
  checkpoint through parent-linked complete-page chains, ancestor pinning and fenced retirement
  (`docs/gpu-prefix-cache.md`, opening section). In `helios/src/cache.rs`, `Checkpoint` holds `parent`,
  `tail_pages`, `pins` and `direct_pins`, `reused` and `prefill_ns`; `PrefixCheckpointCache::pin` walks `chain(id)`
  and pins every ancestor; publish checks the parent chain and requires a child to extend its parent and transfer
  exactly the additional complete pages.
- A branch pins its ancestor checkpoint, shares immutable pages, restores state into a private live slot and
  allocates private suffix pages (`docs/gpu-prefix-cache.md`, "Branching and lifetime"). Complete pages hold
  immutable shared KV content. A restore does not consume the ancestor.
- On host offload, lookup walks parent links and uploads only the missing suffix pages
  (`docs/prefix-cache-offload.md` section 2.3; section 2.12: "GPU ancestor pages stay resident and only the missing
  suffix uploads").
- One aggregate page pool bounds all active and cached histories (`docs/scheduling-runtime-design.md`, "Page growth,
  preemption, and readmission"). Context limit bounds one request. Admission reserves the prompt plus one output page,
  reservations grow a page ahead of decode rounds, and an initial reservation larger than the whole pool fails
  admission. Checkpoints share immutable pages across concurrent requests.

Their docs give no measured hit-rate or TTFT gain for page sharing alone. Their GB10 figures in
`docs/prefix-cache-offload.md` section 4 cover copy-out and restore timing, not sharing. Halocline must measure its
own numbers.

## 3. Phase 1 design: parked images are shareable

Keep a parked `SavedConversation` immutable. Put its large buffers behind shared ownership after it is parked:

- `ConversationCheckpoint::state_a` to `state_e` (`CheckpointBytes`) and the `ConversationKv` buffers in
  `SavedConversation` become shared const buffers, for example `std::shared_ptr<const CheckpointBytes>` and a
  `ConversationKv` holding shared const buffers. The token and image arrays stay plain vectors.
- `ConversationCache` keeps the entry on a lease instead of erasing it in `take`. A new acquire call returns a
  handle to the same entry and increments a holder count. A second session with the same prefix gets the same
  handle.
- `Request::restore` and the `restore_t0` block in `request_restore.cpp` copy only the small arrays out of the
  image: `live.ids` into `runtime_.live`, `live.imgs` into `runtime_.live_imgs`, and each checkpoint's `ids`,
  `imgs` and `used` stamp into `runtime_.checks`, with the checkpoint state buffers shared const. Do not move out
  of a shared image.
- The session reads state and K/V through the existing restore code, which already copies into the session's own
  buffers: dense `restore_image()` calls `restore_cells(incoming->kv, positions)` and
  `restore_running_from(incoming->live.state_a, positions)`; sparse `conversation_snapshot_restore` copies the image
  K/V into the session cells and restores the live checkpoint. Validation reads the image too.

One path must change with the shared image. On the sparse path, `QfnRequest::retain_image` moves `incoming->kv` into
`ConversationCache::retain` as `reuse_`, and a later `conversation_snapshot_save` with that reuse writes the changed
suffix into the same buffers in place (`conversation_kv_save`). A shared image must not enter that path. Either skip
retained-buffer reuse for a shared image, or copy the buffers into session-owned memory before the first capture.
Skipping reuse costs one extra snapshot buffer on the next park; measure it.

RAM accounting must charge an image while any holder keeps it. The entry stays in `entries_` and its bytes stay in
`bytes_` and `budgeted_bytes()` while a holder is active; the holder adds a pin, not a second charge. `make_room`,
`put`, `put_slot`, `drop_superseded`, `evict_oldest`, `clear` and the RAM shed must skip pinned entries (or defer
them), so an image cannot be freed under a reading session. When the last holder releases, the entry becomes
evictable again, and an entry with no cache reference and no holder returns its bytes. One consequence is visible
to the operator: a long decode session pins its image's RAM until it ends.

Files: `include/halo/core/conversation_cache.hpp`, `src/program/serve/request_restore.cpp`,
`src/program/serve/request_finish.cpp` (release the lease at request end),
`src/program/serve/session_engine.cpp` (dense image copy and release), `src/models/qwen4exp/serve/qfn_restore.cpp`
(`restore_image`, `adopt_checkpoints`, `retain_image`), and `src/models/qwen4exp/conversation/conversation_state.cpp`
or `conversation_snapshot.cpp` if the save and reuse signatures change.

CPU tests in `tests/core`:

- `conversation_cache_test.cpp`: acquire twice returns one image; the entry stays after acquire; pin blocks
  eviction, `drop_superseded` and slot eviction; byte accounting counts the image once while held and returns it
  after the last release and eviction; `clear` and shed keep held images alive.
- `conversation_memory_test.cpp`: RAM admission counts shared bytes as admitted memory.
- `conversation_validation_test.cpp`: fail-closed validation of a const image is unchanged.
- `conversation_snapshot_test.cpp` is a GPU test in CMake; extend it to restore twice from one const image and
  compare bytes.

Risk: a stale or mutated shared buffer. Make the image const after park, with no move-out, no in-place write and no
reuse path that writes the image's buffers. Test that the image bytes are identical before and after a restore, and
after a second session parks a new image.

Measurement that must follow: two concurrent sessions on one 32K prefix, dense and sparse, with and without the
change. Report reused tokens of the second session, restore milliseconds, TTFT of the second session and RAM bytes
held. The mock engine checks cache semantics; the card run gives timing. One eval directory holds the run.

## 4. Phase 2: measure slots before any slot KV change

No code until these numbers exist, on both packs at 262K:

- Request and output length distribution under `--parallel 4`.
- Shared-prefix bytes duplicated across slots: shared tokens between slot conversations times bytes per token
  (`q4_0` is 1,152 bytes a cell on the dense path; use the planner or a measured figure, labelled).
- Count of requests refused by the per-slot cap in a realistic agent burst (one session id with parallel
  subagents, per `docs/running.md`).

Record the command, raw output and script under `evals/2026-12-29/<name>/` per CONTRIBUTING. A refusal count alone
is not a latency claim.

## 5. Phase 3 design sketch: one aggregate KV pool

Only a sketch. Choose no kernel design before the phase 2 numbers.

First step: one aggregate KV pool with per-slot elastic caps assigned at admission from the free pool, instead of
`max-context / N`. Second step: shared immutable pages across slots, the Hyperflare page-chain shape.

This touches paged K/V indexing in the attention kernels and the cache write: dense `gqa_decode_attn` and
`gqa_prompt_attn` and the dense cache write, and the sparse QSA kernels, all of which index fixed per-session arrays
today (`src/dense/session.cpp`, `src/dense/model.cpp`, `session_bytes` and per-layer offsets). It also touches the
fixed per-slot session allocation in `src/models/qwen4exp/load/sessions.cpp` and the per-slot `slot_cap`, and it
changes VRAM use under the protected reference configuration (dense UD-Q4_K_XL with `--long-context` and sparse
UD-IQ4_XS at 262K).

Gates if kernels change: parity for every new or changed kernel against the current kernel and the CPU reference with
max absolute and relative error; KLD against the frozen BF16 base; greedy identity with expert tiers pinned; a SASS
record per function under `gates/`; ABBA decode and prefill against the previous build within run-to-run range; the
kernel profile line (microseconds and GB/s or TFLOP/s); decode number beside every prefill number.

## 6. Already present or in flight

Already in Halocline, so not proposed again:

- Exact token-prefix matching with image keys and fail-closed restore validation: `Request::starts_with`,
  `validate_incoming` and `conversation_snapshot_validate`; disk headers and block hashes.
- Disk block sharing: one shared file per K/V block and checkpoint state, named by prefix and bytes
  (`include/halo/core/conversation_store.hpp`).
- Turn, root, media-end and periodic checkpoints (`request_prefill.cpp`: `turn_at`, `root_at`, `media_at`;
  `--prompt-cache-every`).
- Sparse elastic KV (`kv_ceiling`, `kv_fit`, `kv_arena`).
- Prompt-read yield (`YIELDS_MAX = 2`), session affinity and longest-prefix slot choice (`pick_slot` in
  `serve/engine/process.py`).
- Under `--parallel`, admission already bounds cache-hit overtakes with `OVERTAKE_MAX = 4` in
  `serve/engine/slots.py`.
- Open PRs: #251 (batch concurrent prompt reads across Qwen slots), #235 (Mistral5 integration, another model
  family), #162 and #170 (speculative sampling). Merged: #256 (turn checkpoints across token splits) and #250
  (control waiter arrival order).

## 7. Open questions and gates

Questions for the maintainer:

1. Pin a held entry until the holder releases, or let eviction drop the cache reference and charge the held bytes
   separately? The first is simpler and can pin RAM for a long decode.
2. For shared images on the sparse path: skip retained-buffer reuse and pay one snapshot copy on the next park, or
   copy the buffers for the session at restore?
3. Should the dense path gain a slot-to-slot copy before phase 3, or wait for shared pages?
4. Should the server refuse `--slot-full-context` on the dense 262K profile up front, since four slots need about
   28 GiB?
5. Which agent burst should the phase 2 trace record, and how many runs?

Gates for phase 1 under CONTRIBUTING: the CPU tests above; no kernel parity, no KLD and no SASS record, because the
output math and the kernels do not change; one eval under `evals/` for any hit-rate or latency claim. Greedy
identity is not required for a cache-only change: a changed hit or miss changes prompt chunking only if it changes
what is read, and chunking can move greedy near-ties (`src/models/qwen4exp/serve/prompt.cpp`). Phase 1 keeps the
restore path (`request_restore.cpp`, `retain_image`) and gives a second session a restore where it read cold, so one
greedy identity run on a restored prompt is cheap and belongs with the eval.
