# Compressing parked conversation state

Status 2026-12-29: **planned** (written down, not built). Nothing in this page is a measured claim.

This proposal comes from two review findings on Hyperflare (`/var/tmp/hf-review/exec.md` finding 4, and P3.8 in
`/var/tmp/hf-review/serve.md`). Every fact about Hyperflare below was checked in their repository at commit `0ee7748`
(`docs/prefix-cache-offload.md`, `selene/src/shared/codec.rs`). Every fact about Halocline was checked in this tree at
`9017090a`.

## 1. Claim and scope

Halocline writes parked conversations raw in both tiers. A lossless CPU codec can shrink those bytes before they cross
the disk and the host RAM, one sm_89 card, no change to weights, math or numerics.

Disk tier. `ConversationStore` (`include/halo/core/conversation_store.hpp`, `src/core/conversation_store.cpp`) writes
each parked conversation as one conversation file `<identity>-<key>.bcs`, plus shared block files
(`<identity>-b<key>.bcs`, `kBlockCells = 4096` K/V cells each) and shared state files (`<identity>-s<key>.bcs`, one
checkpoint state each). Every section payload carries one XXH64 hash per 1 MiB block (`kBlock`,
`conversation_store_hash`). The directory keeps to a byte budget and evicts least recently used conversations
(`evict_locked`). The format is `kConversationFormat = 2`; a write refuses unless the volume keeps `kSpaceFloor`
(4 GiB) free after it.

RAM tier. `ConversationCache` (`include/halo/core/conversation_cache.hpp`) holds `SavedConversation` images raw in
`ConversationBuffer` bytes and `CheckpointBytes` (`std::vector<uint8_t, PooledAlloc<uint8_t>>`). Large blocks come from
a shared pool and are page-locked when a `HostPin` is given. `include/halo/core/checkpoint_transfer.hpp` copies those
bytes to and from the device. No compression exists in either tier.

The bytes in play are tokens (`int32`), K/V in the configured format (`fp16`, `int8`, `k8v4`, `q4_0`), GDN recurrent
state (FP32 floats, section kind `kGdn`), PLE history (`kPle`), checkpoint tails and block positions.

## 2. What Hyperflare does

`docs/prefix-cache-offload.md` §0. `--lossless-kv-compression` has two modes:

- `cpu` (`ZKV1/v1/64-pivots`): copies raw pages and continuation rows to host staging, encodes each unit with a
  bit-exact 64-pivot matrix predictor and 64 KiB Zstandard frames on a bounded CPU worker pool (half the host CPUs,
  clamped to 1..24), and decodes restores on that pool before upload.
- `gpu` (`GKV1/v2/64-pivots-rans32`): a CUDA rANS codec on a reserved Green Context SM partition, loaded as a cubin.

Compressed bytes stay compressed across `MemoryStore`, `DiskStore`, `CompositeStore` and pooled tiers. Units that do not
shrink fall back to literal storage with xxh3. Decoders verify stored and original CRC-32/IEEE checksums before
publishing. §2.12: compression is strictly lossless, state is never requantized.

`selene/src/shared/codec.rs`: 128x128 float32 recurrent state matrices use the 64-pivot low-rank predictor with 4-lane
residual low-bit packing and Zstandard. Other typed fields use byte-lane shuffle or compound KV page value/scale
splitting and Zstandard. Frames that do not shrink stay literal.

Their GB10 figures (theirs, on GB10 sm_121 unified memory, not reproduced here): copy-out 13.00 GB/s on the memory tier
and 18.84 GB/s composite; inbound restores 3.12 to 7.44 GB/s; decode round p50 moved +0.06% (memory) and +0.11%
(composite); one 4-worker inbound test saw decode p99 rise 41.59% while a 108.3K restore ran. The document reports no
compression ratio, so none is quoted.

## 3. Halocline fit

- CPU codec only. Drop the GPU codec and the Green Context; Halocline has one card and no SM partition path.
- No compressor is linked today. `CMakeLists.txt` finds only `CUDAToolkit`, and `src/` has no zstd or lz4; the zlib
  decoder in `src/vision/stb_image.h` serves PNG only. zstd is a new dependency. Two options: system libzstd found by
  CMake, or a pinned zstd source vendored and built statically into `core`. The maintainer picks.
- Disk tier first. It is a cache of immutable files, so a codec touches file encode, decode and size accounting only.
  The RAM tier decodes before H2D upload on the restore path and waits for measurement.
- Weights, math and numerics do not change. Bit-exact round trip is testable with the existing block hashes: decode a
  restored image and compare `conversation_store_hash` per block against the original bytes.
- The format bumps: `kConversationFormat` goes from 2 to 3. `read_index` already refuses a file whose header version
  differs, so a v2 directory is dropped on upgrade, as for any format change.
- Fail closed. Reader and writer refuse a bad frame magic or checksum, a truncated frame, a length mismatch and an
  unknown version. A compressed frame where raw bytes are expected and raw bytes where a frame is expected both drop
  the conversation.
- Budget accounting uses stored bytes. `PartFile::bytes`, the budget check and `Stats` count the compressed file sizes;
  LRU eviction and GC then work on disk cost. `whole_bytes` keeps its meaning over the same files.
- Byte mix differs between a dense and a sparse run. Quantized K/V (`int8`, `k8v4`, `q4_0`) may compress poorly; FP32
  GDN state, PLE history and token arrays carry redundancy. Measure by class before trusting any aggregate ratio.

## 4. Measurement first, with a stop condition

A script under `tools/` reads real saved conversation images (the `.bcs` files a run writes with
`--conversation-cache-disk-mib`) from one dense run and one sparse run. For each image and byte class (K/V per format,
GDN state, PLE history, tokens, tails) it reports:

- compression ratio, input bytes over output bytes;
- encode and decode MB/s, one thread and the proposed worker count;
- added restore ms, decode plus copy;
- byte equality of the round trip.

It tries plain zstd levels 1 to 6. If cheap to add, it also tries a 64-pivot or delta predictor in front of zstd. The
command, script and raw output go under `evals/2026-12-29/<name>/`.

Stop condition: write the codec only if decode time stays small against the prefill the restore saves (proposed: under
10% of that prefill on the reference machine) and restore latency stays in run-to-run range. If the ratio is too low or
decode costs too much, close the proposal and keep the eval as the record.

## 5. Gates

Per CONTRIBUTING, the code change carries:

- CPU tests for bit-exact round trip on random bytes and on real saved layouts, rejection of corrupted and truncated
  frames, rejection of an unknown format version, literal fallback for incompressible blocks, and budget plus GC
  behaviour over compressed sizes. `conversation_store_test` needs 4 GiB free where it writes (`kSpaceFloor` in
  `src/core/conversation_store.cpp`); the test script points `TMPDIR` at a build-tree directory for this.
- Restore latency and decode-in-flight measurement: restore time and decode throughput of a parked image with the
  decode running beside decode requests, reported against the prefill the restore avoids.
- No SASS record. No kernel is added or changed.
- No KLD gate. Weights, math and numerics are unchanged; bitwise identity of restored state is the quality gate.
- One fast path. A default switch waits for a measured win on the reference machine. Compression replaces the raw write
  for the disk tier, with no second mode and no runtime knob; a literal frame covers an incompressible unit.

## 6. Phases and open questions

| Phase | Status | Where |
|---|---|---|
| 1. Measure ratio, MB/s, restore ms and equality on dense and sparse images | planned | `tools/`, `evals/2026-12-29/` |
| 2. Disk tier CPU codec behind `kConversationFormat = 3` | planned | `src/core/conversation_store.cpp` |
| 3. Tests and gates above | planned | `tests/core/` |
| 4. RAM tier, only if measured to win | planned | `conversation_cache.hpp`, `checkpoint_transfer.hpp` |

Open questions for the maintainer:

1. Dependency: system libzstd, or a pinned copy vendored into the tree?
2. Proceed threshold: is the proposed 10% decode share of saved prefill the right bar, and is there a minimum ratio?
3. Per class or per unit: compress each unit only when its frame shrinks (Hyperflare's literal fallback), or decide per
   byte class from the measurement?
4. Frame size and worker count for the store's writer and readers, and their priority against serving threads.
5. RAM tier: does a good memory ratio justify CPU decode before H2D upload, or should the RAM tier stay raw?
6. Upgrades: dropping a v2 store directory is acceptable because it is a cache, or does a v2 reader matter?
