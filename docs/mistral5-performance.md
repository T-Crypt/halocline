# Mistral 5 Nano on the RTX 4090: performance and roadmap

**Current prefill: Q8_0 MMQ dense projections with split-BF16 fallback, one-term BF16 grouped experts (`HALO_MISTRAL_MOE_TERMS=2` for two), and the tensor-core WY GDP scan. The compact native pack batches native IQ expert MMQ products in groups of up to 16 experts with a staged device gather.**
**Decode and projection weights: BF16X near-lossless by default. `--trunk bf16` keeps the stored BF16 trunk, `--trunk bf16x-lossless` adds sparse overflow tables for exact BF16 weights, and `--trunk mxfp8` selects runtime MXFP8 block-32 quantization of the 112 `qscale_weight` matrices.** The opt-in MXFP8 path is lossy: a 16-token prompt diagnostic kept top-1 agreement at 100% with first-row KL 0.02518; an earlier 20-chunk MXFP8 pack gate measured KLD 0.00372 and top-1 97.27%.
On the 59,995,682,610-byte Mistral5 pack, BF16X covers all 443 block-aligned BF16 tensors (9.452 GiB, 99.95% of BF16 bytes); with the packed GPU row layout, `bf16x` stores 6.81 GiB at 11.52 bpw with 2.087% clamped elements and 99.437% exact bits. `bf16x-lossless` adds the same row layout and 411 MiB of CSR overflow tables, and reconstructs every BF16 bit. On the 4x500k server, `bf16x` reduced GPU weights 7.96 to 5.72 GiB and grew the expert cache from 4,037 to 4,733 slots; after adding the packed GPU row layout it uses 5.73 GiB and 4,836 slots (15.05 GiB) with the three-slot slot-full-context layout. Lossless reduced GPU weights to about 6.07 GiB before the row-layout padding and grew it to 4,622 slots. Both modes loaded and served requests; the first 96-token check measured 82.2 tok/s (near-lossless) and 74.1 to 75.3 tok/s (lossless) against 68.1 tok/s for the initial BF16 check. Lossless weights restored all four greedy tokens and all four top-1 logits on the fixed-cache 16-token diagnostic; logits still differed by up to 0.58 from the different decode-kernel summation order and expert placement. On four natural wikitext test chunks (1,020 scored rows, rows 256..510), near-lossless against lossless with the same compressed decode kernels and fixed placement measured KLD mean 0.00115, median 0.00024, p99 0.01365, max 0.05487, and top-1 agreement 99.80%; this isolates weight compression from kernel summation order.
The projection fallback splits each activation into two BF16 terms. Grouped experts use one BF16
activation term by default, and `HALO_MISTRAL_MOE_TERMS=2` selects two. Tensor-core GEMMs accumulate
in FP32 and keep the stored projection and expert weights exact. The opt-in `--prefill-tc` route
also uses one BF16 term for the remaining projection fallback. Prompt blocks of at least 64 rows use a two-stage BF16 tensor-core WY
DeltaProduct scan (`gdp_tc.cu`). Each 16-token chunk carries one BF16 state term between steps.
The state remains FP32 between chunks. On the 1,025-row parity case, the tensor-core scan measured
`0.00376` output relative L2. Final-state relative L2 was `0.00314` against the FP32 scan.
Blocks below 64 rows keep the FP32 scan. No FP32 GDP parity contract applies to this path.
No full 100-chunk KLD gate has run for this scan change. Different summation order can still
change deterministic logits, at a scale comparable to changing the prefill block. On AVX-512 hosts,
prefills also run streamed grouped-MoE experts on the CPU worker pool. CPU and GPU work run in
parallel. There is no model
flag for a separate long-prompt precision mode. Long prompt chunks use a single-pass F16
tensor-core online-softmax sparse-attention kernel: E4M3 K/V rows convert exactly to F16, the
BF16-rounded query converts to F16, and softmax probabilities split into two F16 terms for the
PV tensor-core product with FP32 accumulation. The FP32 scan used below 64 rows prefetches its next
input row.

## Which build to use

Work in `/home/sam/projects/halocline` on local `m5-consolidated`.
The [branch guide](../branches/halo-mistral/README.md) describes the architecture and pack format.
Use the measurements here for the integrated build.

| Reference | Role |
|---|---|
| `m5-consolidated` | Current consolidated source and the new build artifact when validated. Includes the integrated Mistral5 work, shared expert tiers, QFN option parsing and validation, short-read, periodic checkpoints, MTP cap and window ring with an 8-row ceiling, full cache-mode cell parking, expert-profile save and reload, native MXFP4 PROBE rates, shared control vectors, fixed split-BF16 prefill, packed word-plane BF16X device rows, single-pass tensor-core prompt FP8 attention, transposed eight-token tensor-core decode MoE with duplicate-expert task grouping and early CPU-plan publication, dynamic small-row tensor-core FP8 indexer scoring, compact multi-CTA radix top-k, split-key FP8 sparse attention, split-K BF16X decode projections, tagged recent-window KV ring, solo MTP chain graph capture, shared `--kv-resident` streaming, elastic indexer backing, adaptive-width score batching, and borrowed prefill, KV-stage and aliased tensor scratch. |
| `86b064b` | Earlier measured control for the document tests below; its binary is not retained in this checkout. |
| `/home/sam/projects/halocline/models/Mistral-5-Nano-MXFP4-mtp.halo` | Local text pack, 59,995,682,610 bytes. MXFP4 routed experts, BF16 trunk and multi-token prediction (MTP). |
| `/home/sam/projects/halocline/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.halo` | Local pack, 45,021,923,566 bytes. IQ3_S source-quantized trunk and per-layer IQ experts kept in their GGUF encodings, the companion MTP GGUF converted into the pack (MXFP4 MTP experts and dense MTP matrices), and the BF16 Pixtral projector in `vision/mmproj`. |

Compare future changes against the current build **in the same precision mode**. Do not count the precision change twice.

Build the compact NemoChonk pack with
`python3 tools/convert/convert.py --gguf NEMOCHONK.gguf --mtp-source MTP.gguf --mmproj MMPROJ.gguf --out PACK.halo`.
The companion MTP and BF16 Pixtral mmproj GGUFs are optional; without the MTP GGUF the pack has the 28 target expert
layers and needs `--spec 0`, and without the mmproj GGUF the pack is text-only. The route takes one main GGUF and
optional MTP and mmproj GGUFs, plus `--out`, `--name`, `--force` and `--dry-run`. It rejects `--no-vision`,
`--sections-from`, `--mtp-dense` and `--draft-vocab`. The converter keeps quantized trunk tensors and native IQ target
expert blobs in their source GGUF encodings (`native_gguf_iq`), converts the companion MTP layer's dense tensors and
MXFP4 experts, maps the llama.cpp Pixtral projector names and F32 tensors into the pack's BF16 `vision/mmproj` section,
and reconstructs `tokenizer/tekken.json` from the GGUF BPE metadata. It does not expand the trunk to BF16 or pad the
target experts to MXFP4 slots: the local IQ3_S pack is 45,021,923,566 bytes against the 39,965,122,144-byte main GGUF,
3,530,486,464-byte MTP GGUF and 3,375,478,720-byte mmproj GGUF. Its `gguf` section is 4,330,037,248 bytes (1,081
tensors), its `experts` section is 37,320,916,992 bytes (28 native IQ layers plus the MXFP4 MTP layer, 512 experts
each), and its `vision/mmproj` section is 3,339,257,984 bytes (276 tensors). The MTP layer gives the pack its drafter;
use the default `--spec` or `--spec 0` to disable drafting. Native IQ target experts and the MTP layer run on the GPU
through the expert cache; the MXFP4 CPU expert assist does not apply. `--trunk bf16` and `--trunk bf16x` affect only
stored BF16 matrices, not the source-quantized trunk or experts. Verify the pack with
`python3 tools/model_file.py verify PACK.halo`.
On this pack BF16X covers the host embedding (about 432 MiB host RAM saved) and 134 small BF16 matrices (about
45 MiB VRAM saved); `--trunk bf16` keeps the stored BF16 weights exact and avoids BF16X decode work when that small
memory gain is not needed.

| Workload | Native engine arguments | What changes |
|---|---|---|
| Fast document, FP32 activation precision | `--max-context 65536 --spec 0` | Q8_0 MMQ dense projections, two-term split-BF16 projection fallback, and one-term BF16 grouped experts (two terms with `HALO_MISTRAL_MOE_TERMS=2`), FP32 sums. Blocks of 64+ rows use the BF16 tensor-core WY GDP scan; shorter blocks use the FP32 scan. |
| Fast document with MTP | `--max-context 65536 --spec 4` | Split-BF16 prefill; also builds draft history and reserves draft expert slots. |
| Short MTP regression | `--max-context 8192 --spec 4` | Verifies up to three draft tokens with one anchor. Small blocks use the automatic exact fallback. |

Check `--gpu-plan` and the native `INFO` records rather than inferring precision from speed.
The split-BF16 path reports `proj=bf16-tc-split`.
The engine selects kernels per block, not by total request length.
Above eight rows, projections and the recurrent scan use the accelerated path. At 512 rows, grouped
experts and [BF16 index scoring](../branches/halo-mistral/TILED-INDEXER.md) also qualify.
Decode keeps its arithmetic, but different prompt state can change every subsequent prediction.
The [disk cache key](../src/program/serve/session_engine.cpp) separates all prompt modes.

## Expert swapping and external engine notes

`expert_slot_offsets` sets the initial per-layer slot quotas. Each adaptive round ranks decayed usage
across all target MoE layers together, like QFN's shared tier: the hottest missing experts replace the
coldest resident slots when the candidate has usage at least 1.5 and beats the victim by at least
1.5. A round moves up to `adapt-swaps` slots; the Mistral5 default is 16, and the round runs every
`adapt-every` decode window (1 in server mode, 4 outside `--serve`) with `adapt-decay` (0.85 server
default, 0.7 otherwise). Slot ownership can move between layers or be replaced inside one layer.

A round queues slot copies on a dedicated adapt stream. An evicted GPU-only expert is copied to a
spare place in the resident RAM pool before the incoming RAM expert is copied into its slot; the
spare pool is sized from `adapt-swaps` with a minimum of 64 places (the default 16 uses 64 places,
204 MiB for uniform MXFP4 experts). Pending slots are hidden from cache selection and CPU choice, and
the current block computes incoming experts through its normal CPU or scratch path. Copies overlap
decode work and finish before the next use or at cache changes, profile save, `PROBE adapt` and
shutdown.

The tier also checks the measured decode hit share. It stops promoting when the hit share reaches
0.85 for one row or 0.90 for concurrent windows. `--adapt-every 0` or `--adapt-swaps 0` keeps the loaded placement.
`--expert-profile-save` stores the current placement and routing heat, and a start places from it.
`PROBE adapt` resets the placement to the start placement, or to a supplied profile ranking, and
applies new `adapt-every`, `adapt-swaps` and `adapt-decay` values between requests. Moving experts
changes rounding, so adapt-on output is not bit-identical to a fixed placement.

With a fixed restored profile under the service CPU affinity, a fresh 160-token run at four
concurrent slots measured 183.6 aggregate tok/s median for frozen placement (rounds 175.7, 184.2,
183.6; hit 79.3%) and 186.1 for adaptive (rounds 171.8, 186.1, 191.2; hit 77.9-85.4%). An earlier
pair on the pre-kernel build measured 174.0 frozen against 176.2 adaptive (hit 80.0% to 82.9-83.2%).
The first adaptive round paid the copy cost; settled rounds reached about 7% more aggregate
throughput in that pair. A single-slot pair with the same profile measured 69.8 and 70.8 tok/s
median (hit 86.3% to 89.4%), within clock variance. Read paired order and hit share, not the
absolute rates across runs.

The exact GDP path fuses the six BF16 input projections into one launch for 1-8 rows and fuses the
Q, K and V convolution windows into one launch with the same arithmetic and verification-slot
layout as the separate calls. Batched decode windows pass one `GdpBatchSeg` descriptor per session:
convolution, recurrence and gated RMSNorm each use one launch for all segments of a layer, and the
descriptors travel by value in the kernel arguments. The fused and batched kernels are covered by
bitwise parity tests.

For decode-size projections, BF16 rows at or above 1,024 output columns use a warp-per-row kernel
with grouped pair loads when the input width is a multiple of 8; smaller output matrices keep the
existing multi-row path. Single-token and four-row and eight-row windows use branch-free row
templates, and four-row windows pair two output rows per warp so each activation load serves both
rows. MXFP8 rows at or above 128 output columns use a split-K row-group kernel:
each block owns eight output rows and eight warps split the input block groups, reducing input-vector
traffic across output rows. Both keep each column's addition order independent of the number of
token rows. On AVX-512BF16 hosts, the w1 output is exact BF16, so single-row CPU expert groups
use a one-term exact BF16 w2 path, and two-row through four-row groups use fused w1/w2 paths with
shared activation conversions and `vdpbf16ps` accumulation for w2. Groups of five or more rows
predecode eight w2 weight rows into scaled BF16 once, convert the activation rows to BF16 once per
task, and run four-token by four-row `vdpbf16ps` tiles over the decoded weights. The scaled weight
decode keeps the exact E2M1 products in BF16 and leaves only FP32 summation-order differences
against the FP32 w2 path. CPU scratch buffers (`wrow`, the BF16 activation copy, and `h` rows) use
64-byte alignment, and BF16 w2 row strides add 32 elements of padding to avoid 8 KiB cache-set
aliasing. In a standalone 15-worker pool run over 100 experts (3,000 entries, 1,400 tasks), median
task time fell from 32.7 ms for the pre-change kernels to 22.5 ms with the aligned padded build.
`CPU expert n=1 relative L2` is `8.49832e-08`, n=2 is `8.97139e-08`, n=3 is
`9.0564e-08`, n=4 is `8.86835e-08`, n=5 is `8.9513e-08`, n=6 is `9.05512e-08`, and n=11 is
`8.87253e-06`, all below the `1e-5` parity bound in
`tests/models/mistral5/prefill_parity_test.cpp`.
Near-lossless BF16X GPU rows use a packed word-plane layout. Every lane owns one 11-bit code per
32-column block (`sign`, 7-bit mantissa, 3-bit exponent delta); each row stores the two emax bytes
per block and the lane bitstreams as 32-word bit planes. A decode warp advances a sliding 64-bit
window through the planes with coalesced loads, while the emax array loads two blocks per 32-bit
word. Rows whose block count is not a multiple of 32 add alignment padding (zero for 3072, 4096 and
6144 inputs). The host embedding table keeps the original 46-byte host layout. On low-clock
microbenchmarks with four token rows, 1024 x 3072 was flat at 0.012 ms and 4096 x 3072 fell from
0.0339 to 0.0284 ms. A 16-row tensor-core small-window projection remains rejected: on
4096 x 3072 x 4 it measured 0.126 ms against 0.109 ms for the scalar kernel, because BF16X decoding
and shared staging cost more than the four scalar FMAs. A warp-cooperative 46-byte block decode that
replaced the lane loads with shuffles regressed paired `e_proj` by 5.2% and `g_head` by 39%, so it
was replaced by the word-plane row layout. Weight-plane reads use streaming loads while the reused
activation vector keeps read-only caching. On a warmed four-token microbenchmark over 3072x3072,
3072x9216, 3072x4608 and 4096x4096, the combined time fell from 0.1256 to 0.1226 ms; the 4608 and
4096 output shapes fell from 0.0270 to 0.0256 ms and from 0.0321 to 0.0299 ms.
For 1-8 row decode windows, the wide residual write and the next sublayer's wide read plus RMSNorm
run in one 256-thread block per row (`wide_write_read`), bitwise equal to the separate kernels. The
H=3072 kernels store the residual streams as packed BF16x4 vectors and read/write the update,
output, and norm vectors as float4, including the separate-write and fused paths. Q8_1 activation
quantization is fused into those wide readers/writers and into gated RMSNorm, RMSNorm rows/vectors
and the clamped-ReLU² epilogue for both single and batched windows, with bitwise parity against the
separate quantize launch. The BF16 matrices sharing the GDP input and the sparse K/V/indexer input
use one `bf16_proj_batch` launch with the same per-row arithmetic as `bf16_gemv_fp32_mmvf_multi`.
On paired
49,379-token prompts the total `d_wide` GPU event time fell from 791.8 ms to 768.8 ms (-2.9%),
with identical prompt wall time within the CPU-MoE noise.
Small-row dense and shared-expert `w1` projections apply `clamped_relu2` and its BF16 rounding points
in the projection epilogue, bitwise equal to the separate projection plus activation kernel.
The grouped MXFP4 expert kernel folds each group scale into the two weight products before its
row FMAs, decodes two output rows per warp, and uses a shared 256-entry E2M1 table for w1. The
per-row and grouped paths keep bitwise parity; the exact-input host gate stays
bitwise and the random grouped-relative-L2 check is `6.75e-07`, below its `1e-5` bound.
Target decode and verify windows now send resident routed entries through the transposed eight-token
grouped MXFP4 tensor-core kernel (`mxfp4_prefill.cu`): weight rows fill the M=16 tile and tokens fill
N=8, so windows of at most eight rows do not pad sixteen token rows. w1 carries one BF16 term by
default (`HALO_MISTRAL_MOE_TERMS=2` selects two), w2 uses the reference's already rounded BF16 activation, and both
accumulate in FP32. The device plan groups resident selections by expert into tasks of up to 16 token
rows, and a task longer than eight rows processes another eight-token tile. It publishes CPU misses
before attention and the shared-expert projections, so the
topology worker pool runs while the GPU continues and the combine waits only for the mailbox ack.
FP8 decode indexer scoring uses a fixed-grid dynamic-position tensor-core kernel for one to eight rows.
Selection uses a multi-CTA radix workspace with 128 histogram blocks per row and a final bitonic sort.
When the selected boundary bucket has at most 6,144 keys, the next pass compacts all keys at or above
the prefix into an 8,192-key per-row buffer; the remaining radix passes then scan that compact list,
reducing the usual full-context scans from eight to three. The workspace is fixed per session and
graph-safe. Small-window FP8 sparse attention splits the selected keys across blocks (eight splits for
one row, four for two, two for three or four, capped at eight) and merges partial softmax outputs in
split order. On a 2,048-key, 16-head microbenchmark, one row measured 0.035 ms against 0.352 ms and
three rows measured 0.112 ms against 0.355 ms. Solo MTP chains capture all requested draft steps in
one CUDA graph: the ring position is a device scalar, draft KV and indexer rows write physical ring
slots, the physical ring is scored with invalid slots masked, and the next draft token is read from
device logprobs by `embed_row_dev` from a mapped draft-row embedding table. The server requests at
most the last window's accepted drafts plus one, with a minimum of two. A short-context MTP graph variant selects
the single-block dynamic top-k when the deepest draft position is within `kSparseTopK`; deeper chains use the
workspace selector. Host-position indexer batches up to 128 rows use the single-block selector below 64 Ki keys
and the shared 128-block compact workspace above it; BF16 row scoring tiles 16 query rows and the deep-context
score buffer holds at least 16 rows.

Basalt-Ada's Mistral5 page describes swaps that replace cached copies of experts a conversation
stopped using with experts it keeps routing to, prompt staging that borrows from cached copies, and
a multi-chunk pass that stages each layer's experts once across up to three chunks. Strata's
NemoChonk guide uses an async pinned-ring LRU copy stream with `--promote N`, a hot expert profile,
elastic VMM that can lend unused long-context KV VRAM to expert slots, a fused 6-in-1 GDP input
projection and fused 3-in-1 QKV convolution. Strata 0.2.35 described MTP depth 2 as optimal, while
current Strata releases name DMTP-5 as the shipped NemoChonk drafter. Flashbang 0.15.0 lists
NemoChonk Nano Q2, Q3 and Q4 packs; its public release page gives no MTP or KV tuning defaults.
Basalt's MXFP8 projection path and both engines' lower-precision KV options are quality tradeoffs,
not lossless parity targets.
Basalt 0.11 adds column-major W_down to one-card Mistral 5 Nano. It also adds sparse CPU and GPU
decode, tensor-core sparse attention, and decode fusions. Its release reports 31-62% higher decode
and 1-3.7% higher prompt rates on a 16 GiB card with experts in RAM. NInfer's 2026-12-24 artifact stores
W_down in 64-row column tiles and skips zero squared-ReLU columns. It reports 41-47% faster W2
decode and 3-4% higher decode rate on an RTX 3090, plus 0.9-1.3% higher prompt rate. Column tiles
require the full expert pool in RAM. Strata 0.2.36 describes a four-tier dynamic expert engine,
DMTP-5 drafting, and a layer-major prefill stack. Flashbang 0.15.0's public page is login-gated
and supplied no verified kernel or cache details.
NInfer's `--fast-prefill` rounds dense prompt weights to Q8_0 and activations to Q8_1 for integer
MMQ products, and runs routed experts as E4M3 on sm_89 and Blackwell. Its quality table reports
Mistral 5 Nano PPL rising from 4.361330 to 4.364957 (`+0.083%`) on the RTX 5090, with a 19% shorter
first-token time at 64,000 tokens on the RTX 5090 and 18% on the RTX 4090. Halocline now uses the
Q8_0 dense route with its existing MMQ library, including BF16-input w2 projections and a direct
BF16X-to-Q8_0 weight path. Its CPU w1 one-term BF16 path is more precise than the E4M3 expert route.
The grouped BF16 prefill default uses one activation term and measures `0.00356` relative L2
against the precise path; `HALO_MISTRAL_MOE_TERMS=2` uses two and measures `6.74e-5`. A grouped
E4M3 expert prefill route remains an open candidate.
Basalt's tensor-core WY DeltaProduct prompt scan reports 5e-3 relative error. Halocline's
two-stage port keeps that approach for blocks of 64+ rows. On the 1,025-row parity test it measured
`0.00376` output relative L2 and `0.00314` final-state relative L2. A warmed alternating scan-only
benchmark measured 0.445 ms for FP32 against 0.171 ms for tensor-core at 1,025 rows (2.60x). At
2,048 rows it measured 0.891 ms against 0.352 ms (2.53x). The shorter FP32 scan
stays for blocks below 64 rows and measures `2.5e-7` relative L2.
The tensor-core scan uses a 31.1 MiB shared VRAM scratch, 64 chunks of 24 packed head records, and
1,024-row strips. Explicit CPU MXFP4 row prefetch is retained in the BF16 dot4 and W2 loops although
isolated pool timing was flat: 41.9 versus 41.8 us per expert at 128 experts across alternating runs.

## Deployed 1,000,000-token configuration

`/home/sam/projects/halocline/halo_config.json` serves
`models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.halo` as alias `nemochonk-5-nano` on port 9931 with
`--trunk bf16`, `--resident-experts`, `--kv fp8`, `--kv-resident 5120`, `--prefill auto:16384`, `--max-context 1000000`,
`--slot-full-context`, `--spec 4`, `--parallel 6`, `--mtp-window 32768`,
`--expert-profile-save /home/sam/.cache/halocline/mistral5-72x512.prof`, and `--gpu 0`. The pack has 1.66 GiB of
BF16 storage, mostly the 1.50 GiB host token embedding; BF16X would save about 432 MiB host RAM and 45 MiB VRAM at the
cost of load encoding and decode work, so this pack keeps stored BF16 weights unchanged. Its IQ4_XS output head is
source-quantized, so the config does not pass `--draft-vocab`; the MTP draft head reads rows 0..32767 of the main head.
The service enables dynamic image input with `"vision": "dynamic"` and `"vision-weights": "on-demand"`.

The live 1,000,000-token load reports `1081 tensors, 2.45 GiB on the GPU; experts 32.09 GiB (mapped file)`,
`split-BF16 + Q8_0 MMQ + one-term MoE tensor prefill`, `kv=fp8`, `kv-resident=5120`, `indexer elastic floor 4096 cells`,
`prefill block: 16384 rows (auto)`, `borrowed prefill scratch 4611.5 MiB`, `expert scratch 102.0 MiB`,
`expert cache: 8310 slots (17.47 GiB), first layer 464, last 249, draft 64, shared by 6 sessions`,
`resident RAM mode: 14.85 GiB of experts in RAM (page-locked), 8310 in the GPU cache`, and
`987 MiB of VRAM free with everything loaded`. Native target expert groups above eight rows batch their MMQ
products in groups of up to 16 experts using a staged 16-byte gather (`copy_blob_group`), keeping the same MMQ
arithmetic; smaller groups use iq_mmvq. During decode, native IQ decode/verify windows use the grouped single-W1
clamped-ReLU² path (one W1 launch, one activation+quantize launch and one W2 launch over all routed entries,
bitwise equal to the per-entry iq_mmvq sequence), with up to 8-row trunk projections routed through native_mmvq
for Q8_0, Q4_K and IQ4_XS and the four quantized GDP input matrices issued in one heterogeneous `iq_mmvq_batch`
launch. Q8_1 activation quantization is fused into wide residual read/write, gated RMSNorm, RMSNorm rows/vectors
and the clamped-ReLU² epilogue, using the same block arithmetic and warp reduction order as the separate
quantizer. Producers invalidate old cache keys before writing and mark the fused Q8_1 result after writing, so
projections reuse the producer's quantization; prompt projections share one cached MMQ activation across matrices
with the same input, width, rows and layout, and `wide_write_read` also serves prompt blocks. Prompt native expert
groups fuse clamped-ReLU² into the D4 Q8_1 quantizer and keep the two-step path for non-D4 layouts. Tensor-core
GDP prompt blocks write BF16 Q/K directly from conv+SiLU+RMSNorm and feed stage A without an FP32 round trip.
Native target experts and the embedded MXFP4 MTP layer offload resident-RAM misses to the 11-worker CPU
pool (Q8_K activations, clamped ReLU² with BF16 rounding) while resident GPU work runs on the async MoE stream;
the projection Q8_1 activation cache reuses unchanged inputs. Native IQ target layers and the embedded MXFP4 MTP
layer use the device-planned MoE tail in decode windows: the device plan classifies resident and CPU entries,
native W1/activation+Q8_1/W2 kernels consume the plan without a host router sync, and the CPU mailbox runs native
misses through the CPU pool (`HALO_MISTRAL_MTP_DEV=0` disables the MTP layer's tail for comparison). Multi-session
decode batches use the same device-planned tail across all rows through the lead session's plan and mailbox.
Captured FP8 verify windows store KV, indexer K and query quanta in batched row launches; BF16 streamed-KV stores
use one fused row, ring and tag launch. Parked-conversation images retain their typed KV buffers and copy only the
suffix after the restored prefix; a dirty prefix or layout change falls back to a full image copy. The MTP graph's 192 MiB pinned draft embedding table is allocated once per model and shared by all
sessions, and wide sampler buffers are reserved before a sampled window so a memory-short request fails cleanly.
MTP drafter FP8 indexer scoring uses the tensor-core row kernel; the captured drafter graph scores
the ring in logical position order, runs the multi-CTA dynamic top-k with its count-zero tail and uses a
device-count sparse-attention kernel, so graph replay starts at position 1. The same logical-ring scoring,
count-zero-filled top-k, device-count attention and fused norm-indexer-store path works for BF16 KV as well as
FP8 KV. Graphs are pre-captured in
`prepare()` for 2- and 3-draft chains, the MoE service runs inline after the graph launch, and slot-pointer and
residency-table uploads skip unchanged snapshots. `MMVQ_MMA=1` enables the IQ3_S/IQ4_XS tensor-core multi-column
paths at startup. Single-row target FP8 indexer scoring uses the tensor-core row kernel. Prompt-end cache regrowth
keeps the borrowed slots as free slots and decode admits needed experts lazily from retained RAM homes; no eager
2.1 GiB refill or synchronous RAM-home compaction runs inside decode. With `--spec 0` the loader skips every
`mtp_*` tensor and maps only the 28 target expert layers. With `--spec 4` it maps the MTP layer and its initial
64-slot draft quota. Server mode applies the adaptive expert tier every decode window with up to 16 swaps and decay
0.85; the saved expert-profile file is loaded on start when present. MTP drafts when one slot is active; with two
or more active slots verification rows compete with fresh batch rows, so the server leaves MTP idle and preserves
the non-drafting rate. Drafter history stays current through those windows, so drafting resumes when one slot is
active again.

Live compact-pack measurements after the native-expert grouped/CPU/stream/MTP-tail fixes: a 26-token prompt
streamed 128 tokens at 181.5 tok/s on a warm repeat (127.5 tok/s cold first request) with 54/102 MTP drafts
accepted, 91.8% cache hit rate and 0.0% PCIe share; a fresh 22,122-token prompt read in 4,446 ms (4,976 tok/s)
and decoded 96 tokens at 156.5 tok/s with 49/71 drafts accepted and 0.0% PCIe share; cached-prefix repeats decoded
at 166.1 tok/s. A fresh 31,714-token prompt read in 6,024 ms (5,265 tok/s) and decoded at 153.0 tok/s with 48/76
drafts accepted and 87.3% cache hit rate. Earlier baselines measured 84.6 tok/s short and 57.4 tok/s on the
31,422-token request; the 31,422-token prompt read at 4,923 tok/s in the MMQ-only build.

The next pass adds native expert MMQ batching for prefill, fused producer/Q8_1 kernels, GDP projection batching,
native_mmvq routing for the Q8_0/Q4_K/IQ4_XS trunk matrices, and dynamic MTP graph replay from short contexts.
On a clean repeat the short warm prompt measured 186.3 tok/s median; a fresh 22,122-token prompt read in
4,048-4,170 ms (5,305-5,464 tok/s) and decoded at 153-169 tok/s depending on draft acceptance and host CPU load,
with cached repeats reaching 182-187 tok/s under the same profile. A fresh 31,714-token prompt read in 5,590-5,722 ms
(5,542-5,674 tok/s). The opt-in profile of the dominant 3-row verify window measured 11.5 ms wall / 11.8 ms GPU:
projection `e_proj` 5.44 ms GPU (46%), MoE `f_moe` 2.28 ms GPU / 9.25 ms host wall, sparse attention 1.44 ms,
GDP 0.84 ms, wide residual 0.76 ms, indexer 0.52 ms and head 0.46 ms; a 1-row window measured 8.07 ms wall /
8.30 ms GPU with `e_proj` 4.49 ms. The profile sync overhead and the absence of graph replay inflate these
wall figures slightly. Earlier profile measurements before this pass reported `e_proj` 6.84 ms and `f_moe` 1.03 ms
GPU / 7.86 ms wall on a different window mix.

After the mixed scheduler, fused-cache and shared-embedding pass, the warm 26-token prompt with 128 output tokens
measured 193.2-195.6 tok/s (54-55 of 101-103 MTP drafts accepted); a fresh 31,714-token prompt read in 5,129 ms
(6,183 tok/s) and decoded at 169.7 tok/s with 43/71 drafts accepted, 90.5% expert-cache hit rate and 0.0% PCIe share.
After the native device-tail, BF16-GDP, indexer-workspace and drafter-history pass, the warm 26-token prompt
measured 241-253 tok/s with 72-78 of 98-110 drafts accepted; a fresh 21,154-token prompt read in 3,520-4,098 ms
(5,162-6,010 tok/s), and a 7,071-token prompt decoded 64 tokens at 168.3 tok/s with 28/54 drafts accepted.
After two-slot concurrent decode windows the same slot kept its drafter history and measured 78/110 drafts at
252.5 tok/s.
After the parked-KV reuse, batched-store, short-MTP-graph and multi-session-tail pass, the warm 26-token prompt
measured 258-263 tok/s with 76-80 of 94-98 drafts accepted; a fresh 21,154-token prompt read in 3,506-4,067 ms
(5,203-6,033 tok/s). Two concurrent decode streams measured 65.3 and 103.9 tok/s (aggregate 169 tok/s) and matched
their sequential greedy outputs byte for byte.

After the resident-prefix bypass, exact-width projection and native decode-kernel pass, the device-plan MoE
kernel pass, the CPU-pool scheduler pass and the native short-prompt grouped pass, a warm 128-token short-prompt
request completed in 0.79-0.87 s (median 0.87 s) with 56 of 95 drafts accepted. The engine's pass logs recorded
164-204 tok/s on the target pass (pass-to-pass acceptance varies). A fresh 84-token prompt read in 179 ms
(468 tok/s), down from 539 ms before the pass, and an 82-token continuation read in 137 ms (595 tok/s). Isolated
microbenchmarks measured the native T=2..4 decode projection kernels 2-16% faster on Q4_K and 2-7% faster on
IQ4_XS at small output widths (parity-bitwise), the device MoE plan kernel T=4 mixed at 6.4 us against 73.0 us
(about 1.9 ms less serialized plan work across 28 layers), the combine kernel 1.2-1.55x faster, and CPU pool
start/wait latency 20-30% lower at the gaps between decode layers. The FP8 split-cache online attention removes
the selected-row gather for long streamed prompts, the resident-prefix bypass removes decode gathers and staging
while `pos+T <= kv-resident`, and the short-context target graph uses the TC FP8 scorer, single-block top-k and
resident-prefix direct reads. The host tokenizer uses a byte trie for special literals, reuses pre-tokenizer
scratch, and parses token lists with `std::from_chars`; the server tool-call parser scans JSON incrementally and
the API collectors accumulate pieces instead of quadratic string concatenation.

After the vectorized FP8 attention, grouped-expert compaction, streamed-staging overlap, Q8 prompt buffer,
state-slot cleanup, suffix-reset and server hot-path pass, an 82-token continuation read in 108 ms (757 tok/s,
down from 137 ms); a fresh 2,730-token prompt read in 1,057 ms (2,583 tok/s) and decoded 8 tokens at 155 tok/s;
a 2,187-token prompt read in 773 ms (2,829 tok/s) against 1,042 ms before the pass. Warm 128-token short-prompt
requests completed in 0.94-0.99 s with 36 of 66-67 drafts accepted (pass logs 151-165 tok/s; acceptance varies
with prompt and placement). Isolated microbenchmarks measured the short-context FP8 attention/store verify
chain 2.15-2.81x faster at T=1..4 (6.1x at T=5..8), the grouped native expert kernels up to 18-24% faster on
duplicate experts with small T=1 regressions up to 9-10% on tiny distinct shapes, and the router warp
selection parity-bitwise with 20 fewer block barriers per call. Native prompt compaction covers 129-512-row
blocks without recomputing hot groups, Q8 prompt projection activations are always allocated for prompt layouts
when available, and streamed KV staging overlaps the sparse projections. Conversation parking now moves checkpoint
chains instead of deep-copying, filters disk checkpoints before copying, and resets suffix tables in O(1).
Server state updates reduce per-token lock copies and metrics slot-table rebuilds (metrics 4x faster in
microbenchmarks), and the protocol tokenizer runs on a bounded FIFO worker so STOP and control lines keep flowing
during long tokenization.

After the union-gather, fused-residual, policy and CPU-kernel pass, a fresh 1,830-token prompt read in 611 ms
(2,996 tok/s) using a single 1,830-row block, a fresh 3,450-token prompt read in 939 ms (3,676 tok/s), and a fresh
6,330-token prompt read in 1,467 ms (4,314 tok/s) against 2,081 ms for a fresh 6,507-token prompt before the pass.
Warm 128-token short-prompt requests completed in 0.78-0.95 s with pass logs at 190-207 tok/s and 31-34 accepted
drafts of 74-81 offered (acceptance varies). Synthetic measurements show union-selected KV gather at 0.34 ms
against 0.73 ms for the per-row gather at 75% overlap (U=5,632), wide residual write plus next-norm fusion
1.6x faster (37.1 to 23.2 us at 118 rows), CPU native IQ row decode 1.37-1.90x faster at nt=5..8 and
1.04-1.32x at nt=1..4 bitwise, and the combined device-release MoE wait removes the per-layer wait launch
while avoiding multi-block host-memory polling. Indexer top-k scales its compact capacity within the existing
workspace when the active batch has fewer than 256 rows, and the tensor-core indexer kernel specializes query
group count to active rows. MTP policy keeps separate cost tables for greedy/sampled regimes and no-draft
windows, resets per-request acceptance, and requests only the draft width the policy expects to verify. Streaming
APIs group frames per event batch for one handler write while preserving exact SSE bytes.

After the wide-projection, MTP small-T, async-swap and prompt-assist pass, `iq_mmvq` gained exact-bitwise wide
kernels for types 12/16/17/18/20/21/22/23 (one row a block, shared per-call terms staged and replayed in the old
lane order): 30-38% faster at T=8 on 1024 x 3072 small-row shapes; GDP batch T=3/4 improved 6-7% with 8-warp
staged activation for smem <=25 KiB; projection shapes improved 8-18% at T=4/8; native Q5_K now handles the GDP
`wo` path bitwise; small width-768 IQ4_XS projections improved 9-11% by row-group launch thresholds; and the
device-planned single-W kernels use global activation rows with no per-block staging barriers. MTP MXFP4 small-T
kernels added one-warp W1/W2 dispatch, hoisted weight/scale fragments, branchless sparse W2 tiles (5.7-7.2x faster
at T=1..3) and a one-warp device plan for <=32 entries (~8% faster). CPU native W1 activation and Q8_K
quantization are fused into one register pass (bitwise equal; pool launch/wait uses atomic completion); the restore
stream hides the 31.65 MB verify-state copy (median 0.043 ms) behind MTP drafting; target T=2-4 graphs are
pre-captured; the MoE service thread is persistent; adaptive swaps no longer synchronize their D2H copy inline;
slot-pointer uploads split from residency uploads; and native prompt blocks up to 512 rows use RAM-resident CPU
experts. On the live service a fresh 294-token prompt read in 153 ms (1,922 tok/s) against 484 ms before the
pass; fresh 6,516-token prompts read in 1,376-1,671 ms (3,899-4,733 tok/s) with decode 219-266 tok/s on 8-token
requests; a warm sampled 128-token request completed in 0.76-0.79 s at 166-170 tok/s; and a fresh 165-token greedy
request read in 541-651 ms with 158-193 tok/s decode and 64/113 or 68/119 accepted drafts. Single live observations
vary with host load and cache state. Draft policy now keeps same-regime chance calibration across requests, probes an
unmeasured next width against its expected rate rather than a fixed joint threshold, and passes only verified draft
chances; tokenizer plain spans use an ordered cursor in C++.

## Mixed prefill and decode

In batch mode a Mistral5 prompt read uses the configured prefill/prompt-cache horizon capped at 16,384 rows while
alone. While active slots decode, it starts in 512-token chunks and adapts the next chunk toward a 75 ms chunk
target between 256 and 2,048 rows. Active slots decode for a whole-window budget of half the time a chunk took
after each chunk, and a waiting shorter request takes precedence through the existing BYIELD path when the read is
text-only, prompt caching is on and its target slot is free with room: the read parks its partial prefix in its
reserved slot and resumes from its saved chunk. Before mixed scheduling a 21,155-token prefill blocked active
decode for its full 4.17 s; the interleaving path bounds that gap to the adaptive chunk target while keeping
active-slot decode windows running between chunks.

Measured live-load budget on the RTX 4090 (24 GiB):

| Consumer | Size |
|---|---:|
| GPU trunk weights | 2.45 GiB (source-quantized trunk, stored BF16 matrices) |
| Expert cache | 8,698 slots (18.29 GiB; 64 initial draft slots with `--spec 4`, 32 floor) |
| Expert resident RAM | 14.04 GiB page-locked (8,698 experts remain in the GPU cache) |
| Retained RAM homes after prompt borrow | up to about 2.1 GiB page-locked until the next fresh prompt releases cached homes |
| Target and MTP KV pinned tail | 3.91 GiB per slot in host RAM (`kv` FP8, `kv-resident 5120`) |
| Host embedding cache | 1.50 GiB host RAM (stored BF16) |
| Indexer elastic floor | 16 MiB VRAM per slot at load, grows on demand |
| Borrowed prefill scratch | 4,611.5 MiB reported at load, released after the prompt |
| Tensor-core scratch | 384.0 MiB x16 plus 72.0 MiB weight16 |
| Expert scratch | 102.0 MiB |
| Free VRAM after load | 800 MiB |

### Earlier 60 GB MXFP4-pack configuration and measurements

The earlier 60 GB MXFP4-pack deployment selected
`--trunk bf16x`, `--resident-experts`, `--kv fp8`, `--kv-resident 5120`, `--prefill auto:16384`, `--max-context 1000000`,
`--slot-full-context`, `--spec 4`, `--parallel 3`, `--mtp-window 32768`,
`--draft-vocab data/draft_vocab/mistral5-nano-docs-src-n32768.bin`,
`--expert-profile-save /home/sam/.cache/halocline/mistral5-72x512.prof`, and
`--gpu 0`. The default `--trunk bf16x` keeps near-lossless 11.5 bpw blocks of the stored BF16 trunk; `--trunk bf16` keeps the stored weights unchanged and `--trunk mxfp8` is an opt-in lossy runtime quantization path.
MTP drafts when one slot is active; with two or more active slots verification rows compete with fresh batch rows,
so the server leaves MTP idle and preserves the non-drafting rate. Drafter history stays current through those
windows, so drafting resumes when one slot is active again. It does not select `vision-weights` or `prefill-cpu-share`. At startup the engine reports split-BF16 plus Q8_0 MMQ tensor
prefill, the resident RAM mode, `kv=fp8`, `kv-resident=5120`, `indexer elastic floor 4096
cells`, `prefill block: 16384 rows (auto)`, `borrowed prefill scratch 4395.5 MiB`, an expert cache of
4,813 slots (14.98 GiB), and 11 CPU expert workers. With `--spec 0` the loader
skips every `mtp_*` tensor and maps only the 28 target expert layers. With `--spec 4` it maps the
MTP layer and its initial 64-slot draft quota. The adaptive tier can trade draft slots down to a
32-slot floor and promotes with a 0.5 usage margin when measured hit rate is more than three points
below the single-window or concurrent target; otherwise it keeps the 1.5 margin. Earlier measurements
below that list 32 draft slots used the previous initial quota.
Server mode applies the adaptive expert tier every decode window with up to 16 swaps and decay 0.85;
the saved expert-profile file is loaded on start when present. The tier stops promoting at a decode
hit share of 0.85 for one row and 0.90 for concurrent windows.
The token embedding table is stored as BF16X on the host (1.08 GiB instead of 1.50 GiB) and rows are decoded when staged, so
prompt staging reads resident memory instead of faulting rows from storage. The host decoder uses word-packed
mantissa/delta extraction, and `stage_embeddings_host` splits prompts of at least 512 rows across up to 16
threads. In profile runs of the 49,379-token prompt, the wide/common staging phase fell from 319.6 ms
to 52.5 ms. Earlier 14,851-token random-prompt runs measured 1,794 ms cold and 62 ms warm; both produced
token `1032`.

`slot-full-context` gives every parallel slot the full context instead of 262,144. At the previous 1,048,576-cell test with four slots and BF16 KV, the tails
pinned 7.96 GiB of target KV per slot, 31.84 GiB total, so the resident expert copy was limited to about 12.6 GiB and expert
misses fell back to the mapped file. In a fresh four-slot 80-token test that BF16 configuration managed only 16.1 aggregate tok/s
(12.65 GiB expert RAM). With FP8 KV the four tails pinned 4.10 GiB each, 16.40 GiB total, `resident-experts` kept the full
33.87 GiB expert copy, and the same test measured 109.5 to 115.7 aggregate tok/s. That deployment used `kv fp8`,
`--trunk bf16x` and 1,000,000 cells per slot. Near-lossless BF16X measured KLD mean 0.00115, top-1 agreement
99.80% across four natural wikitext test chunks (1,020 scored rows) against lossless BF16X under the same compressed kernels and fixed placement. FP8 KV quality: the earlier 20-chunk gate measured KLD mean 0.00140 (SE 0.00022), top-1 agreement
98.65% and PPL 6.9281 against the 6.9246 BF16 control; a 16-token prompt diagnostic measured first-row KL 0.00205 with the
same top-1, and a 64-token greedy continuation shared its first 18 tokens before diverging. BF16 KV remains the lossless
choice when 262,144 cells per slot are enough.

`--resident-experts` was set in that deployment. It copies every expert the VRAM cache does not hold into page-locked RAM;
experts already in the VRAM cache stay in VRAM. `resident-cpu-experts` is the pageable variant and can swap under memory pressure.
That live 1,000,000-token load copied the full complement through layer 29/29 and reported 31.44 GiB page-locked resident
RAM, 4,813 VRAM cache slots, 3.91 GiB pinned FP8 KV per slot (11.74 GiB total across three slots), and 767 MiB free VRAM. The
expert mapping reports zero swap. The startup label reports `split-BF16 + Q8_0 MMQ + one-term MoE tensor prefill`. A live
1,519-token prompt read in 1,176 ms (1,291 tok/s) on this load. Startup probes PCIe host-to-device bandwidth and host RAM read bandwidth with the shared
QFN mechanisms: on the 16.0x16 link it measured 26.8 GB/s PCIe and 75.1 GB/s host RAM, and sets the shared `pcie_frac 0.55`
base (`pcie_num 141`). Host-planned decode windows send that share of distinct missed experts, in routing order and capped by
the shared 16-blob staging limit, to the GPU. The shared `fetch_blobs` staging kernel copies them from their mapped pinned device
aliases into VRAM scratch; the CPU pool computes the rest. Parallel batch windows use the shared `staged_experts_for` rate
calculation with the measured RAM and link rates. Prompt chunks keep the shared `prefill_cpu_share` split and DMA staging.
`ExpertCounts` reports `offloaded` entries and file reads like QFN. With the shared split and staging, a fresh 40-token live
request decoded 64 tokens at 66.7 tok/s, then 77.7 tok/s after cache adaptation; `pcie_share` was 0.042 to 0.069 and
`ssd_share` was null. Four concurrent 32-token requests decoded at 13.2 to 19.1 tok/s per slot with `pcie_share` 0.018 to
0.050 and `ssd_share` null. Adaptive swaps land an evicted expert in its RAM home before the window reads it, so the
resident tier serves every miss from RAM or VRAM and reports no file reads. Prefill scratch borrowing moves every expert in a
logical slot whose physical backing is dropped into RAM homes and clears that slot before the cache shrinks. On that
load, an 89-token random prompt with 79.5% expert cache hits reported `pcie_share` 0.139 and `ssd_share` null, and a 452-token
prompt that borrowed prefill VRAM decoded at 70.9 tok/s with `pcie_share` 0.081 and `ssd_share` null.

`--draft-vocab FILE` maps selected token rows from the main output head instead of copying them into VRAM. The shipped
`data/draft_vocab/mistral5-nano-docs-src-n32768.bin` is frequency-ranked over the repository prose and source corpus
(27,050 distinct tokens seen, 100% corpus coverage). In 120-token single-request runs on the parallel-4 server, default leading
32K rows accepted 46/93 and 48/100 drafts, the mapped frequency-ranked 32K subset accepted 53/104 and 52/94, and a 64K
frequency-ranked subset accepted 57/99 and 53/94 while reading twice the draft-head bytes. The target verifier always scores
the full vocabulary, so draft-vocab selection does not change output.

Earlier MXFP4-pack live measurements used 4,813 slots (14.98 GiB) and a 5.73 GiB BF16X trunk; the current compact pack
loads 5,871 slots (18.28 GiB), a 2.45 GiB GPU trunk, and 19.96 GiB of resident expert RAM.

Before runtime MXFP8 trunk quantization, the earlier MXFP4-pack `--spec 4 --mtp-window 32768` load reported 1,081 tensors,
8.14 GiB GPU weights (including 150.8 MiB of MTP dense weights and 192 MiB of draft embeddings),
46.22 GiB of mapped experts, 4,196 expert slots, 197 draft slots and 33.16 GiB of resident RAM.
With `--trunk mxfp8`, the same load reports 1,081 tensors, 6.78 GiB GPU weights, 46.22 GiB of mapped
experts, 4,373 shared slots including 32 draft slots, 32.81 GiB of resident RAM and 824 MiB free
VRAM at four slots. The `--trunk bf16` load uses 7.96 GiB GPU weights, 4,016 shared slots including
32 draft slots, 33.92 GiB resident RAM and 824 MiB free VRAM.

Before disabling MTP, three fresh native processes with the `--spec 4` configuration read the same 14,851-token random-token
prompt in 3,864, 3,827 and 3,891 ms (median 3,864 ms, 3,843 tok/s); the prompt phase took a median
of 3,952 ms. An 8,192-row build with adaptive score batching and scratch aliasing but synchronous
refill measured 4,058 ms prefill and 4,318 ms prompt; the earlier deployed build took 7,636 ms
(1,945 tok/s) with an 8,345 ms prompt phase, and the build before adaptive-width score batching
and scratch aliasing took 5,948 ms. A live server request with a 6,015-token text
prompt read it in 2,858 ms (2,104 tok/s) and
decoded at 71.4 tok/s with both supplied drafts accepted; a short 22-token prompt decoded 8 tokens
at 49.6 tok/s with 7 of 7 drafts accepted. Prompt time includes first-use kernel loading on a fresh
server.

`--kv-resident 5120` keeps the first 5,120 target cells of each sparse layer in VRAM and pins
the rest in mapped host RAM. The MTP windowed ring stays in VRAM. The target indexer cache is
VMM-backed from a 32,768-cell floor and maps more pages as the reached context grows; a reset
unmaps the tail back to the floor. Prompt row scratch and the one-layer prefix stage are mapped
from VRAM borrowed from the segmented expert cache for the duration of the prompt. The borrowed
region is released. A background worker copies the evicted expert slots back while decoding starts;
pending slots are hidden from cache selection and CPU expert choice until their copies complete.
Any prefill, cache resize or profile save finishes pending copies first. Physical slot order
interleaves layers so a shrink removes the tail of every layer's quota instead of whole layers.

### Adaptive-width score batching and scratch tail reuse

The prefill indexer score buffer holds about 8,388,608 floats. At a 1M context the old row count
was eight rows (`score_rows(1048576) = 8`) because every score row carried a `max_ctx` stride. Each
prefill block therefore ran 1,024 indexer and attention batches of only eight rows, leaving
most SMs idle. Score rows now use the current causal width as their row stride, bounded by the
shared score buffer, the prefill row arena's dot storage, and a 256-row cap. `idx_dev` is sized for
256 selection rows. Staged prefix attention runs at the full batch, and streamed KV attention
gathers in eight-row sub-batches under the existing scratch bound. On the 14,851-token prompt at
the 1,048,576-cell configuration, the GPU profiler's indexer phase fell from 574 ms to about 150 ms
and sparse attention from 1,729 ms to about 355 ms; prefill fell from 5,948 ms to about 4,058 ms
with identical tokens. The background refill worker then cut the end-of-prompt cache work from
245 ms to about 37 ms at the 14,851-token prompt; with 16,384-row blocks the median prefill is
3,864 ms (prompt 3,952 ms).

The prefill row arena reserves the first 128 MiB of its `b_` scratch for indexer head dots and
aliases `tc_x16` and `tc_xlo16` into the remaining tail. `tc_xlo16` holds at most 4,096 values per
row, and the dense activation `tc_x16` may overwrite its unused tail between projection phases.
The GDP convolution still uses `b_` in sequence on the same stream. This cuts borrowed prefill
scratch from 3,449.8 MiB to 3,065.8 MiB at 8,192 rows and from 5,847.7 MiB to 5,079.7 MiB at 16,384
rows, with identical tokens.

Semantics are unchanged from whole-cache VRAM: BF16 output tokens match `--kv-resident 8192`
(all prompt positions in the VRAM prefix) byte for byte, including MTP drafting and the
non-ringed `--mtp-window 0` path. `--kv-resident 0` keeps all target and MTP KV in VRAM; at 1M
BF16 that leaves too little VRAM for a useful expert cache on a 24 GiB card.
With streamed target KV and a tail of at least 4,096 cells, each sparse layer also keeps a
4,096-cell recent-window ring in VRAM with one int32 position tag per slot. Tail cells are written
to both the pinned host tail and the tagged ring; gather uses the VRAM prefix, then the ring when
the slot tag matches the selected cell, then the pinned host tail. Tags are cleared on reset and
restore, and writes larger than the ring keep only the newest 4,096 cells. The FP8 ring adds
16.5 MiB of rows and 128 KiB of tags across the eight sparse layers.

`--resident-experts` uses the shared `FileExpertSource` resident mechanism that QFN uses:
after the per-layer VRAM slot geometry is known, the engine copies the complement of those
slots into RAM, page-locks it when the driver allows, leaves the RAM reserve and file-cache
floor free, and keeps the hottest experts that fit when RAM is short. The complement is ranked
by `--expert-profile` when given, otherwise by router bias. On this host the complement is
9,961 of 14,336 target experts, 31.01 GiB plus 204 MiB of exchange places at `--spec 0`; 7.96 GiB of host RAM holds the streamed BF16 target KV
tail. The copy is byte-identical raw expert data and changes no arithmetic.
`--resident-budget-gib N` caps the resident copy; `--resident-cpu-experts --mmap-experts`
keeps it pageable; `--mmap-experts` alone leaves the mapped-file behavior. When a segmented VRAM shrink
removes expert slots, Mistral5 copies every GPU-only expert into the shared `FileExpertSource` RAM homes
before shrinking and releases those homes as slots return; a shrink that cannot fit the homes is refused
instead of falling back to the file mapping.

When RAM is short, the resident mode keeps the hottest experts that fit and leaves the rest in
the file.

### KV format comparison

The deployed configuration uses `--kv fp8`: 528-byte K/V and 132-byte indexer rows. The
lossless `--kv bf16` option stores 1,024-byte K/V rows and 256-byte indexer rows at full
precision; `--kv fp16` is an alias for the same BF16 rows and matches its output. FP8 KV has the measured
distribution shift recorded against the frozen BF16 self-reference
([validation](../branches/halo-mistral/evals/2026-12-17/validation.md)). Mistral5 refuses
`--kv int8`.

Decode throughput depends on depth: short prompts keep most drafts accepted, while a longer
prefix makes the indexer score more keys and lowers draft acceptance.

### QFN shared options and code paths

Mistral5 now uses the shared `FileExpertSource`, `ExpertCache`, `read_expert_profile`,
`auto_pool_workers`, and resident-complement code paths used by QFN. The common option parser owns
the shared flags (`kv`, `kv-resident`, `spec`, `draft-vocab`, `draft-log`, resident/mmap flags, `no-pool`,
`no-capture`, `vision-weights`, `prefill`, `prefill-cpu-share`, `suffix-draft`, `vram-elastic`, and
`vram-segment-mib`); the Mistral5 adapter enforces its model-specific bounds and takes `adapt-every`,
`adapt-swaps`, `adapt-decay` and `PROBE adapt`. The option audit is:
See the [QFN vs NemoChonk 5 Nano feature matrix](mistral5-qfn-matrix.md) for the capability comparison and remaining gaps.

| Family | Options shared or adapted | Mistral5 behavior |
|---|---|---|
| Expert storage and residency | `resident-experts`, `resident-budget-gib`, `resident-cpu-experts`, `mmap-experts`, `expert-profile`, `expert-cache` | Shared `FileExpertSource` and `ExpertCache`; per-layer cache geometry is opened with `ExpertCache::open_layered`. `--expert-profile` fills the layered VRAM slots at prepare, verifies one slot, seeds the heat order, and ranks the resident RAM complement; budget, soft fallback and VRAM-shrink RAM homes match QFN. |
| Adaptive expert tier | `adapt-every`, `adapt-swaps`, `adapt-decay`, `PROBE adapt` | Shared tier behavior: decayed usage ranks all target layers together, hottest missing experts swap with coldest resident slots up to `adapt-swaps` per round (Mistral5 default 16), copies run asynchronously, and the hit-share balance target stops promotions when the GPU share is high enough. `PROBE adapt` resets placement and applies live settings. |
| CPU pool and prompt work | `pool-workers`, `pool-affinity`, `no-pool`, `prefill-cpu-share` | Applied to Mistral's MXFP4 CPU pool. Explicit worker count wins; otherwise the shared `auto_pool_workers` sizing is used. `--no-pool` disables host experts. When `--prefill-cpu-share` is omitted, prompt blocks of at most 128 rows compute all streamed misses on the CPU, blocks from 129 to 255 rows use 0.6, and longer blocks use 0.70; an explicit value applies to all prompt sizes. |
| Prefill | `prefill` (`auto`, `auto:8192`, `auto:16384`, or 8–16,384 rows) | `--prefill` caps the model's automatic block, sized against VRAM borrowable from the expert cache after the indexer tail and cache floor. In batch mode the session scheduler feeds 2,048-token text chunks while active slots decode and 4,096-token chunks while reading alone. Default prefill uses Q8_0 MMQ dense projections, fused grouped MXFP4 tensor-core experts with one BF16 activation term, and the tensor-core WY GDP scan for blocks of 64+ rows; `HALO_MISTRAL_MOE_TERMS=2` keeps two grouped expert terms and `--prefill-tc` selects one-term projection fallback. BF16 chunk-stream prefill is the default; `HALO_MISTRAL_LAYER_MAJOR=1` opts into layer-major spans up to 65,536 tokens. |
| Memory and graphs | `vram-reserve-mib`, `vram-elastic`, `vram-segment-mib`, `ram-reserve-mib`, `no-capture` | Reserve applies to the VRAM plan and expert cache. Shared validation enforces the platform VRAM floor on startup and serve `VRAM`. The expert cache is segmented for borrowed prefill/stage scratch, elastic indexer growth and serve `VRAM`/`SLEEP`/`WAKE`, keeps at least 128 slots, and restores evicted placements on grow. `--vram-elastic` selects the explicit segment size for cache resizing. RAM reserve applies to the resident copy; `--no-capture` disables GDP, full decode-window and MTP chain graphs. |
| Drafting | `spec` (0–8), `mtp-max-t`, `mtp-window`, `draft-log`, `draft-vocab`, `suffix-draft` | Mistral MTP windows, separate drafter caps, a windowed ring cache, draft logging, draft-head subset selection, and shared prompt lookup in native generation and serving. `--draft-window` caps native and solo serving windows up to 8 rows and disables prompt lookup. `--serve --spec 0|1` uses one-token windows without lookup, as QFN does. |
| KV and vision | `kv` (`bf16`, `fp16`, `fp8`), `kv-resident`, `vision-weights` | Mistral-specific sparse KV: `bf16` and `fp16` alias, `fp8` reference rows; `kv-resident N` uses the shared streaming contract, keeping the first N target cells of each sparse layer in VRAM and the rest in pinned mapped RAM. The indexer cache is VMM-elastic from a 32,768-cell floor (4,096 per slot with `parallel`). `vision-weights` accepts `resident` (page-locked host image) and `on-demand` (re-read per image). |
| Shared serving controls | `short-read`, `prompt-cache-every`, `mtp-max-t`, `mtp-window`, `expert-profile-save`, `expert-profile-save-every`, `control-vector*`, `cvec-*` | Shared with QFN: short prompt parts can read through decode windows, periodic prompt checkpoints save on part stride, MTP windows cap separately from suffix lookup with a windowed ring cache, the current placement and heat can be saved as a profile, and loaded control vectors steer residual streams with a per-request switch. |
| Model-specific QFN controls not applicable | `ple-*`, `dump-residual`, `dump-mixed`, `dump-routing`, `dump-final-r`, `prefill-until`, `stage-timing`, `graph-only`, `gpu-only-full`, `stats`, `profile`, `wait-stats`, `decode-timing`, `force-zero-doorbell`, `exp`, `gpu-stages`, `spec-oracle`, `spec-corrupt`, `bf16-tc`, `route-tail-skip`, `route-prior`, `relaxed-drafting`, `shared-expert-arena` | QFN architecture, lossy-routing, PLE, or graph-measurement features with no Mistral5 counterpart. |

## Current fast prefill

Projection prefill uses Q8_0 MMQ for blocks of at least 1,024 rows, input widths that are multiples of
128 (up to 4,096 for float inputs and 12,288 for the BF16 clamped-ReLU^2 w2 input), and output widths
of at least 128. Exact-width activation quantization handles widths such as `moe_up`'s 768 without
padding. Weights are decoded from non-lossless BF16X rows directly into a 40.1 MiB shared Q8_0
scratch buffer; lossless and MXFP8 weights first decode to BF16 as before. The weight quantizer uses
float division with a rare double fallback and matches the reference Q8_0 bytes. BF16 w2 activations
have a direct MMQ Q8_1 quantizer. Float activations are quantized once into MMQ's Q8_1 layout and
cached while consecutive projections share the same input pointer, width and row count. On a random
3,072 x 3,072 x 2,048 projection the Q8_0 output measured `0.00757` relative L2 against the
split-BF16 reference. Eligible calls fall back to split-BF16 otherwise, or when
`HALO_MISTRAL_PREFILL_Q8=0`. Other prompt projections keep split-BF16: two BF16 activation terms
accumulate in FP32 and projection weights stay exactly as stored. Grouped prompt experts use one
BF16 activation term by default and `HALO_MISTRAL_MOE_TERMS=2` selects two. The opt-in
`--prefill-tc` path uses one BF16 activation term for the remaining projection fallback and is
lossy. `--prefill-fast` stays retired.
On a 49,380-token profile prompt, the first Q8_0 dense route lowered the `e_proj` GPU event sum from
5,237 to 3,511 ms (-33%). In a final A-B-B-A comparison of the earlier build against the current
Q8_0 w2, `moe_up`, fused BF16X-to-Q8_0 and two-term grouped-expert build, `e_proj` measured
3,866 and 3,834 ms against 3,126 and 3,119 ms (-18.9% median). Prompt `DONE` times measured 9,084
and 8,938 ms against 9,013 and 8,499 ms (-2.8% median); all four arms produced identical 128-token
greedy outputs. The profile wall medians were 9,584 against 8,801 ms. The auto block planner still
selects 8,192-row prompt blocks.
Prompt blocks of at least 64 rows use the BF16 tensor-core WY GDP scan. The top of this document
records its relative L2 against the FP32 scan. Blocks below 64 rows keep the FP32 scan. Grouped
routed-expert prefill no longer writes
BF16 weight matrices into global scratch or calls cuBLAS once per expert. `mxfp4_prefill.cu` decodes
the MXFP4 weight blocks into shared memory, reuses each weight fragment across up to 96 routed rows on
the BF16 tensor cores, skips MMA work for 16-row tiles beyond the task's active row count, and fuses
the squared-ReLU activation into the w1 epilogue. One prefill work item covers 256 output rows with
256 threads, so the activation tile is staged once per 256 output rows instead of 128. A paired
49,364-token profile run measured `f_moe` 3,154 ms in the second baseline arm against 2,874 and
2,719 ms in the two new-build arms (-8.9% and -13.8%; the first baseline arm hit a 5,174 ms transient),
with all 128 greedy output token IDs identical. The production
route carries one BF16 term of the FP32 activation through the weight fragment by default;
`HALO_MISTRAL_MOE_TERMS=2` carries two, and the precise reference path also supports three. On the
grouped parity fixture the one-term output measured `0.00356` relative L2 against the precise path
and the two-term output measured `6.74e-5`. A one-block 7,726-token paired prompt measured 2,484 ms
before and 2,223 ms after switching the default to one term (-10.5%); its `f_moe` GPU event sum
fell from 2,771 to 1,515 ms, and one of the 128 output tokens differed. In the longer 49,370-token
pair the `f_moe` GPU event sum fell from 3,252 to 3,109 ms (-4.4%) and prompt time from 8,510 to
8,465 ms. The grouped w1 activation split and squared-ReLU epilogue use the native round-to-nearest-even BF16
conversion. In paired A-B-B-A profiles of the 49,305-token prompt, the `f_moe` GPU event sum fell from
4,989 to 4,281 ms in one pair and from 3,580 to 3,444 ms in the other, with the same finish reason and
draft counters. The existing one-warp FP32 GDP scan remains for blocks below 64 rows. A two-warp
split scan raised paired prefill `c_gdp` from 1,151/1,159 ms to 2,084/2,095 ms. All scalar BF16
rounding in the hot projection, expert, FP8-cache and activation kernels now uses the native
round-to-nearest-even conversion helper. An earlier probe covered only some of those kernels and
left paired `e_proj` and prompt wall within noise. The wider change is retained against conversion
parity tests, not a wall-time claim.
GPU SiLU, gated RMSNorm, sparse-softmax and squared-ReLU epilogues now use the hardware `__expf` and
`__tanhf` approximations with the same BF16 rounding points. On a uniform `[-64, 64]` sample,
`__tanhf` differed from `tanhf` by at most `0.000127` absolute and changed the BF16 rounding of
1,681 of 4,194,304 values. In a 7,726-token A-B-B-A prompt pair, median prompt time fell from
2,215.8 to 2,153.3 ms (-2.8%) and profile wall from 2,938.5 to 2,906.7 ms (-1.1%). The accurate
math functions remain in CPU paths and strict parity references; the GDP window reference mirrors
the optimized `__expf` recurrence. Deterministic output tokens can differ slightly.
The MoE input is also split into one BF16 activation plane once per layer in prefill scratch by
default (two with `HALO_MISTRAL_MOE_TERMS=2`), keeping the two-plane scratch allowance for that fallback,
instead of once per 128-row expert output tile. In paired A-B-B-A profiles of the same prompt, all
128 greedy output token IDs matched the control; profile wall fell from 11,136/11,377 ms to
10,967/11,117 ms and the `f_moe` GPU event sum fell from 3,460/3,703 ms to 3,378/3,561 ms.
Prompt chunk planning now orders cached GPU experts first, staged GPU misses next, and CPU-skipped
experts last, so resident tasks fill chunks instead of flushing at every skipped expert. In paired
A-B-B-A 49,305-token runs, all 128 output token IDs matched; prompt time fell from 11,836/11,558 ms
to 11,329/10,858 ms, profile wall from 11,679/11,856 ms to 11,172/10,826 ms, and the `f_moe` GPU
event sum from 4,079/4,256 ms to 2,859/2,536 ms. Raising `kGroupEntries` to 4,096 kept wall flat
and slightly increased prompt median time, so the 2,048-row chunks stay.
With resident GPU MoE work faster, the default long-block CPU share moved from 0.6 to 0.45. In
paired A-B-B-A 49,305-token runs, all 128 output token IDs matched and prompt time fell from
10,747.8/11,370.5 ms to 10,219.7/10,410.3 ms (median -6.7%); profile wall fell from
10,660.1/11,105.5 ms to 10,114.1/10,159.4 ms. The 149-152-row tail block is faster with 0.6
(about 289 ms against 358 ms), so omitted-flag blocks from 129 to 255 rows keep 0.6. An explicit
`--prefill-cpu-share` still applies to all prompt sizes.
After the one-term grouped expert and fast GPU math changes, a fresh 49,364-token probe measured
prompt time of 8,590 ms at share 0.45, 8,267 ms at 0.55, 8,192/8,266 ms at 0.70, 8,373 ms at
0.85, and 8,740 ms at 1.0; lower shares measured 9,407 ms at 0.30, 10,344 ms at 0.15, and
11,228 ms at 0.0. The default long-block share moved to 0.70. Raising the CPU work budget to
5,000 ms regressed prompt time to 11,187 ms, so the automatic budget remains unchanged.
The device-planned decode w1 path also prepares the small per-window split once per layer before its
eight-token tiles. In the earlier paired A-B-B-A prompt runs with 128 decoded tokens, all output token
IDs matched and `DONE` decode time fell from 2,066/2,087 ms to 2,051/2,049 ms.
The transposed eight-token decode kernel keeps the same weight fragments and FP32 accumulation while
using the token dimension for N=8. On a warmed RTX 4090 microbenchmark with 28 one-row expert tasks,
three-term w1 fell from 0.0526 to 0.0382 ms and w2 fell from 0.0670 to 0.0628 ms. In a later paired
A-B-B-A 49,305-token prompt run, all 128 greedy token IDs matched the control with the same draft
acceptance; `DONE` decode time measured 2,139.8/2,100.7 ms against 2,124.4/2,262.2 ms for control,
where the second control accepted 70/133 drafts instead of 72/137, so the isolated kernel saving is
the primary evidence.
The decode tile now stages 128 K values for w1 and 256 for w2, with four or eight scale bytes per
row and two or four 64-value halves between barriers. Bitwise parity holds. On the warmed 28-task
microbenchmark, one-row tasks fell from 0.1026 to 0.0890 ms, two-row tasks from 0.0796 to 0.0632 ms,
four-row tasks from 0.0704 to 0.0529 ms and eight-row tasks from 0.0700 to 0.0526 ms. In a later
paired A-B-B-A 49,305-token run, all four arms produced the same 128 token IDs; `DONE` decode time
fell from 2,105.3/2,084.4 ms to 2,078.7/2,074.3 ms with unchanged prompt time.
The decode work item now spans 64 output rows on four warps, one 16-row tile per warp, and all four
warps split each staged weight row's bytes and scales. Warmed 28-task times fall again from the
128-row item: one row 0.0900 to 0.0733 ms, two rows 0.0630 to 0.0484 ms, four rows 0.0528 to
0.0355 ms, and eight rows 0.0526 to 0.0340 ms. In a paired A-B-B-A run of the combined build against
the earlier build, the clean pair matched all 128 output token IDs and lowered prompt time from
11,302.8 to 10,918.5 ms and `DONE` decode time from 2,105.7 to 2,052.1 ms.
Prefill and decode tiles stage only the task's active rows; padded rows in the 96-row and 16-row
prefill tiles and the eight-token decode tile are not loaded or stored because each MMA output row
and column is independent.
The production prefill no longer calls `mxfp4_prefill_precise/fast`; those per-expert reference paths remain
only in the parity fixture against the grouped kernel. On the fixture, grouped one-term and three-term
outputs match their per-expert references below 1% relative L2, the two-term output is `6.74e-5`
relative L2 from the precise path, and the one-term output stays below 2% relative L2 against grouped
exact.

The automatic block planner uses the row-scratch fit only, not `max_ctx_` staging size, and candidates
run through 16,384 rows. Prompt block cost favors fewer blocks while charging row scratch against expert
cache capacity; on the 14,852-token prompt it selected 8,192 rows and on 64,000 tokens 16,384 rows when the
session passes one span. Forcing `HALO_MISTRAL_PREFILL_ROWS=16384` on the 49,379-token serving
prompt raised prompt time to 15.13 s from 11.55 s because it evicted 1,222 cache experts
(3,895 MiB held) against 620 experts (1,976 MiB) at the automatic 8,192-row block; automatic
block selection stays unchanged. `map_prompt_scratch` retries by halving rows if a lease fails,
so automatic plans
fall back safely without failing the prompt.

FP8 indexer scoring uses `indexer_tc.cu` for captured decode windows and multi-row prompt calls: a
block owns 32 cached keys and 32 queries, each warp runs `m16n8k16` f16 products (E4M3 is exact in
f16) with FP32 accumulation, then combines four heads with `relu(dot * key_scale) * weight` in head
order. Persistent blocks limit the prompt launch to 512 blocks (`min(n_tiles, max(1, 512 / y))`) so
each CTA reuses its staged query rows across key tiles; the decode launcher uses a fixed 384-block
query grid. On a 128-row, 49,152-key microbench the prompt kernel measured 0.213 ms before the grid
cap and 0.149 ms after (-30%); the 4-row dynamic decode kernel measured 0.049 ms before and 0.042 ms
after (-14%). Sparse attention uses the single-pass F16 tensor-core online kernel for long prompt
blocks and the batched kernel for short blocks. Online prompt calls with at least 512 keys split the
key range to target 256 blocks (up to 16 splits), using the score buffer for partial outputs and
per-split softmax state, then combine the splits before the next batch. On the 128-row, 2,048-key
microbench the online kernel measured 0.756 ms unsplit and 0.629 ms with two splits (-17%); an
8-row batch measured 0.760 ms unsplit and 0.107 ms with eight splits. Split and unsplit attention
outputs agreed within `1e-5` on the parity fixture (`2e-4` relative tolerance). A 49,364-token
A-B-B-A pair measured `b_attn` 1,029.2 and 1,028.1 ms against 915.8 and 920.1 ms (-10.7% median),
`a_indexer` 391.3 and 394.9 ms against 356.7 and 353.2 ms (-9.7% median), and profile wall 8,448 and
8,478 ms against 8,323 and 8,404 ms (-1.2% median). The normal prompt read was 8,087 ms against
baseline 8,178 and 8,211 ms, but one new-build run had an unprofiled 6.9 s stall outside the model
profile and read in 15,284 ms. The tiny attention rounding change moved the greedy continuation after
token 25 and accepted 74 rather than 75 drafts. The MTP history batch path uses batched FP8 K stores
for FP8 caches. A persisting-L2 access policy window now marks the staged FP8 KV buffer on each
session stream. The earlier probe lowered paired `b_attn` by less than 1%; the window is retained as
a low-risk cache hint. On the RTX 4090 with `--prefill-tc`, `--spec 4`,
`--kv fp8`, `--kv-resident 5120` and `--max-context 500000`, a 14,852-token prompt measured 3,341 ms
(4,446 tok/s) and a 64,000-token prompt measured 11,066 ms (5,783 tok/s). The earlier split-BF16
projection path with the FP32 GDP scan measured 3,994 ms on the same 14,852-token prompt. These are
single-slot native prompt times; MTP accepted 0 drafts
on the one-token decode in that fixture.

Layer-major prefill is implemented behind `HALO_MISTRAL_LAYER_MAJOR=1`. It keeps a residual stream for
the span, processes one layer across all span blocks, and reuses a VRAM expert buffer with one upload per
expert per span. On the 40,000-token and 64,000-token fixtures it measured 7.17 s and 11.17 s, against
7.08 s and 11.07 s for the default chunk-stream path with four-slot serving and checkpoints every 16,384
tokens. On the current 49,379-token serving prompt without profiling, layer-major measured 11.75 s
and 16.41 s in two runs against 11.58-12.02 s for the default chunk-stream path; its larger cache
eviction and RAM headroom requirement keep it opt-in. Profiling layer-major adds a stream sync per
layer-block and is not a valid timing comparison. The chunk-stream path follows QFN's
`prefill/expert_stream.cpp` pattern: fused expert tiles, a separate upload stream, and per-layer
expert streaming with copy overlap. Layer-major therefore stays opt-in rather than replacing the
default path.

The quality gate for lossy `--prefill-tc` compared all 262,144 logits of a 512-token prompt against
the then-current split-BF16 prefill with the FP32 scan on the same pack. The first scored row had KL(exact||fast) 0.00315 nats, maximum
absolute logit difference 0.83, and a different top-1 token (1189 exact, 1184 fast); the first eight rows
diverged after that first token and are not independent samples. `--prefill-tc` therefore stays
opt-in for the remaining projection fallback. The current default uses Q8_0 projections and one-term
grouped experts; the grouped output measured `0.00356` relative L2 against the precise path, and
`HALO_MISTRAL_MOE_TERMS=2` restores the two-term path at `6.74e-5` relative L2. The Q8_0 w2 and fused
weight A-B-B-A comparison matched all 128 greedy tokens of the previous default with two-term grouped
experts in all four arms. A full 100-chunk paired KLD/PPL gate has not run for the Q8_0 and grouped
one-term defaults; run it against a compatible frozen base before treating the quality trade as
settled.

## CPU expert assist

On x86-64 CPUs with AVX-512F/BW/VL/DQ, Mistral5 sizes its CPU pool with the shared `auto_pool_workers`
layout. In native IQ packs, resident-RAM target experts that are not in the GPU cache can run on the same pool
during decode and verify windows (`T <= 8`): the blob is read directly as single W1 + clamped ReLU² + W2 with
256-row W1 scheduling and IQ row kernels using Q8_K activations. This differs from the GPU native path's Q8_1
activation rounding by roughly `1e-3` relative; `HALO_MISTRAL_CPU=0` disables both native and MXFP4 host experts.
The embedded MXFP4 MTP layer also uses the pool for its decode misses. Grouped-MoE MXFP4 experts
excluded from VRAM residency (the ones that would stream through scratch) are computed from the mapped MXFP4
blobs on the host while the GPU computes resident experts. The host copies `moe_latent_in_` once per
layer. It computes w1 with FP32 accumulation and w2 with the reference BF16 activation rounding. It
copies the partials back before the unchanged selection-order combine. CPU expert relative L2
against the GPU exact path is about `9e-8` for n=1..6 and `0.0036` to `0.0038` for n=11..64 with
the one-term BF16 w1 path. CPU and GPU summation order differ, so deterministic logits can change.
Workers claim pending w1 ranges before ready w2 ranges. Each
expert's w2 becomes ready when its w1 ranges finish. The waiting caller executes tasks too.
Host workers split each prompt expert into 256-row w1 ranges always; w2 ranges are 256 rows when at
least eight CPU experts are queued and 64 rows otherwise, with larger experts queued first. In a
32-expert host benchmark with 160 rows per expert, w1 step 256 measured 16.6 ms against 16.9 ms at
512. Decoding each w2 task's E8M0 group scales once into worker scratch before the token loop
measured 9.42 ms for 256-row w2 ranges against 9.81 ms at 128 and 13.28 ms at 64; a 128-expert
benchmark measured 38.17 ms at 256 against 40.19 ms at 128. The scale table applies to tasks with
at least eight token rows; smaller decode tasks keep per-token scale decoding. A paired 49,364-token
prompt measured 8,781 ms against 8,316 ms (-5.3%) and profile wall 8,853 ms against 8,463 ms
(-4.4%), with identical output tokens. The CPU kernels
process eight weight rows against three token rows at a time to amortise weight and activation
loads; two-row through four-row groups use fused decode/accumulate paths that keep the token
vectors in registers and avoid the decoded-row scratch. On AVX-512BF16 hosts, single-row w2 uses
the exact BF16 w1 output directly instead of splitting it into three terms, and two-row through
four-row w2 converts the activation rows once and reuses each decoded weight row across them.
The FP32 fused and three-term paths remain as fallbacks. In alternating local microbenchmarks with 256-row w1 and
64-row w2 tasks on the Ryzen 9 7950X3D host, CPU workers measured 32.1-32.5 us/expert for one
row against 34.5-38.3 before the change, and 57.4-63.2 us/expert for four rows against
61.7-65.8 before it. Host load and CPU frequency caused significant noise in these measurements.
On AVX-512BF16 hosts, prompt CPU groups of at least 8 rows use one-term BF16 w1: weights decode
exactly to BF16 and each activation row rounds once to BF16 before `vdpbf16ps` accumulation. Local
CPU-pool runs over eight experts with 512-row w1 and 128-row w2 tasks measured 116 versus 119 us per
expert at 8 rows, 198 versus 219 at 16 rows, and 358 versus 413 at 32 rows. Smaller groups keep the
existing FP32 and split-activation paths. `HALO_MISTRAL_CPU_BF16_W1=0` disables the one-term path.
The activation path now evaluates 4 or 8 outputs per AVX-512 call. Its vector `tanh` uses a degree-19
odd polynomial below 0.5 and an `exp`-based branch above 0.5. Over a sampled `[-12, 12]` range its
maximum absolute error was `1.33e-7`. No BF16 rounding differences appeared on 24,016 sampled points.
The standalone CPU-pool saving measured earlier was 10-15%, while paired 49,305-token profile wall
was unchanged. The vector path is retained for hot mixed groups; scalar `activate` remains for
single-output tails. The CPU expert parity values below `1e-5` relative L2 still pass.
An AVX-512BF16 two-term w1 candidate predecoded scaled weights to BF16 and split each activation
into high and middle BF16 terms. Standalone A-B runs for n=8, 32 and 512 were 21-23%, 14-27% and
3-9% slower than the FP32 w1 path. Outputs at n=5, 6 and 11 differed from the FP32 path by 4.0e-5,
1.4e-4 and 1.2e-4 relative L2. The candidate was rejected.
On the 49,310-token profile prompt, disabling host experts raised scratch uploads from 33,020 to
58,181 blobs. Prompt time rose from 10.1-10.8 s to 12.5-12.7 s. Host-work budgets from 600 to
1500 ms stayed near default prompt time. Budgets of 2200 ms and 3200 ms regressed to 12.0-13.0 s.
The automatic budget remains.
The GPU slots and pinned RAM complement must cover every planned layer. Resident expert blobs then
use a lossless column-major W_down layout. Startup permutes both copies once. CPU sparse
W2 skips zero squared-ReLU columns: at 86% sparsity it was 53-74% faster for one to four rows and
14-63% faster for eight to 160 rows. GPU verify W2 skips the same columns: 36% faster for one-row
tasks, equal at two rows, and 54% slower at four rows. GPU prompt W2 transposes column tiles during
its shared-memory stage and measured 5.4% slower on that kernel. Paired on/off 49,310-token profiles
measured 10,337 ms against 10,250 ms prompt median and 10,353 ms against 10,203 ms profile wall.
Both enabled runs matched the first disabled run's 128 output token IDs. Draft acceptance was lower
in both enabled arms. The kernel-level CPU and one-row decode gains are retained.
Short prompt blocks of
at most 128 rows use all streamed misses on the CPU when `--prefill-cpu-share` is omitted; blocks
from 129 to 255 rows use 0.6 and longer blocks use 0.70. The per-layer activation D2H copy starts before the CPU task
arrays are filled and is waited immediately before the pool starts.

- `HALO_MISTRAL_CPU=0` disables host experts.
- `HALO_MISTRAL_SPARSE_DOWN=0` keeps row-major W_down expert blobs.
- `HALO_MISTRAL_PREFILL_Q8=0` disables the Q8_0 dense prompt route.
- `HALO_MISTRAL_MOE_TERMS=2` selects the two-term grouped prompt and device-plan expert split.
- `HALO_MISTRAL_CPU_BF16_W1=0` disables the one-term BF16 CPU w1 route for groups of 8+ rows.
- `HALO_MISTRAL_CPU_MS=X` overrides the per-layer host-work budget. The default follows prompt rows:
  about 600 ms at 383 rows, 945 ms at 4,095 rows, and capped at 1,950 ms for long prompts.

## Batch slots

The server gives each slot `max-context / N` cells unless `slot-full-context` is set. Each session
owns its KV, elastic indexer, state and decode row arena. Sessions share one VRAM expert cache,
prefill and KV-stage borrowing, and the model-wide scratch buffers protected by the run lock:
scores, selection ids, expert scratch blobs, group hidden, cuBLAS workspace, KV gather scratch,
tensor weight scratch and CPU staging. Startup plans those shared bytes once. With
`--kv-resident`, each slot keeps its first N target cells in VRAM, pins the rest in host RAM and
maps its indexer cache from a 4,096-cell floor. Prompt row scratch and prefix staging borrow VRAM
from the shared cache for the active request and refill through the background worker while
decoding starts.

Concurrent slot windows decode together through `ModelSession::decode_batch`. The server packs
active slot windows into groups of at most 8 rows; the lowest active slot runs the combined row
forward in its decode row arena, then copies each session's hidden rows and logits back and samples
each session on the combined stream. Shared projections, routed and shared experts, FFN and output
head read weights once across all rows of the group. Batched GDP convolution, recurrence and gated
RMSNorm take one descriptor per session and keep state and verification slots isolated per session;
sparse KV/indexer writes and attention, indexer selection, logits, sampling and MTP drafting stay
isolated per session. MTP drafting runs only when one slot is active; with two or more active slots the batch path
leaves MTP idle and keeps drafter history current so drafting resumes alone. The grouped MXFP4
kernel shares one expert blob across up to 4 rows when a chunk repeats the expert (window count
at least 32 entries). During decode, the routed-expert branch runs on a high-priority non-blocking
stream after the router event, overlapping its GPU work with attention and shared-expert
projections on the main stream before the combine join. Small-row projection windows reuse one
activation load across two or four output rows per warp, dispatch exact token widths, and share a
double-buffered activation slice for long-input T=6..8 windows.

On the deployed model with `--parallel 4`, 256k cells per slot, `--prefill auto:16384`, and
`--kv-resident 5120`, startup chooses 2,048-row automatic blocks, reports 851.5 MiB of borrowable
prefill scratch per slot, 3,761 shared expert-cache slots (11.71 GiB), 1.96 GiB of pinned target KV
tail per slot, and 823 MiB of free VRAM. With `--kv bf16 --no-pool --prompt-cache 0 --spec 4`,
four concurrent short-prompt deterministic requests matched the single-slot baseline exactly over
140 generated tokens (zero log-probability difference, including draft verify and state restore
windows); the same check passed with `--kv fp8`. The MTP history parity test also passes.

With CPU expert assist enabled and the service CPU affinity (2-7, 10-15), fresh-process paired runs
of four concurrent 160-token requests completed in 4.01 and 5.37 s wall (159.6 and 119.3 aggregate
decode tokens per second, 29.8-40.7 t/s per slot) against 4.99 and 6.48 s for the `cd1d57d` control
(128.1 and 98.8 aggregate). Each slot keeps the same model output and expert-cache sharing rules.
With the async decode stream, paired two-row output, shared w1 table and fused CPU paths, fresh
paired runs on the same host measured 73.0/77.8 t/s single-slot against 69.0/73.8 before the
change, and 147.5/168.9 aggregate t/s for four concurrent 160-token requests against 143.1/162.9.
Clock variance across runs remains large. The single-slot deterministic prompt matched the
previous binary, and the kernel parity tests passed.

## Device-planned MoE tail and decode graphs

Each target MoE layer uses a device-planned tail during decode and verification windows. The plan kernel reads the
device residency table and the logical-to-physical slot pointer table, classifies the window's entries, groups
resident entries by expert for the MXFP4 grouped kernels, and publishes CPU entries, token rows and input rows to a
mapped per-layer mailbox. Resident entries run on the GPU. The service thread runs the CPU entries through the
shared topology worker pool and expert source, writes their partials into mapped memory, and raises the layer ack;
a device wait kernel holds combine until the ack lands. Heat, usage, hit/lookup and adaptive counters are updated
from the same plan. Nonresident experts use the same expert source as the existing CPU assist path; with
`--resident-experts` they stay in the RAM source and add no file reads.

Prefill, batched multi-session windows and hosts without a usable CPU pool keep the existing host-planned path with
the shared PCIe stage rates and `fetch_blobs`. Solo MTP drafter steps use the same device tail for their expert
layer. `--no-capture` disables the GDP, decode-window and MTP chain graphs.

Target decode and verify windows capture the full forward sequence in a CUDA graph when the FP8 streamed sparse path
is active and the context has reached `kSparseTopK` (2048); at that point causal widths are fixed and the moving
position is read from a device scalar by the FP8 KV/indexer kernels. The graph key covers the row width, logits/hidden
outputs and state-save mode. Replays refresh the residency and slot-pointer tables, recapture after an indexer or
expert-cache pointer mismatch, and fall back to the direct sequence on a capture failure. Solo MTP chains capture
per requested draft count when the FP8 ring drafter has reached its full window; replays stage the anchor embedding
and device position before one graph launch.

On the live 21-token prompt, the warm 55-token continuation measured 93.8 tok/s with 31/45 drafts accepted,
against 76.8 tok/s with 30/44 accepted for the prior binary on the same service and configuration. A fresh
16,702-token prompt measured 3,467 tok/s prefill and 54.0 tok/s decode before cache adaptation; its repeated
suffix measured 88.8 tok/s with 13/14 drafts accepted. These are single warm-run observations, not paired medians.

The GPU test `mistral5_device_moe_gpu_test` covers plan grouping, mapped mailbox service, wait/combine, the per-row
reference, and bitwise parity of the dynamic-position FP8 KV, indexer, score and top-k kernels. Measure live service
throughput in an idle GPU window before changing defaults.

## Packed BF16X and prompt FP8 attention pair

Fresh RTX 4090 processes at 450 W with the production argument vector, `HALO_MISTRAL_PROFILE=1`, and the
same 180,116-byte repository-docs prompt (49,379 tokens) were paired against control `1bb730a4`. Each launch
sent two 128-token greedy requests. The first read the prompt; the second reused 49,378 tokens. Profiles
disable decode graphs and synchronize every block, so they are attribution runs, not live latency.

| Measurement, two launches each | Control `1bb730a4` | Packed BF16X + TC prompt attention |
|---|---:|---:|
| Prefill `b_attn` GPU event sum, per 49,379-token prompt | 1,528 / 1,541 ms | 1,090 / 1,083 ms |
| Prefill `c_gdp` GPU event sum | 1,130 / 1,126 ms | 1,123 / 1,120 ms |
| Prefill `e_proj` GPU event sum | 4,099 / 4,080 ms | 4,129 / 4,118 ms |
| Prompt read wall time (`DONE` field 3) | 13,451 / 11,951 ms | 11,573 / 11,641 ms |
| Cold first-request decode time (`DONE` field 4) | 2,345 / 2,211 ms | 2,028 / 1,994 ms |
| Warm reused-prefix decode time (`DONE` field 4) | 1,616 / 1,741 ms | 1,546 / 1,458 ms |

The first control process ran under higher host load (13.45 s prompt read); use the paired phase event sums
for attribution. Prompt sparse attention fell about 29%, saving about 448 ms of GPU work per request. Decode
warm time fell about 10.5% on mean (1,678 to 1,502 ms); across both decode profiles, `e_proj` event sums fell
about 19% and `g_head` about 32%. The 29% sparse-attention cut uses the single-pass F16 tensor-core kernel;
the packed BF16X row layout cuts BF16X decode projection and head work, while its prefill dequant path costs
about 0.8% of `e_proj`. A shared-memory chunked GDP scan was rejected: it raised `c_gdp` from 1.13 to
1.46 s in the same paired profile.

An earlier full `mistral5_*` CTest selection passed 31 of 32 tests with one environmental skip
(`mistral5_draft_restore_test` requires the pack argument); the focused GPU parity commands passed with
`mistral5_bf16x_test`, `mistral5_fp8_cache_gpu_test`, `mistral5_prefill_parity_test` and
`mistral5_gdp_window_test`.
The current build passed 30 selected Mistral5 CTest entries. `mistral5_grouped_moe_parity_gpu_test`
passed separately with the service stopped. The `mistral5_gdp_window_test` cases cover the
tensor-core and pre-normalized scans.

## Measured performance

All local GPU results below use one RTX 4090 at 450 W. Run names refer to `build/evals/` in this checkout.
The document tests use fresh engine processes, warm filesystem cache, mapped expert weights and zero prompt reuse.
The GPU expert cache starts empty. These are native prompt rates, not HTTP latency or cold storage guarantees.

### Document prefill, tokens per second

| Input tokens | Exact `934fbc0` | Accelerated candidate | Final `86b064b` | Accelerated median | Samples | Run directories |
|---:|---:|---:|---:|---:|---:|---|
| 4,096 | 663.3 | 2,078.2 / 2,078.4 | 1,829.1 / 1,858.1 | **1,968.2** | 4 | `ppDoc1`, `ppRelease` |
| 8,192 | not run | 3,055.0 / 3,159.9 | not run | **3,107.4** | 2 | `ppLengths` |
| 14,852 | 652.3 | 3,999.1 / 3,997.6 | 3,763.9 / 3,830.6 | **3,914.1** | 4 | `ppDoc1`, `ppRelease` |
| 32,768 | not run | 4,275.4 / 4,304.6 | not run | **4,290.0** | 2 | `ppLengths` |
| 64,000 | not run | 4,243.5 / 4,245.1 | 4,244.1 / 4,272.8 | **4,244.6** | 4 | `ppLengths`, `ppRelease` |

The median pools unprofiled accelerated samples, not the exact runs. The final build adds disk cache separation.
These requests did not use the disk cache. The 4,096-token rates differ between sessions, so keep both sets visible.

- `ppDoc1` alternated exact and accelerated builds in A-B-B-A order. Each build used its automatic memory allocation.
- At 4,096 tokens, mean prompt time fell from 6.175 s to 1.971 s (**3.13×**).
- At 14,852 tokens, mean prompt time fell from 22.768 s to 3.715 s (**6.13×**).
- Those ratios compare complete configurations. They do not isolate a single kernel or describe the pooled medians.
- With `--spec 4`, `ppMtpDoc` measured 3,853.8 and 3,911.3 tok/s at 14,852 tokens. Each run accepted 15 of 28 drafts.

[NInfer's measurements](https://github.com/iamwavecut/ninfer-all/blob/e37e92947f871e52f208d4df651fec2b2c7d4935/docs/mistral5.md#measurements) report 2,910 tok/s at 4,096 and 8,200 at 64,000 on a 450 W RTX 4090.
Its dense weight format differs. Treat those results as research targets, not a paired comparison or proof of a particular bottleneck.

### Decode and short prompts

`peakExact` and `peakExactrev` used opposite run orders, with four samples per build.
Every run generated the same 164 tokens from the same 384-token prompt and stopped naturally.

| Median rate | Exact `934fbc0` | Exact candidate and final | Difference |
|---|---:|---:|---:|
| Prefill | 287.0 tok/s | 272.4 tok/s | **−5.1%** |
| Decode with MTP | 108.0 tok/s | 110.3 tok/s | **+2.1%** |

The short prefill regression remains open. The direction changed with run order. Check page faults and input reads before attributing it to CUDA.
The decode result covers one continuation, not sustained performance across workloads.

The [single-row W2 kernel](../src/models/mistral5/kernels/mxfp4.cu) uses five warps per output row and combines experts in selection order.
In `microSingle/wbench`, variants `v0` and `v2` took about 43 and 21 microseconds with one weight set.
With six rotating sets, they took about 75 and 27 microseconds. This isolated gain does not double application throughput.

### Memory and latency costs

`ppDoc1` startup logs and `DONE` records show the cost of larger blocks at context 65,536 without drafts.

| Resource or operation | Exact | Accelerated |
|---|---:|---:|
| Automatic block capacity | 2,048 rows | 16,384 rows |
| Reported prefill scratch | 483.8 MiB | 4,476.2 MiB |
| GPU expert slots | 4,093 | 2,792 |
| Decode hits after 4,096 tokens | 6,841 / 8,960 | 6,216 / 8,960 |
| Mean decode time for 32 tokens after 4,096 | 651.2 ms | 679.3 ms |
| Mean decode time for 32 tokens after 14,852 | 671.7 ms | 698.2 ms |

The capped continuations took about 4% longer with accelerated prefill. These samples do not isolate the cause.
With MTP, `ppMtpDoc` had 2,668 slots, including 124 draft slots.
Larger blocks also delay progress and cancellation checks until the current block finishes.

The old experimental `HALO_MISTRAL_PIN_EXPERTS` whole-map registration path is retired. Use
`--resident-experts` or `--resident-budget-gib`, which share `FileExpertSource` with QFN.

## Numerical quality and outstanding checks

`microLogits/qualityold` compared all 262,144 logits after exact and accelerated prefill on the same pack.
Both sessions consumed the exact continuation at each step. This isolates distribution changes from divergent token histories.

| Prompt tokens | Same top prediction | Mean KL divergence, nats | Maximum KL divergence, nats |
|---:|---:|---:|---:|
| 4,096 | 32 / 32 | 0.001588017 | 0.011970248 |
| 14,852 | 32 / 32 | 0.003066040 | 0.017440537 |

The divergence is from exact to accelerated. The two greedy continuations in `ppDoc1` also matched token for token.
This is a self-comparison against the MXFP4 pack, not an independent full-precision reference or a 100-chunk quality gate.

- `build/Testing/Temporary/LastTest.log`: all 16 selected Mistral CPU tests passed. CTest can overwrite this local log.
- `ppProfConv`: prefill parity and Gated DeltaProduct (GDP) window tests passed. Tensor expert relative L2 error was 0.00370791.
- `ppProfConv`: relative L2 errors for the earlier FP32 parallel GDP scan were 2.52e-7 for outputs and 5.91e-8 for final state.
- `mistral5_gdp_window_test`: the FP32 scan measures `2.48275e-7` output and `5.88822e-8` state relative L2 on the 17-row window case. The tensor-core WY scan measures `0.00376` output and `0.00314` state relative L2 on the 1,025-row case. That case covers both scratch strips and the partial tail chunk.
- `mistral5_prefill_parity_test`: `bf16_to_q8_0` matches `quantize_q8_0` byte for byte on the 512-block random BF16 weight fixture. `quantize_bf16` matches `quantize_exact` byte for byte on the 3 x 768 width case; an unpadded 768-column Q8_0 MMQ product with 1,024 rows stays near the BF16 reference; and `bf16x_to_q8_0` matches decode followed by `bf16_to_q8_0` byte for byte. CPU expert relative L2 is `0.00367` at n=11, `0.00362` at n=16 and `0.00365` at n=64; n=1..6 remain below `1e-5`.
- `mistral5_device_moe_gpu_test`: the grouped one-term w1 output measured `0.00356` relative L2 from the precise path and the two-term output measured `6.74e-5`; the pre-split BF16 activation buffer matches the direct float split. The device-plan decode form passes with one and two terms.
- `ppMtp`: the indexer, grouped experts and router tests passed. Use `ppMtpDoc` for completed MTP timings.
- `peakExact`: the MTP history parity test passed. See the [model tests](../tests/models/mistral5/) for individual assertions.

Before considering a default change, run the [quality gate](../tools/ppl_gate.py) on 100 paired chunks against a verified, compatible frozen base.
Confirm that the scored continuations actually follow accelerated prefill. Include multiple depths, natural documents, code and structured output.
Report perplexity, mean and p99 divergence, top-1 agreement and sampled behavior. Keep exact mode available regardless of the result.

## Where the time goes

`ppProfConv/4096B1.err` and `ppProfConv/14852B1.err` contain these accelerated **block** profiles, in milliseconds.
The [request handler](../src/program/serve/request_prefill.cpp) reserves the last prompt token for the first decode window.
Use the block records, not the process totals that include decode.

| Prompt rows in block | GPU event total | Routed experts and router (`f_moe`) | Projections | GDP | Sparse attention | Indexer | Wide residual | Host router wait |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,095 | 1,960.6 | 1,305.5 | 218.9 | 210.8 | 174.6 | 9.7 | 41.2 | 104.4 |
| 14,851 | 3,814.9 | 1,350.1 | 699.8 | 768.0 | 782.7 | 73.4 | 141.0 | 321.5 |

The expert phase accounts for about 67% of the shorter block and 35% of the longer one.
Its duration barely changes as the row count grows. That makes fixed expert costs the first hypothesis to test.
The [profiler](../src/models/mistral5/model.cpp) records events on the main stream, including waits for other streams.
`f_moe` is not pure matrix multiplication time. Do not add host waits to GPU time.

`ppProfCli/14852B0.err` recorded an outlier: 1,280 tok/s with 8,822 ms in `f_moe` on an intermediate build.
File residency is a possible cause, not a proven one. Separate cold storage, warm filesystem and warm GPU cache results.

### A transfer budget for the 4K target

This is a **conditional calculation**, not measured traffic. The [group planner](../src/models/mistral5/expert_group.hpp) covers 28 target layers.
Each layer has 512 experts. Each [packed blob](../src/models/mistral5/model.cpp) occupies 3,342,336 bytes.
That calculation is the MXFP4 pack's uniform target layout. The compact native IQ pack's 28 target layers total
32,740,737,024 bytes, with per-layer blobs from 1,720,320 to 2,703,360 bytes; its MTP layer keeps the 3,342,336-byte
MXFP4 blob layout.

- One upload per expert across all target layers would move `28 × 512 × 3,342,336 = 47,915,728,896` bytes.
- Transferring that volume in `4096 / 3000` seconds would require **35.1 GB/s**, even with perfect compute overlap.
- The [PCIe 4.0 x16 estimate](../branches/halo-mistral/NEMOCHONK-4090.md#bandwidth-and-memory-on-your-box) allows about 31.5 GB/s before overhead. That permits roughly **43 GB** in the target interval.

The router may select fewer experts. Verify actual link speed, uploaded bytes and transfer overlap before declaring a bandwidth limit.
If traffic exceeds the budget, faster matrix kernels alone cannot meet the target on that link.

## Roadmap in priority order

### 1. Measure actual expert traffic at 4,096 tokens

Start with `Session::run_grouped_moe` and `upload_expert` in [model.cpp](../src/models/mistral5/model.cpp).
Compare the same 4,096-token fixture with the full 14,852-token document.

1. Count distinct experts per layer, retained hits, newly admitted experts, temporary uploads and repeated uploads.
2. Count bytes once per successful blob upload. The [staging worker](../src/models/mistral5/expert_stage.hpp) submits two halves per staged blob.
3. Measure host staging, upload waits, device copies, unpacking, both matrix products and the final stream join separately.
4. Record major page faults, input blocks, available RAM and the negotiated PCIe link under load.
5. Compare the transfer lower bound with 1,365 ms. Identify which work actually delays the next layer.

`--diag-mistral-timing` counts temporary uploads but excludes new resident admissions. `DONE` reports decode cache hits, not prompt traffic.
Neither counter alone answers the question. Use `HALO_MISTRAL_PROFILE=1` only for attribution, never for acceptance timing.

### 2. Choose the intervention from the measured limit

| Evidence | First experiment | What would rule it out |
|---|---|---|
| Bytes exceed the 4K budget | Eliminate duplicate transfers. If unique misses dominate, estimate the cost of computing a subset on the host instead of copying their weights. | Reject host execution if activation transfers and host computation exceed the avoided transfer time. Require separate numerical parity checks. |
| Link idle while work waits | Inspect the three staging buffers, host copy completion and upload events. Test one scheduling change at a time. | No reduction in exposed wait, or added memory pressure and page faults. |
| Unpack or small products dominate | Replay actual group sizes in [mxfp4_group.cu](../src/models/mistral5/kernels/mxfp4_group.cu). Compare grouped dispatch or tiled unpack against `mxfp4_prefill`. | More temporary traffic, padding or launches offset the gain. |
| Router synchronization dominates | Trace `router_event_` relative to attention and the shared expert. Move only independent work before the wait. | The wait already overlaps useful work or the change alters routing order. |

The existing [expert pipeline](../branches/halo-mistral/LAYERWISE-PREFILL.md) already overlaps transfers and compute.
Blocks of at least 512 rows can run routed Tensor Core work on a separate stream.
Each group expands both MXFP4 matrices to BF16 and calls cuBLAS twice.
Preserve the original top-k combine order, scratch ownership across adjacent chunks and the join before normalization.

### 3. Recover expert capacity and protect decode

- Compare `HALO_MISTRAL_PREFILL_ROWS` values `4096`, `8192` and `16384` in accelerated mode at fixed context.
- Record actual block size, scratch, expert slots, hit rate and post-prompt decode time. A smaller block can force another expert pass.
- Compare short and long continuations with `--spec 0` and `--spec 4`. Report accepted and offered drafts plus time per verification window.
- Repeat the exact 384-token comparison in both orders. Match placement and inspect the saved `.metrics` before changing the exact kernels.
- Prefer a smaller workspace only if it improves request time without a repeatable decode loss. Check cancellation between blocks.

### 4. Explain the long-context plateau

Profile the final build at 14,852, 32,768 and 64,000 tokens. Add a nonrepeating long document before generalizing.
Compare equal-sized blocks at increasing prefix depths to separate attention growth from repeated expert uploads.

- If GDP dominates, inspect [gdp_tc.cu](../src/models/mistral5/kernels/gdp_tc.cu) for long blocks and [ops.cu](../src/models/mistral5/kernels/ops.cu) for the FP32 fallback and convolution. Check both outputs and recurrent state.
- If attention grows fastest, split [index scoring](../src/models/mistral5/kernels/indexer.cu), top-k selection and sparse attention. Preserve causal limits and tie order.
- If transfers repeat across blocks, evaluate layer-major scheduling only after budgeting residuals, partials, progress and cancellation.
- Retain the [MTP history](../branches/halo-mistral/MTP-HISTORY.md) and [verification state](../branches/halo-mistral/GDP-WINDOW.md) checks when changing block boundaries.

## Resume and verify

1. Check `git status --short --branch` and `df -h .` before building. The home filesystem was nearly full during testing.
2. Preserve the measured binary, request files, `job.json`, `.out`, `.err` and `.metrics` files. Git ignores `build/`.
3. Verify the binary hashes below. Build the candidate separately with Ninja, Release, CUDA architecture `89`, `HALO_MODELS=mistral5`, `BUILD_TESTING=ON` and `WERROR=ON`.
4. Use `~/.cache/halocline-calibrate/prompt1143.py` and `peak1143.py` as local references, not reusable launch commands. They depend on previous binaries and temporary files.
5. Bind both executable paths and hashes to a fresh worker. Validate it with `/home/sam/projects/Homelab/scripts/halocline-calibrate.sh --berth-worker WORKER.py --plan` before requesting a lease.
6. Use that runner only in a new authorized idle GPU window. Leave production services untouched. Prior measurements do not authorize deployment.

| Binary | SHA-256 from the local run manifests |
|---|---|
| `934fbc0` control | `d23e94ed7c0cb7ab022b43469416e977c57e343a7087555492d3f85f709ab98b` |
| `ppDoc1`, `ppLengths`, `ppMtpDoc`, `peakExact` candidate | `aee5f4bd10fe403e12517af0404eeb216510d5dd6133d3d7ce0c8e0b23430c29` |
| `ppRelease`, `peakExactrev` final | `6ba13ec205f17900e35924959477e0b086ff1019e22482e460ce9b1efad1919a` |

### Reconstruct the requests

Use `ppDoc1/4096`, `ppDoc1/14852` and the length-named files in `ppLengths` as complete native requests.
The [Basalt token fixture](https://github.com/jesdga95/basalt/blob/33d6bc80c78932c93df857898b77ffd2fa0d137c/data/bench/mistral5/prefill.ids) has SHA-256 `a72154b8f358b7f45c71622a89b0c4ffa40bbd3649c76f5bf461b00f0ed41988`.
Its three comma-separated lines contain 16 prefix IDs, 14,825 body IDs and 11 suffix IDs.
For length `N`, keep both ends and take `N - 27` IDs from the repeated body.

Use the native `--serve --model PACK` protocol with the selected arguments above, not the Python HTTP wrapper.
After `READY`, send one `GEN 32 temperature=0 seed=43 <comma-separated-IDs>` line. After `DONE`, send `QUIT` and require exit zero.
The separate exact probe uses `peakExact/prompt384`, a 768-token cap and request SHA-256 `3b25c674156b893a0eb0d6c8f558a3ebd6d73bfb4cd360b8f26d8b7398a84d0c`.

### Acceptance criteria

- Alternate control and candidate in A-B-B-A and B-A-A-B order. Match pack, prompt, precision, drafting, context, power and cache conditions.
- Require `REUSED 0`, no errors, one [DONE record](../src/program/serve/request_finish.cpp) and the expected finish reason. Require `read_n` to equal prompt length.
- Count `DONE` as field zero. Fields 1, 3, 4 and 14 contain `produced_n`, `prompt_ms`, `decode_ms` and `read_n`, respectively.
- Calculate prefill as `1000 × read_n / prompt_ms` and decode as `1000 × produced_n / decode_ms`. Report all runs and median rates.
- Require repeatable **3,000 tok/s at 4,096 tokens** on fresh processes. Preserve the 8,192-token result and 4,000 tok/s at both long lengths.
- Compare decode and exact short prefill separately. Keep isolated kernel improvements distinct from end-to-end gains. Report regressions even when aggregate time improves.
- For exact changes, compare all output IDs, cache state and [kernel parity](../tests/models/mistral5/). For changed arithmetic, repeat the distribution checks above.
