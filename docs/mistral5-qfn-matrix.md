# QFN vs NemoChonk 5 Nano feature matrix

This matrix compares the shared Halocline engine features and the model-specific features of Qwen3.8-Flash-Next (`qwen4exp`, QFN) and Mistral 5 Nano (`mistral5`, NemoChonk 5 Nano).

Status terms:

- **Shared**: both models use the same engine feature, with model-specific bounds or formats where noted.
- **Partial**: both have a form of the feature, but one model has a narrower implementation or missing sub-feature.
- **QFN only**: QFN implements the feature and NemoChonk 5 Nano does not.
- **NemoChonk only**: NemoChonk 5 Nano implements the feature and QFN does not.
- **Model-specific**: the difference follows the model architecture and is not a direct parity gap.

## Model and format baseline

| Property | QFN / Flash-Next (`qwen4exp`) | NemoChonk 5 Nano (`mistral5`) | Disposition |
|---|---|---|---|
| Parameters | 125B total, 6B active | 95.2B total, 6.7B active | Model-specific |
| Backbone | 48 layers: 36 Gated DeltaNet, 12 Qwen Sparse Attention | 72 sublayers: 32 Gated DeltaProduct, 8 sparse MQA with DSA indexer, 28 shortcut latent MoE, 4 dense FFN | Model-specific |
| Routed experts | 512 per layer, top 10 plus 1 shared, intermediate 640 | 512 per MoE sublayer, top 10 plus 1 shared, latent 768, expert hidden 4096 | Model-specific |
| Context | 262,144 native; RoPE `linear` and `yarn` scaling flags | NoPE; 500,000 configured and deployed (1,048,576 supported); no RoPE scaling flags | Model-specific |
| KV formats | `fp16`, `int8`, `q4_0`, `k8v4`; `--kv-resident` streams cells from pinned RAM | `bf16`, `fp16` alias, `fp8`; `--kv-resident N` keeps N cells of each sparse layer in VRAM, pins the rest and keeps the indexer elastic | Shared contract; model-specific row formats |
| Expert storage | Native GGUF mixed formats, variable per-layer blob sizes | Uniform 3,342,336-byte MXFP4 E2M1/UE8M0 blobs, 29 layers including MTP | Model-specific |
| Trunk weights | Quantized GGUF tensors copied as stored, with BF16 compatibility casts | BF16X near-lossless trunks by default (`--trunk bf16x`, 11.5 bpw, 2.24 GiB less GPU memory); `--trunk bf16` keeps stored BF16 weights; `--trunk mxfp8` quantizes BF16 `qscale_weight` matrices at load to MXFP8 block-32, freeing about 1.06 GiB of VRAM and halving those projection reads at a measured quality cost; `--trunk bf16x-lossless` adds sparse overflow tables (12.18 bpw, 1.89 GiB less GPU memory, bit-exact weights) | Model-specific |
| Vision | Dynamic encoder in borrowed expert slots; CPU and GPU sidecar modes | Pixtral encoder in engine (`--vision`); `--vision-external` refused; `resident` and `on-demand` weights verified | Partial: QFN has CPU and external sidecar modes |
| Drafting | MTP layer, `--spec 8` default, prompt lookup, optional draft-vocab | MTP layer, `--spec` 4 default, `--spec` 0-8 ceiling, prompt lookup, optional draft-vocab; solo MTP chains capture in CUDA graphs with device-side draft-row embedding lookup, and the server requests no more than the last accepted count plus one (at least two) | Shared engine; model default differs |
| Per-layer n-gram table | 51B PLE table with `ple-*` options | None | Model-specific |

## Shared engine and serving features

| Feature | QFN | NemoChonk 5 Nano | Missing or disposition |
|---|---|---|---|
| Common option parser and resource validation | Shared `kv`, `kv-resident`, `spec`, `draft-vocab`, `draft-log`, resident/mmap flags, `no-pool`, `no-capture`, `vision-weights`, `prefill`, `prefill-cpu-share`, `suffix-draft`, `vram-elastic`, `vram-segment-mib`, pool options | Same parser and validator; Mistral-only options live in `models/mistral5/options.hpp` | Shared |
| Expert VRAM cache | Shared `ExpertCache`, profile fill, per-layer sizing, elastic segments | Shared `ExpertCache`, `open_layered`, profile fill with slot verification; initial per-layer quotas from `expert_slot_offsets`; adaptive rounds move slot ownership across layers; the device-plan tail reads the residency and logical-to-physical slot-pointer tables refreshed each decode window | Shared behavior; model-specific initial placement |
| Device-planned MoE tail | `dec_moe` route/plan, mapped ring, wait and combine kernels in captured verify/batch windows | MXFP4 device plan kernel groups resident entries and publishes CPU misses/rows to a mapped per-layer mailbox; the plan is published before attention and the shared-expert projections so CPU entries run through the topology worker pool while the GPU continues. Resident entries run the 16-row tensor-core grouped decode (`mxfp4_prefill.cu`, three activation terms for w1) and CPU entries join at the device wait/combine. Target decode/verify windows and solo MTP drafter steps use it while prefill and batched windows keep the host plan/PCIe fallback | Shared behavior; model-specific formats |
| Resident RAM expert complement | Shared `FileExpertSource`, budget and soft fallback, top-up and adaptive spares | Shared `FileExpertSource`, budget and soft fallback, profile-ranked complement, VRAM-shrink RAM homes and adaptive spares; exchange pool sized from `adapt-swaps` (64 places by default); adaptive swaps copy evicted GPU-only experts to spare places and copy incoming experts on the adapt stream | **Partial**: NemoChonk shares the VRAM-shrink RAM-home path; it lacks initial dynamic RAM top-up |
| Adaptive expert tier | `adapt-every`, `adapt-swaps`, `adapt-decay`, profile save/load, `PROBE adapt`; decayed usage ranks across layers of one blob size and swaps hottest misses for coldest residents | Shared controls, profile save/load and `PROBE adapt`; decayed usage ranks all target MoE layers together, swaps top missing experts for coldest residents up to `adapt-swaps` per round on an async copy stream, and stops growing the GPU share at the 0.90 multi-slot balance target (0.85 solo). Default `adapt-swaps` 16 | Shared behavior; model-specific default and balance |
| Resident budget controls | `resident-experts`, `resident-budget-gib`, `mmap-experts`, `resident-cpu-experts`, shared PCIe probe, shared `fetch_blobs` staging, shared batch stage rates and offloaded/file-read expert counters | Same shared controls and base `pcie_frac 0.55`; host-planned decode uses the shared `pcie_frac`/`fetch_blobs` path, parallel batches use `staged_experts_for`, and `ExpertCounts` reports offloaded/files | Shared |
| Expert profile save | `expert-profile-save`, `expert-profile-save-every` | Save the current placement and heat; load on start | Shared |
| Shared expert arena | `shared-expert-arena FILE` | Not accepted | **QFN only** |
| Prompt-path cache loans | Last expert-cache slots lend prompt buffers; refilled after prompt; loan size sizes automatic chunks | Per-prompt row scratch, dynamic KV prefix stage and indexer growth borrow VRAM from the segmented expert cache. Evicted slots refill through a background worker while decoding starts; pending slots stay hidden from cache selection and CPU choice, and cache changes finish them first. Physical slot order interleaves layers so the shrink is distributed across every layer | **Shared behavior**; model-specific placement |
| Elastic KV tail | `kv-resident` cells can borrow the elastic cache tail | Target sparse KV streams from a VRAM prefix and pinned tail; indexer pools are VMM-backed from a floor and grow and shrink with context; prompt staging lives in the borrowed scratch | **Shared behavior** |
| VRAM reserve, `VRAM`, `SLEEP`, `WAKE` | Shared floor, segmented cache, resize and refill | Shared floor, segmented cache, 128-slot minimum, grow refill | Shared |
| CPU expert pool sizing | Shared `auto_pool_workers`, `pool-workers`, `pool-affinity`, `no-pool` | Shared `auto_pool_workers`, `pool-workers`, `pool-affinity`, `no-pool` | Shared |
| CPU expert assist | Native quantized expert pool; QFN `PROBE set workers` and `PROBE rates` live controls | AVX-512 MXFP4 assist for prompt and decode windows, per-expert ready-task scheduling, waiting caller executes tasks, exact-BF16 single-row w2 and fused two-row through four-row w1/w2 paths on AVX-512BF16 hosts, short prompt blocks use all streamed CPU misses by default; `PROBE set workers`, native MXFP4 `PROBE rates` and `PROBE adapt` | Shared |
| Prefill kernels | Native MMQ and Q2_0/Q3/Q4/Q5/Q6/Q8 expert paths plus FP8 dense GEMM, QSA prompt attention on tensor cores, and an expert ring on a separate copy stream | Fused grouped MXFP4 tensor-core prefill on a separate upload stream (`mxfp4_prefill.cu`, 96-row tiles, exact three-term BF16 split by default and opt-in `--prefill-tc` one-term); FP8 indexer row scores on f16 tensor cores (`indexer_tc.cu`), online FP8 sparse attention, batched FP8 KV/indexer stores, and split-BF16 trunk projections | Shared architecture patterns; model-specific formats. The QFN `moe_fused` kernel and `fp8_gemm` fragment rules are the source of the MXFP4 grouped decode-in-shared-memory pattern |
| Prompt chunking | `--prefill auto`, `auto:N` up to 32768, cache-loan sizing, 8192-row default chunks | `--prefill auto`, `auto:8192`, `auto:16384`, or 8-16384; automatic block sized against row scratch and borrowable cache without the old multi-slot 2,048-row cap; per-prompt cost model and halving fallback; opt-in `HALO_MISTRAL_LAYER_MAJOR=1` layer-major spans through 65,536 tokens | Shared chunk-stream behavior; model-specific bounds and opt-in layer-major |
| Short prompt read path | `--short-read N` reads short fresh prompts through verify windows | Shared `--short-read N` on text spans when the session window is wider than one row | Shared |
| Speculative window | `--spec` default 8; suffix lookup may widen a window by up to 2, capped at 8; `--mtp-max-t` caps drafter windows | `--spec` default 4, ceiling 8; suffix lookup widens up to 2 capped at 8; shared `--mtp-max-t`; `--draft-window` diagnostic caps solo windows up to 8 rows | Shared; model default differs |
| MTP cache window | `--mtp-window` limits drafter attention to last N cells | Shared `--mtp-window` limits attention to last N cells and keeps a ring of N + 15 cells (at least 32); ring sessions read conversations again instead of parking. Captured drafter chains score the physical ring with invalid slots masked, write ring slots from a device position, and hand the next draft row to `embed_row_dev` without a host round trip | Shared |
| Prompt lookup | `--suffix-draft` in generation and serving | `--suffix-draft` in native generation and serving; verified with 2 lookup windows | Shared |
| Draft subset and logging | `--draft-vocab`, `--draft-log` | `--draft-vocab`, `--draft-log` in native and serving; `--draft-window` diagnostic | Shared; Mistral-only `--draft-window` |
| Lossy drafting and routing controls | `--relaxed-drafting`, `--route-tail-skip`, `--route-prior`, `--bf16-tc` | Not implemented; Mistral stays exact | QFN-only quality tradeoffs; not a parity target without an explicit quality decision |
| Control vectors | `--control-vector*`, `--cvec-*`, per-request switch | Shared parser, loader and BF16 residual-stream kernel; per-request switch through the shared runtime | Shared |
| Batch slots (`--batch`, `--parallel`) | Up to 8 slots; slots decode together through batched windows | All slots share the expert cache; prompt scratch and staging are borrowed per active request; `decode_batch` packs slot windows into groups of up to 8 rows, sharing projections, experts, FFN and head while each session keeps its own KV, indexer, GDP state, sampling and MTP drafts. Server default is 4 slots. MTP drafts when one slot is active; with two or more it leaves MTP idle because verify rows compete with fresh batch rows | Shared |
| Conversation cache | RAM and disk checkpoints; periodic fresh-prompt checkpoints with `--prompt-cache-every`; cell parking | Shared checkpoint/restore, periodic checkpoints and conversation cache; cell parking covers BF16, FP8, kv-resident and drafter sessions; ring sessions read again | Shared |
| Grammar and tool forms | `--grammar`; Qwen tool-form metadata supplied to the server | Shared `--grammar` path; `tool_form()` is empty and the Mistral dialect handles tool calls | Partial |
| `--no-capture` | Disables captured graphs | Disables captured GDP, full decode-window and solo MTP chain graphs | Shared |
| `PROBE` live controls | `PROBE rates`, `PROBE set workers=K`, `PROBE adapt` | `PROBE set workers=K`, native MXFP4 `PROBE rates` and `PROBE adapt` work through the shared session runtime | Shared |
| GPU selection and planning | Shared `--gpu`, `--gpu-plan`, one-card selection | Shared | Shared |

## Diagnostics and model-specific controls

| Control family | QFN | NemoChonk 5 Nano | Disposition |
|---|---|---|---|
| QFN diagnostics | `dump-residual`, `dump-mixed`, `dump-routing`, `dump-final-r`, `prefill-until`, `stage-timing`, `graph-only`, `gpu-only-full`, `stats`, `profile`, `wait-stats`, `decode-timing`, `force-zero-doorbell`, `exp`, `gpu-stages`, `spec-oracle`, `spec-corrupt` | Not accepted | **QFN only** |
| NemoChonk diagnostics | Not accepted | `--diag-mistral-timing`, `--diag-no-gdp-graphs`, `--diag-sparse-force`, `--draft-window` | **NemoChonk only** |
| PLE options | `--ple-io`, `--ple-row-cache`, `--ple-inflight`, `--ple-delay-us` | None; checkpoint has no PLE table | Model-specific |
| QFN sparse-path optimizations | MMQ prompt path, Gated DeltaNet kernels, Qwen indexer, QSA prompt attention on tensor cores, fused Q2_0 prefill experts, separate expert copy stream | Fused grouped MXFP4 prefill and 16-row decode experts on tensor cores, dynamic-position small-row FP8 indexer scoring on f16 tensor cores, multi-CTA radix top-k with a workspace, online FP8 sparse attention, batched FP8 KV/indexer row stores, mixed MTP history batching for FP8, adaptive-width indexer score batches, tiled BF16 indexer scoring, short-prefix sparse bypass, batched slot windows with per-session stateful mixers, packed MXFP4 pair unpack, MXFP4 AVX-512 CPU expert assist, topology CPU pool, runtime MXFP8 trunk quantization, early-published device-planned MXFP4 MoE tail, full decode-window CUDA graph capture on the FP8 streamed sparse path, solo MTP chain graph capture, GDP graph capture and parallel GDP scan, register-resident wide residual reads, layerwise prefill scratch reuse, background expert-cache refill, split VRAM/pinned KV streaming, elastic indexer backing, resident complement and layered expert cache, suffix lookup, and MTP window ring | Model-specific; shared tensor-core/reuse patterns |

## Remaining gaps in NemoChonk 5 Nano

In priority order, the QFN capabilities still missing from NemoChonk 5 Nano are:

1. **Shared expert arena**: `shared-expert-arena FILE` is not accepted; NemoChonk uses its own `FileExpertSource` resident complement.
2. **Dynamic resident spares**: NemoChonk sizes exchange places from `adapt-swaps` at startup; QFN tops up and resizes them.

The QFN lossy controls (`--relaxed-drafting`, `--route-tail-skip`, `--route-prior`, `--bf16-tc`) are not included in that parity list because they trade output quality for speed. They need separate measurements and an explicit accuracy decision before adoption.
