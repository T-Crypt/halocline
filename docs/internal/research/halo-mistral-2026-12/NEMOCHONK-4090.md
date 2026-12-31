# NemoChonk 95B-A7B on Halocline: why it’s slow and what a 4090 can do

Dec 18, 2026 · @Trevin

## Bottom line

NemoChonk is slower than QFN (Qwen3.8-Flash-Next 125B-A6B) on your box because it moves about 2.7x more bytes per token, and its Halocline path is one day old. Total parameter count is the wrong yardstick: decode speed follows bytes read per token, and NemoChonk’s 8.4 GB trunk is BF16 while QFN’s is about 4-bit.

- **Decode today:** 17-41 tok/s measured vs QFN’s 100 tok/s without a drafter and 148-182 with one.
- **Prefill today:** 20-39 tok/s on short prompts and 115 tok/s on a 23.5K prompt, vs QFN’s 5,600-6,300 tok/s. A 40K agent prompt takes about 6 minutes. This is most likely the slowness you felt.
- **Can it run well on a 4090 + 64GB DDR5 + 14900K?** Yes. It fits at 262K context today. Lossless engine work should reach 60-90 tok/s decode and 1,000-3,000 tok/s prefill. Matching QFN (120-180 tok/s) needs a working MTP drafter plus an 8-bit GDP and LM head, which is lossy and unmeasured.
- **Quality:** the pack is the released model. Routed experts ship as MXFP4 (trained that way), and the trunk is full BF16. Mistral’s own serving precision (MXFP8 trunk) measured KLD 0.0037 against it on your card. QFN’s pack sits at KLD 0.082 from its BF16 model.

Computed figures are marked (computed); figures from the branch’s own eval logs are marked (measured).

## Why it’s slower than QFN on halo-mistral

I read QFN as Qwen3.8-Flash-Next, the 125B-A6B model on `main` (the repo names its pack `QFN-UD-IQ4_XS.halo`). It fits “smaller but slower”: NemoChonk is 95B total. If you meant Qwen4-35B-A3B, the gap is larger, since that model keeps every expert on the card.

Five causes, largest first. Line refs are `src/models/mistral5/model.cpp` on `halo-mistral` at `20d1888`.

1. **The trunk is BF16, so each token reads 9.3 GB.** The branch keeps the 8.39 GB of non-expert weights it touches per token at 16 bits: GDP projections alone are 3.95 GB, and the untied 262K-row LM head is 1.61 GB. Routed experts add 0.94 GB (280 MXFP4 blobs of 3.34 MB). QFN’s UD-IQ4\_XS trunk is about 4-5 bits, so it reads about 3.3-3.6 GB per token (computed). At 1,008 GB/s of VRAM bandwidth that alone caps NemoChonk near 86 tok/s, even with every expert on the card (computed).
2. **Expert misses are copied from pageable memory and block the stream.** The VRAM cache holds 148 of 512 experts per layer (12.9 GiB, 28%). Hit rate is 83-91% on chat (measured), so 25-48 blobs (84-160 MB) cross PCIe each token. `prepare_experts` copies each miss from the `mmap`’d pack with `cudaMemcpyAsync` on the main stream. Pageable copies stage through a driver buffer and run well below the 25 GB/s a pinned copy gets. `HALO_MISTRAL_PIN_EXPERTS=1` (line 813) registers the whole section, but it is an env knob and off by default. QFN instead computes RAM-resident experts on the CPU from page-locked RAM (`src/kernels/cpu/`), so only activations cross the bus. There is no MXFP4 CPU kernel yet.
3. **Prefill runs per row inside each block.** `forward_rows` batches the projections but loops `for t < T` 13 times per block for conv, GDP recurrence, indexer, sparse attention, wide-residual reads and writes, and the expert combine. That is several hundred kernel launches per prompt token. Projections use a CUDA-core BF16 kernel (`proj_rows.cu`); the tensor-core path (`HALO_MISTRAL_TC`) exists but has never run on the card. Each 2,048-row block also pulls about 34 GB of non-resident experts over PCIe. Result: 205 s for 23,535 tokens (measured).
4. **MTP drafting loses time.** Acceptance was 13/30 on conv, 15/33 on struct and 1/69 on prose, and a 4-row verify costs 65-141 ms, so `--spec 4` is slower than `--spec 0` (measured). A trained 3-token MTP head should accept far more; the research note’s warning about the hidden-state input (final normed hidden, BF16-rounded) is the first suspect (inferred).
5. **Per-token host waits and no CUDA graphs.** Each MoE layer copies its router ids to the host and waits (`router_event_`), 28 times per token, and no decode path is graph-captured.

The model explains the measured number: 9.3 GB at about 800 GB/s is 11.7 ms, plus about 140 MB of pageable miss copies at about 10 GB/s is 14 ms, for about 26 ms or 39 tok/s (computed). The card measured 41 tok/s warm.

If you ran it through the console: the branch README still names the live entry as release `halo-mistral-538cc49` (2026-12-17 12:59). That is the first-light build with token-by-token prefill and 36 host syncs per token, slower than the branch head.

I checked for the QFN-style layer misclassification flagged on 2026-12-17 (a dense model treated as 64 full-attention layers, 4x KV). It does not apply here: the branch allocates K/V for exactly the 8 sparse-MQA layers, and the 32 GDP layers keep fixed 786 KB states.

## Bandwidth and memory on your box

Everything fits: 262K context loads today with 771 MiB of VRAM free (measured, MXFP8 trunk). The limit is bytes per token, not capacity.

| Link | Rate used here | Source |
| --- | --- | --- |
| RTX 4090 VRAM | 1,008 GB/s spec, about 800 GB/s for GEMV | spec; 80% is an assumption |
| PCIe 4.0 x16, pinned copy | 31.5 GB/s spec, about 25 GB/s real | spec; real at 70-85% per the cloudmash write-up |
| PCIe, pageable copy from `mmap` | about 8-12 GB/s | inferred; driver staging |
| Dual-channel DDR5 | 90-100 GB/s spec, about 60-80 GB/s for CPU expert reads | spec; effective is an assumption |

| Config | Trunk read per token | Routed experts per token | Total | Decode ceiling, all on card |
| --- | --- | --- | --- | --- |
| NemoChonk, BF16 trunk (branch default) | 8.39 GB | 0.94 GB | 9.33 GB | about 86 tok/s |
| NemoChonk, MXFP8 trunk (built, opt-in) | 7.19 GB | 0.94 GB | 8.13 GB | about 98 tok/s |
| NemoChonk, 8-bit whole trunk (ggml-org recipe) | about 4.5 GB | 0.94 GB | about 5.4 GB | about 148 tok/s |
| QFN UD-IQ4\_XS | about 2.0-2.3 GB | 1.25 GB | about 3.3-3.6 GB | about 230 tok/s |

Trunk and expert bytes for NemoChonk come from the branch’s checkpoint-header counts. The 8-bit row scales the trunk by 0.53 (Q8\_0). QFN rows are computed from its geometry at about 4.25-5 bits (inferred). Ceilings divide 800 GB/s by the total and ignore misses, attention and launch overhead.

Memory budget at 262K context with FP8 caches:

- **VRAM (24 GiB):** trunk 9.46 GiB (8.28 GiB with MXFP8), FP8 K/V and indexer caches 1.57 GiB with MTP, the rest is expert cache: 133 slots per layer at 262K (measured, MXFP8), about 26% of experts.
- **RAM (64 GB):** 46.2 GiB of expert blobs. Pinning the roughly 33 GiB that is not on the card leaves about 25 GiB for the OS and server. QFN already pins 41 GiB on this box, so this works.
- **1M context:** caches grow to about 6.3 GiB and cut the expert cache roughly in half (from the branch plan). Expect decode to drop by about 20-35% from lower hit rate (inferred).
- **Long-context cost is low.** Only 8 of 72 sublayers keep K/V, and each attends to 2,048 indexer-picked positions. At 262K the indexer reads about 277 MB per token, about 0.35 ms (computed), so decode at 262K should stay within about 5% of 8K.

## Estimates for your box

The lossless stages land at 60-90 tok/s decode and 1,000-3,000 tok/s prefill. QFN-class decode needs stages D and E. Each stage includes the ones above it. Single stream, 8K-64K context, greedy, 350 W.

| Stage | What changes | Decode tok/s | Prefill tok/s (20-60K prompt) | Context | Quality vs the release |
| --- | --- | --- | --- | --- | --- |
| Today (branch head) | measured | 41 warm, 17-41 on chat | 115 at 23.5K; 20-39 short | 262K loads; tested to 23.5K | identical: BF16 trunk, stored MXFP4 experts |
| A. Lossless plumbing | pinned RAM tier, CPU MXFP4 experts or side-stream prefetch, no router host waits, CUDA graphs | 60-80 | 115 | same | identical; CPU math changes rounding only |
| B. Real batched prefill | tensor-core GEMMs, chunked GDP, batched indexer and sparse attention, 4-8K row blocks, pinned streaming | 60-80 | 1,000-3,000 | same | reduction order changes; gate with KLD, expect under 0.005 |
| C. Mistral’s serving precision | MXFP8 trunk default, FP8 K/V and indexer cache | 70-90 | 1,200-3,500 | 262K with room; 1M possible | measured KLD 0.0037 (MXFP8), 0.0014 (FP8 KV), top-1 97.3% and 98.7% |
| D. Working MTP | 3 drafts, 2.0-2.5 tokens accepted per verify | 85-140 | same as C | same | identical to C under greedy verify |
| E. 8-bit whole trunk | GDP, LM head, router and latent projections at Q8 or FP8 | 130-200 | 1,500-4,000 | same | lossy, unmeasured; my guess is KLD 0.005-0.015 |
| QFN today, for reference | measured | 100 no drafter; 148-182 short and 121-123 at 36K-137K with drafter | 5,664-6,298 | 262K | KLD 0.082, top-1 90.45% vs its BF16 |

All stage rows are computed from the byte table and the measured miss rates, not measured. Today and QFN rows are measured. KLD figures are 20-chunk runs against the branch’s frozen BF16-trunk self-reference.

How the ranges were built:

- **A:** 9.3 GB at about 800 GB/s is 11.7 ms. Misses of about 140 MB per token cost about 5.6 ms on a pinned copy, half of it hidden, or about 2 ms if the CPU computes them from DDR5. That gives 13-16 ms per token.
- **B:** about 13.4 GFLOP per token at an effective 60-80 TFLOPS of BF16 tensor work caps compute near 5,000 tok/s. Each block still pulls about 34 GB of experts over PCIe in 1.4 s, so 2K blocks give about 1,450 tok/s and 8K blocks about 5,800. The range assumes 4-8K blocks and imperfect overlap.
- **D:** a 4-row verify window touches up to 40 experts per MoE layer instead of 10, so it costs about 1.5-1.8x a single row, not 1.1x. That holds the MTP gain to about 1.2-1.6x. QFN’s drafter gains about 1.5-1.8x on the same kind of 512-expert layout.
- **E:** trunk drops from 8.4 to about 4.5 GB and frees about 3.9 GiB of VRAM, about 40 more expert slots per layer.

Two quality notes:

- **Published scores (Mistral’s model card, Max reasoning effort):** Artificial Analysis Intelligence Index 35.7 vs 28.2 for QFN and 24.7 for Qwen4-35B-A3B. These are vendor-reported preview numbers. Max effort also means long thinking traces, so decode speed sets how long each answer takes.
- **2-bit experts are a poor trade.** ggml-org’s `IQ2_M` GGUF (37 GB) would fit about twice as many experts on the card. But the routed experts were trained with MXFP4 fake quantization (`experts_fake_quant: mxfp4`), so the MXFP4 blobs are the model. Requantizing them to about 2.7 bits is a real loss, and nobody has published its KLD.

## Fixes for the branch, ranked

Batched prefill is the biggest win for agent use; pinned and CPU-computed experts is the biggest decode win. Gains are estimates against the branch head unless marked.

| Rank | Fix | Expected gain | Quality risk | Where |
| --- | --- | --- | --- | --- |
| 0 | Point the console entry at the branch head, not `halo-mistral-538cc49` | prefill 20-39 to about 115 tok/s; decode to about 41 (measured on later builds) | none | homelab `console-fleet.toml` |
| 1 | Real batched prefill: tensor-core projections, chunked GDP, batched indexer, sparse attention and wide residual across rows, 4-8K blocks | prefill 10-25x, to 1,000-3,000 tok/s | reduction order; KLD gate | `forward_rows`, `proj_rows.cu`, new chunked GDP kernel |
| 2 | Pinned RAM tier for the non-resident experts, plus an AVX2-VNNI MXFP4 CPU expert kernel (the 14900K has no AVX-512) | decode 1.5-1.9x, to 60-80 | none for pinned copies; CPU path changes rounding | `prepare_experts`, `src/kernels/cpu/` |
| 3 | Find why MTP acceptance is low (1/69 on prose), check the hidden-state input to `mtp_norm_h`, batch the verify head | decode 1.2-1.6x once acceptance is near 60-70% | none under greedy verify | MTP path in `model.cpp` |
| 4 | Make MXFP8 trunk and FP8 K/V the default | decode +10-20%; about 13 more expert slots per layer | measured KLD 0.0037 and 0.0014 | `--trunk mxfp8` pack, `--kv fp8` |
| 5 | Drop the 28 router host waits per token (GPU expert-pointer table), then capture decode in CUDA graphs | decode +10-25% | none | `router.cu`, decode loop |
| 6 | Port QFN’s adaptive expert tier and saved routing profile | hit rate from 83-91% toward 90-95% (inferred); decode +5-15% | rounding when experts move | from `src/models/qwen4exp/` |
| 7 | Opt-in 8-bit GDP projections, LM head and latent projections | decode +30-45%; about 40 more slots per layer | lossy, unmeasured | converter and `proj` kernels |

A cheap test before any code: run the branch head with `HALO_MISTRAL_PIN_EXPERTS=1`. It registers the mapped experts with CUDA, so misses copy at pinned speed. If misses drop from about 14 ms to about 6 ms per token, decode should move from about 41 to about 55 tok/s (computed). It needs about 46 GiB of RAM locked, so close other large jobs first.

For an outside reference on the same box, ggml-org published an MXFP4 GGUF with MTP that needs llama.cpp PR 35052. Running it with `--n-cpu-moe` gives a CPU-expert baseline to compare rank 2 against. I found no published speed numbers for it.

## Sources and assumptions

**Measured** (from the repo, `halo-mistral` at `20d1888`):

- `branches/halo-mistral/README.md`: first-light decode and prefill, trunk and expert-cache sizes, hit rates, console entry `halo-mistral-538cc49`.
- `branches/halo-mistral/evals/2026-12-17/validation.md`: 23,535-token prefill timings, warm decode about 41 tok/s, MTP acceptance, MXFP8 trunk and FP8 K/V KLD.
- `branches/halo-mistral/evals/2026-12-17/gpu-validation.md`: 262K context fit with MXFP8 trunk.
- `evals/2026-11-17/halocline-llama-swap/README.md` and the main `README.md`: QFN decode, prefill and KLD.
- Code read for the cause: `src/models/mistral5/model.cpp` (`prepare_experts`, `forward_rows`, router sync, `HALO_MISTRAL_PIN_EXPERTS`), `proj_rows.cu`.

**Model facts**: Mistral’s [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and its `params.json` (layer layout, expert count, MXFP4 experts, MTP, context). ggml-org’s GGUF repo for the MXFP4 and IQ2\_M file sizes.

**Literature for the fixes**: Fiddler (arXiv 2402.07033) and HybriMoE (arXiv 2504.05897) for CPU-GPU expert split on one consumer GPU; MoE-Lens (2504.09345) and MoE-Gen (2503.09716) for batched offloaded prefill.

**Assumptions** (not measured on this box):

- 4090 effective bandwidth for GEMV about 800 GB/s of the 1,008 GB/s spec.
- PCIe 4.0 x16 about 25 GB/s pinned and 8-12 GB/s pageable.
- Dual-channel DDR5 about 60-80 GB/s effective for CPU expert reads.
- Every speed in the estimates table is computed from bytes per token against those rates. The computed today figure (about 39 tok/s) matches the measured 41, which is the main check on the method.
- Quality notes outside the measured KLD rows rest on the model card’s published scores and on how IQ2-class quants usually behave, not on runs here.
