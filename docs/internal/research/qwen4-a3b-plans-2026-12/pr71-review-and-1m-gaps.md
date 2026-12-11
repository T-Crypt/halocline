# PR #71 review and the 1M gaps on one 4090, 2026-12-10

A code-level read of PR #71 (`efb30dc`) and engine 0.5.0 at `b2ab63b`, against the goal of serving
Qwen4-35B-A3B UD-Q8_K_XL at its native 1,048,576 on one RTX 4090. The measurements marked *measured* come from the repo or
the PR. A number a cited paper reports is *source claim*, with its hardware. *Estimate* means arithmetic here, not
profiled.

Verdict: PR #71 characterizes k8v4 elastic KV at about 900K tokens on UD-Q8_K_XL. It does not validate the 1M plan,
and its memory explanation contradicts the code. Merging the eval with the corrections below is reasonable. The
threshold proposal is rejected, as the maintainer's review said.

## What PR #71 gets right

- The artifacts are hashed, the reproduction commands are given, both arms are reported, and the caveats are honest.
- First on-card RULER run: 45 of 45.
- The depth curve reaches 900K: 6,062 t/s on a 900,065-token cold prompt (148.5 s), 9,250 t/s at 145K, 8,101 t/s
  mean at 36K (n = 3).
- Park and restore across a reboot: 331,146 of 336,743 tokens restored.
- The k8v4-over-int8 KLD direction (+0.0032 at 32K, +0.0056 at 262K) agrees with the model's known sensitivity to V
  precision and with the p99 and max tail growth (k8v4 p99 0.12 to 0.17, max 0.31 to 0.98).

## What is wrong, ranked

1. **The memory story contradicts the code.** The README says the k8v4 KV "is added elastically (hot pages in VRAM,
   the rest streamed from RAM)". `src/models/qwen4exp/cli/options.cpp:131` rejects `--kv k8v4` with `--kv-resident`,
   so k8v4 has no streamed form. Elastic KV lends the expert cache's tail to the sessions
   (`src/models/qwen4exp/load/cache_size.cpp:205-215`), and a lent slot becomes a CPU miss. The KV is fully
   VRAM-resident and displaces experts. The maintainer's finding stands.
   - Estimate of the displacement cost: a routed expert is 3 × 2048 × 512 ≈ 3.15M parameters, about 3.34 MB at
     ~8.5 bpw. A token touches 320 routed experts (8 × 40 layers). Going from 96% to 48% hit adds ~513 MB of misses
     per token. At ~80 GB/s effective from dual-channel DDR5-6400, that is ~6.4 ms per token, close to the measured
     drop from ~7.4 ms (135 t/s) to ~14.1 ms (71 t/s). MTP amortization makes this mapping approximate.
   - The 71 t/s point is 32 tokens right after a 148.5 s prefill. The PR also reports 110.1 t/s warm decode at
     766–838K (n = 12), only about 10% shallower. Displacement alone does not explain a 1.55× gap over that range, so
     part of the 48.4% hit rate is likely a cold expert cache after prefill. Report the hit rate for the warm run, and
     decode at least 256 tokens per point.
2. **It did not run the plan it is credited with.** The roadmap item
   (`docs/internal/research/qwen4-a3b-plans-2026-12/appendix/kv-resident-500k-1m-plan.md`) is `--kv-resident` on the
   A3B at 262K, 500K and 1M, int8, UD-IQ4_XS, with resident pools of 20,480, 65,536 and 131,072 cells, passing on
   bit-identical logprobs. k8v4 cannot use `--kv-resident`, so the streaming pilot remains unrun. Nothing was filled
   to 1,048,576 tokens; the deepest prompt was 900,065.
3. **The KLD standard errors ignore clustering.** `tools/longctx/metrics.py:73` computes the SE over rows as
   independent. The 2,048 rows per depth are 4 contiguous 512-token windows.
   - From the PR's own figures, z = 6.74 at +0.0032 implies an iid SE of ~0.00047 and a row-level SD of ~0.021. With
     m = 512 rows per window, an intra-window correlation of 0.02 gives a design effect of about 11 and a true z near
     2.0. A correlation of 0.1 gives about 52 and a z below 1.
   - Four clusters mean 3 degrees of freedom (t critical 3.18), and a cluster bootstrap over 4 units is itself
     unreliable. "Real, not noise", the top-1 lower bound, and the growth contrast (1.062 against 1.224) all need
     recomputation per window.
   - The loops bootstrap resamples prompts correctly (`metrics.py:165-167`); the KLD pair does not. `rows.tsv` is not
     committed, so nobody can recompute it from the PR.
4. **The floor comparison is apples to oranges.** int8 depth KLD at 32K (0.0103) is about half of Halocline int8
   against the same-weights base at 512-token windows (0.0198, `evals/2026-12-07/a3b-q8kxl-same-weights`). The 0.0175
   floor was measured on 512-token wikitext-2 chunks; the depth runs use wikitext-103 at 32K and deeper. Lower
   predictive entropy deep in a document is a plausible cause, and it is unverified. The right anchor is a
   depth-matched, document-matched run of main against the reference.
5. **The threshold recalibration is circular.** Limits set to the candidate's own measurement plus 12–41% pass it by
   construction. The contributor agreed.
6. **The 1M quality evidence is thin.** No KLD, RULER or loop data past 262K. RULER ran with `--samples 1` on the
   default noise haystack (`tools/longctx/ruler.py:24`), where the needle is the only non-repeating content, so a
   lexical indexer finds it trivially. The 1M claim rests on one codeword at ~750K. The 92% MTP acceptance was
   measured on filler, which inflates acceptance. The question that matters at 1M is unmeasured: whether QSA's
   top-2048-cell selection over ~262K pooled blocks keeps finding the right evidence. Sparse-attention studies find
   that needle and single-query tasks survive heavy sparsification while multi-query and aggregation tasks break
   first.
7. **The loop metric is saturated.** Greedy on wikitext loops in 44–69% of generations in both arms, with 16
   generations per arm per bucket from 4 prompts. The reported k8v4 onset (~430–447 against ~800 tokens) is a mean
   conditioned on looping, which is biased when loop rates differ, and with 4 prompts it may be selection noise.

### Changes before the eval merges

| # | Change |
|---|---|
| 1 | Rewrite the README's memory section: k8v4 KV is fully VRAM-resident through elastic lending; the decode drop is KV-versus-expert arbitration, plus a likely cold cache |
| 2 | Retitle as "k8v4 elastic at 900K on UD-Q8_K_XL"; state that the `--kv-resident` 1M pilot is unrun and the deepest prompt was 900,065 |
| 3 | Commit `rows.tsv`; recompute the KLD deltas per window (4 paired means, t with 3 df, or an exact sign-flip over windows); drop "real, not noise" |
| 4 | Drop the threshold proposal |
| 5 | Remove the 0.0175 and 0.0198 comparisons; add a TODO for a depth-matched floor |
| 6 | Qualify every 1M statement (one needle, noise haystack, one sample, 32-token decode, filler MTP); add the warm-run hit rate |
| 7 | Label the loop results saturated and inconclusive; redo onset as a survival curve |
| 8 | Explain the 5,597 tokens not restored; keep durability and ops out of the eval; caveat the different build in the depth curve |

## The four engine gaps, ranked

Effects are estimates until profiled.

| # | Gap | Component | Estimated effect | First gate |
|---|---|---|---|---|
| 1 | KV-versus-expert VRAM arbitration; serial resolve | `options.cpp:131`, elastic KV (`cache_size.cpp:205`), `kv_stream.cu`, `kv_stream_resolve` | Return ~7.8–10.5 GiB to experts; 900K decode from 71 toward ~105–120 t/s | Run the unrun `--kv-resident` pilot; measure the resolve copy primitive and per-layer hit curves |
| 2 | Quadratic selection in prefill | `qsa_block_scores_tc` (3xTF32), `qsa_block_scores`, `qsa_block_topk` | Up to ~61 s of the 148.5 s at 900K; prefill to ~95–110 s | nsys/ncu split of the 900K prefill |
| 3 | FP32 indexer keys | pooled-key storage, decode scoring, `qsa.hpp` "Phase 3" | 1.25 to ~0.33 GiB VRAM; key reads ~1.15 to ~0.30 GB per token | Flip and recall study at 32K, 262K, 900K |
| 4 | Per-cell decode selection | `qsa_index_kernel`, `topk_kernel` (32 bit-serial passes) | 4× fewer candidates, 32 to 1–2 passes | Time the decode selection share at 900K |
| 5 | Prompt attention waste | `qsa_prompt_attn` (G = 8 padded to 16 rows) | Tens of percent of attention time | Adjacent-query selection Jaccard |
| 6 | No long-context fidelity detectors | indexer, GDN prompt and decode kernels | Turns "passes one needle" into measured risk | FP64 selection IoU; GDN state drift |
| 7 | Generic MMQ for A3B MoE prefill | MoE prompt path (roadmap item 4) | Linear-term gain, unprofiled | Profile the linear term first |

### 1. KV-versus-expert VRAM arbitration

At 1M the k8v4 cells are 816 B × 1,048,576 × 10 = 7.97 GiB. The pooled FP32 indexer keys add 1.25 GiB. Elastic KV
gives all of it the expert cache's tail. `--kv-resident` exists only for int8, and its resolve runs between a QSA
layer's selection and its attention, inside the captured graph, so misses cannot hide behind the preceding GDN
layers.

The literature measures the pieces:

- HiSparse keeps the full KV in pinned host memory and the indexer keys in VRAM, with a per-layer GPU buffer of B
  slots: about 30% misses per step at B = k, 13.4% with LRU at B = 2k, 6.7% at B = 8,192. Misses are served by
  GPU-issued non-coherent loads from pinned host memory, inside the decode graph (GH200/H200/B200).
- GVR measures exact top-2048 overlap between consecutive decode steps on DeepSeek-V3.2: about 35–50% in layers
  20–60 and 1–2% in layers 0–1 (64K, Blackwell).
- ESS reports, for 656 B entries, 0.79 GB/s host-to-device with per-entry `cudaMemcpyAsync` against 37 GB/s with
  address-driven UVA loads (PCIe 5). It also splits attention into a resident part that runs during the copy and a
  fetched part merged by LSE.
- InfiniGen shows consecutive layers' block inputs have cosine similarity 0.89–0.97, which supports predicting the
  next layer's selection one layer ahead.
- VAMP repartitions HBM between KV and experts with CUDA VMM at expert-group granularity without copying KV (H100).
  MoE-CORE sizes per-layer expert slots from replayed routing curves inside a budget shared with KV.
- We found no system that does this on a single consumer GPU at 1M.

Estimate of streaming cost against displaced experts:

| Miss rate | Source of rate | int8 MB per token | ms at 25 GB/s | ms at 0.79 GB/s |
|---|---|---|---|---|
| 6.7% | HiSparse LRU, B = 8K | 1.45 | 0.06 | 1.8 |
| 13.4% | HiSparse LRU, B = 2K | 2.90 | 0.12 | 3.7 |
| 30% | B = k | 6.49 | 0.26 | 8.2 |
| 100% | cold layer | 21.6 | 0.87 | 27 |

The expert penalty this removes is ~6.4 ms per token. A per-layer pool of 4,096–8,192 cells is 43–87 MB int8 over 10
layers. Under `--spec 8`, the verify step's union at 44% overlap is ~11.2K cells per layer, ~118 MB if fully missed.
The binding constraint is latency and copy efficiency, not bandwidth. Ten serialized resolves at ~290 KB each cost an
estimated 0.15–0.2 ms per token; per-page DMA would cost ~3.7 ms at the 13.4% rate.

Technique:

- Add a streamed form for k8v4 and q4_0 so long context never lends expert slots.
- Replace the uniform elastic tail with one arbiter over a VRAM slab whose two clients, KV pages and expert slots, are
  sized from per-layer hit curves. Pool sizes should be per layer, because early-layer overlap collapses.
- Inside `kv_stream_resolve`, use a fixed-capacity miss-list gather kernel with a device-side count, reading mapped
  pinned memory directly so the graph stays capturable.
- Take resolve off the critical path: split attention into hit pages, run immediately, and fetched pages merged by
  LSE; prefetch from the previous token's selection, the MTP draft union, and the previous QSA layer's selection as a
  hint.
- Indexer keys stay VRAM-resident.

sm_89 feasibility: mapped pinned memory, `ld.global.nc`, cp.async and atomics are all available, and HiSparse uses no
Hopper features. Platform risk is WSL2: NVIDIA documents limited pinned memory there, `cudaHostRegister` is reported
broken while `cudaHostAlloc` works, and the int8 authoritative KV at 1M is 10.3 GiB, which fits under ~26 GB only if
the pinned ceiling holds.

Expected effect: returning ~7.8–10.5 GiB (~2,500–3,400 Q8 expert slots) should restore the 93–96% hit regime measured
at 93–207K. Decode at 900K would be bounded by ~7.4 ms plus the long-context fixed costs (~1.1 ms of key reads, plus
selection), about 105–120 t/s against 71.

Pilot and gate:

1. Run the existing plan as written: int8, IQ4_XS, pools of 20,480, 65,536 and 131,072, bit-identical logprobs against
   fully resident, hit rate per arm.
2. Instrument `kv_stream_resolve`: per-page copies or kernel loads, and time per layer at 262K and 900K.
3. Log per-QSA-layer exact step overlap and pool hit rate on real documents at 262K, 500K and 1M.
4. Allocate 11 GiB with `cudaHostAlloc(cudaHostAllocMapped)` inside the 52 GB WSL2 VM and measure 4 KiB scattered
   zero-copy throughput.

Go if identity holds, resolve uses kernel loads at 10 GB/s or more effective, and the summed exposed resolve time is
under 1 ms per token at 900K. No-go on WSL2 if the pinned allocation fails: move the 1M target to bare-metal Linux.

### 2. Quadratic selection in prefill

The prompt path writes FP32 scores [nq, max_blocks] to global memory, then runs a 4-pass radix select per query over
~N/4 blocks. These are the only O(N²) kernels in the model; GDN, MoE and gathered attention are linear.

A two-point fit of T(N) = aN + bN² to the measured prefills (145K: 15.7 s; 900,065: 148.5 s) gives a quadratic term of
~61 s at 900K and a linear rate of ~10,300 t/s (estimate, n = 1 per point; the 36K point does not fit, which indicates
fixed overheads). The indexer GEMM alone is ~128·N² FLOP per layer, ~1.04e15 FLOP over 10 layers at 900K. At the
measured 4090 dense TF32 rate of 89 TFLOPS, 3xTF32 runs at ~30 effective TFLOPS, ~35 s at peak, more than half of the
fitted quadratic term. Score writes plus four radix reads are a further ≤2 TB per layer upper bound (~20 s over 10
layers with no L2 reuse).

Technique:

- Drop 3xTF32. On the 4090 the rate ladder is INT8 ~708 TOPS, FP16 to FP16 ~358, FP16 to FP32 ~179, TF32 ~89. Single-
  pass FP16 with FP32 output cuts the GEMM to ~5.8 s at peak; INT8 with exact int32 sums to ~1.5 s.
- Fuse score and selection so the matrix never reaches DRAM. Threshold-filtered top-k is exact when a stale threshold
  only admits extra candidates. LiteTopK reports 146.6 to 41.9 ms per kernel at 1M and 153.3 to 128.4 s end-to-end
  prefill (B200). StreamIndex keeps 1M inside 6.21 GB peak memory. LongCat reports the main indexer cost is top-k on
  vector units, not the matmul, which argues for fusing even after the GEMM is cheaper.
- One accuracy constraint is published: StreamIndex found FP16 score accumulation cut perfect-recall rows from 99.99%
  to 91.82%. Accumulation must stay FP32.

sm_89 feasibility: the design is a CTA that owns a 16–64-query tile and streams pooled-key tiles through cp.async,
runs FP16 or s8 mma.sync with FP32 or int32 accumulation, applies ReLU, head weights and the head sum in registers,
and appends scores at or above a per-query threshold into a candidate buffer with warp-aggregated atomics. Exact
radix refinement runs on the buffer until the cell budget reaches 2,048. No TMA, clusters or wgmma.

Expected effect: if most of the ~61 s is GEMM and score traffic, 900K prefill falls from 148.5 s to ~95–110 s, about
8,200–9,500 t/s. Scratch memory stops scaling with N.

Pilot and gate: profile the 900K prefill with nsys and ncu, splitting the scoring kernels, top-k, prompt attention,
GDN and MoE, with DRAM bytes for top-k, and confirm which scoring kernel runs. Go if the score and top-k kernels
exceed ~25% of prefill. Unit test the fused selector against the unfused radix output at equal score precision.

### 3. Indexer key precision and storage

Pooled indexer keys are FP32, 512 B per block per layer. At 1M that is 1.25 GiB of VRAM; decode reads ~1.15 GB per
token over 10 layers (~1.1 ms if not L2-resident). `qsa.hpp` defers INT8 keys to "Phase 3" pending a flip study that
does not exist.

- DeepSeek-V3.2 says its indexer "can be implemented in FP8" and selects top-2048, with no published flip or recall
  comparison. vLLM stores DSA indexer keys in FP8 with per-block scales. We found no paper that reports selection
  flips or recall for a learned indexer below FP32 or BF16.
- The indirect evidence favors INT8 over FP8 for dot-product fidelity: SageAttention measures per-token QK cosine of
  99.54% for INT8 against 92.83% for E4M3 (diffusion data, RTX 4090). INT8 accumulation is integer.
- Baseline for interpreting flips: DeepSeek-V3.2-Exp's indexer top-k overlaps exact-attention top-k only ~60% on 128K
  HELMET. The selector is already approximate, so only flips that move attention mass matter.

Expected effect: FP16 keys halve VRAM and reads (0.63 GiB, ~0.58 GB per token); INT8 or FP8 with per-key scales cut
them to ~0.33 GiB and ~0.30 GB per token, saving ~0.8 ms per decode token at 900K and returning ~0.9 GiB to experts.

Pilot and gate: on real documents at 32K, 262K and 900K, per QSA layer, compare FP32, FP16, INT8-per-key and
E4M3-per-key against FP64 scores. Measure cell-weighted recall of the FP64 top-2048, selected attention mass recall,
and output KLD conditioned on flips. Go for a precision if mass recall stays at 99.5% or more at 900K and the
conditioned KLD delta is inside the depth-matched margin.

### 4. Decode-path selection

The per-token decode path scores per row, then runs `topk_kernel`, 32 bit-serial passes over every cell. The header
calls it "a large share of a decode token". The prompt path already selects at block level.

Technique: move decode onto the block-level path (4× fewer candidates, tensor-core scoring), seed the exact threshold
from the previous token's selected-score range (GVR's secant search finishes in one iteration 67.6% of the time and is
exact, 1.88× average over radix on real decode data, B200), and score the nine verify queries of `--spec 8` in one
pass over each key tile. Do not reuse selections directly: at ~44% exact overlap that is lossy.

Gate: time the decode selection kernels at 262K and 900K under spec 8. Go if they exceed ~10% of the token.

### 5. Prompt attention kernel efficiency

`qsa_prompt_attn` runs one CTA per (query, KV head), pads G = 8 heads to 16 MMA rows, and gathers its own 2,048 cells
per query, about 2 TB of gathers per layer at 900K before L2 reuse.

Technique:

- A query-pair union: two adjacent queries fill 16 rows, iterate the union of their selections, and mask non-members
  per row. Exact, and LiteDSA reports 1.34× end-to-end at 1M prefill (B200).
- INT8 QK directly on stored int8 K codes, with two s8 k32 MMAs per 64-channel group and FP32 rescale.
- PV with an FP16 accumulator flushed to FP32 every one or two MMAs, matching SageAttention's worst-case FP32
  accuracy; the FP16-to-FP16 rate is ~2× FP16-to-FP32 on the 4090.
- FP8 PV only for k8v4's Q4 values, behind range limits, lowest priority.

Gate: log Jaccard(sel(t), sel(t+1)) per QSA layer at 32K, 262K and 900K. Go for the union kernel if median Jaccard is
0.4 or more.

### 6. Long-context fidelity detectors

Nothing measures whether selection or GDN state stays faithful past 262K. The depth growth (1.06 against 1.22) is
unlocalized.

- Selection IoU and mass recall of the production top-k against FP64 exact top-k over the same pooled keys, sampled
  at many depths.
- A per-layer ablation that forces FP64 selection in one QSA layer at a time.
- A GDN consistency check: teacher-force the same long sequence through chunked prefill and token-by-token decode,
  compare the 30 FP32 states every 64K, with a 16K FP64 reference. Histogram per-head cumulative log-decay and count
  denormal or zero intermediates.
- Gold/Poison/Benign card probes at 512K and 1M with a dense-calibrated delta.

Gate: IoU of 0.99 or more against FP64 at 900K for the shipped precision; GDN relative error should not grow with
depth beyond the 16K bound times the chunk count.

### 7. MoE prefill scheduling

A3B prefill uses the generic MMQ path. With 8 of 256 experts routed, a 900K prompt gives ~28K rows per expert, but
the scheduling unit is the micro-batch. Token-sorted grouped GEMM on the existing int8 MMQ tile mainly saves launches
and weight reuse. Profile it before ranking it above gap 2.

## Validation plan for 1M

### Statistics

The unit of independence is the document. Every engine-arm comparison should use per-document paired deltas, each arm
scored against the same-weights reference on identical windows, with a t-interval or an exact sign-flip permutation
over documents, and a cluster bootstrap over documents for tail statistics.

- Report the effective sample size from the lag autocorrelation of per-token KLD, truncated with Geyer's initial
  positive sequence, next to every SE.
- Draw windows from distinct long documents (PG19 books, long arXiv papers), not concatenated wikitext-103, which
  reintroduces dependence and cannot fill 262K with distinct text.
- Size the gate from the between-document SD of the delta, which nobody has measured. For a paired two-sided test at
  α = 0.05 and power 0.8, n ≈ 7.84·σ²/Δ². At σ = 0.004, 14 documents detect Δ = 0.003; at 0.006, 32; at 0.010, 88. Run
  a 16-document pilot per depth to estimate σ, then size the gate.
- For a format change, the gate is one-sided non-inferiority. For refactors and `--kv-resident`, bit identity is the
  test, with equivalence testing only where identity is impossible.
- Fix the margin before the run from an external anchor: the depth-matched floor (main against the reference at the
  same depth and documents) and a downstream flip budget. Never use the candidate's own measurement.
- Add a main-against-main rerun at each depth. It should show zero difference; if not, it supplies the empirical null
  and tests the entropy explanation for the floor mismatch.
- For loops, use 64 or more distinct documents per bucket, 2–4 seeds at the model card's sampling settings, resample
  prompts, and report a Kaplan–Meier onset curve. Gate on continuous metrics (last-256-gram repetition, distinct-4,
  gzip bytes per token) that still discriminate when the binary flag saturates.

### Benchmarks

| Benchmark | Why it stresses QSA at 1M | Cost per arm (estimate) |
|---|---|---|
| OpenAI-MRCR, 2/4/8 needles | Bins to 1,048,576, 100 samples per bin, each sample an independent document | 1.5–2.5 h pilot; 1M prefill ~165 s at 6,062 t/s |
| RULER with `--haystack` on real text | Removes the trivial noise haystack; multi-key, multi-value and variable tracking are where sparse attention fails first | 1–2 h per length |
| BABILong qa2/qa3 | Multi-fact reasoning in PG19 text | ~1 h |
| NoLiMa-style probe | Non-literal retrieval | ~1 h |
| Gold/Poison/Benign probes | Detects selection effects that aggregates cancel | ~1 h |
| Selection IoU against FP64 | Direct measure of the indexer at depth | Free with the runs above |
| `kv_resident_identity` | Correctness of streaming | Per gap 1 |
| MTP acceptance on natural text | Filler inflates acceptance | Free with the runs above |

Published evaluation of a learned DSA-style indexer above 128K on non-literal or aggregation tasks does not exist;
QSA's behavior at 2,048 of ~262K blocks is new territory. Synthetic recall does not predict downstream performance,
so a NIAH result is not enough.

## Open questions

| Item | Status | How to resolve |
|---|---|---|
| The PR's "≈10.7 GiB" k8v4 KV against 7.97 GiB of cells | Cells plus FP32 indexer keys are 9.22 GiB; adding one more layer gives "10.7" as GB with an 11th attention layer. Unverified | Read `cache_size.cpp`; log the allocator breakdown at 1M |
| 4090 TF32 rate | 89.0 TFLOPS dense m16n8k8 at boost; 3xTF32 ≈ 30 effective (estimate). Which scoring kernel runs at 900K is unknown | ncu on the 900K prefill |
| Cold against warm decode at ~900K | 71 t/s at 48.4% hit from 32 tokens; 110.1 t/s at 766–838K with no hit rate | Report both hit rates; 256 tokens per point |
| `--kv-resident` minimum of 20,480 cells | Unclear if per layer or total | Read `kv_stream.hpp` |
| Resolve copy primitive | Decides 0.12 against ~3.7 ms per token at 13.4% misses | Instrument `kv_stream_resolve` |
| WSL2 pinned ceiling in a 52 GB VM | Undocumented | Allocate 11 GiB mapped; measure |
| QSA step and adjacent-query overlap at 1M | Unmeasured anywhere; GVR data is DSA at 64K | Log from `qsa_block_topk` |
| Half-size int8 KLD at 32K depth | Plausibly lower entropy at depth; unverified | Depth-matched main against reference |
| 5,597 tokens not restored in park/restore | Unexplained in the PR | Ask the contributor |
| Expert-miss cost model | Assumes ~80 GB/s effective CPU reads under WSL2 and ignores MTP amortization | Serve-log hit-rate curves against slots |

Kernel speedups in the sources below were mostly measured on datacenter GPUs (A100, H20, H100, H200, GH200, B200) or
an NPU, and do not transfer one-to-one to an RTX 4090. References with 4090 measurements: SageAttention,
SageAttention2, the Hopper benchmark table, and BitDecoding. None of the numbers here is a run on this card except
where the text says measured.

## Sources

1. DeepSeek-V3.2, arXiv 2512.02556
2. HiSparse, arXiv 2608.07009
3. Guess-Verify-Refine (GVR), arXiv 2604.22312
4. AVSG, arXiv 2609.37538
5. ESS, arXiv 2512.10576
6. InfiniGen, arXiv 2406.19707
7. VAMP, arXiv 2609.13537
8. MoE-CORE, arXiv 2610.01950
9. HOBBIT, arXiv 2411.01433
10. NOSA, arXiv 2510.13602
11. LiteTopK, arXiv 2607.11976
12. Sample-Guided Exact Top-K, arXiv 2609.08450
13. StreamIndex, arXiv 2605.02568
14. AttnEx, arXiv 2612.01233
15. LongCat Sparse Attention, arXiv 2608.01662
16. IndexCache, arXiv 2603.12201
17. Native Sparse Attention, arXiv 2502.11089
18. Flash Sparse Attention, arXiv 2508.18224
19. SageAttention, arXiv 2410.02367
20. SageAttention2, arXiv 2411.10958
21. SageAttention2++, arXiv 2505.21136
22. Accurate Models of NVIDIA Tensor Cores, arXiv 2512.07004
23. Benchmarking and Dissecting the Nvidia Hopper GPU Architecture, arXiv 2402.13499 (Table VII, 4090 mma rates)
24. BitDecoding, arXiv 2503.18773
25. Native Top-k Sparse Attention study, arXiv 2512.03494
26. MISA, arXiv 2605.07363
27. The Sparse Frontier, arXiv 2504.17768
28. Counterfactual selectivity audit, arXiv 2608.01676
29. NoLiMa, arXiv 2502.05167
30. Retrieval and Multi-Hop Reasoning in 1M-Token Context Windows, arXiv 2605.02173
31. Michelangelo, arXiv 2409.12640
32. BABILong, arXiv 2406.10149
33. HELMET, arXiv 2410.02694
34. LOFT, arXiv 2406.13121
35. Adding Error Bars to Evals, arXiv 2411.00640
36. Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints, arXiv 2503.01747
37. Gated Delta Networks, arXiv 2412.06464
38. MiniMax-M1, arXiv 2506.13585
39. Far, Not Just Long, arXiv 2612.03576
40. MagicDec, arXiv 2408.11049
41. Cloud-Grade SLOs for Local MoE Inference, arXiv 2606.10493
42. OpenAI MRCR dataset card
43. vLLM blog, DeepSeek-V3.2-Exp in vLLM (2025-09-29); DeepGEMM README
44. NVIDIA TensorRT-LLM tech blog 21, Temporal Correlation Meets Sparse Attention
45. CUDA on WSL User Guide 13.2.2
46. NVIDIA Developer Forums, pinned-memory limit on Windows and `cudaHostRegister` on WSL2
47. CUDA Graph constraints
48. Künsch (1989), the jackknife and the bootstrap for stationary observations
49. Lakens (2017), equivalence tests
