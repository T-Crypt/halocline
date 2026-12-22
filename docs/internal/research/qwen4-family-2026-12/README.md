# Qwen4 family preview: sparse and dense on sm_89

Research session of 2026-12-09, checked against `main` at `ada2bcb` (PR 61's research folder merged since as
[`../qwen4-a3b-plans-2026-12/`](../qwen4-a3b-plans-2026-12/README.md)) and [PR 62](https://github.com/T-Crypt/halocline/pull/62).
No GPU run backs this page.

| File | What |
| --- | --- |
| this page | the family report: public record on Qwen4-27B and Qwen4-Flash, the three models on `main`, claim ledger, day-0 changes, ranked work, pilots |
| [`carbon-family-review.md`](carbon-family-review.md) | the review of the last external research round |
| [`appendix/carbon-family-round.md`](appendix/carbon-family-round.md) | that round, verbatim. **Unverified external draft with known defects. Not a plan.** |

## Verdict

Qwen4-27B will run on the qwen4exp spine with no experts and no n-gram table, so its real proxy is qwen4exp at `n_expert = 0`, not the `src/dense` path that serves Qwen3.8-27B today. Five findings change the plan:

1. **The dense Qwen4 has no PLE.** The merged transformers code (`modular_qwen4.py`, PR #51678) deletes `ple_layer_ids`, `ple_embed_dim` and every n-gram field, and the dense decoder layer deletes `self.ple`. `docs/qwen4-27b.md` predicts an engram table from an operator note of 2026-12-06. The code wins until the checkpoint says otherwise. Code tier, not config tier: a released `config.json` cannot add a module the class deleted.
2. **The 27B indexer may be 4x wider per layer than the A3B's.** The dense class defaults to 16 indexer heads of 256 dims. The released A3B config uses 4 of 128. The engine pins `idx_dim 128` and 4 heads (`native_qsa_indexer.hpp`, `qsa.hpp`). If the 27B ships the default, fp32 pooled keys cost 1 GiB at 262,144 tokens and 4 GiB at 1,048,576 (*arithmetic*, 16 QSA layers), and reading them is about 1 ms a token at 262K (*estimate*).
3. **QSA makes the dense q4_0 KV default unnecessary.** A query reads at most 2,051 cells a layer, and `--kv-resident` already streams the rest from pinned RAM with output byte-identical. The dense model needs no RAM for experts, so int8 KV at 262K (8.25 GiB host mirror, *arithmetic*) fits. That removes the +0.0011 mean KLD the q4_0 profile pays over K8V4 (`evals/2026-11-18/halocline-long-context`). It is the largest quality lever on the dense side, and the code path is testable today on A3B.
   *Note 2026-12-09:* "byte-identical" was stated before any run. Pilot F3's first run on the A3B (int8, 249,752
   tokens, R = 20,480 / 65,536 / 131,072) was byte-identical only with the expert placement pinned (`--expert-cache
   4600 --adapt-swaps 0`, 12/12 probes per arm); with `--expert-cache auto` no probe matched, because the freed VRAM
   changes which experts the GPU computes (`evals/2026-12-09/a3b-kv-resident-identity`). Streaming itself is
   arithmetic-neutral on the A3B. The dense streaming path and the int8-streaming 27B default are still unmeasured and
   wait for their own run.
4. **Flash-Next's 0.08195 has never been split into floor and removable error.** On A3B, 0.0175 of 0.0216 is an arithmetic floor that any batch-shape change produces (`evals/2026-12-07/a3b-q8kxl-same-weights`). Flash-Next has more routers (48 layers, top-10 of 512). One llama.cpp same-weights run tells how much of its distance the engine can still remove.
5. **Qwen4-Flash has a name and nothing else.** Alibaba named it at Apsara on 2026-09-22. No config, checkpoint, transformers class or engine PR names it. Flash work today means improving Flash-Next and keeping the shape check generic.

Every number below names its eval, its source, or a label: *measured* (an eval in the repo), *arithmetic* (derived from a published shape), *estimate*, or *unmeasured*.

## Questions that would change the plan

The plan below assumes the answer in brackets for each.

1. **Which tier is the 27B target, UD-Q4_K_XL or UD-Q5_K_XL?** Q5 (21.0 GB on Qwen3.8) only fits if KV leaves the card, which QSA streaming now allows. (Assumed: Q4_K_XL on day one, Q5_K_XL measured next.)
2. **Is int8 KV with streaming acceptable as the dense default if decode at 262K drops?** Standing order 7 says quality wins. The cost is unmeasured. (Assumed: yes, with the speed recorded.)
3. **Which sparse tier carries the Flash family?** Flash-Next is UD-IQ4_XS because 93.7 GB fills VRAM plus RAM, with about 4 GiB of RAM free (`FINDINGS.md`). A larger tier needs SSD experts. (Assumed: IQ4_XS stays, and work goes to the removable part of its error.)
4. **Should the gate track the served path or the batch path?** The gate scores T = 3 windows; the server runs `--spec 8`. (Assumed: the served path, per PR 62's width-invariance gate.)
5. **Does the operator source for a 27B n-gram table outrank the transformers code?** (Assumed: no, until a checkpoint ships.)

## Public record on Qwen4-27B and Qwen4-Flash

No Qwen4-27B or Qwen4-Flash weights, card or config are public as of 2026-12-09. The merged transformers code is the strongest source on the 27B. Every link below was opened on 2026-12-09. Tiers: **code** (merged or open source code read directly), **official** (Qwen, HF or engine maintainers), **report** (third party), **rumor** (unsourced or contradicted).

### Engine and library PRs

| Link | State | What it shows | Tier |
| --- | --- | --- | --- |
| [transformers #51678](https://github.com/huggingface/transformers/pull/51678) "Add qwen4" | merged 2026-12-03 (e5f7ee3) | Adds `qwen4` (dense) and `qwen4_moe`. Dense reuses Qwen4-Exp blocks, deletes experts and PLE, keeps GDN, QSA (`indexed_attention`) and the 4-stream gated residual. The comment "The real checkpoint contains full_attention entries for layers that are actually using an indexer" implies the authors had a checkpoint | code |
| [transformers #48337](https://github.com/huggingface/transformers/pull/48337) | merged 2026-08-26 | `qwen4_exp` (Flash-Next) | code |
| [llama.cpp #33626](https://github.com/ggml-org/llama.cpp/pull/33626) "model: qwen4" | merged 2026-12-03 (74e7f44) | Matches transformers #51678. `llama-arch.cpp` on master has one Qwen4 arch, `qwen4exp`, so dense and MoE Qwen4 GGUFs will both say `qwen4exp` (*inference from the arch table*) | code |
| [llama.cpp #27739](https://github.com/ggml-org/llama.cpp/pull/27739) | superseded by #27742 | First Qwen4-Exp port; PLE table on CPU with `-ot` | code |
| [llama.cpp issue #31072](https://github.com/ggml-org/llama.cpp/issues/31072) | open | Community comparison: 27B on the Qwen3.8-27B backbone, hc rank 320, sigmoid output gate, FFN "likely 14,336" | report |
| [vLLM #71659](https://github.com/vllm-project/vllm/pull/71659) "Add Qwen4 MoE" | draft, 2026-12-03 | MoE only, NVFP4 KV for QSA layers; no dense class | code |
| [vLLM #61607](https://github.com/vllm-project/vllm/pull/61607) | open, needs rebase | Qwen4Exp on XPU | code |
| [SGLang #46191](https://github.com/sgl-project/sglang/pull/46191) HiSparse | open | Host KV tier for QSA; 2.2 ms a token of host reads at 262K on 2x L20 (their measurement, Flash-Next NVFP4) | code |
| [SGLang #39614](https://github.com/sgl-project/sglang/pull/39614) | state not shown | fp8 indexer cache; bf16 default; GSM8K 97.80 vs 97.65 on Flash-Next | code |
| SGLang #55182 | named by the [SGLang A3B cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) as the day-0 source | not opened directly | official |
| analytics-zoo vllm-xpu-kernels #22 | merged per [satyajit.si](https://ai.satyajit.si/articles/qwen4-27b-vllm-xpu) | "Qwen4-27B dense" kernel tuning; H5120 visible; heads and FFN inferred from Qwen3.8-27B | report |

### What the 27B shape is

| Key | Released A3B ([config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)) | Dense `qwen4` class default | Expected 27B | Basis |
| --- | --- | --- | --- | --- |
| hidden / layers | 2048 / 40 | 2048 / 40 | 5120 / 64 | Qwen3.8-27B; XPU PR H5120 (report) |
| layer pattern | 3 GDN : 1 QSA | 3 GDN : 1 QSA | 48 GDN + 16 QSA | default interval 4 |
| attention heads / KV / dim | 16 / 2 / 256 | 16 / 2 / 256 | 24 / 4 / 256 | Qwen3.8-27B |
| indexer heads / dim | **4 / 128** | **16 / 256** | unknown: 4/128 or 16/256 | the MoE class defaults to 4 heads; the dense class alone changed it to 16 |
| indexer budget / block | 2048 / 4 | 2048 / 4 | 2048 / 4 | both |
| hc count / low rank | 4 / 256 | 4 / 320 | 4 / 320 or 640 | 320 = class default and #31072; 640 = OpenVINO, cited in `docs/qwen4-27b.md` |
| PLE / n-gram | layer 2, 16 heads, 10M base | **deleted** | none | code |
| output gate | sigmoid | sigmoid or silu | sigmoid | #31072, A3B |
| FFN | 256 experts x 512 + shared | dense SwiGLU 12,288 | 17,408 or 14,336 | Qwen3.8-27B vs #31072 |
| GDN value heads | 32 | 32 | 48 | Qwen3.8-27B |
| MTP | 1 layer, `mtp.hybrid` | no MTP config field; `mtp.*` ignored on load | unknown | code |
| context | 1,048,576 | 32,768 default | 1,048,576 | family so far |

### Qwen4-Flash

- Named on the Apsara slide on 2026-09-22 with Max, Plus and an open 27B ([llmlearner](https://llmlearner.com/models/qwen4-flash), report).
- Qwen Code PR #15762 gives `qwen4` model ids a 1M-token client fallback. A client default, not a spec (report).
- The [HF Qwen4 blog](https://huggingface.co/blog/qwen4) calls Flash-Next an "architectural preview". It names no Flash release (official).
- No transformers, vLLM, SGLang or llama.cpp code names a Qwen4-Flash. The `qwen4_moe` class already covers a Flash-Next-shaped MoE (512 experts, top-10 defaults).
- **Rumor:** 53 "Qwen4-27B" HF uploads from other accounts (counted by [stealthmodels](https://stealthmodels.com/qwen-4)) and the `gxunda/Qwen4-27B-Upcycle-PLE` repo. None are Qwen's.

### Facts from the A3B release that bear on the family

- vLLM's [release post](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md) says "The model is trained for an NVFP4 KV cache" and lists NVFP4 KV on SM89. Alibaba's card is silent. Unverified.
- The same post: with batch invariance off, 97.8% of generated tokens (4,005 of 4,096) diverge between rollout and trainer.
- SGLang runs the GDN state in BF16 (`--mamba-ssm-dtype bfloat16`). Halocline keeps it in fp32.
- [Unsloth](https://unsloth.ai/docs/models/qwen4): a Q8_0 engram cuts UD-Q4_K_XL mean KLD from 0.0375 to 0.0352; BF16 adds nothing over Q8_0. MTP acceptance 0.89 / 0.68 / 0.48-0.51 at depth 1 / 2 / 3.

## The three models on main

The A3B is the only Qwen4 checkpoint the engine serves; Flash-Next and Qwen3.8-27B are proxies that need their own work, not just placeholders. All numbers are the 100-chunk wikitext-2 gate against BF16 unless marked.

| | Qwen3.8-Flash-Next (sparse, proxy for Qwen4-Flash) | Qwen4-35B-A3B (sparse, released) | Qwen3.8-27B (dense, proxy for Qwen4-27B) |
| --- | --- | --- | --- |
| Engine path | `qwen4exp`, Flash-Next shape | `qwen4exp`, A3B shape | `src/dense` (qwen35 converter); **not** the path the 27B will use |
| Pack | UD-IQ4_XS, 93.7 GB; 18.2 GiB experts in VRAM, up to 41.3 GiB pinned | UD-Q8_K_XL default; Q6_K_XL, IQ4_XS | UD-Q4_K_XL, 17.7 GB |
| Mean KLD / top-1 | 0.08195 / 90.45% (`halocline-kv-kld`) | 0.02164 / 93.98% (`a3b-q8kxl-kld`) | 0.00582 / 96.67% (`halocline-dense-quality`) |
| Known floor | **unmeasured** | about 0.0175 from any arithmetic change, 5.5% top-1 flips (`a3b-q8kxl-same-weights`) | none seen; at llama.cpp parity (0.00573) |
| Removable error | unknown; the weight share is not isolated (KV spread is 0.0065) | about 0.004 above the floor | small; Q1 to Q3 levers open (roadmap) |
| KV at short context | int8 1,056 B a cell; fp16 within noise (+0.00035 [-0.00061, +0.00131]) | int8; +0.001073 over fp16, z 2.51 (per-window 2026-12-22: SE 0.000508, z 2.11, 95% [+0.00008, +0.00207]) | int8 2,112 B a cell |
| KV at 262K | int8; k8v4 +0.0043, q4_0 +0.0065 at 512 tokens | int8, all IQ4_XS experts resident; Q8_K_XL keeps 56% of slots | **q4_0** (`--long-context`), +0.00112 / +0.00116 / +0.00108 over K8V4 at 65K / 140K / 174K |
| KV beyond 262K | native 262,144 | int8 at 500K keeps 86% of IQ4_XS experts, 119.0 tok/s (`qwen4-a3b-kv`); 1M unmeasured | native 262,144; K8V4 caps at 175,616 |
| Depth quality | needles at 36K and 137K only; no depth KLD | 12-probe KL at 250K only (not KLD to BF16) | depth KLD to 174,080 measured |
| Attention | 12 QSA layers; selection exact-dense below 2,051 cells | 10 QSA layers | 16 full gated-attention layers; no selection |
| Drafting | MTP, `--spec 8` | MTP; DFlash2 not ported | MTP + DFlash 2 block drafter |
| Decode | 131.8 / 264.6 / 133.7 tok/s fixtures (standing order 3) | 177.8 tok/s served reply (`qwen4-a3b-first-light`) | 81.5 / 74.0 / 63.5 prose at short / 36K / 137K on the 262K profile (`halocline-w22`) |
| Open quality gaps | 195 `hc_*` Q8_0 to BF16 cast; CPU AVX2 experts' arithmetic vs GPU not shown equal on the KLD gate; engram type in the pack unchecked | routing floor; BF16 `hc8_down`; QSA never exercised by the gate; verify width T = 3 vs served 8 | BF16 residual (Q1); fp16 activation scales (Q2); `ssm_alpha`/`ssm_beta` rounded Q8_0 to BF16 (Q3); q4_0 KV |

### What carries over from the A3B work

| A3B item (PR 61, PR 62) | Flash-Next | Qwen4-27B | Qwen3.8-27B |
| --- | --- | --- | --- |
| Routing-flip pilot and route replay | yes: more routers, likely a larger floor | no routers | no |
| Depth KLD past 2,051 (PR 62) | yes, same geometry rule | yes; QSA selection flips are the dense model's new discontinuity | partly: depth KLD exists, no selection to test |
| Width-invariance gate | yes | yes | yes (MMVQ to MMQ switch past 5 rows) |
| Rotated int8 K at 1,056 B | yes, same cell | yes; cell is 2,112 B at 4 KV heads | already ships H256-rotated q4_0 |
| `--kv-resident` at depth | yes | **yes, and it replaces q4_0** | no gain: full attention reads every cell |
| DFlash2 port | no public Flash-Next drafter found | wait for weights | already has one |
| Grouped MoE prefill | yes, larger win (512 experts) | no experts | no |
| Native BF16 `hc8_down`, hc read at new widths | `fused_gr` is built for 2560 | needed at 5120, rank 320 or 640 | no hc |

One finding cuts across both proxies. The 27B's discontinuities are QSA selections, not routers, so the A3B and Flash-Next are the only real-weight proxies for the 27B's long-context behaviour. Qwen3.8-27B proxies its GDN, FFN and head kernels at 5120 and sets the quality bar.

## Claim ledger

Each row is a hypothesis one run can kill. F1 to F7 are new; A3B rows H1 to H8 stand as written in PR 61's `quality-floor.md`.

| # | Model | Hypothesis | Refuted by | Main confound |
| --- | --- | --- | --- | --- |
| F1 | Flash-Next | More than half of the 0.08195 is an arithmetic floor: llama.cpp scoring the same UD-IQ4_XS GGUF against its own base at `-ub 1` costs over 0.04 | the same-weights run lands under 0.02 | IQ4_XS error is large enough to move positions on its own; stratify by base entropy and top-1 margin as for A3B |
| F2 | Flash-Next | The CPU AVX2 expert path changes output relative to the GPU MMQ path for the same expert | KLD with every streamed expert forced to the GPU (smaller context, same positions) equals the default run row for row | expert placement also changes which experts are cached; pin `--adapt-swaps 0` |
| F3 | Qwen4-27B on A3B code | int8 KV streamed from RAM at 262K gives byte-identical rows to int8 fully resident, and lower depth KLD than q4_0 by about 0.001 | `rows.tsv` differ, or the gap is inside the paired interval | the A3B has 10 QSA layers and 2 KV heads; the 27B cell and miss rate scale differently |
| F4 | Qwen4-27B | A low-precision indexer pass plus an fp32 rescore of the blocks near the 512th score selects exactly the fp32 top-512 | any selection differs from fp32 on the depth corpus | the error bound must cover the indexer's whole score function, not only the dot product |
| F5 | all QSA models | Past 2,051 cells, selection flips carry a measurable share of depth KLD | forced-dense vs selected at 32K shows identical KLD | forced-dense changes the attention too; compare against llama.cpp's own dense-vs-QSA divergence (3% of positions at 8K, llama.cpp #27742) |
| F6 | Qwen3.8-27B | An fp32 residual (Q1) lowers mean KLD by a paired, nonzero amount | paired interval holds zero | at 0.00582 and llama.cpp parity, the effect may be below the gate's resolution; report p99 too |
| F7 | all three | Exact Q8_0 GDN gates (Q3) lower KLD on every model that rounds them | paired interval holds zero on all three | the A3B floor hides any gain under 0.0175; use #43's per-layer fp64 reference there |

H5 from PR 61 (NVFP4-grid KV beats q4_0 at the same bytes because Qwen4 trained for it) matters most to the dense model, which serves 4-bit KV today. It stays untested, and the only source is vLLM's post.

## Changes to make now for a lossless day-0 landing

The goal is that a Qwen4-27B or Qwen4-Flash GGUF converts, passes parity and scores against a same-day BF16 base within hours, with no format the GGUF does not already carry.

### Pack check and geometry

1. **Read every Qwen4 key llama.cpp writes, and refuse what the build cannot run.** `meta.hpp` reads indexer `head_count` and `key_length` only. llama.cpp also writes `indexer.top_k`, `block_size`, `local_blocks`, `types`, `kpool`, `kpool_select_tail`, `source_layers` and two `candidate_*` keys, plus `hyper_connection.sinkhorn_iterations`, `epsilon`, `magnitude`, `single_pass` and the `ple.*` set. Any of these that differs from the compiled constant must refuse the pack by name. Today a pack with a different `top_k` or `block_size` would load and run with the compiled 2,048 and 4.
2. **Make `expert_count` optional and add `n_expert == 0`.** It is `required` in `read_geometry`, so a dense GGUF is refused before any shape check. Then the port plan's step 2 (`ffn_gate`/`up`/`down` on the shared-expert SwiGLU without its sigmoid gate). `adapter.cpp:28` also names every non-A3B shape "Qwen3.8-Flash-Next".
3. **Make PLE optional.** Every qwen4exp path assumes a PLE layer. Expect none on the dense model.
4. **Template the indexer on heads and dim.** `native_qsa_indexer`, `qsa_select`, `qsa_seg` and the pooled-key buffers fix 4 x 128. Instantiate 16 x 256 now, with a CPU parity test, so either shape loads.
5. **Template hc read and fused gated residual on (N, LR).** `hc_read_ada.cu` (`kMaxLR 320`), `fused_gr.cu` and `hc_fused_ada.cu` (N 2560, LR 320): add 5120 x 320 and 5120 x 640.
6. **Output gate type.** Read sigmoid vs silu from the pack; refuse silu until a kernel exists.
7. **QSA query group 6** (24 / 4) in `qsa_dec_attn.cu`, and heads at width 5120 for Q6_K and Q8_0.
8. **Synthetic packs** from `tools/synth_qwen4exp.py` at both candidate 27B shapes (indexer 4 x 128 and 16 x 256; hc rank 320 and 640). Run the whole decode and prompt path against the CPU reference. Flash-Next and A3B SASS must stay unchanged (`gates/`).

### Quality on every Qwen4 model

9. **int8 KV with `--kv-resident` as the dense default design.** Size the 27B plan on int8 KV in pinned RAM (8.25 GiB at 262K, 33 GiB at 1M, *arithmetic* at 16 layers x 2,112 B) with a VRAM pool. Prove the mechanism now on A3B (PR 61 item 5) and on Flash-Next. Keep q4_0 as the fallback flag, not the default.
10. **fp32 pooled indexer keys stay.** vLLM and SGLang store them in fp8 or bf16. That changes selection, so it is lossy here. If the 27B's 16 x 256 indexer makes them too large, use the certified rescore below rather than a lower format.
11. **Exact Q8_0 GDN gates (Q3).** `gdn_window.cu` is shared and already takes 5120, so this one change serves Qwen3.8-27B now, the A3B, Flash-Next and the 27B.
12. **Native reads of the `hc_*` tensors.** On Q8_0 sources hc8 equals the GGUF value for value (`evals/2026-12-05/hc-cast`). Where a BF16 copy is read directly (`fused_gr` on Flash-Next), it is a rounding of the Q8_0 value. Check which read Flash-Next serves, and drop `--compat-bf16` where the hc8 path covers it. For BF16 sources (Q8_K_XL), finish the BF16 `hc8_down`.
13. **Generic MTP layer.** The A3B drafter blob layout is A3B-specific (`kA3BKernelsReady` note). Make it shape-driven so a 27B or Flash MTP head loads on day one.

### Release-day script

14. Extend `tools/day0_formats.py` to diff the GGUF header against both synthetic shapes and print the first refusing key. Build the BF16 base and the depth bases (32K, 131K, 261,631) the same day. Score Q4_K_XL and Q5_K_XL at int8-streamed and q4_0 KV, paired.

### Mechanism: the certified indexer rescore

If the 27B ships a 16 x 256 indexer, reading fp32 pooled keys is the dominant decode cost at depth (about 1 GiB a token at 262K). A lossless way to halve it:

- Keep a bf16 copy of the pooled keys in VRAM and the fp32 copy in pinned RAM.
- Score every block from bf16 with an fp32 accumulator, and bound each score's error by |q| times the per-block bf16 rounding bound (computable per block at write time).
- Let s512 be the 512th coarse score. A block whose interval lies wholly above s512 is in; wholly below, out. Rescore only the blocks whose interval straddles s512, from fp32 keys fetched over PCIe.
- The result equals the fp32 top-512, ties included, if the bound is valid. The bound has to cover the whole score function (per-head weights, any ReLU), which is the risk. Expected band size and speed: *unmeasured*.

This is the same certify-then-fall-back structure as exact top-k with a guard band. No paper on QSA does it, as far as this search found.

## Ranked work across the family

Quality items first, ordered by how much removable KLD they reach and how many models they serve. Performance items follow, all lossless (byte-identical rows, or fp64 parity plus the paired depth gate at +0.00000). Effects are *unmeasured* unless an eval is named.

### Quality

| Rank | Item | Models | Why here | Gate to start |
| --- | --- | --- | --- | --- |
| Q1 | Long-context gate (PR 62) run and calibrated on all three, plus Qwen3.8-27B through `src/dense` | all | every item below is invisible to the 512-token gate | none; measurement only |
| Q2 | Same-weights floor and routing-flip split on Flash-Next (F1), next to PR 61's A3B pilot | Flash-Next, A3B | 0.082 is the largest number in the family, and nobody knows how much is removable | none; llama.cpp only, about an hour of card time (*estimate*) |
| Q3 | int8 KV with `--kv-resident` replacing q4_0 for the dense Qwen4 (F3) | Qwen4-27B; proven on A3B and Flash-Next | removes the measured +0.0011 the dense default pays; the only measured lossy step left on the dense path | bit-identity of streamed vs resident on A3B |
| Q4 | Day-0 geometry work (changes 1 to 8 above) | Qwen4-27B, Qwen4-Flash | a refused pack on release day costs days; a mis-read key costs quality silently | none; synthetic packs and CPU parity |
| Q5 | Exact Q8_0 GDN gates (F7) | all four, through shared `gdn_window.cu` | the one rounding on the dense path; shared code | paired gate on Qwen3.8-27B, where no floor hides it |
| Q6 | Native `hc_*` reads; BF16 `hc8_down` | Flash-Next, A3B Q8_K_XL, Qwen4-27B | hc8 adds 0.68 to 0.81% relative error on BF16 sources (`hc-cast`) | #43's per-layer fp64 reference |
| Q7 | CPU vs GPU expert arithmetic on Flash-Next (F2) | Flash-Next | A3B shows CPU experts alone cost about 0.0173 in llama.cpp; Halocline's claim that placement changes no text has a greedy-identity test, not a KLD one | Q2's result |
| Q8 | fp32 residual on `src/dense` (F6) | Qwen3.8-27B only | proxy-only; does not carry to the 27B, which runs the 4-stream gated residual | paired gate |
| Q9 | Q8_0 engram for IQ4 packs | A3B IQ4_XS; not Flash-Next (no RAM left for a larger table) | Unsloth: 0.0375 to 0.0352 on Q4_K_XL; not on wikitext-2 | PR 61's A9 arm |
| Q10 | Rotated int8 K at the same cell size | A3B, Flash-Next, Qwen4-27B | small at 512 tokens (+0.00107 is the whole int8 cost); may matter at depth | PR 61's real-dump pilot |

### Performance

| Rank | Item | Models | Why here | Gate to start |
| --- | --- | --- | --- | --- |
| P1 | Certified indexer rescore (F4) | Qwen4-27B if 16 x 256; all QSA models at 1M | fp32 pooled-key reads grow with context and dominate decode at depth (*arithmetic*) | profile the indexer's share of decode at 262K on A3B first |
| P2 | Miss-path cost of `--kv-resident` at 262K to 1M | Qwen4-27B, A3B | decides whether Q3 costs decode; SGLang measured 2.2 ms a token of host reads at 262K on its own design | Q3's identity check |
| P3 | Few-row MMQ for verify windows (llama.cpp #31533, roadmap S2) | all | verify windows of 6 to 16 rows fall off the GEMV path past 5 rows | GPU suite plus gate |
| P4 | DFlash2 on A3B | A3B | the dense path already has the drafter | t_verify(T) profile; 15% predicted gain on 2 of 3 fixtures |
| P5 | Grouped token-sorted MoE prefill | A3B, Flash-Next | A3B's fused prompt-expert kernels are gated off | profile at 16K shows experts dominate |
| P6 | Unrolled verify at 5120, QSA group 6 tuning | Qwen4-27B | the generic path is correct; this is speed | after Q4 |

Two items from earlier plans drop down. DMTP needs training (arXiv 2611.37561) and has no Qwen4 weights. FP8 KV after rotation loses to int8 on synthetic data (`evals/2026-12-09/kv-fp8-vs-int8-synthetic`).

## Failure modes

| Failure | How it shows | Early test |
| --- | --- | --- |
| The 27B ships a shape neither synthetic pack covers (FFN 14,336, a third indexer width, PLE after all) | pack refused on day one | the pack check names every differing key; template every width that has two candidates |
| A new indexer key is ignored | the pack loads and selects with the wrong `top_k` or block size; KLD rises at depth only | change 1; a synthetic pack with `top_k` 1024 must be refused |
| KV streaming costs more decode than the quality is worth | 262K decode falls well under the q4_0 profile | P2 before the default changes; standing order 7 says quality wins, but the number must be on record |
| The streaming miss list sits on the critical path | each QSA layer's selection exists only after its indexer runs, so misses cannot hide behind GDN layers (PR 61 review) | profile `kv_stream_resolve` per layer at 262K |
| The floor hides regressions on sparse models | a lossy kernel scores inside 0.0175 on A3B, or inside an unknown floor on Flash-Next | Q2 measures Flash-Next's floor; #43's fp64 per-layer reference catches smooth error |
| The gate certifies a path nobody serves | T = 3 gate vs `--spec 8` served | PR 62's width-invariance gate on all three |
| Proxy work does not carry | fp32 residual and other `src/dense` work never reaches the 27B | rank shared-kernel work above `src/dense`-only work (done above) |
| Certified rescore bound is wrong | a selection differs from fp32 on rare positions | compare against fp32 selection on every position of the depth corpus before use; any mismatch kills it |
| vLLM's NVFP4 claim leads to a 4-bit KV default | KLD looks fine at 512 tokens and drifts at depth | H5 runs only through the depth gate, never on the 512-token gate |
| Host memory pressure on Flash-Next | prompt rates fall 30 to 40%, OOM kill (`FINDINGS.md`) | record free RAM in every Flash-Next run |

## Next step: two pilots, one card evening

Run these before any engine change. Neither needs new Halocline code.

1. **Flash-Next same-weights floor (F1).** llama.cpp at the base's commit (`436f6f89e`) on the UD-IQ4_XS GGUF: write a base at `-b 8192 -ub 8192`, then score it at `-ub 1`, over the same 100 chunks. Dump per-layer top-10 ids if the flag exists at that commit.
    - Floor over 0.04: most of 0.082 is arithmetic. Flash-Next quality work moves to routing (PR 61's flip pilot, replay) and away from weights.
    - Floor under 0.02: the weights or the engine hold most of it. Next: Halocline against the same-weights base, as the A3B eval did.
2. **Streaming identity on A3B (F3).** `evals/2026-12-04/qwen4-a3b-kv/kv_run.sh`, int8 KV, UD-IQ4_XS: `--kv-resident 20480` vs fully resident at 32K and 131K. Pass = byte-identical `rows.tsv`. Record decode and the serve log's hit rate, restarting per arm.
    - Pass: the dense 27B plan sizes on int8 streamed KV, and q4_0 becomes a fallback.
    - Fail: fix streaming before it carries the dense default.

In parallel, with no card: changes 1, 2 and 4 (pack keys, optional `expert_count`, indexer template) and the two synthetic 27B packs.

## Sources

Repository (main `ada2bcb`): `docs/qwen4-27b.md`, `docs/models/*.md`, `docs/precision/qwen38-flash-next.md`, `docs/roadmap.md`, `docs/internal/research/FINDINGS.md`, `src/models/qwen4exp/meta.hpp`, `include/halo/models/qwen4exp/kernels/qsa.hpp`, `native_qsa_indexer.hpp`, `evals/2026-12-05/hc-cast`. [PR 61](https://github.com/T-Crypt/halocline/pull/61) research folder; [PR 62](https://github.com/T-Crypt/halocline/pull/62) `docs/longctx-gates.md`.

Code read directly: transformers `src/transformers/models/qwen4/` and `qwen4_moe/` (`configuration_*`, `modular_*`, `modeling_*`) on main; llama.cpp master `src/llama-arch.cpp`.

Pages opened: transformers #51678, #48337; llama.cpp #33626, #27739, issue #31072; vLLM #71659, #61607, vLLM A3B post; SGLang #46191, #39614, SGLang A3B cookbook; Qwen4-35B-A3B config.json, HF Qwen4 blog, Unsloth Qwen4 guide; reports from llmlearner, stealthmodels, pasqualepillitteri, satyajit.si, orcarouter. URLs as linked above.

arXiv: 2611.37561 (DMTP), 2410.21465 (ShadowKV), 2611.10611 (Detent), 2404.06654 (RULER), 2402.02750 (KIVI), 2401.18079 (KVQuant), 1710.03740 (mixed precision), as cited in PR 61 and PR 62.

Not verified: SGLang #55182 (named by the cookbook, not opened); the analytics-zoo XPU PR (seen through one report); vLLM's NVFP4-training claim.
