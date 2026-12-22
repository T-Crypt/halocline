# Long-context quality gates

One gate set covers the whole Qwen4 family that Halocline serves: Qwen4-Flash, Qwen4-35B-A3B and Qwen4-27B. Qwen4-Flash
and Qwen4-27B have no public weights yet (`docs/roadmap.md`). Their gates run on the stand-ins main serves today,
Qwen3.8-Flash-Next and Qwen3.8-27B, and move to the real packs when those ship. `tools/longctx/profiles.json` holds each
model's depths, KV formats, applicable gates and baselines, and `--profile` selects them. The per-model sections below
say what differs.

The 100-chunk KLD gate scores 512-token chunks with a 256-token prefix. On every model in the family that misses three
things: KV error that grows with depth, the repetition loops long contexts provoke, and retrieval far into the context.
On the two sparse models it also never reaches QSA's selection:
`qsa_selection_width(n_kv) = min(n_kv, idx_top_k + idx_block - 1) = min(n_kv, 2051)`
(`include/halo/models/qwen4exp/kernels/qsa.hpp`; Flash-Next and the A3B share the indexer's top-k 2048 and block 4), so
every position below 2,051 attends every cell.

Every gate compares a candidate with current main on the same positions, prompts and seeds. None is an absolute KLD bar:
each model sits at its own level, and on the A3B any change of arithmetic already costs about 0.0175 at 512 tokens
(`evals/2026-12-07/a3b-q8kxl-same-weights`).

Status, 2026-12-09: the harness is in `tools/longctx/`, unit-tested against a mock engine. **No gate has run on the card
yet.** Every limit marked provisional is a starting value, not a measured one; calibrate it as the calibration section
says before it blocks a merge.

Status, 2026-12-17: the gates have run on all three profiles at their depths. The calibrated values are in
`tools/longctx/thresholds.json` under `profiles`, with the source eval directories in the table under
[Calibrated so far](#calibrated-so-far-2026-12-14). A profile entry lies over the shared limits in the table below;
limits a profile does not list stay provisional.

## The gates

| Gate | Metric | Limit | Why |
|---|---|---|---|
| Depth KLD, lossless | `rows.tsv` at the profile's depths, candidate against main | byte-identical (exact) | A change that claims unchanged output must not move one logit at depth either. Same rule as roadmap order 7. |
| Depth KLD, mean | candidate minus main mean KLD per bucket, paired, one-sided 95% upper bound | <= 0.0011 (provisional) | On the A3B, int8 KV costs +0.001073 over fp16 at 512 tokens (z 2.51, `evals/2026-12-07/a3b-q8kxl-same-weights`). On the 27B, the served 262K profile costs +0.00108 to +0.00116 over K8V4 at depth (`evals/2026-11-18/halocline-long-context`). A change may not cost more than the KV choice main already ships. |
| Depth KLD, tail | candidate p99 minus main p99, per bucket | <= 10% of main's p99 (provisional) | Loops start from rare large errors, not from the mean. A format that clips outliers shows first at the p99. |
| Depth top-1 | paired same-top-1 change, one-sided 95% lower bound | >= -0.25 points (provisional) | The argmax is what greedy and low-temperature decoding emit. |
| Depth growth | KLD(deepest bucket) / KLD(32,768), candidate over main | <= 1.10 (provisional) | KIVI (arXiv:2402.02750) finds a few fixed key channels with very large magnitudes and quantizes keys per channel; KVQuant (arXiv:2401.18079) quantizes keys per channel and pre-RoPE for the same reason. Error from those channels accumulates as the cache grows, so the ratio catches a format that holds at 32K and drifts at 262K. |
| Loops | generations that end in a loop; seq-rep-4; distinct-4 (pooled); candidate KV against the profile's reference KV, same pack, prompts, sampling and seeds | loop rate and seq-rep-4: bootstrap 95% upper bound of the delta <= +0.02; distinct-4 drop <= 0.02 (provisional) | Holtzman et al. (arXiv:1904.09751, Fig. 4): "the probability of a repeated phrase increases with each repetition, creating a positive feedback loop." Xu et al. (arXiv:2206.02369): the more a sentence repeats in the context, the likelier the model continues it. A small logit error late in a long context can start that loop, so the gate counts loops directly. seq-rep-n follows Welleck et al. (arXiv:1908.04319, Eq. 10, n = 4); distinct-n follows Li et al. (arXiv:1510.03055). |
| Retrieval | RULER-style score per depth (single, multi-key, multi-value, multi-query needles; variable tracking), candidate against the reference arm; niah_single at 11 needle depths | mean: bootstrap 95% lower bound of the delta >= -0.02; worst needle depth: drop <= 0.05 (provisional) | RULER (arXiv:2404.06654) found that low perplexity at a length does not mean the model can retrieve there; its effective length is the longest context whose average stays above Llama2-7B's 85.6% at 4K. Lost in the Middle (arXiv:2307.03172) found a U-shaped curve over the fact's position, so the gate checks the worst position as well as the mean. |
| KV streaming | `rows.tsv` with `--kv-resident R` against the whole cache in VRAM | byte-identical (exact) | See below. fp16, int8 and q4_0 stream on the sparse path; fp16 and int8 on the dense path. |
| Width invariance | argmax changes between verify windows T = 1 and T = 3, 8 on the same depth positions | main's count + 0.1% of rows at most (provisional); zero with `--lossless` | Main is not width-invariant today: past 5 rows the GEMV switches to MMQ, with other rounding (`docs/roadmap.md`, S1c). The gate keeps a change from making it worse; a width-invariant router is the fix it will measure. |
| Route flips | per-layer MoE top-k flip rate, first-flip layer, and the share of the KLD delta on flipped positions | report only; sparse models only | Splits a regression into routing flips and smooth arithmetic error, so a failing number points at a cause. The dense 27B has no router. |

### Fewer than 16 prompts per bucket: inconclusive, not a verdict (2026-12-11)

The loops bar is 0.02 on the bootstrap upper bound. At 4 prompts per bucket the bootstrap interval is wider than the
bar, so a point estimate over it cannot fail a build. `longctx_gate.py gate` reports `INCONCLUSIVE` for loops rows when
a bucket has fewer than `min_prompts` (16, in `thresholds.json`), and it does not count them as failures. The 12-10
run's loops rows use 4 prompts per bucket, so they read inconclusive: not resolved, not failures. Raise the count with
more chunks per bucket; the bar stays 0.02.

### KV streaming is a residency cache, not eviction

**2026-12-09: identity needs pinned placement.** On the A3B, `--kv-resident` 20,480, 65,536 and 131,072 gave
byte-identical logprobs to the whole cache in VRAM only with one fixed `--expert-cache N` and `--adapt-swaps 0` in every
arm (12/12 probes each). With `--expert-cache auto` they differed in every probe (0/12): the VRAM streaming leaves
changes the slot count (5,697 fully resident; 5,647, 5,504 and 5,296 streamed), and CPU and GPU experts round
differently (`evals/2026-12-09/a3b-kv-resident-identity`). So `resident` on a sparse profile now refuses a run without
a fixed `--expert-cache N`; give it the fit of the arm with the least free VRAM, the fully resident one. The identity
claim below holds with that pin. The dense path is not yet measured.


StreamingLLM (Xiao et al., arXiv:2309.17453) shows that window attention collapses "even just evicting the KV of the
first token," and that keeping 4 initial tokens restores it. `--kv-resident` evicts no tokens in that sense. A streamed
QSA layer keeps every cell in a pinned host copy, and `kv_stream_resolve` makes each selected block resident after the
selection and before the attention (`include/halo/models/qwen4exp/kernels/kv_stream.hpp`). The dense path streams fp16
and int8 the same way: it stages the cells past the resident window from the host copy (`resident_cells`,
`src/dense/model.cpp`), and dense attention reads every cell. The attention input is the same set of cells either way,
so the gate demands byte-identical rows with and without streaming, a stronger check than "the first tokens stay
resident". A residency bug that served a stale or missing block breaks that identity, and the sink tokens would be
among its first victims.

Whether QSA's indexer keeps selecting the first blocks at depth is a property of the model, not of the cache. Measure
it from the route trace once the engine records QSA block ids.

## Running it

Build bases with `tools/depth_kld` from the model's own geometry, one per profile depth:

```
python3 tools/depth_kld/depth_kld.py plan --model BF16-00001-of-0000N.gguf --geometry gguf --min-depth 2052 \
    --depths 32768,131072,261616 --window 512 --chunks 8 --text corpus.txt --llama-bin LLAMA/build/bin --out-dir BASES
```

For the dense model use `--min-depth 0` and the 27B profile's five depths. Then run main and the candidate build, each
into its own directory, with the KV flags from the model's section:

```
G="python3 tools/longctx/longctx_gate.py"; P="--profile qwen4-35b-a3b --model PACK"
$G kld        $P --bases BASES/*.kld --out main/kld              [served KV flags]
$G invariance $P --bases BASES/*.kld --out main/inv --widths 1,3,8
$G resident   $P --bases BASES/*.kld --out main/res --resident 20480 --kv int8 --expert-cache N   # N: the fully resident arm's fit
$G loops      $P --bases BASES/*.kld --out main/loops-ref  [reference KV flags] --seeds 0-3 --max-new 2048 --expert-cache M
$G loops      $P --bases BASES/*.kld --out main/loops-cand [candidate KV flags] --seeds 0-3 --max-new 2048 --expert-cache M
$G ruler      $P --tokenizer ANY-QUANT.gguf --out main/ruler-ref  [reference KV flags] --expert-cache M
$G ruler      $P --tokenizer ANY-QUANT.gguf --out main/ruler-cand [candidate KV flags] --expert-cache M
```

Then judge:

```
$G compare main/kld cand/kld --out kld.json
$G compare main/loops-ref cand/loops-cand --out loops.json
$G compare main/ruler-ref cand/ruler-cand --out ruler.json
$G compare main/inv cand/inv --out inv.json
$G compare main/res cand/res --out res.json
$G gate kld.json loops.json ruler.json inv.json res.json --profile qwen4-35b-a3b   # --lossless for an identity claim
```

Notes:

- `M` (sparse models only) is one fixed expert cache for every loops and ruler arm: at most the slots `auto` picks
  for the arm with the largest KV, minus the slots its log says it lends to KV. `loops` and `ruler` refuse `auto` and
  turn `--adapt-swaps` off, so the expert placement stays the same from request to request (#104). On the A3B at
  262,144 cells of fp16 KV, `auto` picks 5,600 and lends 1,661, so `M` is 3,900.
- The loop and retrieval arms differ only in their KV flags: same pack, prompts and seeds. None of the three BF16
  models fits the card, so the reference arm is the engine's best KV at that depth, and the depth KLD gate ties the
  whole system to BF16.
- Loops default to greedy decoding, which Holtzman et al. found most prone to repetition. Add an arm at the served
  sampling settings (`--temperature --top-p --top-k`) when a change touches the sampler.
- The engine admits prompt + max_new + 8 <= `--max-context`. The deepest profile depth, 261,616, leaves room for a
  512-row window. `loops` cuts its prompts to the context minus `--max-new` minus 8, and `ruler` cuts its deepest
  depth the same way.
- `invariance` raises `--spec` to the window width so a T = 8 window fits the verifier. Check in the engine log that
  the windows ran at the width asked; nobody has confirmed that on the card.
- Report every number with its run directory, as AGENTS.md requires.

## Per model

### Qwen4-35B-A3B (`--profile qwen4-35b-a3b`)

- Sparse path (`src/models/qwen4exp`): 40 layers, 10 QSA, 256 experts top-8. Depths 32,768 / 131,072 / 261,616, every
  scored position >= 2,052.
- KV: main serves int8, and fp16 is the reference arm (about 20 KiB per token over 10 QSA layers in int8, so fp16
  fits at 262K). K8V4 does not stream; `--kv-resident` refuses it.
- All gates apply. Route flips use the profile's 40 MoE layers.
- Baselines: 512-token gate against the same-weights base, Halocline Q8 int8 0.021165 and fp16 0.020092, int8 minus
  fp16 +0.001073 (z 2.51), arithmetic floor about 0.0175 (`evals/2026-12-07/a3b-q8kxl-same-weights`); Q8 against BF16
  0.02164 (`evals/2026-12-06/a3b-q8kxl-kld`). No depth run exists. Correction, 2026-12-22: the int8-minus-fp16 z is
  2.11 with the per-window SE 0.000508 (95% [+0.00008, +0.00207]); the 2.51 above was row-iid.

### Qwen4-Flash (`--profile qwen4-flash`, on Qwen3.8-Flash-Next)

- Sparse path, the same code as the A3B: 48 layers, 12 QSA, 512 experts top-10, the same indexer (top-k 2048, block
  4). Same 2,052 floor, same depths.
- KV: main serves int8 (`examples/halo_config.json`), and fp16 is the reference arm. At 512 tokens fp16 and int8 tie
  (+0.00035 [-0.00061, +0.00131]); K8V4 costs +0.00426 and q4_0 +0.00647 (`evals/2026-11-17/halocline-kv-kld`). fp16
  takes VRAM from the expert cache, which slows the reference arm without changing its numbers.
- All gates apply. Route flips use 48 MoE layers.
- Baselines: UD-IQ4_XS with int8 KV, mean KLD 0.08195 and top-1 90.45% on 100 chunks
  (`evals/2026-11-17/halocline-kv-kld`, reproduced in `evals/2026-11-17/halocline-sparse-regress`). No depth run
  exists.
- When Qwen4-Flash ships, read `full_attention_interval`, the indexer's top-k and the expert count from its GGUF before
  reusing this profile.

### Qwen4-27B (`--profile qwen4-27b`, on Qwen3.8-27B)

- Dense path (`src/models/qwen35`): 64 layers, 16 of them attention, the rest GDN. No QSA means no 2,052 floor. No
  router means **route flips do not apply**, and `routes` refuses this profile.
- Depths 32,768 / 65,536 / 140,288 / 174,080 / 261,616. The middle three match the published depth runs, so their
  numbers carry over as baselines. 174,080 is the deepest K8V4 fits (175,616 context); 261,616 covers the 262K profile.
- KV: main serves `--long-context` by default (rotated q4_0 K and V at 262,144; roadmap standing order 8). K8V4 at
  175,616 is the lower-KLD profile. The reference arm is int8, which fits to 140,288; past that it needs
  `--kv-resident 131072`. Run the streaming identity gate on int8 first: it proves the streamed reference equals the
  resident one. q4_0 and K8V4 do not stream.
- Baselines, UD-Q4_K_XL mean KLD at depth (`evals/2026-11-17/halocline-d8-depth`,
  `evals/2026-11-18/halocline-long-context`):

  | depth | int8 | K8V4 | rotated q4_0 (262K profile) | q4_0 minus K8V4 [95% CI] |
  |---|---|---|---|---|
  | 65,536 | 0.00418 | 0.00490 | 0.00602 | +0.00112 [+0.00080, +0.00144] |
  | 140,288 | 0.00494 | 0.00560 | 0.00676 | +0.00116 [+0.00096, +0.00137] |
  | 174,080 | does not fit | 0.00654 | 0.00762 | +0.00108 [+0.00092, +0.00125] |

  512-token gate: 0.00582, top-1 96.67% with int8 KV (`evals/2026-11-17/halocline-dense-quality`). The 0.0011 mean
  limit is about a sixth of this model's KLD level at depth, against about a twentieth of the A3B's at 512 tokens, so
  it bites harder here. No run exists at 261,616.
- When Qwen4-27B ships, read the attention interval and KV geometry from its GGUF (`depth_kld.py --geometry gguf`
  does) before reusing this profile.

## Calibrating the provisional limits

Turn each provisional limit into a measured one from main's own spread, per model:

1. **Depth KLD.** Run `kld` on main twice, at `--t 1` and `--t 3`, and `compare` the two. That pair changes arithmetic
   only, so its upper bound per bucket is the noise floor at depth. Set `max_upper95` per bucket to 0.0011 plus that
   floor. If the floor alone exceeds 0.0011, the gate cannot rank lossless paths at that depth; write that down rather
   than loosen the limit.
2. **Loops and retrieval.** Run main's reference arm twice with the same seeds and `compare` the two runs. The
   bootstrap interval of that pair is the run-to-run spread. A limit tighter than the spread fails identical builds, so
   set each limit to the larger of the starting value and the spread's bound. `loops` decodes greedily by default, and
   a greedy run ignores its seed, so a second seed set measures nothing more; `compare` also pairs rows by prompt and
   seed, so two disjoint seed sets give it no pair. On a sparse model both runs need the expert tiers pinned: `loops`
   and `ruler` take one fixed `--expert-cache N`, below the slots the arm's whole KV leaves, and turn `--adapt-swaps`
   off. Unpinned, the placement a request meets depends on the requests before it, and two runs of one build differ
   (#104). If two pinned greedy runs still differ, that is an engine determinism bug, and the loops limit cannot be
   calibrated until it is fixed.
3. **Width invariance.** Main's own counts serve as the reference, so this limit needs no extra run.
4. **Growth.** Use main's measured ratio. Revisit 1.10 once two KV formats have run at every depth of the profile.

The three models sit at different KLD levels and floors, so a limit measured on one does not carry to another. Commit
the calibrated values in `tools/longctx/thresholds.json`, one block per profile, with `"provisional": false` and the
eval directory that produced them.

### Calibrated so far (2026-12-14)

`thresholds.json` now has a `profiles` block, and `gate --profile P` lays P's calibrated entries over the shared
limits. A gate a profile does not list keeps the shared provisional limit.

| Profile | Depth KLD floor (T=1 against T=3) | Loops and RULER spread | Width invariance on main | Source |
|---|---|---|---|---|
| `qwen4-35b-a3b` | 0 at all 3 depths; two T=3 runs also identical | 0: two pinned runs matched token for token | T=3: 0 changes; T=8: 72 of 4,096 rows at 261,616 | `evals/2026-12-09/a3b-gates`, `evals/2026-12-13/gates/a3b` |
| `qwen4-27b` | 0 at all 5 depths | one run; the A3B's 0 carries over | 0 changes at T=3 and T=8: the dense path is width-invariant | `evals/2026-12-13/gates/27b/run1` |
| `qwen4-flash` | 0 at all 3 depths | loops: one run, 24 of 24 prompt pairs (seed 1 against seed 0) matched token for token; RULER: one run, the A3B's 0 carries over | T=3: 0 changes at all 3 depths | `evals/2026-12-13/gates/flash` |

The 27B and Flash-Next run once each. The A3B showed that pinned greedy runs repeat exactly, and the 27B has no expert
placement to move, so a second run would measure nothing new. With a floor of 0, `depth_kld_mean` stays at 0.0011 on
all three calibrated profiles.

**How many runs (operator, 2026-12-14).** The current models stand in for Qwen4 and run once each. Each Qwen4 model
gets the full two runs when it lands, because it will be served for a long time. Its limits come from its own bases and
runs: a limit measured on one model does not carry to another. Flash-Next's loops determinism comes from the run itself:
in all 24 prompt pairs (8 prompts at each depth) the seed-1 greedy request gave the seed-0 tokens.

The runs used 8 prompts per depth, so `loops` verdicts on a candidate at that count still read `INCONCLUSIVE`; a
candidate needs 16 prompts per bucket for a verdict. Depth p99, top-1 and growth have no calibration step yet and stay
provisional.

## Not covered yet

- **QSA block ids and route replay** (sparse models). The blueprint's record/replay harness (`.hroute`, forced top-8
  and forced QSA blocks) needs engine changes: a device-to-host copy of the selection ids after each window, and a
  replay path that writes reference ids into the router and selection buffers inside the captured graphs. Both touch
  the decode path, so they need a build, the SASS gate and a run on the card. This change has neither.
- **MoE trace coverage.** `routes` reads the engine's existing `--dump-routing` records (layer, k, ids, weights). On the
  verify path `drive_pool_multi` writes them (`src/models/qwen4exp/load/engine_local.cpp`), and it runs only when the
  expert pool dispatches. Nobody has confirmed on the card whether it records every position and layer with the whole
  expert set resident, or whether it records rejected draft rows. `routes` refuses traces that do not divide into whole
  passes over the model, and refuses `--rows` when the counts disagree.
- **RULER's aggregation and QA tasks** (common and frequent words, SQuAD and HotpotQA with distractors). The five tasks
  here are the retrieval and tracing ones, where KV error shows.
