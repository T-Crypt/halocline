# Long-context quality gates

The 100-chunk KLD gate scores 512-token chunks with a 256-token prefix. On Qwen4-35B-A3B that never reaches QSA's
sparse selection: `qsa_selection_width(n_kv) = min(n_kv, idx_top_k + idx_block - 1) = min(n_kv, 2051)`
(`include/halo/models/qwen4exp/kernels/qsa.hpp`), so every position below 2,051 attends every cell. KV error that
grows with depth, a selection that drifts, and the degenerate loops that long contexts provoke are all invisible to it.
These gates cover that. Every gate compares a candidate with current main on the same positions, prompts and seeds;
none of them is an absolute KLD bar, because on the A3B any change of arithmetic already costs about 0.0175 at 512
tokens (`evals/2026-12-07/a3b-q8kxl-same-weights`).

Status, 2026-12-09: the harness is in `tools/longctx/`, unit-tested against a mock engine. **No gate has run on the
card yet**, so every limit marked provisional below is a starting value, not a measured one. Calibrate it as the
last section says before it blocks a merge.

## The gates

| Gate | Metric | Limit | Why |
|---|---|---|---|
| Depth KLD, lossless | `rows.tsv` at 32,768 / 131,072 / 261,631, candidate against main | byte-identical (exact) | A change that claims unchanged output must not move one logit at depth either. Same rule as roadmap order 7. |
| Depth KLD, mean | candidate minus main mean KLD per bucket, paired, one-sided 95% upper bound | <= 0.0011 (provisional) | 0.0011 is what main already pays for int8 KV over fp16 at 512 tokens (+0.001073, z 2.51, `evals/2026-12-07/a3b-q8kxl-same-weights`). A change may not cost more at depth than the KV format main ships costs at short context. |
| Depth KLD, tail | candidate p99 minus main p99, per bucket | <= 10% of main's p99 (provisional) | Loops start from rare large errors, not from the mean. The p99 is where a format that clips outliers shows first. |
| Depth top-1 | paired same-top-1 change, one-sided 95% lower bound | >= -0.25 points (provisional) | The argmax is what greedy and low-temperature decoding emit. |
| Depth growth | KLD(261,631) / KLD(32,768), candidate over main | <= 1.10 (provisional) | KIVI (arXiv:2402.02750) finds a few fixed key channels with very large magnitudes and quantizes keys per channel; KVQuant (arXiv:2401.18079) quantizes keys per channel and pre-RoPE for the same reason. Error from those channels accumulates as the cache grows, so the ratio catches a format that holds at 32K and drifts at 262K. |
| Loops | generations that end in a loop; seq-rep-4; distinct-4 (pooled); candidate KV against fp16 KV, same pack, prompts, sampling and seeds | loop rate and seq-rep-4: bootstrap 95% upper bound of the delta <= +0.02; distinct-4 drop <= 0.02 (provisional) | Holtzman et al. (arXiv:1904.09751, Fig. 4): "the probability of a repeated phrase increases with each repetition, creating a positive feedback loop." Xu et al. (arXiv:2206.02369): the more a sentence repeats in the context, the likelier the model continues it. A small logit error late in a long context can start that loop, so the gate counts loops directly. seq-rep-n is Welleck et al.'s definition (arXiv:1908.04319, Eq. 10, n = 4); distinct-n is Li et al.'s (arXiv:1510.03055). |
| Retrieval | RULER-style score per depth (single, multi-key, multi-value, multi-query needles; variable tracking), candidate against the reference arm; niah_single at 11 needle depths | mean: bootstrap 95% lower bound of the delta >= -0.02; worst needle depth: drop <= 0.05 (provisional) | RULER (arXiv:2404.06654) found that low perplexity at a length does not mean the model can retrieve there; its effective length is the longest context whose average stays above Llama2-7B's 85.6% at 4K. Lost in the Middle (arXiv:2307.03172) found a U-shaped curve over the fact's position, so the gate checks the worst position, not only the mean. |
| KV streaming | `rows.tsv` with `--kv-resident 20480` against the whole cache in VRAM | byte-identical (exact) | See below. |
| Width invariance | argmax changes between verify windows T = 1 and T = 3, 8 on the same depth positions | no more than main's count + 0.1% of rows (provisional); zero with `--lossless` | Today's engine is not width-invariant: past 5 rows the GEMV is MMQ, with other rounding (`docs/roadmap.md`, S1c). The gate keeps a change from making it worse. A width-invariant router is the fix this gate will measure. |
| Route flips | per-layer MoE top-k flip rate, first-flip layer, and the share of the KLD delta carried by flipped positions | report only | Splits a regression into routing flips and smooth arithmetic error, so a failing number points at a cause. |

### KV streaming is a residency cache, not eviction

StreamingLLM (Xiao et al., arXiv:2309.17453) shows that window attention collapses "even just evicting the KV of the
first token," and that keeping 4 initial tokens restores it. `--kv-resident` does not evict tokens in that sense. A
streamed QSA layer keeps every cell in a pinned host copy; after the selection and before the attention,
`kv_stream_resolve` makes every selected block resident (`include/halo/models/qwen4exp/kernels/kv_stream.hpp`). The
attention input is the same set of cells either way. So the right check is stronger than "the first tokens stay
resident": the rows must be byte-identical with and without streaming. A residency bug that served a stale or missing
block would break that identity, and the sink tokens would be among the first casualties.

Whether QSA's indexer keeps selecting the first blocks at depth is a property of the model, not of the cache. The
route trace below is where to measure it once QSA block ids are recorded.

## Running it

Bases come from `tools/depth_kld` with the A3B's own geometry and every window past QSA's dense range:

```
python3 tools/depth_kld/depth_kld.py plan --model Qwen4-35B-A3B-BF16-00001-of-0000N.gguf --geometry gguf \
    --min-depth 2052 --depths 32768,131072,261631 --window 512 --chunks 8 --text corpus.txt \
    --llama-bin LLAMA/build/bin --out-dir BASES [--run]
```

Then, for main and for the candidate build, each into its own directory:

```
G=tools/longctx/longctx_gate.py
python3 $G kld        --model PACK --bases BASES/*.kld --out main/kld              [--kv int8]
python3 $G invariance --model PACK --bases BASES/*.kld --out main/inv --widths 1,3,8
python3 $G resident   --model PACK --bases BASES/*.kld --out main/res --resident 20480 --kv int8
python3 $G loops      --model PACK --bases BASES/*.kld --out main/loops-fp16 --kv fp16 --seeds 0-3 --max-new 2048
python3 $G loops      --model PACK --bases BASES/*.kld --out main/loops-int8 --kv int8 --seeds 0-3 --max-new 2048
python3 $G ruler      --model PACK --tokenizer ANY-A3B.gguf --out main/ruler-fp16 --kv fp16
python3 $G ruler      --model PACK --tokenizer ANY-A3B.gguf --out main/ruler-int8 --kv int8
```

and judge:

```
python3 $G compare main/kld cand/kld --out kld.json
python3 $G compare main/loops-fp16 cand/loops-int8 --out loops.json
python3 $G compare main/ruler-fp16 cand/ruler-int8 --out ruler.json
python3 $G compare main/inv cand/inv --out inv.json
python3 $G compare main/res cand/res --out res.json
python3 $G gate kld.json loops.json ruler.json inv.json res.json        # --lossless for a change that claims identity
```

Notes:

- The loop and retrieval arms differ only in `--kv`: same pack, same prompts, same seeds. fp16 KV is the reference arm
  because the BF16 model does not fit the card; the depth KLD gate is what ties the whole system to BF16.
- Loops default to greedy decoding, the decoding Holtzman et al. found most prone to repetition. Run a second arm at
  the served sampling settings (`--temperature --top-p --top-k`) when a change touches the sampler.
- The 261,631 bucket's prompt is cut to 262,144 - `--max-new` tokens for the loop arms, so it fits the context.
- `invariance` raises `--spec` to the window width so a T = 8 window fits the verifier. Check the engine log that the
  windows ran at the width asked; that has not been confirmed on the card.
- Report every number with its run directory, as AGENTS.md requires.

## Calibrating the provisional limits

Each provisional limit becomes a measured one from main's own spread:

1. **Depth KLD.** Run `kld` on main twice, at `--t 1` and `--t 3`, and `compare` them. That pair changes arithmetic
   only, so its upper bound per bucket is the noise floor at depth. Set `max_upper95` per bucket to 0.0011 plus that
   floor. If the floor alone exceeds 0.0011, the gate cannot rank lossless paths at that depth, and the doc should
   say so rather than loosen silently.
2. **Loops and retrieval.** Run the fp16 arm of main again with other seeds (`--seeds 4-7`, `ruler --seed 1`) and
   `compare` the two fp16 runs. The bootstrap interval of that pair is the run-to-run spread. A limit tighter than
   the spread fails identical builds, so set each limit to the larger of the starting value and the spread's bound.
3. **Width invariance.** main's own counts are the reference, so this limit needs no separate run.
4. **Growth.** Use main's measured ratio. Revisit 1.10 once two KV formats have been measured at all three depths.

Commit the calibrated values in `tools/longctx/thresholds.json` with `"provisional": false` and the eval directory
that produced them.

## Not covered yet

- **QSA block ids and route replay.** The blueprint's record/replay harness (`.hroute`, forced top-8 and forced QSA
  blocks) needs engine changes: a device-to-host copy of the selection ids after each window, and a replay path that
  writes reference ids into the router and selection buffers inside the captured graphs. Both touch the decode path,
  so they have to be built, SASS-gated and checked on the card. They are not in this change.
- **MoE trace coverage.** `routes` reads the engine's existing `--dump-routing` records (layer, k, ids, weights). On
  the verify path those come from `drive_pool_multi` (`src/models/qwen4exp/load/engine_local.cpp`), which runs only
  when the expert pool dispatches. Whether every position and layer is recorded with the whole expert set resident,
  and whether rejected draft rows are recorded, has to be confirmed on the card. `routes` refuses traces that do not
  divide into whole passes over the model, and refuses `--rows` when the counts disagree.
- **Aggregation and QA tasks** from RULER (common and frequent words, SQuAD and HotpotQA with distractors) are not
  built. The five tasks here are the retrieval and tracing ones, which is where KV error shows.
