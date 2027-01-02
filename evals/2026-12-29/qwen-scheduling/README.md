# Qwen group completion and stream pauses

[Inputs and builds](run-record.txt) · [Launch records](starts.jsonl) · [All timings](timings.txt) · [Commands](steps.sh) · [Raw records](runs/)

## Which policy finishes the group first?

On Flash-Next, prefill priority finished the staggered group 2.95 s earlier than bounded reads. It also left the running stream without output for 2.10 s. Bounded reads cut that gap to 0.74 s. Dense Qwen showed no group advantage for prefill priority.

The [timings](timings.txt) use an RTX 4090 at 450 W. These are contributor runs, not the reference machine. Compare C and D for the policy decision. A and B answer the review's baseline questions.

| Arm | Source | Scheduled reads |
|---|---|---|
| A | `main` at `b9c031e0` | No packed path |
| B | Reviewed PR at `9372cf0b` | Drain first, earlier base |
| C | `c21aebd3` on `b9c031e0` | Drain first |
| D | `a32c2382` on `b9c031e0` | One shared pass of up to 1,024 rows before each decode window while a slot can decode |

D also checks cancellation and memory pressure before a window. No request cancelled or hit the memory guard. The only native differences between C and D are in `src/program/serve/commands.cpp` and `state.hpp`.

### Mean group wall time, ms

| Model | Arrivals | A | B | C | D |
|---|---|---:|---:|---:|---:|
| Dense | Staggered | 9446.60 | 9223.66 | 9455.56 | 9226.48 |
| Dense | Unequal prompts together | 6116.46 | 6381.21 | 6295.52 | 6101.39 |
| Dense | Similar prompts together | 5137.15 | 5358.51 | 5171.56 | 5153.29 |
| Flash-Next | Staggered | 15523.01 | 14985.65 | 15252.35 | 18200.67 |
| Flash-Next | Unequal prompts together | 9203.51 | 7608.55 | 7633.43 | 10053.17 |
| Flash-Next | Similar prompts together | 8407.61 | 6426.24 | 6395.30 | 6412.11 |

Wall time starts just before the first write and ends at the last completion receipt. It includes the original stream before the other requests join. It excludes loading the model, tokenization and HTTP transport. The client sends token IDs over native pipes.

### Running stream during staggered arrivals

| Model | Arm | Longest gap, ms | Tokens/s during overlap | Join to last new first token, mean ms |
|---|---|---:|---:|---:|
| Dense | A | 2308.45 | 1.83 | 2189.68 |
| Dense | B | 2033.09 | 1.98 | 2015.18 |
| Dense | C | 2025.44 | 1.99 | 2014.81 |
| Dense | D | 338.71 | 12.30 | 2358.53 |
| Flash-Next | A | 2733.80 | 0.37 | 2718.12 |
| Flash-Next | B | 2105.68 | 0.48 | 2103.31 |
| Flash-Next | C | 2104.94 | 0.48 | 2103.91 |
| Flash-Next | D | 740.11 | 5.54 | 4874.35 |

Overlap starts when three new requests join and ends when all three have emitted a token. Divide the original stream's tokens in that interval by the summed interval duration across both runs. The gap is the longest observed time between consecutive output bursts intersecting that interval. It is not a time guarantee.

## Controls and limits

- [cases.py](cases.py) runs the [reviewed inputs](../../2026-12-27/qwen-mixed/workload.py) with fixed draft costs. Each arm starts a fresh process. Each model runs A1 B1 C1 D1 D2 C2 B2 A2. Each comparison therefore has two repetitions in reverse order.
- Staggered runs first. A 540-token request generates 512 tokens. Three prompts of 2,051, 2,413 and 2,761 tokens join after at least 96 output tokens. C and D joined at the same token count for each model. Each new request generates 128 tokens.
- The other cases run next in the same process with the prompt cache off. `mixed` starts four unequal prompts together. `burst` starts four similar prompts together. `solo` uses native `GEN` and does not test HTTP admission.
- Each sparse timing run used 6,998 GPU expert slots, no adaptive swaps, no file spill and `pcie_frac 0.55`. The traces include the stop token. Every output matched its expected IDs. Two repetitions establish the observed differences, not a general speed ratio.
- [analyze.py](analyze.py) checks answers across arms and regenerates [timings.txt](timings.txt) from `runs/*/rows.json.xz`. Logs replace local path prefixes with the labels in the run record.

## Validation

[Dense and Flash-Next fixtures](gpu.txt) exercise packed reads. The Flash-Next test starts a second request during decode. The original stream advanced between reads. The [remaining selections](gpu-suite.txt) ran in four groups, including the CPU fixture for IQ parity. Two tests skipped. `window_gemm_two_gpu` needs a second GPU. `generate_prompt_test` needs the NVFP4 pack. See [the first group log](runs/suite-0/last.log.xz) for both skips.

The Flash-Next test source is in `2ea31386`. The engine and server are unchanged from D. The quality and timing inputs use the same packs as [the previous review](../packed-review/run-record.txt).

The [dense](dense-quality.txt) and [Flash-Next](sparse-quality.txt) reports use the [paired quality driver](../packed-review/packed.py). Each pack has 100 chunks and 25,500 scored targets. They compare D with the frozen BF16 base and the earlier packed rows. The earlier run used the previous draft cost default. Compared with those rows, seven dense top choices changed. All sparse rows matched. The intervals for changes in mean and p99 KLD include zero. These pairs do not have a concurrent decoder during prefill. They check packed prefill through subsequent decode, not all mixed-arrival rounding effects.
