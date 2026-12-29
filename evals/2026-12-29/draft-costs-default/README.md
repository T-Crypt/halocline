# `--draft-costs fixed` against `measured`: speed on three models (2026-12-29)

Question (#204): what does `fixed` cost, if it becomes the default? `measured` picks draft windows from round times, so
two runs of one greedy prompt can differ. [The repeat runs of 2026-12-22](../../2026-12-22/fixed-draft-costs/) showed
that `fixed` stops this on Qwen3.8-27B, and left the speed unmeasured.

Setup: RTX 4090 at 350 W, driver 615.78.08, i9-14900K. The binary is the 0.5.5 candidate `b0aa0fc8`, `halocline`
sha256 `6fbc4d08f96eff9d`. Packs: Qwen3.8-27B UD-Q4_K_XL (`--spec 7` at depth), Qwen3.8-Flash-Next UD-IQ4_XS and
Qwen4-35B-A3B UD-Q6_K_XL (`--spec 8`, `--expert-cache` 6400 or 6000 and 4000).

## Short prompts

`halocline-bench -t conv,struct,prose --seed 1 -- --kv int8`, order measured, fixed, fixed, measured. Mean tok/s:

| Model | conv | struct | prose |
|---|---|---|---|
| 27B | 103.2 → 106.4 (+3.2%) | 192.7 → 192.9 (+0.1%) | 88.8 → 87.9 (-1.0%) |
| Flash-Next | 140.2 → 138.2 (-1.4%) | 277.9 → 279.1 (+0.4%) | 142.6 → 144.4 (+1.2%) |
| A3B | 172.1 → 175.7 (+2.1%) | 229.9 → 231.4 (+0.7%) | 179.6 → 177.2 (-1.3%) |

Both `fixed` runs took the same number of windows with the same acceptance in all nine rows. The `measured` runs did so
in the Flash-Next rows only. A3B prose gave 921 tokens with `fixed` and 1,188 or 1,200 with `measured`: sampled text of
a different length, so that row compares different answers.

## After a prompt of about 9,000 tokens

`tools/greedy_identity.py`, up to 1,000 greedy tokens, both orders, a fresh engine for each side. Mean tok/s:

| Model | conv | struct | prose |
|---|---|---|---|
| 27B | 101.4 → 101.2 (-0.2%) | 173.3 → 174.8 (+0.8%) | 88.8 → 88.9 (+0.1%) |
| Flash-Next | 113.7 → 113.8 (+0.1%) | 97.7 → 96.4 (-1.3%) | 109.4 → 109.5 (+0.0%) |
| A3B | 96.3 → 97.1 (+0.8%) | 112.7 → 111.6 (-1.0%) | 93.4 → 93.6 (+0.2%) |

On Flash-Next and A3B the two settings gave the same tokens. On the 27B they differ from conv token 134.

## Not measured

- Any other card. The table was timed on an RTX 4090; `--draft-costs measured` stays for a machine it does not fit.
- Prompts longer than 9,123 tokens, and more than one request at a time.
