# Expert placement: average quality and single tokens (2026-12-22)

Question (issue #214): does the output change when more experts run on the CPU and fewer on the GPU?

Method: the 0.5.3 release binary (`env.txt`), RTX 4090 at 350 W, i9-14900K, `tools/ppl_gate.py` with `--kv int8`,
100 chunks, 25,500 scored rows against each model's BF16 base. Only `--expert-cache` (experts in VRAM) changes. The
first arm ran twice.

| Pack | Experts in VRAM | Decode requests from VRAM | Mean KLD | 95% per window | Top-1 against BF16 | Decode ms a chunk |
|---|---|---|---|---|---|---|
| Flash-Next UD-IQ4_XS | 6,400 | 46.2% | 0.08154 | 0.07619 to 0.08690 | 90.54% | 2,543 |
| Flash-Next UD-IQ4_XS | 3,400 | 24.7% | 0.08148 | 0.07611 to 0.08686 | 90.62% | 3,143 |
| Flash-Next UD-IQ4_XS | 1,700 | 11.6% | 0.08097 | 0.07563 to 0.08631 | 90.55% | 3,521 |
| A3B UD-Q6_K_XL | 4,000 | 39.1% | 0.02781 | 0.02599 to 0.02963 | 92.93% | 2,152 |
| A3B UD-Q6_K_XL | 2,000 | 19.3% | 0.02822 | 0.02638 to 0.03006 | 93.17% | 2,456 |

Paired on the same rows (`diffs.txt`):

| Change | dKLD, 95% per window | Rows whose top token changes | Largest change of one row's NLL |
|---|---|---|---|
| Flash-Next 6,400, run twice | 0, 0 | 0 of 25,500 | 0 |
| Flash-Next 6,400 to 3,400 | -0.00006, -0.00091 to +0.00079 | 915 (3.6%) | 3.57 |
| Flash-Next 6,400 to 1,700 | -0.00058, -0.00144 to +0.00028 | 869 (3.4%) | 3.48 |
| A3B 4,000 to 2,000 | +0.00041, -0.00032 to +0.00114 | 1,390 (5.5%) | 4.68 |

## What it says

1. **Average quality does not depend on placement** within the interval, down to 11.6% of requests from VRAM.
2. **Single tokens do depend on it.** At a fixed placement every row repeats bit for bit. At another placement the top
   token changes on 3.4% to 5.5% of rows. A mean KLD gate cannot see this.

It does not say what a 16 GB or 12 GB card does. Every arm ran on the 24 GB card, and only the expert cache shrank.

## Correction and follow-up, 2026-12-22 afternoon

**The Flash-Next rows at 1,700 experts are not a clean placement test.** The model did not fit in this machine's RAM at
that size, so 2,268 experts were read from the SSD. A second run with the same flags left 2,213 there and changed 803 top
tokens (3.1%, `qfn-1700b`). Its engine is a #239 build with that change off. The number of experts left in the file follows
the free RAM at start. Use the 3,400 row for Flash-Next.

**Matching the CPU's rounding to the GPU's does not stop the changes.** #239 does that behind `--exp cpu_act32`. On the
Q8_0 pack the two paths already agree to about 1e-7 for a single expert without it. All runs below keep every expert in
VRAM or RAM (`diffs-2.txt`).

| Pack, experts in VRAM | One expert, CPU against GPU | Rows whose top token changes | dKLD, 95% per window |
|---|---|---|---|
| A3B UD-Q6_K_XL, 4,000 to 2,000 | different rounding | 1,390 (5.5%) | -0.00032 to +0.00114 |
| A3B UD-Q6_K_XL, 4,000 to 2,000, `cpu_act32` on | matched | 1,206 (4.7%) | -0.00075 to +0.00035 |
| A3B UD-Q8_K_XL, 3,000 to 1,500 | about 1e-7 apart | 1,217 (4.8%) | -0.00009 to +0.00127 |

The likely reading is that the model amplifies any small difference until close calls flip. A layer-by-layer run is needed
to show it. Another difference between the two paths, outside the single expert, is not excluded.
