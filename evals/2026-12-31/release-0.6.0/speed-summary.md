# Speed against v0.5.5 (Section A4)

`tools/abba_gate.py`, reference, new, new, reference, at 350 W on the RTX 4090. Binary pair: rel055 (`halocline-bench`
sha256 `7a726d0b...`) against rel/0.6.0 (`halocline-bench` sha256 `cb7bb832...`). QFN is Flash-Next UD-IQ4_XS, D27 is
Qwen3.8-27B UD-Q4_K_XL, A3B6 is Qwen4-35B-A3B UD-Q6_K_XL. Each table lists the two measurements per side. All three
verdicts are PASS.

## QFN (`logs/abba-qfn/verdict.md`)

Flags: `--kv int8 --spec 8 --expert-cache 6400 --draft-costs fixed`.

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 5879.0, 5953.9 | 5989.7, 6002.4 | +1.3% | PASS |
| pp131072 | 6623.8, 6659.6 | 6698.9, 6688.1 | +0.8% | PASS |
| tg conv | 143.1, 144.9 | 147.2, 146.9 | +2.1% | PASS |
| tg struct | 280.7, 279.8 | 283.6, 285.2 | +1.5% | PASS |
| tg prose | 140.8, 141.7 | 148.2, 143.9 | +3.4% | FASTER |

| pair | mean KLD REF | mean KLD NEW | NEW - REF [95%] | verdict |
|---|---|---|---|---|
| ref1, new1 | 0.08154 | 0.08154 | +0.00000 [+0.00000, +0.00000] | PASS |
| ref2, new2 | 0.08154 | 0.08154 | +0.00000 [+0.00000, +0.00000] | PASS |

## D27 (`logs/abba-d27/verdict.md`)

Flags: `--kv int8 --draft-costs fixed`.

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 3249.7, 3244.2 | 3191.1, 3191.9 | -1.7% | PASS |
| pp131072 | 2530.8, 2526.9 | 2495.0, 2494.9 | -1.3% | PASS |
| tg conv | 106.4, 106.4 | 106.4, 106.5 | +0.1% | PASS |
| tg struct | 192.9, 192.9 | 193.3, 193.3 | +0.2% | PASS |
| tg prose | 87.8, 87.8 | 87.8, 87.8 | -0.0% | PASS |

| pair | mean KLD REF | mean KLD NEW | NEW - REF [95%] | verdict |
|---|---|---|---|---|
| ref1, new1 | 0.00582 | 0.00582 | +0.00000 [+0.00000, +0.00000] | PASS |
| ref2, new2 | 0.00582 | 0.00582 | +0.00000 [+0.00000, +0.00000] | PASS |

## A3B6 (`logs/abba-a3b6/verdict.md`, judge)

Flags: `--kv int8 --spec 8 --expert-cache 6000 --adapt-swaps 0`. The gate ran twice. Both runs had every metric within
tolerance and KLD 0.02725 identical on both pairs; only `tg_conv` read RETRY, because the gate doc's REF expectation
had been set to 178 while REF measured 115.8 to 116.4 (117.3 in the earlier a3b-moe gate with the same pins). The gate
doc was corrected to `tg_conv=117` in `a2aff017`. `abba_gate.py --judge logs/abba-a3b6 --expect pp32768=9547
--expect tg_conv=117` returned PASS (exit 0).

Run 2 (`logs/abba-a3b6`, judged):

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 9621.5, 9621.5 | 9737.0, 9750.4 | +1.3% | PASS |
| pp131072 | 11126.7, 11111.6 | 11174.5, 11187.2 | +0.6% | PASS |
| tg conv | 116.2, 116.4 | 115.7, 116.2 | -0.3% | PASS |
| tg struct | 134.2, 134.4 | 134.9, 135.5 | +0.7% | PASS |
| tg prose | 116.6, 116.6 | 117.4, 116.9 | +0.5% | PASS |

| pair | mean KLD REF | mean KLD NEW | NEW - REF [95%] | verdict |
|---|---|---|---|---|
| ref1, new1 | 0.02725 | 0.02725 | +0.00000 [+0.00000, +0.00000] | PASS |
| ref2, new2 | 0.02725 | 0.02725 | +0.00000 [+0.00000, +0.00000] | PASS |

Run 1 (`logs/abba-a3b6-run1`):

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 9620.4, 9587.4 | 9740.7, 9721.4 | +1.3% | PASS |
| pp131072 | 11105.1, 11107.3 | 11162.8, 11161.2 | +0.5% | PASS |
| tg conv | 115.8, 115.6 | 116.3, 116.6 | +0.7% | RETRY |
| tg struct | 135.1, 135.0 | 134.6, 135.3 | -0.1% | PASS |
| tg prose | 116.5, 116.4 | 116.1, 116.8 | +0.0% | PASS |

Run 1 KLD: 0.02725 mean on both sides, +0.00000 on both pairs (PASS).
