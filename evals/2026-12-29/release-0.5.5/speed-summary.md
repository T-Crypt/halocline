# Speed against v0.5.4

`tools/abba_gate.py`: reference, new, new, reference. tok/s, with `--draft-costs fixed` on both sides. QFN is Flash-Next
UD-IQ4_XS, A3B is UD-Q6_K_XL, D27 is Qwen3.8-27B UD-Q4_K_XL.

## QFN

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 5941.4, 5947.7 | 5963.1, 5972.7 | +0.4% | PASS |
| tg conv | 146.2, 146.4 | 146.0, 146.1 | -0.2% | PASS |
| tg struct | 281.8, 281.5 | 283.3, 281.8 | +0.3% | PASS |
| tg prose | 147.0, 146.9 | 147.4, 147.5 | +0.3% | PASS |

## A3B

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 9547.3, 9549.2 | 9572.8, 9530.1 | +0.0% | PASS |
| tg conv | 177.7, 178.5 | 178.3, 178.0 | +0.0% | PASS |
| tg struct | 231.3, 230.6 | 232.2, 232.2 | +0.5% | PASS |
| tg prose | 174.5, 174.7 | 176.4, 176.7 | +1.1% | PASS |

## D27

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 3264.8, 3258.4 | 3251.8, 3249.8 | -0.3% | PASS |
| tg conv | 99.4, 99.4 | 106.4, 106.4 | +7.1% | FASTER |
| tg struct | 193.0, 192.9 | 192.9, 192.9 | -0.0% | PASS |
| tg prose | 86.6, 86.6 | 87.8, 87.8 | +1.4% | PASS |
