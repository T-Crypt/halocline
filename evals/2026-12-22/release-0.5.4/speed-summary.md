# Speed against v0.5.3

`tools/abba_gate.py`: reference, new, new, reference. tok/s. RETRY means two runs of one build are too far apart for a
verdict. QFN is Flash-Next UD-IQ4_XS, A3B is UD-Q6_K_XL, D27 is Qwen3.8-27B UD-Q4_K_XL. `-2` is a repeat.

## QFN

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 5943.1, 5960.0 | 5938.6, 5929.9 | -0.3% | PASS |
| tg conv | 148.5, 149.1 | 149.1, 149.2 | +0.2% | PASS |
| tg struct | 282.0, 281.2 | 282.7, 281.9 | +0.3% | PASS |
| tg prose | 144.4, 144.5 | 122.0, 145.5 | -7.4% | RETRY |

## QFN-2

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 5919.1, 5928.6 | 5916.7, 5925.2 | -0.0% | PASS |
| tg conv | 149.1, 149.2 | 149.1, 149.1 | -0.0% | PASS |
| tg struct | 282.8, 282.5 | 284.0, 280.9 | -0.1% | PASS |
| tg prose | 145.7, 148.5 | 148.7, 142.3 | -1.1% | RETRY |

## A3B

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 9590.2, 9597.1 | 9584.4, 9574.8 | -0.1% | PASS |
| tg conv | 179.2, 179.3 | 174.0, 179.4 | -1.4% | RETRY |
| tg struct | 234.2, 236.5 | 228.4, 235.0 | -1.6% | PASS |
| tg prose | 179.4, 174.6 | 180.4, 177.8 | +1.2% | PASS |

## A3B-2

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 9592.7, 9565.7 | 9572.0, 9578.6 | -0.0% | PASS |
| tg conv | 178.7, 175.5 | 177.0, 175.6 | -0.5% | PASS |
| tg struct | 235.5, 235.6 | 234.7, 234.2 | -0.5% | PASS |
| tg prose | 178.5, 175.7 | 178.9, 183.3 | +2.2% | PASS |

## D27

| metric | REF | NEW | change | verdict |
|---|---|---|---|---|
| pp32768 | 3261.7, 3256.7 | 3259.7, 3257.1 | -0.0% | PASS |
| tg conv | 103.0, 104.6 | 103.1, 103.0 | -0.7% | PASS |
| tg struct | 192.8, 192.3 | 191.9, 192.8 | -0.1% | PASS |
| tg prose | 87.7, 89.1 | 87.6, 87.8 | -0.8% | PASS |
