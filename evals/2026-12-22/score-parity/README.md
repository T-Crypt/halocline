# `/v1/score` rows against the KLD gate, 2026-12-22

Question (#155): does a score request give the same log-probabilities as the quality gate for the same tokens?

Method: the engine built from `3567345e` (sha256 `6e723d95047f00b6...`), RTX 4090 at 350 W, `score_parity.py`, the first 8 chunks of each
BF16 base, `--kv int8 --spec 5 --adapt-swaps 0`. The rows to match come from `evals/2026-12-22/expert-split-kld`, made by
0.5.3 with the same number of experts in VRAM.

| Pack | Experts in VRAM | Rows | Largest difference to the gate's log-probability | Second request equal |
|---|---|---|---|---|
| Flash-Next UD-IQ4_XS | 6,400 | 2,040 | 0.000001 | 2,040 of 2,040 |
| A3B UD-Q6_K_XL | 4,000 | 2,040 | 0.000001 | 2,040 of 2,040 |

0.000001 is the last printed digit. The dense path was not scored.

Normal requests with the same build give the same greedy tokens as 0.5.3 (`tools/greedy_identity.py`): Flash-Next and the A3B
with `--spec 8` and each prompt sent twice, the 27B with `--spec 0`. All three runs printed `GREEDY IDENTICAL`.
