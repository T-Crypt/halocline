# A3B: greedy loops runs repeat only with the expert tiers pinned (#104)

Date: 2026-12-12 23:37 to 23:45 MST, aphotic, RTX 4090. Engine: the v0.5.1 release (`96ae742`). Tools: public main
`4fdc1a95`. Pack: `Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo`. Script: `pilot.sh`.

## Question

Shipper403's same-seed rerun on #66 showed greedy `loops` generations changing between two runs of one build. #104
names unpinned expert tiers as the likely cause. This pilot tests that.

## Arms

`loops` on the 32,768 base, 2 chunks, seeds 0-1, 512 new tokens, fp16 KV (the reference arm), each arm run twice:

- `unpinned`: the calibration's flags (`--expert-cache auto`, adaptive swaps on).
- `pinned`: the same plus `--adapt-swaps 0 --expert-cache 3900`.

## Result (`python3 check.py`, `check.txt`)

| Arm | Run a against run b | Seed 0 against seed 1 in one run |
| --- | --- | --- |
| unpinned | 2 of 4 identical; the others differ from token 129 and token 8 | differ in both chunks |
| pinned | 4 of 4 identical | identical in both chunks |

Greedy decoding ignores the seed, so the seeds must agree. Unpinned, they do not: the placement a request meets depends
on the requests before it. Pinned, the run repeats and the seeds agree.

The 2026-12-09 calibration's loops rows (`evals/2026-12-09` campaign, run 1 seeds 0-3, run 2 seeds 4-7) show the same
thing at scale: 0 of 24 prompts gave identical text across their 8 greedy generations.

## Costs and open points

- Pinning lowers the decode expert-cache hit rate from 96-99% to 38% in these runs: with swaps off, the cache keeps
  the profile's initial placement, and more experts run on the CPU. The pinned arm is slower than the served engine
  and rounds more on the CPU path. The gate compares arms at the same pinning, so this does not bias a pair.
- The pinned runs' hit-rate lookup counts differ slightly between run a and run b (171,520 to 176,960) while the
  tokens match. Not explained here.
- Only 2 chunks at one depth. The calibration reruns (`evals/2026-12-13`) test it at 8 chunks and three depths.
