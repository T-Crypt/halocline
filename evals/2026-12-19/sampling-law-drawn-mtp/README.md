# Sampling law of the drawn MTP path on the card

Date: 2026-12-19. Machine: aphotic, RTX 4090, power limit 350 W, driver 615.78.08. Builds: CUDA 13.5, Release, sm_89,
built on omarchy.

The question: with drafts drawn from the MTP head (unseeded requests), does the served token distribution match the
plain sampler? Speculative sampling is exact by construction; this run checks the implementation on real rows.

## Setup

- Reference (`plain`, `plain2`): main `4275fc5`, `--spec 0`.
- Candidate (`drawn`): `feat/mtp-drawn-drafts` at `1ef053b` (includes #162 and #165), `--spec 8`. An unseeded request
  draws its drafts (`request_prefill.cpp`: `draw_drafts = !req_seed_given`).
- Pack: `QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo` (Flash-Next).
- Server flags for all three runs: `--kv int8 --max-context 8192 --no-api-key --prompt-cache 0 --short-read 0
  --prefill-cpu-share 0 --adapt-every 0 --adapt-swaps 0 --vision off`.
- Requests: `tools/sampling_dist/sampling_dist.py run --no-seed` (PR #207), 24 prompts x 400 unseeded requests,
  8 tokens each, temperature 1, top_p 0.95, top_k 20, thinking off, one request at a time.
- Order: plain 15:11-16:14, drawn 16:14-17:16, plain2 17:16-18:18.

The flags pin expert residency and the prompt path. Without them, the logits of one prompt change with expert residency
(issue #214), and two runs of the same build already fail this test (an earlier run, not kept here). With them, every
(prompt, first token) pair has one logprob value in each run, and the 61 pairs seen in both `plain` and `plain2` have
equal values.

## Results

`compare --no-seed`: per prompt and position, a two-sample chi-square on token histograms, summed over the 24 prompts,
Bonferroni over 8 positions. `perm_check.py`: the same statistic against 100 random splits of the pooled requests.

plain against drawn (the gate): PASS. Smallest adjusted p 0.070 (position 1). First-token TV mean 0.0192, max 0.0650.

plain against plain2 (the null control, same build): PASS. Smallest adjusted p 0.249 (position 4). First-token TV
mean 0.0254, max 0.0725.

The candidate's statistics fall in the same range as the null control's at every position
(`compare-plain-drawn.txt`, `compare-plain-plain2.txt`, `perm-*.txt`).

Power: at 400 requests per prompt the first-token test detects a 0.101 total-variation shift (the window-law bug on
the toy case) with probability above 99%; a 0.05 shift needs about 1,600 requests per prompt.

## Not covered

- The dense block-drafter path (#165): a separate run on the 27B pack.
- Seeded requests: they keep the old path, which greedy identity and the seeded `sampling_dist` gate cover.

## Files

`plain.jsonl.gz`, `drawn.jsonl.gz`, `plain2.jsonl.gz` (one line per request), `*.run.log`, `env.txt` (server and run times,
flags and GPU), `compare-*.txt`, `perm-*.txt`, `run-sdist.sh` (`SDIST_RUNS` runs the three servers in turn under a
berth lease), `perm_check.py`, `drawn.serve-head.log.gz` (the first 2000 request lines of the candidate server, with
acceptance).
