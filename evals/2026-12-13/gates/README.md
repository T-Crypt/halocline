# Long-context calibration on main, 2026-12-13 to 2026-12-15 (#66)

Engine: public main `4fdc1a95` (release prefix `gates-4fdc1a95`, Release, sm_89). Tools: this PR (`09f7e86`). Card:
RTX 4090 at 350 W, aphotic. Scripts: `scripts/` (`gate_run2.sh` is the per-model run; `driver.sh` runs the queue).

Plan, changed 2026-12-14: the A3B runs twice to measure the run-to-run spread; the 27B and Flash-Next run once each and
take the A3B's spread, since all three pin their generation arms the same way (#104).

## A3B (`a3b/`): loops and RULER, pinned, two runs

The 2026-12-09 campaign's KLD and invariance arms stand; only the generation arms were rerun.
Flags: fp16 reference KV, `--expert-cache 3875 --adapt-swaps 0`, 8 prompts per depth, seeds 0-1, 2,048 new tokens.

| Depth | Loop rate | seq-rep-4 | RULER mean |
| --- | --- | --- | --- |
| 32,768 | 0.625 | 0.650 | 0.98 |
| 131,072 | 0.625 | 0.664 | 1.00 |
| 261,616 | 0.25 | 0.566 | 1.00 |

Run 1 and run 2 match token for token (16 of 16 generations), and RULER matches case for case: the run-to-run spread
is 0 for both. Seeds 0 and 1 of each greedy prompt agree.

## 27B (`27b/run1/`): one run

Invariance at widths 1, 3 and 8 on `--long-context` (the served KV), all 5 depths. Loops and RULER on the reference KV
`--kv int8 --kv-resident 98304` (the most cells in VRAM that fit at 261,641 cells beside the weights).

| Depth | Loop rate | seq-rep-4 | RULER mean |
| --- | --- | --- | --- |
| 32,768 | 0.75 | 0.789 | 1.0 |
| 65,536 | 0.688 | 0.821 | 1.0 |
| 140,288 | 0.812 | 0.791 | 1.0 |
| 174,080 | 0.625 | 0.743 | 1.0 |
| 261,616 | 0.688 | 0.868 | 1.0 |

## Flash-Next (`flash/run1/`): one run

Pack `QFN-UD-IQ4_XS-v3.1-compat-mtp-vision`, main `4fdc1a95`. Invariance at widths 1 and 3 on `--kv int8 --ple-io ram`
(the served KV), all 3 depths: T=1 against T=3 gave 4096/4096 identical rows at every depth, so the arithmetic floor is
0. Loops and RULER on the reference KV with the experts pinned: `--kv fp16 --ple-io ram --expert-cache 3418 --adapt-swaps 0`
(probe at 261,616: auto 6158 slots, 2676 lent to KV). 8 prompts per depth, seeds 0-1, 2,048 new tokens.

| Depth | Loop rate | seq-rep-4 | RULER mean |
| --- | --- | --- | --- |
| 32,768 | 0.25 | 0.561 | 0.90 |
| 131,072 | 0.0 | 0.214 | 0.95 |
| 261,616 | 0.5 | 0.536 | 1.0 |

The RULER gaps are all `niah_multiquery`: 0.5 at 32,768 and 0.75 at 131,072; 261,616 scores 1.0.

Served-KV depth KLD (`inv/t3`): mean 0.01621, 0.01270, 0.01511; p99 0.1368, 0.1079, 0.1285; top-1 0.9553, 0.9607,
0.9485. Growth 0.932.

### Determinism inside the run

In each of the 24 prompt pairs (8 prompts at each of the 3 depths) the seed-1 greedy request reproduced the seed-0
request's tokens exactly, against the same pinned `--expert-cache 3418`. A separate two-run repeat check (one pinned
loops arm at 261,616 run twice) was planned to stand in for a second full run: at 261,616 the engine stopped itself
under its 60-second progress watchdog while refilling the expert-cache slots lent to the prompt read (see the engine
issue). The single run and the 24 matching prompt pairs are used instead.
