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

## Flash-Next

One run, the night of 2026-12-15: invariance at widths 1 and 3, loops and RULER pinned. Added here when it ends.
