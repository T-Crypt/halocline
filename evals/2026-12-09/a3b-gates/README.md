# A3B depth KLD and width invariance on main, 2026-12-10 (#66)

Engine: main `3ee64fa0`, Release, sm_89, RTX 4090 at 350 W. Pack: Qwen4-35B-A3B UD-Q8_K_XL. Served KV flags:
`--kv int8 --ple-io ram` and the A3B draft vocabulary. Bases: BF16 depth bases at 32,768, 131,072 and 261,616, 8 chunks
of 512 rows each.

- `run1/inv`: `longctx_gate.py invariance` at widths 1, 3 and 8.
- `run2/kld`: `longctx_gate.py kld` at T=3, a second run of the same build.
- `floor.py` reads the rows here and prints `floor.txt`.

The generation arms of this campaign (loops, RULER) ran with the expert tiers unpinned and are not used (#104); the
pinned reruns are in `evals/2026-12-13/gates/a3b`.

## Result

| Depth | T=1 against T=3 | T=1 against T=8 | Run 1 against run 2, T=3 |
|---|---|---|---|
| 32,768 | 4096/4096 identical | 4096/4096 identical | 4096/4096 identical |
| 131,072 | 4096/4096 identical | 4096/4096 identical | 4096/4096 identical |
| 261,616 | 4096/4096 identical | 354/4096 identical, 72 argmax changes, upper95 0.00058 | 4096/4096 identical |

The depth-KLD floor is 0 at every depth, so the `depth_kld_mean` limit stays at 0.0011. The T=8 changes at 261,616 are
main's own width variation; the width-invariance gate measures a candidate against them.

| Depth | Mean KLD | p99 | Top-1 |
|---|---|---|---|
| 32,768 | 0.01049 | 0.1169 | 0.9607 |
| 131,072 | 0.01135 | 0.1372 | 0.9565 |
| 261,616 | 0.01305 | 0.1406 | 0.9570 |

Growth, KLD(261,616) / KLD(32,768): 1.244.
