"""Depth-KLD floor of the A3B on main 3ee64fa0: T=1 against T=3 (run 1) and run 1 against run 2 at T=3.

Run from the repo root: python3 evals/2026-12-09/a3b-gates/floor.py. The rows paths in the summaries point at the
campaign directory on aphotic; this script reads the copies here instead."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools" / "longctx"))
import metrics as M  # noqa: E402

for d in (32768, 131072, 261616):
    t1 = M.load_rows(HERE / f"run1/inv/t1/depth{d}/rows.tsv")
    for t in (3, 8):
        p = M.paired(t1, M.load_rows(HERE / f"run1/inv/t{t}/depth{d}/rows.tsv"))
        print(f"{d:>7} T=1 vs T={t}: {p['identical']}/{p['rows']} identical, {p['argmax_changed']} argmax changed, "
              f"d_kld_upper95 {p['d_kld_upper95']:.6f}")
    p = M.paired(M.load_rows(HERE / f"run1/inv/t3/depth{d}/rows.tsv"), M.load_rows(HERE / f"run2/kld/depth{d}/rows.tsv"))
    print(f"{d:>7} run1 vs run2 at T=3: {p['identical']}/{p['rows']} identical, d_kld_upper95 {p['d_kld_upper95']:.6f}")
