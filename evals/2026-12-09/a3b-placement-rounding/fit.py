#!/usr/bin/env python3
"""R1 fit: mean KLD to BF16, and the same-top-1 rate, against the CPU share of the scored windows' expert evaluations, per base.

    fit.py RUN_DIR [--boot 4000]

Reads RUN_DIR/cpu-share.tsv (arm, base, hits, lookups, cpu_share) and RUN_DIR/<arm>-<base>/rows.tsv (ppl_gate rows:
chunk, pos, ..., KLD in column 6). Every arm scores the same chunks and positions, so the fit is paired: a bootstrap
resamples chunks, keeps each chunk's rows in every arm, and refits. Reports the least-squares line KLD = a + b * share,
its intercept a (the floor of a run with no CPU experts) with a 95% interval, the slope, and the residual of each arm
from the line, whose pattern says whether the trend is linear. The same fit runs on same top-1 (%, column 7): a KLD
that moves while top-1 stays flat means placement moves probability mass in the tail without flipping the argmax. The repeat arm (4600b) is left out of the fit and
reported as the run-to-run difference.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path


def chunk_means(rows_tsv: Path, col: int = 5, scale: float = 1.0) -> dict:
    s, n = defaultdict(float), defaultdict(int)
    for line in rows_tsv.read_text().splitlines():
        f = line.split("\t")
        if len(f) < 6 or not f[0].lstrip("-").isdigit():
            continue
        c = int(f[0])
        s[c] += scale * float(f[col])
        n[c] += 1
    return {c: (s[c], n[c]) for c in s}


def fit(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    run = Path(a.run)
    share = {}
    for line in (run / "cpu-share.tsv").read_text().splitlines():
        f = line.split("\t")
        share[(f[0], f[1])] = float(f[4].split("=")[1])
    for base in sorted({b for _, b in share}):
        arms = [arm for arm, b in share if b == base and not arm.endswith("b")]
        for metric, col, scale in (("KLD", 5, 1.0), ("top-1 %", 6, 100.0)):
            report(run, base, arms, share, metric, col, scale, a.boot)


def report(run, base, arms, share, metric, col, scale, n_boot):
    if True:
        per = {arm: chunk_means(run / f"{arm}-{base}" / "rows.tsv", col, scale) for arm in arms}
        chunks = sorted(set.intersection(*(set(p) for p in per.values())))

        def kld(arm, cs):
            t = sum(per[arm][c][0] for c in cs)
            n = sum(per[arm][c][1] for c in cs)
            return t / n

        xs = [share[(arm, base)] for arm in arms]
        a0, b0 = fit(xs, [kld(arm, chunks) for arm in arms])
        rng = random.Random(0)
        boots = []
        for _ in range(n_boot):
            cs = [rng.choice(chunks) for _ in chunks]
            boots.append(fit(xs, [kld(arm, cs) for arm in arms]))
        ia = sorted(x[0] for x in boots)
        ib = sorted(x[1] for x in boots)
        lo, hi = int(0.025 * n_boot), int(0.975 * n_boot) - 1
        print(f"base {base}, {metric}: {len(chunks)} chunks, arms {', '.join(arms)}")
        print(f"  intercept (no CPU experts) {a0:.6f}  95% [{ia[lo]:.6f}, {ia[hi]:.6f}]")
        print(f"  slope per unit CPU share   {b0:.6f}  95% [{ib[lo]:.6f}, {ib[hi]:.6f}]")
        for arm, x in sorted(zip(arms, xs), key=lambda t: t[1]):
            y = kld(arm, chunks)
            print(f"  {arm:>6}  share {x:.4f}  {metric} {y:.6f}  residual {y - (a0 + b0 * x):+.6f}")
        for arm, b in share:
            if b == base and arm.endswith("b"):
                rp = chunk_means(run / f"{arm}-{base}" / "rows.tsv", col, scale)
                orig = arm[:-1]
                cs = [c for c in chunks if c in rp]
                d = sum(rp[c][0] for c in cs) / sum(rp[c][1] for c in cs) - kld(orig, cs)
                print(f"  repeat {arm} minus {orig}: {d:+.6f}")


if __name__ == "__main__":
    main()
