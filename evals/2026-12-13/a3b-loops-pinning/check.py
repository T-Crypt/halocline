"""Compare the pilot's greedy generations: run a against run b per arm, and seed 0 against seed 1 inside a run.

usage: python3 check.py   (from this directory)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(arm: str) -> dict:
    rows = (json.loads(line) for line in (HERE / arm / "generations.jsonl").open())
    return {(r["chunk"], r["seed"]): r["tokens_out"] for r in rows}


def first_diff(a: list, b: list):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


for arm in ("unpinned", "pinned"):
    ra, rb = load(f"{arm}-a"), load(f"{arm}-b")
    same = 0
    for k in sorted(ra):
        d = first_diff(ra[k], rb[k])
        same += d is None
        print(f"{arm:9} chunk {k[0]} seed {k[1]}: " + ("identical" if d is None else f"differs from token {d}"))
    seeds = [ra[(c, 0)] == ra[(c, 1)] for c in sorted({c for c, _ in ra})]
    print(f"{arm:9} run a vs run b: {same}/{len(ra)} identical; seed 0 == seed 1 inside run a: {seeds}")
