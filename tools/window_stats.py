"""Window-aware statistics for KLD rows.

Rows are contiguous positions. Consecutive rows inside one 512-token window are correlated, so a standard error over
rows treats the run as more independent than it is (issue #42, 2026-12-11). These helpers compute the same quantities
over windows: one mean per chunk, an interval over the window means, and an exact sign-flip test for small counts.

Four windows is the depth-gate case: the two-sided 95% interval uses t with 3 df (3.182), and the one-sided 95% upper
bound uses 2.353. The normal limit applies past 10 windows.
"""
from __future__ import annotations

import itertools
import math
import random

# Student t quantiles for df 1..10; past that the normal value is close enough for a gate readout.
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
        6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281}
T95 = {1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150,
       6: 1.9432, 7: 1.8946, 8: 1.8595, 9: 1.8331, 10: 1.8125}


def t975(df: int) -> float:
    return T975.get(df, 1.9600)


def t95(df: int) -> float:
    return T95.get(df, 1.6449)


def window_means(keys, values) -> list[tuple[int, int, float]]:
    """[(chunk, rows, mean)] in chunk order. `keys` are (chunk, pos) pairs, one per value."""
    acc: dict[int, list[float]] = {}
    for k, v in zip(keys, values):
        acc.setdefault(k[0], []).append(v)
    return [(c, len(xs), sum(xs) / len(xs)) for c, xs in sorted(acc.items())]


def mean_se(xs) -> float:
    xs = list(xs)
    k = len(xs)
    if k < 2:
        return 0.0
    m = sum(xs) / k
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (k - 1) / k)


def interval95(xs) -> tuple[float, float]:
    """Two-sided 95% t interval over the values (one value per window)."""
    xs = list(xs)
    if not xs:
        return (0.0, 0.0)
    m = sum(xs) / len(xs)
    half = t975(len(xs) - 1) * mean_se(xs)
    return (m - half, m + half)


def upper95(xs) -> float:
    """One-sided 95% upper bound over the values, the form the gate compares against a limit."""
    xs = list(xs)
    if not xs:
        return 0.0
    return sum(xs) / len(xs) + t95(len(xs) - 1) * mean_se(xs)


def lower95(xs) -> float:
    """One-sided 95% lower bound over the values."""
    xs = list(xs)
    if not xs:
        return 0.0
    return sum(xs) / len(xs) - t95(len(xs) - 1) * mean_se(xs)


def signflip_p(deltas) -> float:
    """One-sided exact sign-flip p for mean(deltas) > 0: the share of sign assignments whose mean is at least the
    observed one. Exact to 16 windows, beyond that 200k seeded flips."""
    d = list(deltas)
    k = len(d)
    if k == 0:
        return 1.0
    observed = sum(d) / k
    if k <= 16:
        hits = 0
        for signs in itertools.product((1, -1), repeat=k):
            if sum(x * s for x, s in zip(d, signs)) / k >= observed:
                hits += 1
        return hits / (2 ** k)
    rng = random.Random(20261211)
    hits = 0
    n = 200_000
    for _ in range(n):
        s = sum(x if rng.random() < 0.5 else -x for x in d) / k
        hits += s >= observed
    return hits / n


def signflip_p2(deltas) -> float:
    """Two-sided exact sign-flip p for mean(deltas) != 0: the share of sign assignments whose absolute mean is at
    least the observed absolute mean. Exact to 16 windows, beyond that 200k seeded flips."""
    d = list(deltas)
    k = len(d)
    if k == 0:
        return 1.0
    observed = abs(sum(d) / k)
    if k <= 16:
        hits = 0
        for signs in itertools.product((1, -1), repeat=k):
            if abs(sum(x * s for x, s in zip(d, signs)) / k) >= observed:
                hits += 1
        return hits / (2 ** k)
    rng = random.Random(20261211)
    hits = 0
    n = 200_000
    for _ in range(n):
        s = abs(sum(x if rng.random() < 0.5 else -x for x in d) / k)
        hits += s >= observed
    return hits / n


def window_block(keys, values, label: str = "kld") -> dict:
    """The summary fields for one series: k, mean of window means, SE over windows, the two-sided interval and the
    one-sided upper bound. `values` are in `keys` order."""
    wm = window_means(keys, values)
    xs = [m for _, _, m in wm]
    lo, hi = interval95(xs)
    return {f"{label}_windows": len(wm), f"{label}_window_mean": sum(xs) / len(xs) if xs else 0.0,
            f"{label}_window_se": mean_se(xs), f"{label}_window_lo95": lo, f"{label}_window_hi95": hi,
            f"{label}_window_upper95": upper95(xs)}
