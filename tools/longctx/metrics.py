"""The arithmetic of the long-context gates, with no engine and no I/O beyond reading rows: depth-KLD bucket summaries
and paired deltas, degeneration metrics on generated token ids, retrieval scoring, MoE route-flip counts, and the
bootstrap the arm comparisons use. tools/longctx/longctx_gate.py drives the engine and calls these; the tests in
test_longctx.py pin each definition.

Definitions and where they come from (each verified against the paper, see docs/longctx-gates.md):
  seq_rep_n       1 - unique n-grams / all n-grams of one sequence: Welleck et al., arXiv:1908.04319 (Eq. 10, n = 4)
  distinct_n      unique n-grams / all n-grams, pooled over every generation of an arm: Li et al., arXiv:1510.03055
  longest_repeat  the longest token span that occurs twice in one sequence (overlap allowed)
  tail_loop       the shortest period p <= max_period whose repetition covers the end of the sequence for at least
                  max(min_reps * p, min_len) tokens; its onset is where that periodic run starts. Holtzman et al.
                  (arXiv:1904.09751, Fig. 4) and Xu et al. (arXiv:2206.02369) show the repeat probability rises with
                  each repetition, so a run that reaches the end of a generation is the loop the gate counts.
"""
from __future__ import annotations

import math
import random
import sys
from collections import Counter
from pathlib import Path

try:
    import window_stats as W
except ImportError:  # imported as tools.longctx.metrics from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import window_stats as W

# ------------------------------------------------------------------ depth KLD rows (ppl_gate.hpp's --ppl-out)
ROW_FIELDS = ("chunk", "pos", "target", "nll", "nll_base", "kld", "same_top", "top", "top_base", "dlogp")


def load_rows(path) -> dict:
    """{(chunk, pos): (nll, nll_base, kld, same_top, top, top_base)} from a rows.tsv; the raw line is kept as [-1]
    so identity checks compare what the engine wrote."""
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 10:
                continue
            out[(int(p[0]), int(p[1]))] = (float(p[3]), float(p[4]), float(p[5]), int(p[6]), int(p[7]), int(p[8]),
                                           "\t".join(p[2:]))
    return out


def quantile(sorted_vals, q: float) -> float:
    """The nearest-rank quantile ppl_gate.py's summary uses (index round(q * (n - 1)))."""
    n = len(sorted_vals)
    return sorted_vals[min(n - 1, int(round(q * (n - 1))))]


def bucket_stats(rows: dict, qsa_min: int = 0) -> dict:
    """mean, per-window standard error, median, p99, max KLD and same-top-1 rate of one depth bucket. Raises
    ValueError when a scored position sits below `qsa_min`: such a row measures dense attention, not the sparse
    selection. Rows inside a window are correlated, so the standard error and interval come from the window means
    (window_stats.window_block), not from rows as if they were independent."""
    if not rows:
        raise ValueError("no rows")
    min_pos = min(pos for _, pos in rows)
    if min_pos < qsa_min:
        raise ValueError(f"a scored position ({min_pos}) is below {qsa_min}: that row never exercises QSA's top-k")
    k = sorted(v[2] for v in rows.values())
    n = len(k)
    mean = sum(k) / n
    keys = list(rows)
    out = {"rows": n, "chunks": len({c for c, _ in rows}), "min_pos": min_pos, "max_pos": max(p for _, p in rows),
           "kld_mean": mean, "kld_median": quantile(k, 0.5), "kld_p99": quantile(k, 0.99),
           "kld_max": k[-1], "top1": sum(v[3] for v in rows.values()) / n,
           "nll_minus_base": sum(v[0] - v[1] for v in rows.values()) / n}
    out.update(W.window_block(keys, [rows[x][2] for x in keys], "kld"))
    out["kld_se"] = out["kld_window_se"]
    out.update(W.window_block(keys, [rows[x][3] for x in keys], "top1"))
    return out


def paired(ref: dict, cand: dict) -> dict:
    """The candidate against the reference on their common positions: identical rows, mean KLD delta with its paired
    per-window standard error, z and the one-sided 95% upper bound (from window_stats, shared with ppl_gate.py; rows
    inside a window are correlated), p99 delta and same-top-1 delta (percentage points) with its per-window lower
    bound, and how many positions changed their argmax between the two runs."""
    keys = sorted(set(ref) & set(cand))
    if not keys:
        raise ValueError("no common positions")
    d = [cand[k][2] - ref[k][2] for k in keys]
    n = len(d)
    mean = sum(d) / n
    rk, ck = sorted(ref[k][2] for k in keys), sorted(cand[k][2] for k in keys)
    t = [cand[k][3] - ref[k][3] for k in keys]   # -1, 0, +1 per position: the paired same-top-1 change
    tm = sum(t) / n
    wm = W.window_means(keys, d)
    tw = [m for _, _, m in W.window_means(keys, t)]
    out = {"rows": n, "identical": sum(ref[k][6] == cand[k][6] for k in keys),
           "argmax_changed": sum(ref[k][4] != cand[k][4] for k in keys),
           "d_kld_mean": mean, "d_kld_p99": quantile(ck, 0.99) - quantile(rk, 0.99),
           "ref_kld_p99": quantile(rk, 0.99), "d_top1_pp": 100.0 * tm,
           "d_top1_lo95_pp": 100.0 * W.lower95(tw),
           "max_abs_d_kld": max(abs(x) for x in d),
           "d_kld_window_signflip_p": W.signflip_p([m for _, _, m in wm]),
           "d_kld_window_rows": [[c, k, m] for c, k, m in wm]}
    out.update(W.window_block(keys, d, "d_kld"))
    out["d_kld_se"] = out["d_kld_window_se"]
    out["d_kld_upper95"] = out["d_kld_window_upper95"]
    out["z"] = (mean / out["d_kld_se"] if out["d_kld_se"] > 0
                else (0.0 if mean == 0 else math.inf))
    return out


# ------------------------------------------------------------------ degeneration on token ids
def ngrams(tokens, n: int):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def seq_rep_n(tokens, n: int = 4) -> float:
    g = ngrams(tokens, n)
    return 0.0 if not g else 1.0 - len(set(g)) / len(g)


def distinct_n(sequences, n: int = 4) -> float:
    """Unique n-grams over all n-grams, pooled across `sequences` (an arm's generations)."""
    seen, total = set(), 0
    for s in sequences:
        g = ngrams(s, n)
        seen.update(g)
        total += len(g)
    return len(seen) / total if total else 0.0


def _repeats_at(tokens, length: int) -> bool:
    """Whether some span of `length` tokens occurs twice (rolling hash, collisions checked by comparison)."""
    if length == 0:
        return True
    mod, base = (1 << 61) - 1, 1_000_003
    h, power = 0, pow(base, length - 1, mod)
    seen: dict[int, list[int]] = {}
    for i, t in enumerate(tokens):
        if i >= length:
            h = (h - (tokens[i - length] + 1) * power) % mod
        h = (h * base + t + 1) % mod
        if i >= length - 1:
            start = i - length + 1
            for j in seen.get(h, ()):
                if tokens[j:j + length] == tokens[start:start + length]:
                    return True
            seen.setdefault(h, []).append(start)
    return False


def longest_repeat(tokens) -> int:
    """The length of the longest span that occurs at least twice (overlapping occurrences count). A span that repeats
    implies every shorter prefix of it repeats, so the length is found by binary search."""
    tokens = list(tokens)
    lo, hi = 0, max(0, len(tokens) - 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _repeats_at(tokens, mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def tail_loop(tokens, max_period: int = 256, min_reps: int = 4, min_len: int = 32):
    """(period, onset, run) of the loop that ends the sequence, or None. `run` counts the tokens from the onset to the
    end that repeat with that period (the first period included)."""
    tokens = list(tokens)
    n = len(tokens)
    for p in range(1, min(max_period, n // 2) + 1):
        i = n - 1
        while i - p >= 0 and tokens[i] == tokens[i - p]:
            i -= 1
        run = n - 1 - i + p if i < n - 1 else 0   # the matched tail plus the period it matched against
        if run >= max(min_reps * p, min_len):
            return p, n - run, run
    return None


def degeneration(tokens, **loop_kw) -> dict:
    """Every per-sequence metric the loop gate reports."""
    tl = tail_loop(tokens, **loop_kw)
    n = len(tokens)
    return {"tokens": n, "seq_rep_4": seq_rep_n(tokens, 4), "longest_repeat": longest_repeat(tokens),
            "longest_repeat_frac": longest_repeat(tokens) / n if n else 0.0, "loop": int(tl is not None),
            "loop_period": tl[0] if tl else 0, "loop_onset": tl[1] if tl else n}


# ------------------------------------------------------------------ arm comparisons
def bootstrap_delta(ref_by: dict, cand_by: dict, metric: str, iters: int = 2000, seed: int = 0) -> dict:
    """Candidate minus reference of a per-sequence metric, paired by prompt and seed, with a percentile bootstrap 95%
    interval that resamples prompts (generations of one prompt are not independent). `*_by`: {prompt: {seed: row}}."""
    prompts = sorted(set(ref_by) & set(cand_by))
    per = []
    for p in prompts:
        seeds = sorted(set(ref_by[p]) & set(cand_by[p]))
        if seeds:
            per.append(sum(cand_by[p][s][metric] - ref_by[p][s][metric] for s in seeds) / len(seeds))
    if not per:
        raise ValueError(f"{metric}: no common prompt and seed")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(per) for _ in per) / len(per) for _ in range(iters))
    return {"prompts": len(per), "delta": sum(per) / len(per), "lo95": means[int(0.025 * iters)],
            "hi95": means[min(iters - 1, int(0.975 * iters))]}


# ------------------------------------------------------------------ retrieval
def retrieval_score(output: str, expected) -> float:
    """RULER's string-match recall (arXiv:2404.06654): the fraction of expected values present in the output."""
    expected = list(expected)
    return sum(1 for e in expected if e in output) / len(expected) if expected else 0.0


# ------------------------------------------------------------------ MoE routes (the engine's --dump-routing records)
def route_positions(records, n_moe_layers: int):
    """Group (layer, ids) records into positions: one record per MoE layer per position, in layer order. Raises when
    the records do not divide into whole positions in that order."""
    if len(records) % n_moe_layers:
        raise ValueError(f"{len(records)} records do not divide into positions of {n_moe_layers} layers")
    out = []
    for i in range(0, len(records), n_moe_layers):
        pos = records[i:i + n_moe_layers]
        layers = [r[0] for r in pos]
        if layers != sorted(layers) or len(set(layers)) != n_moe_layers:
            raise ValueError(f"records {i}..{i + n_moe_layers - 1}: layers {layers} are not one pass over the model")
        out.append([frozenset(r[1]) for r in pos])
    return out


def route_flips(a, b) -> dict:
    """Per-layer flip rate (top-k sets differ), the share of positions with any flip, the first-flip layer histogram
    and the mean Jaccard of the top-k sets, for two equally long position lists from route_positions."""
    if len(a) != len(b) or not a:
        raise ValueError(f"route traces differ in length ({len(a)} vs {len(b)}) or are empty")
    n_l = len(a[0])
    per_layer = [0] * n_l
    first = Counter()
    any_flip, jac = [], 0.0
    for pa, pb in zip(a, b):
        flipped = [pa[l] != pb[l] for l in range(n_l)]
        for l, f in enumerate(flipped):
            per_layer[l] += f
            jac += len(pa[l] & pb[l]) / max(1, len(pa[l] | pb[l]))
        any_flip.append(any(flipped))
        if any(flipped):
            first[flipped.index(True)] += 1
    n = len(a)
    return {"positions": n, "any_flip_rate": sum(any_flip) / n, "per_layer_flip_rate": [x / n for x in per_layer],
            "first_flip_layer": dict(sorted(first.items())), "mean_jaccard": jac / (n * n_l), "flip_mask": any_flip}


def split_kld_by_flip(d_kld, flip_mask) -> dict:
    """The candidate-minus-reference KLD carried by positions whose routing flipped, against those whose did not."""
    if len(d_kld) != len(flip_mask):
        raise ValueError("KLD deltas and the flip mask differ in length")
    f = [d for d, m in zip(d_kld, flip_mask) if m]
    s = [d for d, m in zip(d_kld, flip_mask) if not m]
    tot = sum(abs(x) for x in d_kld)
    return {"flipped": len(f), "smooth": len(s), "mean_abs_d_flipped": sum(map(abs, f)) / len(f) if f else 0.0,
            "mean_abs_d_smooth": sum(map(abs, s)) / len(s) if s else 0.0,
            "flipped_share_of_abs_d": sum(map(abs, f)) / tot if tot else 0.0}
