#!/usr/bin/env python3
"""Perplexity and KL divergence through the decode path, against a llama.cpp base.

The base is `llama-perplexity --kl-divergence-base`'s file (wikitext-2, 512-token chunks, second half scored), or a
depth base from tools/depth_kld ("_logitsF": the scored window starts at the stored `first`, after a long prefix). The
engine runs as `--serve` with the model plus --ppl-base and --ppl-out; per chunk it reads the first half as a prompt
and teacher-forces the rest through verify windows of T tokens (see the engine's ppl_gate.hpp). Flags this tool does
not know are passed to the engine as they are; it sets only what the measurement needs (--spec 5,
no adaptive swaps, the first two visible GPUs when there are two: --gpu 0,1), and an engine flag given here replaces
that value.

  python3 tools/ppl_gate.py --model FILE.halo --base base.kld --out DIR [--engine-bin BIN] [--chunks 20] [--t 3]
                            [--gpu 0 ...]
  python3 tools/ppl_gate.py --report DIR/rows.tsv          # summary of a finished run
  python3 tools/ppl_gate.py --diff A/rows.tsv B/rows.tsv   # row by row: identical rows, largest NLL/KLD change

`--diff` accepts `.xz` compressed rows files. Besides the identical-row count it reports changed top tokens: the
count and share of rows whose top token differs, the 95% share interval from the same block bootstrap as the KLD
delta, the split against the base (right to wrong, wrong to right, wrong to another wrong, total), and the median,
p99 and max of |dNLL|. The direction test is a two-sided sign-flip over per-window net counts (right to wrong minus
wrong to right), not McNemar over rows, because rows inside a window are correlated; it is exact up to 16 windows
and 200k seeded flips beyond. A large symmetric split is a rounding difference; an unequal split is a quality
change.
"""
from __future__ import annotations

import argparse
import lzma
import math
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # window_stats.py sits beside this script
import greedy_identity  # noqa: E402
import window_stats as W  # noqa: E402

ENGINE_BIN = Path(__file__).resolve().parents[1] / "build" / "bin" / "halocline"


def open_rows(path: str):
    """Open a rows.tsv, plain or .xz."""
    return lzma.open(path, "rt") if str(path).endswith(".xz") else open(path)


def read_base(path: str):
    """(n_ctx, n_vocab, n_chunk, first, chunks): `first` is n_ctx/2 in a stock base, stored after n_chunk in a depth base."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic not in (b"_logits_", b"_logitsF"):
            sys.exit(f"{path}: not a llama.cpp KL-divergence base")
        n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
        first = struct.unpack("<i", f.read(4))[0] if magic == b"_logitsF" else n_ctx // 2
        if not 1 <= first <= n_ctx - 2:
            sys.exit(f"{path}: scored window start {first} is outside 1 .. n_ctx-2 (n_ctx {n_ctx})")
        toks = struct.unpack(f"<{n_ctx * n_chunk}i", f.read(4 * n_ctx * n_chunk))
    return n_ctx, n_vocab, n_chunk, first, [toks[k * n_ctx:(k + 1) * n_ctx] for k in range(n_chunk)]


def context_for(n_ctx: int) -> int:
    """--max-context for a base of n_ctx tokens: the engine admits prompt + max_new + 8 <= context, and a chunk's prompt
    plus its teacher-forced rows are n_ctx tokens (evals/2026-11-17/halocline-d8-depth ran depth + 1,033 for 1,024 rows).
    4096 for the stock 512-token gate."""
    return max(4096, n_ctx + 8)


def summary(rows_path: str, extra: dict | None = None) -> str:
    nll, nllb, kld, same, dlp = [], [], [], 0, []
    chunk_of, same_of = [], []
    chunks = set()
    with open_rows(rows_path) as fh:
        lines = fh.readlines()
    for line in lines:
        f = line.split("\t")
        if len(f) < 10:
            continue
        chunks.add(int(f[0]))
        chunk_of.append(int(f[0])); same_of.append(int(f[6]))
        nll.append(float(f[3])); nllb.append(float(f[4])); kld.append(float(f[5]))
        same += int(f[6]); dlp.append(float(f[9]))
    n = len(nll)
    if n == 0:
        return "no rows"
    ks = sorted(kld)
    pct = lambda q: ks[min(n - 1, int(round(q * (n - 1))))]
    mn = sum(nll) / n
    se = math.sqrt(max(0.0, sum(v * v for v in nll) / n - mn * mn) / max(1, n - 1))
    wm = W.window_means([(c, i) for i, c in enumerate(chunk_of)], kld)
    xs = [m for _, _, m in wm]
    lo, hi = W.interval95(xs)
    km = sum(kld) / n
    kse = math.sqrt(max(0.0, sum(v * v for v in kld) / n - km * km) / max(1, n - 1))
    tw = [m for _, _, m in W.window_means([(c, i) for i, c in enumerate(chunk_of)], same_of)]
    tlo, thi = W.interval95([100.0 * x for x in tw])
    out = [f"chunks {len(chunks)}  rows {n}",
           f"PPL {math.exp(mn):.4f} +/- {math.exp(mn) * se:.4f}   base PPL {math.exp(sum(nllb) / n):.4f}   "
           f"ln(PPL/base) {mn - sum(nllb) / n:.5f}",
           f"KLD mean {km:.5f}  median {pct(0.5):.5f}  p99 {pct(0.99):.4f}  max {ks[-1]:.4f}",
           f"  per window ({len(xs)}): mean {sum(xs) / len(xs):.5f}  SE {W.mean_se(xs):.5f}  "
           f"95% [{lo:.5f}, {hi:.5f}]   (row-iid SE {kse:.5f}, too narrow: rows inside a window are correlated)",
           f"same top-1 {100.0 * same / n:.2f}%   per window: {100.0 * sum(tw) / len(tw):.2f}%  "
           f"95% [{tlo:.2f}, {thi:.2f}]   mean |dlogp| of the base top-1 {sum(dlp) / n:.5f}"]
    if extra:
        out.append("  ".join(f"{k} {v}" for k, v in extra.items()))
    return "\n".join(out)


BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261218


def _quantile_sorted(vals: list[float], q: float) -> float:
    """The nearest-rank quantile ppl_gate's summary uses (`round(q * (n - 1))`)."""
    return vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))]


def block_bootstrap(keys, a_values, b_values, blocks=None, iters: int = BOOTSTRAP_RESAMPLES,
                    seed: int = BOOTSTRAP_SEED, events=None) -> dict:
    """Paired block bootstrap of mean KLD delta and p99 KLD delta (B minus A) over common rows.

    `blocks` gives each row's resampling block: chunk by default, or conversation when supplied. Each resample
    draws blocks with replacement and carries every row of a drawn block in both builds, so rows inside a block are
    never treated as independent. `events`, when given, is a 0/1 list per row whose resampled share interval is
    computed in the same resamples. The seed is fixed for a deterministic interval."""
    if blocks is None:
        blocks = [k[0] if len(k) == 3 else int(k[0]) for k in keys]
    order = sorted(set(blocks))
    k_blocks = len(order)
    groups = {x: [] for x in order}
    for i, block in enumerate(blocks):
        groups[block].append(i)
    group_a = [[float(a_values[i]) for i in groups[x]] for x in order]
    group_b = [[float(b_values[i]) for i in groups[x]] for x in order]
    group_d = [[float(b_values[i]) - float(a_values[i]) for i in groups[x]] for x in order]
    sums_d = [sum(x) for x in group_d]
    counts = [len(x) for x in group_a]
    group_e = [[int(events[i]) for i in groups[x]] for x in order] if events is not None else None
    sum_e = [sum(x) for x in group_e] if group_e is not None else None
    all_a = sorted(float(x) for x in a_values)
    all_b = sorted(float(x) for x in b_values)
    n = len(all_a)
    mean_delta = sum(sums_d) / n
    p99_delta = _quantile_sorted(all_b, 0.99) - _quantile_sorted(all_a, 0.99)
    rng = random.Random(seed)
    means, p99s, shares = [], [], []
    for _ in range(iters):
        picks = [rng.randrange(k_blocks) for _ in range(k_blocks)]
        total = sum(counts[i] for i in picks)
        means.append(sum(sums_d[i] for i in picks) / total)
        if group_e is not None:
            shares.append(sum(sum_e[i] for i in picks) / total)
        sa, sb = [], []
        for i in picks:
            sa.extend(group_a[i])
            sb.extend(group_b[i])
        sa.sort()
        sb.sort()
        p99s.append(_quantile_sorted(sb, 0.99) - _quantile_sorted(sa, 0.99))
    means.sort()
    p99s.sort()

    def bounds(xs):
        return xs[int(0.025 * iters)], xs[min(iters - 1, int(0.975 * iters))]

    mean_lo, mean_hi = bounds(means)
    p99_lo, p99_hi = bounds(p99s)
    out = {"blocks": k_blocks, "resamples": iters, "seed": seed,
           "mean_delta": mean_delta, "mean_lo95": mean_lo, "mean_hi95": mean_hi,
           "p99_delta": p99_delta, "p99_lo95": p99_lo, "p99_hi95": p99_hi}
    if group_e is not None:
        shares.sort()
        share_lo, share_hi = bounds(shares)
        out.update({"events_mean": sum(sum_e) / n, "events_lo95": share_lo, "events_hi95": share_hi})
    return out


def truncation_halves(keys, a_values, b_values) -> dict:
    """Mean KLD of A, B and their paired delta over the first and second halves of each chunk (by position)."""
    groups: dict = {}
    for key, av, bv in zip(keys, a_values, b_values):
        if len(key) == 3:
            chunk = (key[0], int(key[1]))
            pos = int(key[2])
        else:
            chunk = (None, int(key[0]))
            pos = int(key[1])
        groups.setdefault(chunk, []).append((pos, float(av), float(bv)))
    halves = {"first": [], "second": []}
    for rows in groups.values():
        rows.sort(key=lambda x: x[0])
        mid = len(rows) // 2
        halves["first"].extend(rows[:mid])
        halves["second"].extend(rows[mid:])

    def means(rows):
        if not rows:
            return {"rows": 0, "a": 0.0, "b": 0.0, "d": 0.0}
        return {"rows": len(rows), "a": sum(x[1] for x in rows) / len(rows),
                "b": sum(x[2] for x in rows) / len(rows),
                "d": sum(x[2] - x[1] for x in rows) / len(rows)}

    return {"first": means(halves["first"]), "second": means(halves["second"])}


def diff(pa: str, pb: str) -> str:
    def load(p):
        out = {}
        with open_rows(p) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) < 10:
                    continue
                key = (f[10], f[0], f[1]) if len(f) > 10 and f[10] != "" else (f[0], f[1])
                out[key] = f
        return out

    def key_order(k):
        if len(k) == 3:
            return (str(k[0]), int(k[1]), int(k[2]))
        return ("", int(k[0]), int(k[1]))

    a, b = load(pa), load(pb)
    keys = sorted(set(a) & set(b), key=key_order)
    if not keys:
        return "no common rows"
    same = sum(a[k][3:] == b[k][3:] for k in keys)
    top = sum(a[k][7] == b[k][7] for k in keys)
    dn = max(abs(float(a[k][3]) - float(b[k][3])) for k in keys)
    dk = max(abs(float(a[k][5]) - float(b[k][5])) for k in keys)
    first = next((k for k in keys if a[k][3:] != b[k][3:]), None)
    if first is None:
        first_text = "none"
    elif len(first) == 3:
        first_text = "conversation %s chunk %s pos %s" % first
    else:
        first_text = "chunk %s pos %s" % first
    ak = [float(a[k][5]) for k in keys]
    bk = [float(b[k][5]) for k in keys]
    d = [y - x for x, y in zip(ak, bk)]
    wm = W.window_means(keys, d)
    xs = [m for _, _, m in wm]
    lo, hi = W.interval95(xs)
    dm = sum(d) / len(d)
    dse = math.sqrt(sum((x - dm) ** 2 for x in d) / max(1, len(d) - 1) / len(d))
    has_conv = any(len(k) == 3 for k in keys)
    blocks = [k[0] if len(k) == 3 else int(k[0]) for k in keys]
    # top-token changes and their split against the base (same_top is field 6, top is field 7)
    changed = [int(a[k][7] != b[k][7]) for k in keys]
    r2w = sum(1 for k in keys if a[k][7] != b[k][7] and a[k][6] == "1" and b[k][6] == "0")
    w2r = sum(1 for k in keys if a[k][7] != b[k][7] and a[k][6] == "0" and b[k][6] == "1")
    w2w = sum(1 for k in keys if a[k][7] != b[k][7] and a[k][6] == "0" and b[k][6] == "0")
    dnll = sorted(abs(float(a[k][3]) - float(b[k][3])) for k in keys)
    # per-window net direction for the sign-flip test (right to wrong +1, wrong to right -1)
    net = {blk: 0 for blk in blocks}
    for k, c in zip(keys, changed):
        if not c:
            continue
        blk = k[0] if len(k) == 3 else int(k[0])
        if a[k][6] == "1" and b[k][6] == "0":
            net[blk] += 1
        elif a[k][6] == "0" and b[k][6] == "1":
            net[blk] -= 1
    direction_p = W.signflip_p2([net[b] for b in sorted(net, key=str)])
    bs = block_bootstrap(keys, ak, bk, blocks, events=changed)
    half = truncation_halves(keys, ak, bk)
    unit = "conversations" if has_conv else "chunks"
    n_rows = len(keys)
    changed_n = sum(changed)
    return "\n".join([
        f"rows {n_rows}: identical {same} ({100.0 * same / n_rows:.2f}%), same top-1 {top}, "
        f"max |dNLL| {dn:.6f}, max |dKLD| {dk:.6f}, first difference {first_text}",
        f"changed top-1 {changed_n} of {n_rows} ({100.0 * changed_n / n_rows:.2f}%)  "
        f"95% [{100.0 * bs['events_lo95']:.2f}%, {100.0 * bs['events_hi95']:.2f}%]  "
        f"right to wrong {r2w}  wrong to right {w2r}  wrong to another wrong {w2w}  total {changed_n}  "
        f"direction sign-flip p={direction_p:.3f}",
        f"|dNLL| median {_quantile_sorted(dnll, 0.5):.6f}  "
        f"p99 {_quantile_sorted(dnll, 0.99):.6f}  max {dnll[-1]:.6f}",
        f"per window ({len(xs)}): dKLD mean {sum(xs) / len(xs):+.5f}  SE {W.mean_se(xs):.5f}  "
        f"95% [{lo:+.5f}, {hi:+.5f}]   sign-flip p={W.signflip_p(xs):.3f}   "
        f"(row-iid: {dm:+.5f} +/- {dse:.5f}, z {dm / dse if dse else 0:.2f}, too narrow)",
        f"block bootstrap ({bs['resamples']} resamples over {bs['blocks']} {unit}, seed {bs['seed']}): "
        f"dKLD mean {bs['mean_delta']:+.5f} 95% [{bs['mean_lo95']:+.5f}, {bs['mean_hi95']:+.5f}]  "
        f"p99 {bs['p99_delta']:+.5f} 95% [{bs['p99_lo95']:+.5f}, {bs['p99_hi95']:+.5f}]",
        f"truncation bias (mean KLD over chunk halves): first half A {half['first']['a']:+.5f} "
        f"B {half['first']['b']:+.5f} dKLD {half['first']['d']:+.5f} ({half['first']['rows']} rows); "
        f"second half A {half['second']['a']:+.5f} B {half['second']['b']:+.5f} "
        f"dKLD {half['second']['d']:+.5f} ({half['second']['rows']} rows)",
    ])


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def placement_flags(model: str) -> list[str]:
    """`--adapt-swaps 0` for a sparse pack, so the expert tiers stay where they started; nothing for a dense pack,
    whose engine refuses the flag as unknown. A path that is not a readable pack (a mock engine's) counts as sparse."""
    try:
        return greedy_identity.pinned_flags(model)
    except (OSError, ValueError, KeyError):
        return list(greedy_identity.SPARSE_PINNED)


def set_args(args: list[str], extra: list[str]) -> list[str]:
    """`args` with each flag of `extra` replacing the same flag (and its value) in `args`, or added."""
    out = list(args)
    i = 0
    while i < len(extra):
        flag = extra[i]
        has_value = i + 1 < len(extra) and not extra[i + 1].startswith("--")
        value = [extra[i + 1]] if has_value else []
        if flag in out:
            j = out.index(flag)
            old_has_value = j + 1 < len(out) and not out[j + 1].startswith("--")
            out[j:j + 1 + old_has_value] = [flag, *value]
        else:
            out += [flag, *value]
        i += 1 + has_value
    return out


def run(a) -> int:
    n_ctx, n_vocab, n_chunk, first, chunks = read_base(a.base)
    args = ["--model", str(Path(a.model).resolve()), "--spec", "5", *placement_flags(a.model),
            "--max-context", str(context_for(n_ctx))]
    if gpu_count() > 1:
        args += ["--gpu", "0,1"]
    args = set_args(args, a.engine_args + ["--ppl-base", str(Path(a.base).resolve())])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = out / "rows.tsv"
    rows.unlink(missing_ok=True)
    args = set_args(args, ["--ppl-out", str(rows)])
    log = open(out / "engine.log", "w")
    log.write(f"ppl_gate: engine={a.engine_bin} T={a.t} chunks={a.chunks} args={' '.join(args)}\n")
    log.flush()
    t0 = time.time()
    eng = subprocess.Popen([a.engine_bin, "--serve", *args], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    try:
        for line in eng.stdout:
            if line.startswith("READY"):
                break
        else:
            print("the engine exited before READY; see", out / "engine.log")
            return 1
        t_load = time.time() - t0
        hits = look = off = 0
        pp_ms = dec_ms = 0.0
        nc = min(a.chunks, n_chunk) if a.chunks > 0 else n_chunk
        t1 = time.time()
        for k in range(nc):
            ids = ",".join(str(t) for t in chunks[k][:first + 1])
            eng.stdin.write(f"GEN {n_ctx - 1 - first} ppl={k} ppl_t={a.t} {ids}\n")
            eng.stdin.flush()
            for line in eng.stdout:
                if line.startswith("ERR"):
                    print(f"chunk {k}: {line.strip()}")
                    return 1
                if line.startswith("DONE"):
                    f = line.split()
                    pp_ms += float(f[3]); dec_ms += float(f[4])
                    if f[8] != "0":
                        print(f"chunk {k}: {f[8]} prompt tokens reused from an earlier request")
                    if len(f) > 10:
                        hits += int(f[9]); look += int(f[10])
                    if len(f) > 15:
                        off += int(f[15])
                    break
            else:
                print(f"chunk {k}: the engine exited; see", out / "engine.log")
                return 1
            if a.progress and (k + 1) % a.progress == 0:
                print(f"  {k + 1}/{nc} chunks, {time.time() - t1:.0f} s", flush=True)
        t_run = time.time() - t1
        eng.stdin.write("QUIT\n")
        eng.stdin.flush()
    finally:
        try:
            eng.wait(timeout=60)
        except subprocess.TimeoutExpired:
            eng.kill()
    extra = {"T": a.t, "load s": f"{t_load:.0f}", "run s": f"{t_run:.1f}",
             "prompt ms/chunk": f"{pp_ms / nc:.0f}", "decode ms/chunk": f"{dec_ms / nc:.0f}",
             "decode routed experts": f"{look + off}: VRAM hits {100.0 * hits / max(1, look + off):.1f}%, "
                                      f"PCIe {100.0 * off / max(1, look + off):.1f}%, "
                                      f"CPU {100.0 * (look - hits) / max(1, look + off):.1f}%"}
    rep = summary(str(rows), extra)
    (out / "report.txt").write_text(f"engine {a.engine_bin}\nargs {' '.join(args)}\n{rep}\n")
    print(rep)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="the .halo file")
    ap.add_argument("--engine-bin", default=str(ENGINE_BIN) if ENGINE_BIN.is_file() else None,
                    help="the engine binary (default: build/bin/halocline in the repo)")
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--chunks", type=int, default=0, help="the first N chunks (0: all)")
    ap.add_argument("--t", type=int, default=3, help="tokens per verify window")
    ap.add_argument("--progress", type=int, default=10, help="a progress line every N chunks (0: none)")
    ap.add_argument("--report", help="print the summary of an existing rows.tsv and exit")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"), help="compare two rows.tsv files row by row and exit")
    a, extra = ap.parse_known_args()
    a.engine_args = extra
    if a.diff:
        print(diff(*a.diff))
        return 0
    if a.report:
        print(summary(a.report))
        return 0
    if not (a.model and a.base and a.out):
        ap.error("--model, --base and --out are required")
    if not a.engine_bin:
        ap.error("no engine binary: pass --engine-bin")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
