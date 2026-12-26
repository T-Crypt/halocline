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
"""
from __future__ import annotations

import argparse
import math
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # window_stats.py sits beside this script
import greedy_identity  # noqa: E402
import window_stats as W  # noqa: E402

ENGINE_BIN = Path(__file__).resolve().parents[1] / "build" / "bin" / "halocline"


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
    for line in open(rows_path):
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


def diff(pa: str, pb: str) -> str:
    def load(p):
        return {(f[0], f[1]): f for f in (l.rstrip("\n").split("\t") for l in open(p)) if len(f) >= 10}
    a, b = load(pa), load(pb)
    keys = sorted(set(a) & set(b), key=lambda k: (int(k[0]), int(k[1])))
    if not keys:
        return "no common rows"
    same = sum(a[k][3:] == b[k][3:] for k in keys)
    top = sum(a[k][7] == b[k][7] for k in keys)
    dn = max(abs(float(a[k][3]) - float(b[k][3])) for k in keys)
    dk = max(abs(float(a[k][5]) - float(b[k][5])) for k in keys)
    first = next((k for k in keys if a[k][3:] != b[k][3:]), None)
    d = [float(b[k][5]) - float(a[k][5]) for k in keys]
    wm = W.window_means(keys, d)
    xs = [m for _, _, m in wm]
    lo, hi = W.interval95(xs)
    dm = sum(d) / len(d)
    dse = math.sqrt(sum((x - dm) ** 2 for x in d) / max(1, len(d) - 1) / len(d))
    return "\n".join([
        f"rows {len(keys)}: identical {same} ({100.0 * same / len(keys):.2f}%), same top-1 {top}, "
        f"max |dNLL| {dn:.6f}, max |dKLD| {dk:.6f}, first difference "
        f"{'none' if first is None else 'chunk %s pos %s' % first}",
        f"per window ({len(xs)}): dKLD mean {sum(xs) / len(xs):+.5f}  SE {W.mean_se(xs):.5f}  "
        f"95% [{lo:+.5f}, {hi:+.5f}]   sign-flip p={W.signflip_p(xs):.3f}   "
        f"(row-iid: {dm:+.5f} +/- {dse:.5f}, z {dm / dse if dse else 0:.2f}, too narrow)",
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


def default_spec(model: str) -> str:
    """The gate's verify-window default. mistral5 has no batched ppl gate base yet: one row."""
    try:
        return "0" if greedy_identity.arch_of(model) == "mistral5" else "5"
    except (OSError, ValueError, KeyError):
        return "5"


def run(a) -> int:
    n_ctx, n_vocab, n_chunk, first, chunks = read_base(a.base)
    args = ["--model", str(Path(a.model).resolve()), "--spec", default_spec(a.model), *placement_flags(a.model),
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
    if extra and extra[0] == "--":
        extra = extra[1:]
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
