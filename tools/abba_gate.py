#!/usr/bin/env python3
"""Compare two builds on speed and KLD: REF, NEW, NEW, REF on one host, with checks that the host was fit to measure.

  python3 tools/abba_gate.py REF_BENCH NEW_BENCH --model PACK.halo --base BASE.kld --out DIR \\
      [--expect pp131072=6019 ...] [--power 350] [-- ENGINE ARGS...]
  python3 tools/abba_gate.py --judge DIR [--expect ...]      # the verdict of a finished run again

Each run is one `halocline-bench` (decode, prefill, and the KLD gate against --base). The gate stops at the first run
that fails or whose rows.tsv is short, because a missing run leaves a pair that cannot be compared.

Exit code and verdict:
  0 PASS      no metric lost more than --tol, and the paired KLD interval of NEW - REF holds 0 or lies below it
  1 FAIL      a loss
  2 INVALID   a run is missing or short
  3 REFUSED   the host is not fit to start (RAM, VRAM in use, power limit)
  4 RETRY     the host moved during the run: memory ran low, or two runs of one build differ by more than --tol, or REF
              is far below --expect. It says nothing about NEW.

Hold a GPU lease around this script. The tool starts one engine at a time and stops nothing that it did not start.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppl_gate  # noqa: E402

LEGS = ("ref1", "new1", "new2", "ref2")
PAIRS = (("ref1", "new1"), ("ref2", "new2"))
EXIT = {"PASS": 0, "FAIL": 1, "INVALID": 2, "REFUSED": 3, "RETRY": 4}


def host_memory(meminfo: str = "/proc/meminfo", vmstat: str = "/proc/vmstat") -> dict:
    """MiB figures of /proc/meminfo and the swap and major-fault counters of /proc/vmstat."""
    info = {k: int(v.split()[0]) // 1024 for k, v in
            (x.split(":", 1) for x in Path(meminfo).read_text().splitlines() if ":" in x)}
    stat = dict(x.split() for x in Path(vmstat).read_text().splitlines())
    return {"available": info["MemAvailable"], "shmem": info.get("Shmem", 0), "unevictable": info.get("Unevictable", 0),
            "swapped_in_pages": int(stat.get("pswpin", 0)), "swapped_out_pages": int(stat.get("pswpout", 0)),
            "major_faults": int(stat.get("pgmajfault", 0))}


def gpu_state() -> dict | None:
    """Used MiB and the enforced power limit of the first GPU; None when nvidia-smi does not answer."""
    try:
        out = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        used, limit = out.strip().splitlines()[0].split(",")
        return {"used": int(used), "power": float(limit)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def refusals(mem: dict, gpu: dict | None, min_available: int, max_used: int, power: float | None) -> list[str]:
    """Why this host must not start a measurement; empty when it can."""
    out = []
    if mem["available"] < min_available:
        out.append(f"{mem['available']} MiB of RAM available, {min_available} needed "
                   f"(tmpfs and shared memory hold {mem['shmem']} MiB)")
    if gpu is None:
        out.append("nvidia-smi did not report the GPU")
        return out
    if gpu["used"] > max_used:
        out.append(f"{gpu['used']} MiB of VRAM in use, at most {max_used} allowed")
    if power is not None and abs(gpu["power"] - power) > 0.5:
        out.append(f"the power limit is {gpu['power']:.0f} W, {power:.0f} W asked")
    return out


class MemoryWatch:
    """The lowest MemAvailable while a run lasts, and what the host swapped and faulted in that time."""

    def __init__(self, every: float = 1.0):
        self.every, self.stop, self.low = every, threading.Event(), None

    def _loop(self):
        while not self.stop.wait(self.every):
            self.low = min(self.low, host_memory()["available"])

    def __enter__(self):
        self.start = host_memory()
        self.low = self.start["available"]
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        end = host_memory()
        self.record = {"available_before": self.start["available"], "available_low": min(self.low, end["available"]),
                       "available_after": end["available"], "shmem_before": self.start["shmem"],
                       **{k: end[k] - self.start[k] for k in ("swapped_in_pages", "swapped_out_pages", "major_faults")}}


def read_rows(path: Path) -> dict:
    """(chunk, position) -> KLD of a rows.tsv."""
    rows = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 10:
                rows[(f[0], f[1])] = float(f[5])
    return rows


def leg_error(leg: Path, rows_wanted: int) -> str | None:
    """Why this run cannot be used; None when it can."""
    try:
        doc = json.loads((leg / "bench.json").read_text())
    except (OSError, ValueError) as e:
        return f"{leg.name}: no usable bench.json ({e})"
    if not doc.get("summary"):
        return f"{leg.name}: bench.json holds no speed summary"
    if rows_wanted:
        rows = leg / "rows.tsv"
        got = len(read_rows(rows)) if rows.is_file() else 0
        if got != rows_wanted:
            return f"{leg.name}: rows.tsv holds {got} rows, {rows_wanted} expected"
    return None


def speed_verdict(ref: list[float], new: list[float], tol: float, expect: float | None, expect_tol: float) -> tuple:
    """(verdict, change in percent) of one metric: RETRY, FAIL, FASTER or PASS."""
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    change = 100.0 * (mean(new) - mean(ref)) / mean(ref)
    spread = max(100.0 * (max(x) - min(x)) / mean(x) for x in (ref, new))
    if spread > tol or (expect and mean(ref) < expect * (1 - expect_tol / 100.0)):
        return "RETRY", change
    return ("FAIL" if change < -tol else "FASTER" if change > tol else "PASS"), change


def judge(out: Path, tol: float, expect: dict, expect_tol: float, min_low: int) -> tuple[str, str]:
    """(verdict, report) of a finished run directory."""
    plan = json.loads((out / "plan.json").read_text())
    errors = [e for e in (leg_error(out / n, plan["rows"]) for n in LEGS) if e]
    if errors:
        return "INVALID", "INVALID\n" + "\n".join(errors) + "\n"
    speed = {n: {r["test"]: r["tok_s_mean"] for r in json.loads((out / n / "bench.json").read_text())["summary"]}
             for n in LEGS}
    verdicts, lines = [], ["| metric | REF | NEW | change | verdict |", "|---|---|---|---|---|"]
    unknown = sorted(set(expect) - set(speed["ref1"]))
    if unknown:
        return "INVALID", f"INVALID\n--expect names tests that did not run: {', '.join(unknown)}\n"
    for t in speed["ref1"]:
        ref, new = ([speed[n].get(t) or 0.0 for n in x] for x in (("ref1", "ref2"), ("new1", "new2")))
        if min(ref + new) <= 0:
            return "INVALID", f"INVALID\n{t}: a run has no rate\n"
        v, change = speed_verdict(ref, new, tol, expect.get(t), expect_tol)
        verdicts.append(v)
        lines.append("| %s | %.1f, %.1f | %.1f, %.1f | %+.1f%% | %s |" % (t, *ref, *new, change, v))
    if plan["rows"]:
        lines += ["", "| pair | mean KLD REF | mean KLD NEW | NEW - REF [95%] | verdict |", "|---|---|---|---|---|"]
        for a, b in PAIRS:
            ra, rb = read_rows(out / a / "rows.tsv"), read_rows(out / b / "rows.tsv")
            if set(ra) != set(rb):
                return "INVALID", f"INVALID\n{a} and {b} scored different rows\n"
            keys = sorted(ra, key=lambda k: (int(k[0]), int(k[1])))
            va, vb = [ra[k] for k in keys], [rb[k] for k in keys]
            bs = ppl_gate.block_bootstrap(keys, va, vb, [int(k[0]) for k in keys])
            v = "FAIL" if bs["mean_lo95"] > 0 else "PASS"
            verdicts.append(v)
            lines.append("| %s, %s | %.5f | %.5f | %+.5f [%+.5f, %+.5f] | %s |" % (
                a, b, sum(va) / len(va), sum(vb) / len(vb), bs["mean_delta"], bs["mean_lo95"], bs["mean_hi95"], v))
    lines.append("")
    for n in LEGS:
        m = json.loads((out / n / "host.json").read_text())
        low = m["available_low"] < min_low
        if low:
            verdicts.append("RETRY")
        lines.append(f"{n}: {m['available_low']} MiB of RAM available at the lowest, {m['swapped_in_pages']} pages swapped "
                     f"in{' - too low' if low else ''}")
    # a host that moved makes the speed verdicts worthless; a KLD loss does not depend on the host
    kld_fail = plan["rows"] and "FAIL" in verdicts[len(speed["ref1"]):]
    v = "FAIL" if kld_fail else "RETRY" if "RETRY" in verdicts else "FAIL" if "FAIL" in verdicts else "PASS"
    return v, v + "\n\n" + "\n".join(lines) + "\n"


def run(a) -> str:
    gpu, mem = gpu_state(), host_memory()
    why = refusals(mem, gpu, a.min_available, a.max_vram_used, a.power)
    if why:
        print("REFUSED\n" + "\n".join(why))
        return "REFUSED"
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED\n{out} is not empty")
        return "REFUSED"
    rows = 0
    quality = []
    if a.base:
        n_ctx, _, n_chunk, first, _ = ppl_gate.read_base(a.base)
        chunks = min(a.chunks, n_chunk)
        rows = chunks * (n_ctx - 1 - first)
        quality = ["--quality", str(chunks), "--kld-base", a.base]
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"ref": a.ref, "new": a.new, "model": a.model, "base": a.base, "rows": rows,
                                               "engine_args": a.engine_args, "host": mem, "gpu": gpu}, indent=1))
    for leg in LEGS:
        d = out / leg
        d.mkdir()
        cmd = [a.ref if leg.startswith("ref") else a.new, "--model", a.model, "-t", a.tests, "-p", a.prefill, "--seed", "1",
               *quality, "--logs", str(d), "-o", "json", "--", *a.engine_args]
        print(f"{leg}: {' '.join(cmd)}", flush=True)
        with open(d / "bench.json", "w") as so, open(d / "bench.err", "w") as se, MemoryWatch() as watch:
            rc = subprocess.run(cmd, stdout=so, stderr=se).returncode
        (d / "host.json").write_text(json.dumps(watch.record, indent=1))
        err = f"{leg}: halocline-bench exited with {rc}, see {d / 'bench.err'}" if rc else leg_error(d, rows)
        if err:
            print(f"INVALID\n{err}")
            return "INVALID"
    return report(a, out)


def report(a, out: Path) -> str:
    verdict, text = judge(out, a.tol, a.expect, a.expect_tol, a.min_low)
    (out / "verdict.md").write_text(text)
    print(text)
    return verdict


def expectation(text: str) -> tuple[str, float]:
    name, _, rate = text.partition("=")
    return name.replace("_", " "), float(rate)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", nargs="?", help="the reference build's halocline-bench")
    ap.add_argument("new", nargs="?", help="the build under test's halocline-bench")
    ap.add_argument("--judge", metavar="DIR", help="only print the verdict of a finished run")
    ap.add_argument("--model")
    ap.add_argument("--base", help="the KLD base; without it only speed is compared")
    ap.add_argument("--out")
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--tests", default="conv,struct,prose")
    ap.add_argument("--prefill", default="32768,131072")
    ap.add_argument("--tol", type=float, default=3.0, help="percent: the largest loss, and the largest spread of one build")
    ap.add_argument("--expect", type=expectation, action="append", default=[], metavar="TEST=RATE",
                    help="a published rate REF must come near, such as pp131072=6019 or tg_conv=131.8")
    ap.add_argument("--expect-tol", type=float, default=10.0, help="percent REF can be below --expect")
    ap.add_argument("--min-available", type=int, default=50 * 1024, help="MiB of RAM needed to start (default 51200: Flash-Next)")
    ap.add_argument("--min-low", type=int, default=2560, help="MiB of RAM that must stay available during a run")
    ap.add_argument("--max-vram-used", type=int, default=500, help="MiB of VRAM that can be in use at the start")
    ap.add_argument("--power", type=float, help="the power limit in W the card must have")
    a = ap.parse_args(argv[:cut])
    a.engine_args, a.expect = argv[cut + 1:], dict(a.expect)
    if a.judge:
        return EXIT[report(a, Path(a.judge))]
    if not (a.ref and a.new and a.model and a.out):
        ap.error("REF_BENCH, NEW_BENCH, --model and --out are required")
    return EXIT[run(a)]


if __name__ == "__main__":
    sys.exit(main())
