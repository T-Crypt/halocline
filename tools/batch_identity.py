#!/usr/bin/env python3
"""Check that requests decoded together give the tokens they give alone, and report their speed.

    python3 tools/batch_identity.py ENGINE --model FILE.halo [--slots 2,4,8] [--tokens N] [--fixtures DIR]
                                    [--out FILE.json] [-- ENGINE ARGS...]

The serve-level batch check for Halocline's `--batch` slots. First each prompt (the bench fixtures conv, struct,
prose) runs through the solo `GEN` path: the reference. Then each slot count N runs an engine with `--batch N`:
each prompt runs alone in the engine, then all N run together, one per slot, at temperature 0. Every slot's tokens
must equal both the reference and its own alone run.

Prints the aggregate tokens per second of the together run (every slot's tokens over the wall time from the first
request to the last end), the experts the engine put in RAM, and IDENTICAL or DIFFERS per slot. `--out` keeps the
tokens so two builds can be compared. Exit 1 when any slot differs, 2 when the engine fails.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = ("conv", "struct", "prose")


def fixture_ids(fixtures: Path, name: str) -> str:
    line = (fixtures / f"{name}.ids").read_text().splitlines()[0].strip()
    return ",".join(t.strip() for t in line.split(",") if t.strip())


class Engine:
    def __init__(self, cmd: list[str], log: Path):
        self.log = log
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(log, "w"), text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine exited before READY (see {log})")
            if line.startswith("READY"):
                return
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the engine exited")
        return line.rstrip("\n")

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def ram_experts(log: Path) -> int:
    """The experts the engine's start put in RAM (0 when every expert is in VRAM or no line names it)."""
    text = log.read_text(errors="replace")
    m = re.search(r"experts: (\d+) of \d+ in RAM", text)
    if m:
        return int(m.group(1))
    m = re.search(r"expert homes of \d+ per layer: .*?RAM (\d+)", text)
    return int(m.group(1)) if m else 0


def solo_tokens(eng: Engine, ids: str, max_new: int) -> list[int]:
    eng.send(f"GEN {max_new} {ids}")
    out: list[int] = []
    while True:
        line = eng.read()
        if line.startswith("T "):
            out.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            return out
        elif line.startswith("ERR"):
            raise RuntimeError(line)


def run_batch(eng: Engine, jobs: list[tuple[int, str]], max_new: int) -> tuple[dict[int, list[int]], float]:
    """Same as run_slots but pays no per-admission wait once all slots are admitted."""
    out: dict[int, list[int]] = {b: [] for b, _ in jobs}
    active: set[int] = set()
    t0 = time.monotonic()
    admitting: int | None = None

    def handle(line: str) -> None:
        nonlocal admitting
        f = line.split()
        if not f:
            return
        if f[0] == "T" and admitting is not None:
            out[admitting].append(int(f[1]))
        elif f[0] == "BT":
            out[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE":
            active.discard(int(f[1]))
        elif f[0] == "BADM":
            b = int(f[1])
            if b != admitting:
                raise RuntimeError(f"BADM for slot {b}, expected {admitting}: {line}")
            if len(f) >= 3 and f[2] in ("1", "2"):
                active.add(b)
            admitting = None
        elif f[0] == "ERR":
            raise RuntimeError(line)

    for b, ids in jobs:
        eng.send(f"BGEN {b} {max_new} {ids}")
        admitting = b
        while admitting is not None:
            handle(eng.read())
    while active:
        handle(eng.read())
    return out, time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--slots", default="2,4,8")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fixtures", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--log-dir", default=".")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]
    fixtures = Path(a.fixtures) if a.fixtures else HERE.parent / "data" / "bench"
    ids_by_prompt = {name: fixture_ids(fixtures, name) for name in PROMPTS}

    report: dict = {"slots": {}}
    differs = False
    log = Path(a.log_dir) / "batch_identity.ref.log"
    try:
        eng = Engine([a.engine, "--serve", "--model", a.model, "--batch", "2", "--prompt-cache", "0"] + extra, log)
        ref = {name: solo_tokens(eng, ids_by_prompt[name], a.tokens) for name in PROMPTS}
        eng.stop()
    except RuntimeError as e:
        print(f"one slot: {e} (see {log})")
        return 2
    report["reference"] = ref
    for n in [int(s) for s in a.slots.split(",")]:
        ids = [ids_by_prompt[PROMPTS[j % len(PROMPTS)]] for j in range(n)]
        log = Path(a.log_dir) / f"batch_identity.{n}.log"
        try:
            eng = Engine([a.engine, "--serve", "--model", a.model, "--batch", str(max(n, 2)),
                          "--prompt-cache", "0"] + extra, log)
        except RuntimeError as e:
            print(e)
            return 2
        try:
            alone = [solo_tokens(eng, ids[j], a.tokens) for j in range(n)]
            together, wall = run_batch(eng, list(enumerate(ids)), a.tokens)
        except RuntimeError as e:
            print(f"{n} slots: {e} (see {log})")
            eng.stop()
            return 2
        eng.stop()
        total = sum(len(t) for t in together.values())
        same = [together[b] == alone[b] == ref[PROMPTS[b % len(PROMPTS)]] for b in range(n)]
        differs |= not all(same)
        rate = total / wall if wall > 0 else 0.0
        ram = ram_experts(log)
        print(f"{n} slots: {total} tokens in {wall:.2f} s = {rate:.1f} tok/s together, {ram} experts in RAM; " +
              ", ".join(f"slot {b} {PROMPTS[b % len(PROMPTS)]} {'IDENTICAL' if s else 'DIFFERS'}"
                        for b, s in enumerate(same)))
        report["slots"][str(n)] = {"tok_s": rate, "tokens": total, "wall_s": wall, "ram_experts": ram,
                                   "alone": alone, "together": [together[b] for b in range(n)]}
    if a.out:
        Path(a.out).write_text(json.dumps(report))
    print("BATCH IDENTICAL" if not differs else "BATCH DIFFERS")
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
