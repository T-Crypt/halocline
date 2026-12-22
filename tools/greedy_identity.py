"""Do two engine builds produce the same greedy tokens?

    python3 tools/greedy_identity.py REF_BIN NEW_BIN --model FILE.halo [--fixtures DIR] [--tokens N] [-- ENGINE ARGS...]

Each binary runs as `--serve` with BASE plus any flags after `--` (which replace BASE values). The bench fixtures'
prompts (conv, struct, prose: comma-separated token ids per line) run at temperature 0 and every token is compared.
On a sparse pack adaptive expert swaps are off so placement cannot drift, and the main card's tier is pinned with
`-- --expert-cache N` when the builds' VRAM use differs, since auto-sized tiers change rounding. A dense pack has no
experts and no tier flags, so it pins nothing there.

`--new-args "FLAGS"` changes flags for the NEW side only, so one binary can be held against itself: `--new-args "--spec 0"`
asks whether drafting changes greedy output. `--repeat 2` sends each prompt twice, so the second read can start from a
checkpoint, and each side's repeats must match its first read. The engine's DONE lines are printed for it, since only
they show that a checkpoint was used. `--prompt-cache 0` on one side is another question: with checkpoints on, a cold
read splits the prompt at the checkpoint, and the last tokens take another path with other rounding.

Prints "GREEDY IDENTICAL" (exit 0) or "GREEDY DIFFERS" with the first difference (exit 1); exit 2 when an engine fails.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_file import ModelFile  # noqa: E402

PROMPTS = ("conv", "struct", "prose")
# flags after `--` replace these
BASE = ["--spec", "7", "--max-context", "8192"]
SPARSE_PINNED = ["--adapt-swaps", "0"]   # the sparse path's adaptive expert swaps move experts between builds
DENSE_ARCH = "qwen35"


def arch_of(model: str) -> str:
    """The pack's architecture id, from its meta section."""
    return str(json.loads(ModelFile(model).read("meta")).get("arch", ""))


def pinned_flags(model: str) -> list[str]:
    """The placement flags for this pack. A dense pack has no experts, and --adapt-swaps is an unknown flag to it."""
    return [] if arch_of(model) == DENSE_ARCH else SPARSE_PINNED


def engine_args(model: str, extra: list[str]) -> list[str]:
    """One side's engine arguments: BASE with the pinned flags and `extra` replacing the same flags."""
    return set_args(["--model", model, *BASE], pinned_flags(model) + extra)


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


def run(label: str, engine_bin: str, args: list[str], prompts: list[str], tokens: int, logs: Path,
        show_done: bool = False) -> list[list[int]] | None:
    """One engine session over the prompts: the generated ids of each, or None when the engine failed."""
    err = open(logs / f"{label}.err", "w")
    proc = subprocess.Popen([engine_bin, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                            text=True, bufsize=1)
    out: list[list[int]] = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            return None
        for ids in prompts:
            proc.stdin.write(f"GEN {tokens} temperature=0 {ids}\n")
            proc.stdin.flush()
            got: list[int] = []
            for line in proc.stdout:
                if line.startswith("T "):
                    got.append(int(line.split()[1]))
                elif line.startswith("DONE"):
                    if show_done:
                        print(f"{label}: {line.strip()}")
                    break
                elif line.startswith("ERR"):
                    print(f"{label}: {line.strip()}", file=sys.stderr)
                    return None
            else:
                return None
            out.append(got)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
        return out
    except (BrokenPipeError, subprocess.TimeoutExpired):
        return None
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        err.close()


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixtures", default=str(HERE.parent / "data" / "bench"))
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--new-args", default="", help="engine flags for the NEW side only, in one quoted string")
    ap.add_argument("--repeat", type=int, default=1, help="send each prompt this many times in a row")
    a = ap.parse_args(argv)
    if a.repeat < 1:
        ap.error("--repeat must be 1 or more")

    prompts = []
    for name in PROMPTS:
        path = Path(a.fixtures) / f"{name}.ids"
        if not path.is_file():
            print(f"greedy_identity: {path} is missing", file=sys.stderr)
            return 2
        prompts.append(path.read_text().strip())
    try:
        args = engine_args(a.model, extra)
        new_args = set_args(args, shlex.split(a.new_args))
    except (KeyError, OSError, ValueError) as e:
        print(f"greedy_identity: cannot read {a.model}: {e}", file=sys.stderr)
        return 2

    names = [f"{n} #{k + 1}" if a.repeat > 1 else n for n in PROMPTS for k in range(a.repeat)]
    prompts = [p for p in prompts for _ in range(a.repeat)]
    logs = Path(tempfile.mkdtemp(prefix="greedy-identity-"))
    results = {}
    for label, engine_bin, side in (("ref", a.ref, args), ("new", a.new, new_args)):
        r = run(label, engine_bin, side, prompts, a.tokens, logs, show_done=a.repeat > 1)
        if r is None:
            tail = (logs / f"{label}.err").read_text().strip().splitlines()[-5:]
            print(f"greedy_identity: the {label} engine failed (logs: {logs})", *tail, sep="\n  ", file=sys.stderr)
            return 2
        print(f"{label}: {sum(map(len, r))} tokens, {len(r)} requests")
        results[label] = r

    for label, r in results.items():
        for i, name in enumerate(names):
            first = r[i - i % a.repeat]
            if r[i] != first:
                k = next((k for k, (x, y) in enumerate(zip(first, r[i])) if x != y), min(len(first), len(r[i])))
                print(f"GREEDY DIFFERS: {label} {name} from its first read, token {k}: first {first[k:k + 5]} "
                      f"repeat {r[i][k:k + 5]} (logs: {logs})")
                return 1
    if a.repeat > 1:
        print("REPEATS IDENTICAL")

    for name, ref, new in zip(names, results["ref"], results["new"]):
        if ref != new:
            i = next((k for k, (x, y) in enumerate(zip(ref, new)) if x != y), min(len(ref), len(new)))
            print(f"GREEDY DIFFERS: {name}, token {i}: ref {ref[i:i + 5]} new {new[i:i + 5]} (logs: {logs})")
            return 1
    print("GREEDY IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
