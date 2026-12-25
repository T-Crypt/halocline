#!/usr/bin/env python3
"""Compare greedy tokens between two builds and retain full engine transcripts."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROMPTS = ("conv", "struct", "prose")
DONE_KEYS = (
    "produced", "prompt", "prompt_ms", "decode_ms", "finish", "accepted", "offered",
    "reused", "hits", "lookups", "ram_blobs", "file_blobs", "file_mb", "read_n", "offloaded",
)


def parse_done(line):
    parts = line.split()
    if not parts or parts[0] != "DONE":
        return None
    return dict(zip(DONE_KEYS, parts[1:]))


def run(label, engine, args, prompts, tokens, outdir):
    out_path = outdir / f"{label}.out"
    err_path = outdir / f"{label}.err"
    with out_path.open("x") as out, err_path.open("x") as err:
        proc = subprocess.Popen(
            [engine, "--serve", *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
            text=True, bufsize=1,
        )

        def read_line():
            line = proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"{label}: engine stdout closed")
            out.write(line)
            out.flush()
            return line.rstrip("\n")

        try:
            while True:
                line = read_line()
                if line.startswith("READY"):
                    break
                if line.startswith("ERR"):
                    raise RuntimeError(f"{label}: {line}")
            results = []
            dones = []
            for ids in prompts:
                proc.stdin.write(f"GEN {tokens} temperature=0 {ids}\n")
                proc.stdin.flush()
                got = []
                while True:
                    line = read_line()
                    if line.startswith("T "):
                        got.append(int(line.split()[1]))
                    elif line.startswith("DONE"):
                        dones.append(parse_done(line))
                        break
                    elif line.startswith("ERR"):
                        raise RuntimeError(f"{label}: {line}")
                results.append(got)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=120)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return results, dones


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    fixtures = Path(a.fixtures)
    prompts = []
    for name in PROMPTS:
        p = fixtures / f"{name}.ids"
        if not p.is_file():
            print(f"missing fixture {p}", file=sys.stderr)
            return 2
        prompts.append(p.read_text().strip())

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    args = ["--model", a.model, *extra]
    report = {"ref": None, "new": None, "prompts": list(PROMPTS)}
    results = {}
    for label, engine in (("ref", a.ref), ("new", a.new)):
        try:
            tokens, dones = run(label, engine, args, prompts, a.tokens, outdir)
        except Exception as e:
            print(f"{label}: {e}", file=sys.stderr)
            return 2
        results[label] = tokens
        report[label] = {"tokens": tokens, "dones": dones}
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        report[label]["token_sha256"] = digest
        print(f"{label}: {sum(len(x) for x in tokens)} tokens, {len(tokens)} requests, sha256 {digest}")
        for name, done in zip(PROMPTS, dones):
            print(f"  {name}: file_blobs={done.get('file_blobs')} file_mb={done.get('file_mb')} "
                  f"prompt_ms={done.get('prompt_ms')} produced={done.get('produced')}")
    (outdir / "tokens.json").write_text(json.dumps(report))
    for name, ref, new in zip(PROMPTS, results["ref"], results["new"]):
        if ref != new:
            i = next((k for k, (x, y) in enumerate(zip(ref, new)) if x != y), min(len(ref), len(new)))
            print(f"GREEDY DIFFERS: {name}, token {i}: ref {ref[i:i + 5]} new {new[i:i + 5]}")
            return 1
    print("GREEDY IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
