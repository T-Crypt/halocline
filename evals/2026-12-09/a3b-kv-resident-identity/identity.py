#!/usr/bin/env python3
"""Byte identity of kv_probe.py outputs: the first file is the reference, every other file must carry the same
token, logprob and top-20 list (tokens and logprobs, in order) for each of the 12 probes. Timing and usage are not
compared. Prints one line per file and exits 1 on any difference."""
import json
import sys


def rows(path):
    d = json.load(open(path))
    return [json.dumps({"q": p["q"], "tok": p["tok"], "logp": p["logp"], "top": p["top"]}, sort_keys=True)
            for p in d["probes"]]


ref_path, *others = sys.argv[1:]
ref = rows(ref_path)
bad = 0
print(f"reference {ref_path}: {len(ref)} probes")
for path in others:
    got = rows(path)
    diff = [i for i, (a, b) in enumerate(zip(ref, got)) if a != b]
    if len(got) != len(ref):
        diff.append(-1)
    same = len(ref) - len([i for i in diff if i >= 0])
    print(f"{path}: {same}/{len(ref)} probes byte-identical" + (f", differ at {diff}" if diff else ""))
    bad += bool(diff)
sys.exit(1 if bad else 0)
