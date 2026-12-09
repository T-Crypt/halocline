#!/usr/bin/env python3
"""A stand-in for `halocline --serve` for test_longctx.py: READY, GEN with ppl=K (rows written to --ppl-out in
ppl_gate.hpp's format, KLD a fixed function of position and --kv), and GEN without it (tokens that loop under --kv
q4_0 and vary otherwise). It reads only the header and tokens of the base."""
import random
import struct
import sys

args = sys.argv[1:]


def flag(name, default=None):
    return args[args.index(name) + 1] if name in args else default


kv = flag("--kv", "int8")
scale = {"fp16": 1.0, "int8": 1.1, "q4_0": 2.0}[kv]
out = open(flag("--ppl-out"), "a") if flag("--ppl-out") else None
base = flag("--ppl-base")
if base:
    with open(base, "rb") as f:
        head = f.read(24)
    n_ctx = struct.unpack_from("<I", head, 8)[0]
    first = struct.unpack_from("<i", head, 20)[0] if head[:8] == b"_logitsF" else n_ctx // 2
print("INFO text_prompt=1", flush=True)
print("READY 262144 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    f = line.split()
    keys = dict(x.split("=", 1) for x in f[2:-1] if "=" in x)
    if "ppl" in keys:
        k = int(keys["ppl"])
        for pos in range(first, n_ctx - 1):
            kld = scale * 0.01 * (1 + (pos % 7) / 7) * (1 + pos / 1e6)
            out.write(f"{k}\t{pos}\t5\t1.0\t0.9\t{kld:.7g}\t{int(pos % 17 != 0)}\t5\t5\t0.01\n")
        out.flush()
        print(f"DONE {n_ctx - 1 - first} {first + 1} 1.0 1.0 length 0 0 0 0 0 0 0 0.0 0 0", flush=True)
        continue
    n = int(f[1])
    rng = random.Random(int(keys.get("seed", 0)) * 7919 + len(f[-1]))
    for i in range(n):
        t = (i % 5) + 100 if kv == "q4_0" and i > n // 2 else rng.randrange(1000)
        print(f"T {t}", flush=True)
    print(f"DONE {n} {len(f[-1].split(','))} 1.0 1.0 length 0 0 0 0 0 0 0 0.0 0 0", flush=True)
