"""Print the requests or check a captured engine transcript. Run from the checkout root."""

import hashlib
from pathlib import Path
import sys


def ids(name, skip):
    return Path(f"data/bench/{name}.ids").read_text().strip().split(",")[skip:]


a, b, c = ids("struct", 0), ids("conv", 3), ids("prose", 4)
A = (a, 64, "2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393")
B = (b, 48, "5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e")
C = (c, 32, "609a6f01c5fb1b21122b7a50052cd301928935b08094ce24a6f6b72c44c139b9")
requests = {"draft": [A, B, C]}[sys.argv[1]]

if len(sys.argv) == 2:
    for prompt, limit, _ in requests:
        print(f"GEN {limit} temperature=0 seed=43 {','.join(prompt)}")
    print("QUIT")
    sys.exit()

_, case, stdout, stderr = sys.argv
if "124 slots per layer (3596 slots" not in Path(stderr).read_text():
    sys.exit("different expert placement")
lines = Path(stdout).read_bytes().splitlines(keepends=True)
if not any(b"kv=bf16" in line and b"drafter=mtp" in line for line in lines):
    sys.exit("expected BF16 KV and MTP")
index = 0
tokens = []
for line in lines:
    if line.startswith(b"ERR"):
        sys.exit(line.decode())
    if line.startswith(b"T "):
        tokens.append(line)
    if line.startswith(b"DONE "):
        prompt, limit, expected = requests[index]
        row = line.split()
        if not (int(row[1]) == len(tokens) == limit and int(row[2]) == int(row[14]) == len(prompt)
                and row[5] == b"length" and 0 <= int(row[6]) <= int(row[7]) and int(row[7]) > 0 and row[8] == b"0"):
            sys.exit(line.decode())

        if hashlib.sha256(b"".join(tokens)).hexdigest() != expected:
            sys.exit(f"reply {index + 1} differs")
        tokens.clear()
        index += 1
if index != len(requests) or tokens:
    sys.exit("incomplete replies")
print(f"{case}: {index} replies matched")
