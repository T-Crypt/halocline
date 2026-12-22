"""PR #155: the S lines of a score request against the KLD gate's rows (rows.tsv) for the same tokens.
usage: score_parity.py ENGINE PACK BASE ROWS CHUNKS LOG [engine args...]"""
import subprocess, sys
sys.path.insert(0, "tools")   # run from the repository root
import ppl_gate as g
eng_bin, pack, base, rows, nc, log, *extra = sys.argv[1:]
n_ctx, _, _, first, chunks = g.read_base(base)
want = {}
for line in open(rows):
    f = line.split("\t")
    want[int(f[0]), int(f[1])] = (int(f[2]), float(f[3]), float(f[4]))
args = g.set_args(["--model", pack, "--spec", "5", "--adapt-swaps", "0", "--max-context", "4096"], extra)
e = subprocess.Popen([eng_bin, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, bufsize=1)
for line in e.stdout:
    if line.startswith("READY"): break
def ask(k, top, repeat):
    n = n_ctx - 1 - first
    ids = ",".join(map(str, chunks[k][:n_ctx]))
    e.stdin.write(f"GEN {n} temperature=0 ppl_t=3 score={first + 1} score_top={top} {ids}\n"); e.stdin.flush()
    got = {}
    for line in e.stdout:
        if line.startswith("S "):
            f = line.split(); got[int(f[1])] = (int(f[2]), float(f[3]), f[4:])
        elif line.startswith("ERR"): sys.exit(line)
        elif line.startswith("DONE"): return got
    sys.exit("engine exited")
bad = 0; dmax = [0.0, 0.0]; dsum = [0.0, 0.0]; n = same = 0
for k in range(int(nc)):
    a, b = ask(k, 5, 0), ask(k, 0, 1)
    same += sum(a[p][1] == b[p][1] for p in a)
    for p in range(first, n_ctx - 1):
        t, x, y = want[k, p]
        if p not in a or a[p][0] != t or len(a[p][2]) != 5: bad += 1; continue
        for i, v in enumerate((x, y)):
            d = abs(-a[p][1] - v); dmax[i] = max(dmax[i], d); dsum[i] += d
        n += 1
e.stdin.write("QUIT\n"); e.stdin.flush(); e.wait(60)
print(f"rows {n}, missing or wrong target {bad}; against column 4: max {dmax[0]:.6f} mean {dsum[0]/n:.6f}; "
      f"against column 5: max {dmax[1]:.6f} mean {dsum[1]/n:.6f}; repeated request equal on {same} of {n}")
