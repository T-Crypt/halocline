"""Permutation calibration for sampling_dist compare --no-seed: per prompt, pool both runs' requests, split at
random into two groups of the original sizes, and recompute the per-position chi-square sums. The observed sum's rank
among the permuted sums is an exact p-value under exchangeability (same law in both runs)."""
import json, random, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
import sampling_dist as sd

def load(p):
    by = collections.defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        if 'meta' in r: continue
        by[r['id']].append([x['token'] for x in r['picks']])
    return by

def stat(A, B, t):
    tot = 0.0
    for pid in A:
        a = collections.Counter(s[t] for s in A[pid] if len(s) > t)
        b = collections.Counter(s[t] for s in B[pid] if len(s) > t)
        if not a or not b: continue
        r = sd.chi_square_2sample(a, b)
        if r: tot += r[0]
    return tot

A, B = load(sys.argv[1]), load(sys.argv[2])
n_perm = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rng = random.Random(1)
T = max(len(s) for v in A.values() for s in v)
obs = [stat(A, B, t) for t in range(T)]
ge = [0] * T
for _ in range(n_perm):
    PA, PB = {}, {}
    for pid in A:
        pool = A[pid] + B[pid]; rng.shuffle(pool)
        PA[pid], PB[pid] = pool[:len(A[pid])], pool[len(A[pid]):]
    for t in range(T):
        if stat(PA, PB, t) >= obs[t]: ge[t] += 1
for t in range(T):
    print(f"pos {t}: chi2 {obs[t]:.1f}  permutation p {(ge[t] + 1) / (n_perm + 1):.4f}")
