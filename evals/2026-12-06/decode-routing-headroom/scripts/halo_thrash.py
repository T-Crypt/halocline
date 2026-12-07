#!/usr/bin/env python3
"""Attribute the LRU-to-Belady gap on a decode routing trace at one capacity.

For every lookup the engine's cache would have missed under LRU, record whether Belady (the offline optimum for the
same sequence and the same capacity) was holding that pair, and how far back the pair was last used. Misses Belady
keeps are the ones a placement policy could win without more slots; how recently they were used says whether they are
a set cycling in and out (thrash) or a long tail that only more capacity would hold.

usage: halo_thrash.py TRACE PROFILE CAPACITY      # PROFILE: data/profiles/<key>.prof
"""
import heapq
import struct
import sys
from collections import deque

TRACE, PROFILE = sys.argv[1], sys.argv[2]
CAP = int(sys.argv[3])
NL, NE = 48, 512

raw = open(TRACE, 'rb').read()
at = 0
seq = []
while at + 8 <= len(raw):
    layer, k = struct.unpack_from('<2i', raw, at)
    at += 8
    ids = struct.unpack_from(f'<{k}i', raw, at)
    at += 8 * k
    base = layer * NE
    seq.extend(base + e for e in ids)
lookups = len(seq)

prof = open(PROFILE, 'rb').read()
n_ranked = struct.unpack_from('<5I', prof, 0)[4]
pairs = struct.unpack_from('<' + 'H' * 2 * n_ranked, prof, 20)
order = [pairs[2 * i] * NE + pairs[2 * i + 1] for i in range(n_ranked)]

pos = {}
for i, p in enumerate(seq):
    pos.setdefault(p, deque()).append(i)

lru_seen = dict.fromkeys(order[:CAP], None)
use = {}
heap = []
for p in order[:CAP]:
    q = pos.get(p)
    use[p] = q[0] if q else float('inf')
    heapq.heappush(heap, (-use[p], p))
last = {}

buckets = [(1 << 10, '<1k'), (1 << 13, '1k-8k'), (1 << 16, '8k-65k'), (1 << 19, '65k-524k'),
           (1 << 22, '524k-4.2M'), (1 << 60, '>4.2M')]
hist = dict((lab, 0) for _, lab in buckets)
hist['never before'] = 0
winnable = 0
lru_miss = 0
belady_hit = 0
lru_hit = 0
for i, p in enumerate(seq):
    q = pos[p]
    q.popleft()
    back = i - last[p] if p in last else None
    # LRU
    if p in lru_seen:
        del lru_seen[p]
        lru_seen[p] = i
        lru_hit += 1
    else:
        lru_miss += 1
        lru_seen[p] = i
        if len(lru_seen) > CAP:
            del lru_seen[next(iter(lru_seen))]
        # Belady at the same position: is it holding p?
        held = p in use
        if held:
            winnable += 1
            lab = next(l for t, l in buckets if back < t) if back is not None else 'never before'
            hist[lab] += 1
    last[p] = i
    # Belady
    if p in use:
        belady_hit += 1
        use[p] = q[0] if q else float('inf')
        heapq.heappush(heap, (-use[p], p))
    else:
        if len(use) < CAP:
            use[p] = q[0] if q else float('inf')
            heapq.heappush(heap, (-use[p], p))
        else:
            while heap:
                neg, cand = heapq.heappop(heap)
                if cand in use and -neg == use[cand]:
                    del use[cand]
                    break
            use[p] = q[0] if q else float('inf')
            heapq.heappush(heap, (-use[p], p))

print(f"capacity {CAP} slots, {lookups} lookups")
print(f"LRU    hits {lru_hit} = {lru_hit / lookups * 100:.2f}%, misses {lru_miss}")
print(f"Belady hits {belady_hit} = {belady_hit / lookups * 100:.2f}%")
print(f"misses LRU drops and Belady holds (winnable at this capacity): {winnable} = "
      f"{winnable / lookups * 100:.2f} of all routed lookups, {winnable / lru_miss * 100:.1f}% of LRU's misses")
print("how far back those winnable pairs were last used, in lookups (one token = 480 lookups):")
for lab in ['never before'] + [l for _, l in buckets]:
    if hist[lab]:
        print(f"  {lab:>12}: {hist[lab]:>9}  ({hist[lab] / winnable * 100:.1f}% of winnable)")
