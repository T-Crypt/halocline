#!/usr/bin/env python3
"""Replay a --dump-routing decode trace against a slot cache and report the headroom.

The trace (src/models/qwen4exp/load/engine_local.cpp) records every routed expert of every decode token, so a lookup
here is a routed expert and the denominator is all routed work: hits + CPU + PCIe. The engine's cache holds slots
shared by all layers (one slot per (layer, expert) pair, `expert_slots` of them), so the replay is one global cache
keyed by (layer, expert) with a slot capacity.

Policies: the profile seed held static (what placement alone buys, with no adaptation), LRU from that seed (the shape
of the engine's adaptive tier: hottest first, then admit what the routing asks for and evict), and Belady from the
same seed (the offline optimum for this exact sequence: what no placement or policy on this capacity could beat).

usage: halo_headroom.py TRACE PROFILE CAP[,CAP...]      # PROFILE: data/profiles/<key>.prof
"""
import heapq
import struct
import sys
from collections import deque

TRACE, PROFILE = sys.argv[1], sys.argv[2]
CAPS = [int(c) for c in sys.argv[3].split(',')]
NL, NE = 48, 512

raw = open(TRACE, 'rb').read()
at = 0
seq = []              # flat list of pair ids, in the order the decode routed them
rows = 0
while at + 8 <= len(raw):
    layer, k = struct.unpack_from('<2i', raw, at)
    at += 8
    ids = struct.unpack_from(f'<{k}i', raw, at)
    at += 8 * k
    base = layer * NE
    for e in ids:
        seq.append(base + e)
    rows += 1
lookups = len(seq)
token_rows = rows // NL
print(f"trace: {token_rows} token-rows x {NL} layers, {lookups} routed lookups, k = {lookups // token_rows // NL}")

prof = open(PROFILE, 'rb').read()
n_ranked = struct.unpack_from('<5I', prof, 0)[4]
pairs = struct.unpack_from('<' + 'H' * 2 * n_ranked, prof, 20)
order = [pairs[2 * i] * NE + pairs[2 * i + 1] for i in range(n_ranked)]
rank = {p: i for i, p in enumerate(order)}
print(f"profile: {n_ranked} ranked pairs, hottest first")

distinct = len(set(seq))
first_pass = len(set(seq))
print(f"distinct pairs routed in this trace: {distinct} of {NL * NE}  (compulsory misses at any capacity: {first_pass})")


def static_hit(cap):
    seed = set(order[:cap])
    return sum(1 for p in seq if p in seed) / lookups


def lru(cap, seed_first=True):
    seen = {}
    order_q = []
    hits = 0
    if seed_first:
        for p in order[:cap]:
            seen[p] = None
    for i, p in enumerate(seq):
        if p in seen:
            del seen[p]
            seen[p] = i
            hits += 1
        else:
            seen[p] = i
            if len(seen) > cap:
                oldest = next(iter(seen))
                del seen[oldest]
    return hits / lookups


def belady(cap, seed_first=True):
    # per pair, the list of positions it appears at; walk forward, consuming each pair's own queue
    pos = {}
    for i, p in enumerate(seq):
        pos.setdefault(p, deque()).append(i)
    use = {}              # resident pair -> its next use position (inf: never again)
    heap = []             # max-heap on next use, via negative, lazily refreshed
    if seed_first:
        for p in order[:cap]:
            q = pos.get(p)
            use[p] = q[0] if q else float('inf')
            heapq.heappush(heap, (-use[p], p))
    hits = 0
    for i, p in enumerate(seq):
        q = pos[p]
        q.popleft()
        if p in use:
            hits += 1
            use[p] = q[0] if q else float('inf')
            heapq.heappush(heap, (-use[p], p))
        else:
            if len(use) < cap:
                use[p] = q[0] if q else float('inf')
                heapq.heappush(heap, (-use[p], p))
            else:
                while heap:
                    neg, cand = heapq.heappop(heap)
                    if cand not in use or -neg != use[cand]:
                        continue      # stale entry
                    del use[cand]
                    break
                use[p] = q[0] if q else float('inf')
                heapq.heappush(heap, (-use[p], p))
    return hits / lookups


print(f"{'slots':>7}  {'profile seed, static':>21}  {'LRU from that seed':>19}  {'Belady from that seed':>22}")
for cap in CAPS:
    s = static_hit(cap)
    l = lru(cap)
    b = belady(cap)
    print(f"{cap:>7}  {s * 100:>20.2f}%  {l * 100:>18.2f}%  {b * 100:>21.2f}%")

for cap in CAPS:
    print(f"slots {cap}: LRU from empty {lru(cap, False) * 100:.2f}%   Belady from empty "
          f"{belady(cap, False) * 100:.2f}%")
