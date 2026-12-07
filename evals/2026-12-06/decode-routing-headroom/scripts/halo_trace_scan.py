#!/usr/bin/env python3
"""Read a --dump-routing trace (src/models/qwen4exp/load/engine_local.cpp: int32 layer, int32 k, k int32 ids,
k float weights, one record per token per layer) and report what it covers."""
import struct
import sys

path = sys.argv[1]
raw = open(path, 'rb').read()
print(f"{path}: {len(raw)} bytes")
at = 0
recs = 0
ks = {}
layers = {}
max_id = 0
bad = 0
while at + 8 <= len(raw):
    layer, k = struct.unpack_from('<2i', raw, at)
    at += 8
    need = 4 * k + 4 * k
    if k <= 0 or k > 64 or at + need > len(raw) or layer < 0 or layer >= 48:
        bad += 1
        break
    ids = struct.unpack_from(f'<{k}i', raw, at)
    at += 4 * k + 4 * k
    if any(i < 0 or i >= 512 for i in ids):
        bad += 1
        break
    recs += 1
    ks[k] = ks.get(k, 0) + 1
    layers[layer] = layers.get(layer, 0) + 1
    m = max(ids)
    if m > max_id:
        max_id = m
print(f"records {recs}, trailing bytes {len(raw) - at}, malformed {bad}")
print(f"k values: {ks}")
print(f"lookups (records x k): {sum(v * kk for kk, v in ks.items())}")
print(f"distinct layers seen: {len(layers)}  records per layer min/max: {min(layers.values())}/{max(layers.values())}")
print(f"max expert id: {max_id}")
