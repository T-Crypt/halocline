"""Run in the extracted history record."""
from pathlib import Path
from statistics import median
import math
import re

log = Path('test/engine.log').read_text().splitlines()
assert Path('test/exit').read_text() == '0\n' and log.count('history complete') == 1
assert sum('124 slots per layer (3596 slots' in s for s in log) == 1
matches = [re.fullmatch(r'parity (\d+) kv (\d+) ik (\d+)', s) for s in log if s.startswith('parity ')]
assert all(matches)
counts = [tuple(map(int, m.groups())) for m in matches]
assert [n for n, _, _ in counts] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 31]
assert log.count('prefill=32 batched=1 window=4') == 1
print('history cells, differing BF16 K/V and indexer elements:', counts)
records = [s.split() for s in log if s.startswith('sample ')]
assert len(records) == 80
print('450 W. CUDA event medians in us per update. First four samples warm up each size.')
print('cells  per-row  tile  tile delta (%)  per-row and tile logical projection TFLOP/s')
for n in (1, 8, 9, 31):
    measured = [[], []]
    for r in range(5):
        for mode in (0, 1, 1, 0):
            v = records.pop(0)
            assert len(v) == 6 and list(map(int, v[1:5])) == [n, r, mode, 512 // n]
            us = float(v[5])
            assert math.isfinite(us) and us > 0
            if r:
                measured[mode].append(us)
    a, b = map(median, measured)
    work = 2 * n * 3072 * (2 * 3072 + 256 + 256 + 128)
    print(n, round(a, 3), round(b, 3), round(100 * (b / a - 1), 2), round(work / a / 1e6, 3), round(work / b / 1e6, 3))
