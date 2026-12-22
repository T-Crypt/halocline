"""ABBA over a fresh process per arm. Usage: compare.py CONTROL CANDIDATE MASK...

A MASK is a CPU list such as 0,2,4,6,8,10,12,14 with one logical CPU per physical core."""
import os
from pathlib import Path
import subprocess
import sys

control, candidate, *masks = sys.argv[1:]
shapes = 'skew reverse even sparse single mixed pairs wide one'.split()
print('cores arm load1 workers bytes gu quant down', *shapes, 'parity')
failed = []
for text in masks:
    mask = {int(cpu) for cpu in text.split(',')}
    os.sched_setaffinity(0, mask)
    if os.sched_getaffinity(0) != mask:
        raise SystemExit('unexpected affinity')
    runs = []
    for arm in 'ABBA':
        load = Path('/proc/loadavg').read_text().split()[0]
        result = subprocess.check_output([control if arm == 'A' else candidate], text=True, timeout=90)
        print(len(mask), arm, load, result.strip(), flush=True)
        workers, size, gu, quant, down, *times, parity = result.split()
        if int(workers) != len(mask) - 1 or parity != 'equal' or len(times) != len(shapes):
            raise SystemExit('unexpected workload or output')
        runs.append([list(map(float, time.split('/'))) for time in times])
    a, b, c, d = runs
    for i, name in enumerate(('p50', 'p95')):
        delta = [100 * ((y[i] + z[i]) / (x[i] + w[i]) - 1) for x, y, z, w in zip(a, b, c, d)]
        print(len(mask), name, *(f'{v:+.2f}%' for v in delta))
        if i == 0:
            medians = delta
    # the 2026-12-12 rule: over 2% off each main shape, no control over +3%, no p95 over +5%
    if not (max(medians[:3]) < -2 and max(medians[3:]) <= 3 and max(delta) <= 5):
        failed.append(text)
if failed:
    raise SystemExit(f'outside screen: {failed}')
