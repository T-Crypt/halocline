"""Run a fresh process per arm. Each mask uses one logical CPU per physical core."""
import os
from pathlib import Path
import subprocess
import sys

control, candidate, pack = sys.argv[1:]
shapes = 'skew reverse even sparse single mixed pairs wide one'.split()
print('cores arm load1 workers bytes gu quant down', *shapes, 'parity')
failed = []
for count in (16, 12, 8, 6, 4):
    mask = set(range(count))
    os.sched_setaffinity(0, mask)
    if os.sched_getaffinity(0) != mask:
        raise SystemExit('unexpected affinity')
    runs = []
    for arm in 'ABBA':
        load = Path('/proc/loadavg').read_text().split()[0]
        result = subprocess.check_output([control if arm == 'A' else candidate, pack], text=True, timeout=45)
        print(count, arm, load, result.strip(), flush=True)
        workers, size, gu, quant, down, *times, parity = result.split()
        if int(workers) != count - 1 or int(size) != 374341632 or parity != 'equal' or len(times) != len(shapes):
            raise SystemExit('unexpected workload or output')
        runs.append([list(map(float, time.split('/'))) for time in times])
    a, b, c, d = runs
    for i, name in enumerate(('p50', 'p95')):
        delta = [100 * ((y[i] + z[i]) / (x[i] + w[i]) - 1) for x, y, z, w in zip(a, b, c, d)]
        print(count, name, *(f'{v:+.2f}%' for v in delta))
        if i == 0:
            medians = delta
    if not (max(medians[:3]) < -2 and max(medians[3:]) <= 3 and max(delta) <= 5):
        failed.append(count)
if failed:
    raise SystemExit(f'outside screen: {failed}')
