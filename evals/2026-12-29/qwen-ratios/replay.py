"""Run a fresh Qwen engine for one scheduling arm from the repository root."""
import json
from pathlib import Path
import runpy
import subprocess
import sys


cases = runpy.run_path('evals/2026-12-29/qwen-scheduling/cases.py')
arguments = cases['arguments']
workload = cases['workload']


def check(rows, groups, label):
    assert list(rows) == ['staggered', 'mixed']
    for name, case in rows.items():
        slots = case['slots']
        for slot, task in zip(slots, groups[name], strict=True):
            assert slot['finish'] == 'stop' and slot['tokens'] == task['expected'], name
            assert slot['progress'][-1][1] == slot['prompt'] - 1 == len(task['ids']) - 1
            assert sum(n for _, n in slot['bursts']) == len(task['expected'])
        first = [s['progress'][0][1] for s in slots]
        if name == 'mixed':
            assert case['join'] is None and first == [640, 1152, 1152, 1152], first
        else:
            assert 96 <= sum(n for t, n in slots[0]['bursts'] if t <= case['join']) <= 99
            cap = 4096 if label == 'drain' else int(label[1:].replace('t', 'w').split('w')[0])
            assert sum(first[1:]) == cap, first
        last_read = max(s['progress'][-1][0] for s in slots)
        start = case['join'] or 0
        begin = min(s['progress'][0][0] for s in slots[1:])
        counts = sum(n for t, n in slots[0]['bursts'] if begin < t < last_read)
        if label == 'drain':
            assert not any(begin < t < last_read for s in slots for t, _ in s['bursts'])
        elif name == 'staggered':
            assert counts > 0, (name, label)
        elif name == 'mixed':
            assert sum(t < last_read for t, _ in slots[0]['bursts']) >= 1
        print(name, 'wall_ms', max(s['end'] for s in slots), 'last_read_ms', last_read - start,
              'original output between reads', counts, 'matched all IDs and stops')


def main():
    model, binary, pack, profile, label, folder = sys.argv[1:]
    fixtures = workload['fixtures'](pack)
    groups = {name: fixtures[name] for name in ('staggered', 'mixed')}
    out = Path(folder)
    out.mkdir()
    with (out / 'engine.log').open('x') as log, (out / 'trace').open('x') as trace:
        with subprocess.Popen([binary, *arguments(model, pack, profile)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log, text=True) as engine:
            try:
                rows = workload['run'](engine, groups, trace)
                if engine.wait(timeout=20):
                    raise RuntimeError('engine failed')
            finally:
                if engine.poll() is None:
                    engine.kill()
    (out / 'rows.json').write_text(json.dumps(rows) + '\n')
    check(rows, groups, label)


if __name__ == '__main__':
    main()
