"""Recompute the pooled rates and latencies from the two ABBA series."""
import csv
import json
from pathlib import Path
from statistics import mean, median

root = Path(__file__).parent
with (root / 'requests.txt').open() as stream:
    replies = list(csv.DictReader(stream, delimiter=' '))
profiles = [json.loads(line) for line in (root / 'decode.jsonl').read_text().splitlines()]

print('model group build mean_earliest_s median_s max_s input/s output/s')
for model in ('dense', 'sparse'):
    for group, width in [('burst', 4), ('mixed', 4), ('solo', 1)]:
        for build in 'AB':
            runs = [[r for r in replies if r['model'] == model and r['group'] == group and r['arm'] == build + number]
                    for number in '12']
            assert all([int(r['slot']) for r in run] == list(range(width)) for run in runs)
            rows = runs[0] + runs[1]
            assert all(r['finish'] == 'stop' for r in rows)
            first = [float(r['first_s']) for r in rows]
            earliest = mean(min(float(r['first_s']) for r in run) for run in runs)
            read = sum(max(float(r['first_s']) for r in run) for run in runs)
            wall = sum(max(float(r['end_s']) for r in run) for run in runs)
            print(model, group, build, f'{earliest:.3f}', f'{median(first):.3f}', f'{max(first):.3f}',
                  f"{sum(int(r['input']) for r in rows) / read:.1f}", f"{sum(int(r['output']) for r in rows) / wall:.2f}")

print('model fixture build ms/window passes/s tokens/s')
for model in ('dense', 'sparse'):
    for fixture in ('conv', 'struct', 'prose', 'all'):
        for build in 'AB':
            runs = [p for p in profiles if p['model'] == model and p['arm'].startswith(build)]
            assert sorted(p['arm'] for p in runs) == [build + '1', build + '2']
            rows = [r for p in runs for r in p['bench']['results'] if fixture == 'all' or r['test'] == 'tg ' + fixture]
            assert len(rows) == (6 if fixture == 'all' else 2)
            ms = sum(r['decode_ms'] for r in rows)
            windows = sum(r['windows'] for r in rows)
            tokens = sum(r['tokens'] for r in rows)
            print(model, fixture, build, f'{ms/windows:.3f}', f'{1000*windows/ms:.3f}', f'{1000*tokens/ms:.2f}')
