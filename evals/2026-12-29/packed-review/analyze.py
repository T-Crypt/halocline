"""Recompute the timing tables from the per-arm JSON records."""
import json
import lzma
from pathlib import Path
from statistics import mean, median

runs = Path(__file__).parent / 'runs'


def read(job, file):
    path = runs / job / file
    if file.endswith('.xz'):
        return json.loads(lzma.decompress(path.read_bytes()))
    return json.loads(path.read_text())


print('Batch: model arm case input/s median_first_ms last_first_ms mean_group_ms output/s overlap_tokens/s longest_gap_ms')
for model in ('dense', 'sparse'):
    for arm in ('A1', 'B1', 'B2', 'A2', 'A', 'B'):
        labels = [arm] if len(arm) == 2 else [arm + '1', arm + '2']
        records = [read(f'batch-{model}-{tag}', 'rows.json.xz') for tag in labels]
        for group in ('burst', 'mixed', 'solo', 'staggered'):
            first, wall, delays, gaps = [], [], [], []
            inputs = outputs = during = 0
            for record in records:
                slots = record[group]['slots']
                joined = record[group]['join'] or 0
                new = slots[1:] if group == 'staggered' else slots
                assert all(s['finish'] == 'stop' for s in slots)
                starts = [s['bursts'][0][0] - joined for s in new]
                first.extend(starts)
                delays.append(max(starts))
                wall.append(max(s['end'] for s in slots))
                inputs += sum(s['prompt'] for s in new)
                outputs += sum(len(s['tokens']) for s in slots)
                if group == 'staggered':
                    bursts = slots[0]['bursts']
                    limit = joined + max(starts)
                    assert 96 <= sum(n for t, n in bursts if t <= joined) <= 99 and slots[0]['end'] > limit
                    during += sum(n for t, n in bursts if joined < t <= limit)
                    gaps.extend(b - a for (a, _), (b, _) in zip(bursts, bursts[1:]) if a < limit and b > joined)
            overlap = f'{1000*during/sum(delays):.2f} {max(gaps):.2f}' if group == 'staggered' else '- -'
            print(model, arm, group, f'{1000*inputs/sum(delays):.2f} {median(first):.2f} {max(first):.2f}',
                  f'{mean(wall):.2f} {1000*outputs/sum(wall):.2f}', overlap)

print('\nServer admission: model arm tag mean_first_ms mean_total_ms mean_prompt_ms mean_decode_ms')
for model in ('dense', 'sparse'):
    for arm in ('A1', 'B1', 'B2', 'A2', 'A', 'B'):
        labels = [arm] if len(arm) == 2 else [arm + '1', arm + '2']
        rows = [read(f'solo-{model}-{tag}', 'result.json') for tag in labels]
        command = 'SGEN' if arm.startswith('A') else 'BGEN'
        for row in rows:
            assert row['command_tags'] == [command] and row['status'] == 'ok' and row['exact_expected']
            assert row['natural_stop_reason'] == 'stop' and row['output_length'] == 128 and row['prompt_tokens'] == 1025
        keys = ['first_token_ms', 'request_wall_ms', 'engine_prefill_ms', 'engine_decode_ms']
        print(model, arm, command, *(f'{mean(r[k] for r in rows):.2f}' for k in keys))

print('\nBench: model arm fixture windows ms/window passes/s tokens finishes')
for model in ('dense', 'sparse'):
    for arm in ('A1', 'B1', 'B2', 'A2', 'A', 'B'):
        labels = [arm] if len(arm) == 2 else [arm + '1', arm + '2']
        data = [row for tag in labels for row in read(f'bench-{model}-{tag}', 'bench.json')['results']]
        for case in ('conv', 'struct', 'prose', 'all'):
            rows = [r for r in data if case == 'all' or r['test'] == 'tg ' + case]
            assert len(rows) == len(labels) * (3 if case == 'all' else 1)
            ms = sum(r['decode_ms'] for r in rows)
            windows = sum(r['windows'] for r in rows)
            print(model, arm, case, windows, f'{ms/windows:.4f} {1000*windows/ms:.4f}',
                  sum(r['tokens'] for r in rows), ','.join(r['finish'] for r in rows))
