"""Replay group times from the native protocol records. No GPU required."""
import json
import lzma
from pathlib import Path
from statistics import mean


TAGS = 'A1 B1 C1 D1 D2 C2 B2 A2'.split()
RUNS = Path(__file__).resolve().parent / 'runs'


def signature(rows):
    return {name: (group['join'] is not None, [(s['prompt'], s['tokens']) for s in group['slots']])
            for name, group in rows.items()}


def measure(group):
    slots, join = group['slots'], group['join']
    if not slots:
        raise ValueError('empty request group')
    for slot in slots:
        bursts = slot['bursts']
        if (slot['finish'] != 'stop' or not bursts or sum(n for _, n in bursts) != len(slot['tokens'])
                or not all(0 < t <= slot['end'] and n > 0 for t, n in bursts)
                or any(a > b for (a, _), (b, _) in zip(bursts, bursts[1:]))):
            raise ValueError('invalid stream or incomplete reply')
    # Every timestamp is relative to the original group write, including late arrivals.
    wall = max(s['end'] for s in slots)
    output = sum(len(s['tokens']) for s in slots)
    if join is None:
        return wall, output, 0, 0, 0, 0
    start = [s['bursts'][0][0] for s in slots[1:]]
    original = slots[0]
    if not start or not original['bursts'][0][0] <= join < min(start) or max(start) >= original['end']:
        raise ValueError('the original stream must span all new first tokens')
    end = max(start)
    bursts = original['bursts']
    during = sum(n for t, n in bursts if join < t <= end)
    gaps = [(a, b) for (a, _), (b, _) in zip(bursts, bursts[1:])]
    intersecting = [b - a for a, b in gaps if a < end and b > join]
    if not intersecting:
        raise ValueError('no observed stream gap intersects the overlap')
    return wall, output, end - join, during, max(intersecting), max(b - a for a, b in gaps)


def report(model, tag, name, samples):
    wall, output, delay, during, gap, overall = zip(*samples)
    timing = f'{mean(wall):.2f} {1000 * sum(output) / sum(wall):.2f}'
    overlap = (f'{mean(delay):.2f} {1000 * sum(during) / sum(delay):.2f} {max(gap):.2f} {max(overall):.2f}'
               if sum(delay) else '- - - -')
    print(model, tag, name, timing, overlap)


def main():
    print('model arm group mean_wall_ms output/s mean_join_to_last_first_ms overlap/s max_gap_ms max_overall_gap_ms')
    for model in ('dense', 'sparse'):
        data = {}
        for tag in TAGS:
            with lzma.open(RUNS / f'{model}-{tag}' / 'rows.json.xz', 'rt') as f:
                rows = json.load(f)
            if set(rows) != {'burst', 'mixed', 'solo', 'staggered'} or signature(rows) != signature(data.get('A1', rows)):
                raise ValueError(f'groups, prompt lengths or answer IDs differ: {model}-{tag}')
            data[tag] = rows
        for name in data['A1']:
            samples = {tag: measure(rows[name]) for tag, rows in data.items()}
            for arm in [*TAGS, *'ABCD']:
                report(model, arm, name, [row for tag, row in samples.items() if tag.startswith(arm)])
            c, d = ([samples[arm + n][0] for n in '12'] for arm in 'CD')
            print(f'{model} {name} C-D ms: {c[0]-d[0]:.2f} {c[1]-d[1]:.2f} mean {mean(c)-mean(d):.2f}, '
                  f'C range {min(c):.2f}..{max(c):.2f}, D range {min(d):.2f}..{max(d):.2f}')


if __name__ == '__main__':
    main()
