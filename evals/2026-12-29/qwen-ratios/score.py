#!/usr/bin/env python3
"""Usage: score.py INPUT_DIR

Write one CSV row per model, group and policy. New slots are slots 1..3 for
staggered and all slots for mixed. Measure their first-token delays from
submission. Divide their total input tokens by the summed time to the last
new first token. Pool both repetitions for the median and the rates.
Overlap ends at the last new first token or slot 0 completion, whichever
comes first. Unavailable values are '-'.
"""
import csv
import json
import lzma
import math
import sys
from pathlib import Path
from statistics import mean, median

MODELS = ('dense', 'sparse')
GROUPS = ('staggered', 'mixed')
POLICIES = ['drain'] + [
    f'r{size}{suffix}'
    for size in (512, 1024, 2048, 3072, 4096)
    for suffix in ('w1', 'w2', 'w4', 'w8', 't125', 't250', 't500', 't1000')
]
LENGTHS = {'staggered': (512, 128, 128, 128), 'mixed': (128, 128, 128, 128)}


def orders():
    folder = Path(__file__).resolve().parent
    planned = []
    for filename, reps in [('order.txt', ('1', '2')), ('confirmation-order.txt', ('3', '4', '5', '6'))]:
        rows = [tuple(line.split()) for line in (folder / filename).read_text().splitlines()]
        for model, label, rep in rows:
            if model not in MODELS or label not in POLICIES or rep not in reps:
                raise ValueError(f'Invalid trial in {filename}: {model} {label} {rep}')
        if len(set(rows)) != len(rows):
            raise ValueError(f'Duplicate trial in {filename}')
        for model in MODELS:
            order = [[label for m, label, r in rows if m == model and r == i] for i in reps]
            expected = len(POLICIES) if len(reps) == 2 else {'dense': 5, 'sparse': 6}[model]
            if (len(order[0]) != expected or not {'drain', 'r1024w1'}.issubset(order[0])
                    or any(set(group) != set(order[0]) for group in order)
                    or any(a != b[::-1] for a, b in zip(order[::2], order[1::2]))):
                raise ValueError(f'Incomplete or unbalanced pairs in {filename}: {model}')
        planned.append(rows)
    with (folder / 'starts.jsonl').open() as stream:
        if [json.loads(line)['job'] for line in stream] != ['-'.join(row) for rows in planned for row in rows]:
            raise ValueError('Run order differs from the recorded launches.')
    return planned


def load(root, model, policy, rep):
    path = root / f'{model}-{policy}-{rep}' / 'rows.json.xz'
    with lzma.open(path, 'rt', encoding='utf-8') as stream:
        groups = json.load(stream)
    if list(groups) != list(GROUPS):
        raise ValueError(f'{model}-{policy}-{rep}: unexpected group order')
    return groups


def validate(name, group):
    slots = group['slots']
    if len(slots) != 4:
        raise ValueError(f'{name}: expected four slots')
    if (group['join'] is not None) != (name == 'staggered'):
        raise ValueError(f'{name}: join presence does not match the group')
    for index, slot in enumerate(slots):
        if slot['finish'] != 'stop':
            raise ValueError(f'{name} slot {index}: finish is not stop')
        if len(slot['tokens']) != LENGTHS[name][index]:
            raise ValueError(f'{name} slot {index}: wrong stream length')
        if not math.isfinite(slot['end']) or slot['end'] <= 0:
            raise ValueError(f'{name} slot {index}: invalid completion')
        if slot['prompt'] != ((540 if name == 'staggered' else 641), 2051, 2413, 2761)[index]:
            raise ValueError(f'{name} slot {index}: invalid prompt length')
        bursts = slot['bursts']
        if not bursts or sum(n for _, n in bursts) != len(slot['tokens']):
            raise ValueError(f'{name} slot {index}: burst token total differs')
        if any(not (0 < t <= slot['end'] and n > 0) for t, n in bursts):
            raise ValueError(f'{name} slot {index}: invalid burst')
        if any(a > b for (a, _), (b, _) in zip(bursts, bursts[1:])):
            raise ValueError(f'{name} slot {index}: bursts are not ordered')
        last_t, last_pos = -1, 0
        for t, pos in slot['progress']:
            if not (0 <= t <= slot['end'] and 0 < pos < slot['prompt']):
                raise ValueError(f'{name} slot {index}: invalid progress')
            if t < last_t or pos <= last_pos:
                raise ValueError(f'{name} slot {index}: progress is not ordered')
            last_t, last_pos = t, pos
        if last_pos != slot['prompt'] - 1:
            raise ValueError(f'{name} slot {index}: incomplete prompt read')
        if last_t > bursts[0][0]:
            raise ValueError(f'{name} slot {index}: progress follows tokens')
    if name == 'staggered':
        join = group['join']
        bursts = slots[0]['bursts']
        total = 0
        # workload.run joins immediately after the first burst reaching 96 tokens.
        for index, (t, n) in enumerate(bursts):
            total += n
            if total >= 96:
                if total > 99:
                    raise ValueError('staggered: join crossed 96..99 tokens incorrectly')
                if join < t:
                    raise ValueError('staggered: join precedes the crossing burst')
                if index + 1 < len(bursts) and bursts[index + 1][0] < join:
                    raise ValueError('staggered: join is not at the 96..99 token burst')
                break
        else:
            raise ValueError('staggered: slot 0 never reaches 96 tokens')
        first_new = [slot['bursts'][0][0] for slot in slots[1:]]
        if not 0 < join < min(first_new) or any(s['progress'][0][0] < join for s in slots[1:]):
            raise ValueError('staggered: join does not precede new first tokens')


def sample(group):
    slots = group['slots']
    join = group['join']
    wall = max(slot['end'] for slot in slots)
    output = sum(len(slot['tokens']) for slot in slots)
    new = slots[1:] if join is not None else slots
    first = [slot['bursts'][0][0] for slot in new]
    last = max(first)
    result = {
        'wall': wall,
        'output': output,
        'input': sum(slot['prompt'] for slot in new),
        'last': last - (join or 0),
        'first': [t - (join or 0) for t in first],
    }
    if join is None:
        result.update(delay=None, during=0, overlap=None, pause=None, gap=None,
                      note='no_join')
        return result
    original = slots[0]
    overlap_end = min(last, original['end'])
    overlap = max(0, overlap_end - join)
    during = sum(n for t, n in original['bursts']
                 if overlap > 0 and join < t <= overlap_end)
    gaps = [(a, b) for (a, _), (b, _) in
            zip(original['bursts'], original['bursts'][1:])]
    pauses = [b - a for a, b in gaps
              if overlap > 0 and a < overlap_end and b > join]
    result.update(
        delay=last - join,
        during=during,
        overlap=overlap,
        pause=max(pauses) if pauses else None,
        gap=max((b - a for a, b in gaps), default=None),
    )
    if original['end'] < last:
        result['note'] = 'slot0_end_before_last_first'
    elif original['end'] == last:
        result['note'] = 'slot0_end_at_last_first'
    else:
        result['note'] = 'ok'
    if overlap <= 0:
        result['note'] += ';no_overlap'
    if overlap > 0 and result['pause'] is None:
        result['note'] += ';no_observed_gap_intersects_overlap'
    if result['gap'] is None:
        result['note'] += ';no_original_gap'
    return result


def rate(tokens, time):
    return 1000 * tokens / time if time > 0 else None


def maximum(values):
    values = [value for value in values if value is not None]
    return max(values) if values else None


def fmt(value):
    return '-' if value is None else f'{value:.2f}'


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: score.py INPUT_DIR')
    root = Path(sys.argv[1])
    screen, _ = orders()
    data = {(m, label, int(rep)): load(root, m, label, rep) for m, label, rep in screen}
    for model in MODELS:
        for name in GROUPS:
            reference = None
            for policy in POLICIES:
                for rep in (1, 2):
                    group = data[model, policy, rep][name]
                    validate(name, group)
                    signature = [(slot['prompt'], slot['tokens'])
                                 for slot in group['slots']]
                    if reference is None:
                        reference = signature
                    elif signature != reference:
                        raise ValueError(
                            f'{model}-{name}-{policy}-{rep}: tokens or prompts differ')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow([
        'model', 'group', 'policy', 'mean_wall_ms', 'wall_rep1_ms', 'wall_rep2_ms',
        'new_input_per_s_until_last_first', 'output_per_s', 'median_new_first_ms',
        'mean_join_to_last_first_ms', 'mean_actual_overlap_ms', 'overlap_original_per_s',
        'max_stream_pause_ms', 'max_original_gap_ms', 'overlap_note',
    ])
    for model in MODELS:
        for name in GROUPS:
            for policy in POLICIES:
                samples = [sample(data[model, policy, rep][name]) for rep in (1, 2)]
                staggered = name == 'staggered'
                writer.writerow([
                    model, name, policy,
                    fmt(mean(sample['wall'] for sample in samples)),
                    fmt(samples[0]['wall']), fmt(samples[1]['wall']),
                    fmt(rate(sum(sample['input'] for sample in samples),
                             sum(sample['last'] for sample in samples))),
                    fmt(rate(sum(sample['output'] for sample in samples),
                             sum(sample['wall'] for sample in samples))),
                    fmt(median(value for sample in samples for value in sample['first'])),
                    fmt(mean(sample['delay'] for sample in samples) if staggered else None),
                    fmt(mean(sample['overlap'] for sample in samples) if staggered else None),
                    fmt(rate(sum(sample['during'] for sample in samples),
                             sum(sample['overlap'] for sample in samples)) if staggered else None),
                    fmt(maximum(sample['pause'] for sample in samples) if staggered else None),
                    fmt(maximum(sample['gap'] for sample in samples) if staggered else None),
                    ';'.join(sorted(set(sample['note'] for sample in samples))),
                ])


if __name__ == '__main__':
    main()
