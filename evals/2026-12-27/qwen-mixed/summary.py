"""Summarize metrics.jsonl, or extract it from a directory with one rows.json per run."""
import json
from pathlib import Path
from statistics import mean, median
import sys


def measure(tag, name, case):
    slots = case['slots']
    late = name == 'staggered'
    origin = case['join'] if late else 0
    new = slots[1:] if late else slots
    first = [s['bursts'][0][0] - origin for s in new]
    assert all(s['finish'] == 'stop' for s in slots)
    row = dict(run=tag, case=name, input=sum(s['prompt'] for s in new), output=sum(len(s['tokens']) for s in slots),
               first_ms=first, wall_ms=max(s['end'] for s in slots), exact_stop=len(slots))
    if not late and name != 'mixed':
        return row
    end = origin + max(first)
    bursts = slots[0]['bursts']
    row.update(at_join=sum(n for t, n in bursts if t <= origin), during=sum(n for t, n in bursts if origin < t <= end),
               gap_ms=max(b - a for (a, _), (b, _) in zip(bursts, bursts[1:]) if b > origin and a < end),
               first_end_ms=slots[0]['end'])
    if late:
        assert 96 <= row['at_join'] <= 99 and slots[0]['end'] > end
    if tag[1] != 'A':
        reads = [s['progress'] for s in slots[1:]]
        assert all(len(r) == 2 for r in reads)
        a, b = max(r[0][0] for r in reads), min(r[1][0] for r in reads)
        between = [(t, n) for t, n in bursts if a < t < b]
        assert between and (late or (len(between) == 1) == (tag[1] == 'C'))
        row.update(between=sum(n for _, n in between), wait_ms=between[-1][0] - a)
    return row


if len(sys.argv) > 1:
    from workload import fixtures

    folder, pack = sys.argv[1:]
    expected = fixtures(pack)
    for tag in ['dA1', 'dB1', 'dC1', 'dC2', 'dB2', 'dA2', 'sA1', 'sB1', 'sC1', 'sC2', 'sB2', 'sA2', 'sC3', 'sB3', 'sB4', 'sC4']:
        cases = json.loads((Path(folder) / tag / 'rows.json').read_text())
        assert list(cases) == list(expected)
        for name, case in cases.items():
            for slot, task in zip(case['slots'], expected[name], strict=True):
                assert slot['prompt'] == len(task['ids']) and slot['tokens'] == task['expected']
            print(json.dumps(measure(tag, name, case), separators=(',', ':')))
    sys.exit()

rows = [json.loads(line) for line in Path(__file__).with_name('metrics.jsonl').read_text().splitlines()]
print('model, case, policy, input/s, median ms, earliest ms, output/s, mean wall ms, original stream output/s')
for model in 'ds':
    for name in ('burst', 'mixed', 'solo', 'staggered'):
        for build in 'ABC':
            runs = [r for r in rows if r['case'] == name and r['run'].startswith(model + build)]
            read = sum(max(r['first_ms']) for r in runs)
            wall = sum(r['wall_ms'] for r in runs)
            numbers = (1000 * sum(r['input'] for r in runs) / read, median(t for r in runs for t in r['first_ms']),
                       mean(min(r['first_ms']) for r in runs), 1000 * sum(r['output'] for r in runs) / wall, wall / len(runs))
            old = 1000 * sum(r['during'] for r in runs) / read if name == 'staggered' else None
            print(model, name, build, *(f'{x:.2f}' for x in numbers), f'{old:.2f}' if old is not None else '-')
