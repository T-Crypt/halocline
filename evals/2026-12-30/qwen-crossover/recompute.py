"""Recompute matched group summaries from native receipt times. No model required."""
import csv
import json
import lzma
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent


def measure(model, key, slots):
    initial = 0 if key.endswith('-together') else 2 if model == 'm5' else 1
    new = slots[initial:]
    for s in slots:
        assert s['finish'] == 'stop' and s['progress'][-1][1] == s['prompt'] - 1
        assert len(s['tokens']) == sum(n for _, n in s['bursts'])
        assert s['submit'] <= s['admit'] <= s['progress'][0][0] <= s['bursts'][0][0] <= s['end']
    first = [s['bursts'][0][0] - s['submit'] for s in new]
    wall = max(s['end'] for s in slots)
    old = slots[:initial]
    span = count = 0
    gaps = []
    if old:
        start = min(s['submit'] for s in new)
        end = min(max(s['bursts'][0][0] for s in new), min(s['end'] for s in old))
        assert end > start
        span = end - start
        for s in old:
            count += sum(n for t, n in s['bursts'] if start < t <= end)
            gaps.extend(b - a for (a, _), (b, _) in zip(s['bursts'], s['bursts'][1:]) if a < end and b > start)
    return wall, first, gaps, span, count


def main():
    values = defaultdict(list)
    excluded = {(r['model'], r['case'], int(r['rep'])) for r in csv.DictReader((here / 'exclusions.csv').open())}
    seen = set()
    answers = {}
    with lzma.open(here / 'runs.jsonl.xz', 'rt') as f:
        for line in f:
            record = json.loads(line)
            name = record['job']
            model, suite, policy, rep = name.split('-')
            assert name not in seen
            seen.add(name)
            for key, slots in record['cases'].items():
                ids = [s['tokens'] for s in slots]
                assert ids == answers.setdefault((model, key), ids)
                if suite != 'agents':
                    assert all(s['exact'] for s in slots)
                result = measure(model, key, slots)
                values[model, key, policy].append(result)
                if (model, key, int(rep)) not in excluded:
                    values[model, suite, policy].append(result)
    assert seen == {json.loads(s)['job'] for s in (here / 'starts.jsonl').read_text().splitlines()}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['model', 'case_or_suite', 'policy', 'groups', 'mean_group_ms', 'median_first_ms',
                     'max_first_ms', 'worst_old_gap_ms', 'old_tok_s'])
    for (model, name, policy), samples in sorted(values.items()):
        walls, firsts, gaps, spans, counts = zip(*samples)
        first = sum(firsts, [])
        pause = sum(gaps, [])
        writer.writerow([model, name, policy, len(samples), round(st.mean(walls), 3), round(st.median(first), 3),
                         round(max(first), 3), round(max(pause), 3) if pause else '',
                         round(1000 * sum(counts) / sum(spans), 3) if sum(spans) else ''])


if __name__ == '__main__':
    main()
