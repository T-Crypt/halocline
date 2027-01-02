"""Score the four additional repetitions separately from the two screening repetitions."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

from score import GROUPS, MODELS, fmt, load, maximum, orders, rate, sample, validate


def main():
    root = Path(sys.argv[1])
    _, jobs = orders()
    data = {(m, label, int(rep)): load(root, m, label, rep) for m, label, rep in jobs}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['model', 'group', 'policy', 'wall_ms', 'min_ms', 'max_ms', 'rep3_ms', 'rep4_ms', 'rep5_ms',
                     'rep6_ms', 'new_input_per_s', 'output_per_s', 'median_new_first_ms', 'overlap_original_per_s',
                     'max_stream_pause_ms', 'mean_original_tokens_between_reads', 'max_original_gap_ms', 'overlap_note'])
    for model in MODELS:
        order = [label for m, label, r in jobs if m == model and r == '3']
        reference = load(root, model, 'drain', 1)
        for name in GROUPS:
            late = name == 'staggered'
            for label in order:
                samples = []
                between = []
                for i in range(3, 7):
                    group = data[model, label, i][name]
                    validate(name, group)
                    slots = group['slots']
                    if any(a['tokens'] != b['tokens'] for a, b in zip(slots, reference[name]['slots'], strict=True)):
                        raise ValueError(f'Output IDs differ: {model} {label} {name} {i}')
                    samples.append(sample(group))
                    start = min(s['progress'][0][0] for s in slots[1:])
                    stop = max(s['progress'][-1][0] for s in slots)
                    between.append(sum(n for t, n in slots[0]['bursts'] if start < t < stop))
                wall = [s['wall'] for s in samples]
                first = [t for s in samples for t in s['first']]
                writer.writerow([
                    model, name, label, fmt(mean(wall)), fmt(min(wall)), fmt(max(wall)), *map(fmt, wall),
                    fmt(rate(sum(s['input'] for s in samples), sum(s['last'] for s in samples))),
                    fmt(rate(sum(s['output'] for s in samples), sum(wall))), fmt(median(first)),
                    fmt(rate(sum(s['during'] for s in samples), sum(s['overlap'] for s in samples)) if late else None),
                    fmt(maximum(s['pause'] for s in samples)), fmt(mean(between)),
                    fmt(maximum(s['gap'] for s in samples)), ';'.join(sorted({s['note'] for s in samples})),
                ])


if __name__ == '__main__':
    main()
