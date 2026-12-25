"""Compare structured verifier intervals in the three archived two-build runs. Supply the checkout root."""
import gzip
import json
from pathlib import Path
import sys
import tarfile

root = Path(sys.argv[1]) / 'evals'
old = root / '2026-12-20/card-220'
keys = ['A1', 'B1', 'B2', 'A2']
commands = {k: json.loads((old / f'abbaB-{k}-command.json').read_text()) for k in keys}
record = (old / 'run-record.txt').read_text()


def intervals(result, log):
    assert result['power_limit'] == '450 W' and result['repetitions'] == 1
    info = result['engine_info']
    assert [info[k] for k in ('expert_slots', 'kv', 'spill_experts', 'pcie_frac')] == ['6411', 'int8', '0', '0.55']
    assert [r['test'] for r in result['results']] == ['tg conv', 'tg struct', 'tg prose', 'pp16384']
    row = result['results'][1]
    assert row['finish'] == 'stop' and row['windows'] == row['tokens'] == 7230
    assert (row['hits'], row['lookups']) == (878045, 3470400)
    groups = []
    for line in log.splitlines():
        v = line.split()
        if not v:
            continue
        if v[0] == 'R':
            assert v == ['R', 'temp=' + ('0.6' if len(groups) in (0, 2) else '0'), 'S=1']
            groups.append([])
        else:
            assert len(v) == 8 and v[:4] == ['W', '1', '0', '0']
            groups[-1].append(round(1000 * float(v[5])))
    assert len(groups) == 4 and [len(s) for s in groups[:3]] == [957, 7230, 1200]
    assert 0 < len(groups[-1]) <= 32
    return groups[1]


def archived(name):
    with tarfile.open(root / '2026-12-21' / name / 'raw.tar.gz') as f:
        job = json.load(f.extractfile('job.json'))
        assert all(job['pins'][p] in record for p in job['pair'].values())
        data = {}
        for k in keys:
            args = job['commands'][k]['argv'][4:]
            i = args.index('--logs') + 1
            args[i] = commands[k][i]
            assert args == commands[k]
            data[k] = intervals(json.load(f.extractfile(k + '/result.json')), f.extractfile(k + '/draft.log').read().decode())
        return data


first = {k: intervals(json.loads((old / f'abbaB-{k}-bench.json').read_text()),
                      gzip.open(old / f'abbaB-{k}-draft.log.gz', 'rt').read()) for k in keys}
print('450 W. W field 6, verifier microseconds. B minus A. Indices start at 1.')
common = set(range(7230))
for label, data in [('original', first), ('repeat', archived('structured-repeat')), ('reversed', archived('structured-order'))]:
    pairs = list(zip(data['A1'], data['A2'], data['B1'], data['B2'], strict=True))
    slower = {i for i, (x, y, u, v) in enumerate(pairs) if min(u, v) > max(x, y)}
    common &= slower
    delta = [(u + v - x - y) / 2 for x, y, u, v in pairs]
    print(label, 'both B slower than both A:', len(slower), 'of', len(delta))
    print('mean delta', round(sum(delta) / len(delta), 3), 'by third',
          *[round(sum(delta[i:i + 2410]) / 2410, 3) for i in range(0, len(delta), 2410)])
    print('total excess (ms)', sum(delta) / 1000, 'ten largest deltas (ms)', sum(sorted(delta)[-10:]) / 1000)
print('same strict ordering in all three comparisons:', len(common), 'indices', *[i + 1 for i in sorted(common)])
