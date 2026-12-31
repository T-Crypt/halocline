"""Read the original short-conversation logs from the evaluation tree. Compare positions, not token IDs."""
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys
import tarfile

root = Path(sys.argv[1]) / 'evals'
cold = root / '2026-12-20/card-212/cold'
pins = json.loads((cold / 'pins.json').read_text())['pins']
keys = ['A1', 'B1', 'B2', 'A2']


def read(name, arm, archive):
    if archive:
        return archive.extractfile(arm + '/' + name).read().decode()
    if name.endswith('.log'):
        with gzip.open(cold / arm / (name + '.gz'), 'rt') as f:
            return f.read()
    return (cold / arm / name).read_text()


def times(arm, archive, job):
    original = json.loads(read('command.json', arm, None))
    if archive:
        argv = job['commands'][arm]['argv'][4:]
        i = argv.index('--logs') + 1
        argv[i] = original[i]
        assert argv == original
    result = json.loads(read('result.json', arm, archive))
    assert result['power_limit'] == '450 W'
    info = result['engine_info']
    assert [info[k] for k in ('expert_slots', 'pcie_frac', 'kv', 'kv_resident', 'spill_experts', 'spec')] == [
        '6411', '0.55', 'int8', '20480', '0', '1']
    row, prefill = result['results']
    assert row['test'] == 'tg conv' and row['finish'] == 'stop' and prefill['test'] == 'pp32768'
    assert row['hits'] == 299145 and row['lookups'] == 459360 and row['tokens'] == row['windows'] == 957
    engine = read('engine.log', arm, archive)
    assert engine.count('prompt 38 tokens = 0 reused + 38 read') == 1
    assert engine.count('GPU 299145 hits this request; since the start RAM 168778 blobs, files 0 blobs') == 1
    assert engine.count('prompt path borrows 821 CUDA0 cache slots') == 1
    lines = read('draft.log', arm, archive).splitlines()
    assert len(lines) == 960 and lines[0] == 'R temp=0.6 S=1' and lines[958] == 'R temp=0 S=1'
    events = [line.split() for line in lines[1:958] + lines[959:]]
    assert all(len(e) == 8 and e[:4] == ['W', '1', '0', '0'] for e in events)
    return [round(float(e[5]) * 1000) for e in events[:-1]]


def report(label, archive=None):
    job = json.load(archive.extractfile('job.json')) if archive else None
    if job:
        assert all(job['pins'][k] == h for k, h in pins.items())
    data = {k: times(k, archive, job) for k in keys}
    print(label, 'verifier microseconds at the same index. Reference is the mean of A1 and A2.')
    for k in ('B1', 'B2'):
        delta = [v - (x + y) / 2 for v, x, y in zip(data[k], data['A1'], data['A2'], strict=True)]
        print(k, 'positive', sum(v > 0 for v in delta), 'of', len(delta), 'median', median(delta),
              'mean', round(mean(delta), 3), 'sum', sum(delta), 'largest', max(delta),
              'sum of ten largest', sum(sorted(delta)[-10:]))


report('cold')
for name in ('conversation-repeat', 'conversation-order'):
    with tarfile.open(root / '2026-12-21' / name / 'raw.tar.gz') as t:
        report(name, t)
