"""Run in the extracted raw directory with the earlier card directory as the argument."""
import ast
import gzip
import json
from pathlib import Path
import re
from statistics import mean
import sys

job = json.loads(Path('job.json').read_text())
small = job['tag'] == '212'
original = Path(sys.argv[1])
keys = ['A1', 'B1', 'B2', 'A2']
assert sum(job['parts'], []) == keys
for part in job['parts']:
    lease = Path(part[0] + '.lease').read_text()
    assert lease.count('released ActiveState=inactive') == 1 and 'status=0/SUCCESS' in lease
    assert re.findall(r'^([AB][12]) 0 ', lease, re.M) == part
    assert lease.count('Gen1 x16') == len(part)
    assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
    assert set(re.findall(r'^ActiveState=(\w+)', lease, re.M)) == {'inactive'}

metrics = {}
for key in keys:
    arm = Path(key)
    assert (arm / 'exit').read_text() == '0\n'
    actual = json.loads((arm / 'result.json').read_text())
    prefix = 'abbaB-' + key + '-'
    old = json.loads((original / (key + '/result.json' if small else prefix + 'bench.json')).read_text())
    assert actual['power_limit'] == old['power_limit'] == '450 W'
    assert actual['engine_args'].split('--draft-log')[0] == old['engine_args'].split('--draft-log')[0]
    info = actual['engine_info']
    for k in ('context', 'kv', 'kv_resident', 'expert_slots', 'pcie_frac', 'spill_experts', 'spill_bytes', 'spec', 'arena_mib'):
        assert info[k] == old['engine_info'][k], (key, k)
    engine = (arm / 'engine.log').read_text()
    old_engine = gzip.open(original / (key + '/engine.log.gz' if small else prefix + 'engine.log.gz'), 'rt').read()
    pattern = r'^halo serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) generated '
    prompts = re.findall(pattern, engine, re.M)
    previous = re.findall(pattern, old_engine, re.M)
    assert prompts[:-1] == previous[:-1] and prompts[-1][:2] == previous[-1][:2]
    assert 1 <= int(prompts[-1][2]) <= 32
    print(key, 'prefill continuation, original and repeat', previous[-1][2], prompts[-1][2])
    groups = []
    for line in (arm / 'draft.log').read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'R':
            groups.append([])
        else:
            assert fields[:4] == ['W', '1', '0', '0']
            groups[-1].append(float(fields[5]))
    host, = [s for s in (arm / 'log').read_text().splitlines() if s.startswith('host ')]
    begin, end = ast.literal_eval(host[5:].replace('} {', '}, {'))
    print(key, 'prompt/reused/generated', prompts, 'host deltas', {k: end[k] - begin[k] for k in ('pgmajfault', 'pgscan_direct', 'pswpin', 'pswpout')})
    for row, ref, group, prompt in zip(actual['results'], old['results'], groups, prompts, strict=True):
        assert len(group) == int(prompt[2])
        for k in ('test', 'finish', 'tokens', 'hits', 'lookups', 'drafted', 'accepted', 'windows', 'prompt_tokens', 'reused_tokens'):
            assert row.get(k) == ref.get(k), (key, k, row, ref)
        name = row['test']
        if 'windows' in row:
            assert row['tokens'] == row['windows'] == len(group)
            print(key, name, row['finish'], row['tokens'], row['hits'], row['lookups'])
            metrics.setdefault(name + ' verify ms', []).append(mean(group))
            if small:
                metrics.setdefault('first 319 verify ms', []).append(mean(group[:319]))
                metrics.setdefault('last 638 verify ms', []).append(mean(group[319:]))
            for k in ('ms_per_window', 'passes_per_s'):
                metrics.setdefault(name + ' ' + k, []).append(row[k])
        else:
            metrics.setdefault(name + ' engine_tok_s', []).append(row['engine_tok_s'])
print('metric A1 B1 B2 A2 mean_A mean_B delta span_A delta_pct span_A_pct')
for name, values in metrics.items():
    a, b = mean(values[::3]), mean(values[1:3])
    span = abs(values[0] - values[-1])
    print(name, *(f'{n:.6f}' for n in (*values, a, b, b-a, span, 100*(b-a)/a, 100*span/a)))
