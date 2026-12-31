"""Run from the extracted raw files. Pass the checkout root as the only argument."""
import ast
import json
from pathlib import Path
import re
from statistics import mean
import sys
import tarfile

job = json.loads(Path('job.json').read_text())
small = job['tag'] == 'comparison212'
assert small or job['tag'] == 'comparison220'
name = 'conv' if small else 'struct'
order = ['B1', 'A1', 'A2', 'B2']
assert sum(job['parts'], []) == order
for part in job['parts']:
    log = Path(part[0] + '.lease').read_text()
    assert log.count('status=0/SUCCESS') == log.count('released ActiveState=inactive') == 1
    assert set(re.findall(r'^NRestarts=(\S+)', log, re.M)) == {'0'}
    assert set(re.findall(r'^ActiveState=(\S+)', log, re.M)) == {'inactive'}
    assert set(re.findall(r'^MainPID=(\S+)', log, re.M)) == {'0'}
    assert re.findall(r'^([AB][12]) 0 ', log, re.M) == part and log.count('Gen1 x16') == len(part)

root = Path(sys.argv[1]) / 'evals'
first = root / '2026-12-20' / ('card-212/cold' if small else 'card-220')
second = root / '2026-12-21' / ('conversation-repeat' if small else 'structured-repeat')
metrics = {}
prior = {}
last = 0
with tarfile.open(second / 'raw.tar.gz') as tar:
    previous = json.load(tar.extractfile('job.json'))
    for field in ('root', 'pair', 'model'):
        assert previous[field] == job[field]
    assert all(job['pins'][p] == digest for p, digest in previous['pins'].items())
    for key in order:
        ref = json.loads((first / (key + '/result.json' if small else 'abbaB-' + key + '-bench.json')).read_text())
        repeat = json.load(tar.extractfile(key + '/result.json'))
        prior[key] = [next(r['ms_per_window'] for r in x['results'] if r['test'] == 'tg ' + name) for x in (ref, repeat)]
        arm = Path(key)
        cmd = job['commands'][key]['argv']
        assert cmd[4:cmd.index('--logs')] == previous['commands'][key]['argv'][4:cmd.index('--logs')]
        assert cmd[cmd.index('--logs') + 2:] == previous['commands'][key]['argv'][cmd.index('--logs') + 2:]
        assert cmd[6] == job['pair']['REF' if key[0] == 'A' else 'NEW'] and cmd[cmd.index('--seed') + 1] == '7'
        assert (arm / 'exit').read_text() == '0\n'
        result = json.loads((arm / 'result.json').read_text())
        assert result['power_limit'] == '450 W' and result['repetitions'] == 1 and result['model'] == job['model']['path']
        info = result['engine_info']
        for field in ('kv', 'context', 'kv_resident', 'pcie_frac', 'expert_slots', 'pool_workers', 'spill_experts', 'spill_bytes', 'arena_mib', 'spec'):
            assert info[field] == repeat['engine_info'][field] == ref['engine_info'][field], field
        assert info['expert_slots'] == '6411' and info['spill_experts'] == '0' and info['pcie_frac'] == '0.55'
        engine = (arm / 'engine.log').read_text()
        pcie, = re.findall(r'PCIe probe: ([0-9.]+) GB/s', engine)
        ready, = re.findall(r'engine ready in (\d+) s', (arm / 'stderr').read_text())
        prompts = re.findall(r'^halo serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) generated ', engine, re.M)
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
        phases = list(map(json.loads, (arm / 'phases.jsonl').read_text().splitlines()))
        assert [k for k, _ in phases] == (['ready', 'conv'] if small else ['ready', 'conv', 'struct', 'prose'])
        assert len({(v['pid'], v['start_ticks']) for _, v in phases}) == 1
        host, = re.findall(r'^host (\{.*?\}) (\{.*?\})$', (arm / 'log').read_text(), re.M)
        start, end = map(ast.literal_eval, host)
        assert last < start['time'] < phases[0][1]['time'] < phases[-1][1]['time'] < end['time']
        last = end['time']
        print(key, 'ready seconds', ready, 'probe GB/s', pcie, 'arena MiB', info['arena_mib'], 'prompt/reuse/generated', prompts)
        print('host swap in/out before ready', *(phases[0][1][k] - start[k] for k in ('pswpin', 'pswpout')))
        for (_, a), (label, b) in zip(phases, phases[1:]):
            assert b['time'] > a['time']
            print(label, 'request deltas', {k: b[k] - a[k] for k in ('pswpin', 'pswpout', 'pgscan_direct', 'engine_majflt', 'engine_read_bytes')})
        for row, old, other, logs, prompt in zip(result['results'], ref['results'], repeat['results'], groups, prompts, strict=True):
            for field in ('test', 'finish', 'tokens', 'windows', 'hits', 'lookups', 'accepted', 'drafted', 'prompt_tokens', 'reused_tokens'):
                assert row.get(field) == old.get(field) == other.get(field), (key, field)
            assert int(prompt[2]) == len(logs) and int(prompt[1]) == 0
            if 'windows' not in row:
                assert 1 <= len(logs) <= 32 and int(prompt[0]) == row['prompt_tokens']
                metrics.setdefault(row['test'] + ' engine_tok_s', []).append(row['engine_tok_s'])
                continue
            assert row['tokens'] == row['windows'] == len(logs)
            assert abs(row['ms_per_window'] - row['decode_ms'] / len(logs)) < 0.001
            assert abs(row['passes_per_s'] - 1000 * len(logs) / row['decode_ms']) < 0.002
            print(row['test'], row['finish'], len(logs), 'hits/lookups', row['hits'], row['lookups'], 'MHz after', row['sm_mhz_after'])
            for field in ('ms_per_window', 'passes_per_s'):
                metrics.setdefault(row['test'] + ' ' + field, []).append(row[field])
            if row['test'] == 'tg ' + name:
                assert row['finish'] == 'stop' and len(logs) == (957 if small else 7230)
                metrics.setdefault('verify ms', []).append(mean(logs))
                for i in range(3):
                    metrics.setdefault('verify third ' + str(i + 1), []).append(mean(logs[i * len(logs) // 3:(i + 1) * len(logs) // 3]))
print('earlier ms/window, A1 B1 B2 A2')
for index in (0, 1):
    print(index + 1, *(prior[k][index] for k in ('A1', 'B1', 'B2', 'A2')))
print('new order: B1 A1 A2 B2 mean_A mean_B B-A span_A delta_pct')
for label, values in metrics.items():
    assert len(values) == 4
    a, b = mean(values[1:3]), mean(values[::3])
    print(label, *(f'{v:.6f}' for v in (*values, a, b, b-a, abs(values[1]-values[2]), 100*(b-a)/a)))
