"""Compare outer and inner launches of the same candidate. Run inside the extracted archive."""
import json
from pathlib import Path
import re
from statistics import mean, median

job = json.loads(Path('job.json').read_text())
order = ['A1', 'B1', 'B2', 'A2']
assert sum(job['parts'], []) == order
exe = job['pair']['NEW']
assert job['pair']['REF'] == exe
print('450 W. Same engine in all positions:', job['pins'][exe])
for part in job['parts']:
    lease = Path(part[0] + '.lease').read_text()
    assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
    assert re.findall(r'^([AB][12]) 0 ', lease, re.M) == part
    assert lease.count('Gen1 x16') == len(part) and set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
small = job['tag'] == 'identical212'
assert small or job['tag'] == 'identical220'
tests = [('conv', 38, 957, 299145, 459360, 'stop')]
if not small:
    tests.extend([('struct', 98, 7230, 878045, 3470400, 'stop'), ('prose', 19, 1200, 367736, 576000, 'length')])
window_times, elapsed, settings, arguments = {}, {}, [], []
for key in order:
    path = Path(key)
    assert (path / 'exit').read_text() == '0\n'
    cmd = job['commands'][key]['argv']
    assert cmd[4:7] == [job['pair']['BENCH'], '--engine', exe] and cmd[cmd.index('--seed') + 1] == '7'
    assert cmd.count(cmd[3]) == 2 and cmd[3] == cmd[cmd.index('--logs') + 1]
    arguments.append([v for v in cmd if v != cmd[3]])
    report = json.loads((path / 'result.json').read_text())
    info = report['engine_info']
    assert report['model'] == job['model']['path'] and report['power_limit'] == '450 W'
    assert [info[k] for k in ('expert_slots', 'kv', 'spill_experts', 'pcie_frac', 'pool_workers', 'spec')] == [
        '6411', 'int8', '0', '0.55', '15', '1']
    settings.append([info[k] for k in ('context', 'kv_resident', 'arena_mib', 'expert_cache_mib')])
    engine = (path / 'engine.log').read_text()
    rate, = re.findall(r'PCIe probe: ([0-9.]+) GB/s', engine)
    prompts = re.findall(r'^halo serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) generated ', engine, re.M)
    groups = []
    for line in (path / 'draft.log').read_text().splitlines():
        v = line.split()
        if not v:
            continue
        if v[0] == 'R':
            assert v[2:] == ['S=1']
            groups.append([])
        else:
            assert len(v) == 8 and v[:4] == ['W', '1', '0', '0']
            groups[-1].append(round(1000 * float(v[5])))
    phases = [json.loads(s) for s in (path / 'phases.jsonl').read_text().splitlines()]
    assert [k for k, _ in phases] == ['ready'] + [t[0] for t in tests]
    assert len({(v['pid'], v['start_ticks']) for _, v in phases}) == 1
    rows = report['results']
    assert len(rows) == len(groups) == len(prompts) == len(tests) + 1 and rows[-1]['test'].startswith('pp')
    assert len(groups[-1]) == int(prompts[-1][2])
    for i, (name, prompt, count, hits, lookups, finish) in enumerate(tests):
        row = rows[i]
        assert prompts[i] == (str(prompt), '0', str(count))
        assert row['test'] == 'tg ' + name and row['finish'] == finish
        assert row['tokens'] == row['windows'] == len(groups[i]) == count
        assert (row['hits'], row['lookups']) == (hits, lookups)
        if name != ('conv' if small else 'struct'):
            continue
        a, b = phases[i][1], phases[i + 1][1]
        assert b['time'] > a['time']
        elapsed[key] = row['ms_per_window']
        window_times[key] = groups[i]
        print(key, name, 'ms/window', elapsed[key], 'passes/s', row['passes_per_s'], 'probe GB/s', rate,
              'host swap-ins', b['pswpin'] - a['pswpin'], 'engine major faults', b['engine_majflt'] - a['engine_majflt'])
assert all(s == settings[0] for s in settings) and all(a == arguments[0] for a in arguments)
print('context, resident cells, arena MiB, cache MiB:', *settings[0])
a, b = [mean([elapsed[c + '1'], elapsed[c + '2']]) for c in 'AB']
print('outer and inner means', round(a, 5), round(b, 5), 'delta %', round(100 * (b / a - 1), 3),
      'outer span', round(abs(elapsed['A1'] - elapsed['A2']), 5), 'full span', round(max(elapsed.values()) - min(elapsed.values()), 5))
for key in ('B1', 'B2'):
    diff = [v - (x + y) / 2 for v, x, y in zip(window_times[key], window_times['A1'], window_times['A2'], strict=True)]
    print(key, 'verifier us above outer midpoint at', sum(d > 0 for d in diff), 'of', len(diff), 'positions, median delta', median(diff))
