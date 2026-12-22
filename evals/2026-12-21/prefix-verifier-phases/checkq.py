"""Reconcile each verifier window with the request, expert counters and process snapshots."""
import hashlib
import json
from pathlib import Path
import re
from statistics import correlation, mean, median

job = json.loads(Path('job.json').read_text())
order = ['B1', 'A1', 'A2', 'B2']
assert sum(job['parts'], []) == order
for part in job['parts']:
    lease = Path(part[0] + '.lease').read_text()
    assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
    assert re.findall(r'^([AB][12]) 0 ', lease, re.M) == part and lease.count('Gen1 x16') == len(part)
    assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
small = job['tag'] == 'sched212'
assert small or job['tag'] == 'trace220'
selected = 0 if small else 1
tests = [('conv', 38, 957, 299145, 459360, 'stop')]
if not small:
    tests.extend([('struct', 98, 7230, 878045, 3470400, 'stop'), ('prose', 19, 1200, 367736, 576000, 'length')])
print('450 W.', tests[selected][0], 'B candidate, A control. Times in ms per window unless noted.')
print('arm arena-MiB PCIe-GB/s decode verify wait pool pool-run stage remainder passes/s')
values, inputs, trace, times, quiet = {}, [], {}, {}, {}
large = set(range(8)) | set(range(16, 24))
domains, cpu = {}, {}
for key in order:
    p = Path(key)
    cmd = job['commands'][key]['argv']
    assert cmd[4:7] == [job['pair']['BENCH'], '--engine', job['pair']['REF' if key[0] == 'A' else 'NEW']]
    assert cmd[cmd.index('--seed') + 1] == '7' and (p / 'exit').read_text() == '0\n'
    assert cmd[cmd.index('--adapt-swaps') + 1] == cmd[cmd.index('--spec') + 1] == '0'
    inputs.append([x for x in cmd if x not in (cmd[3], cmd[6])])
    report = json.loads((p / 'result.json').read_text())
    info = report['engine_info']
    assert report['power_limit'] == '450 W' and report['model'] == job['model']['path']
    assert [info[k] for k in ('expert_slots', 'kv', 'spill_experts', 'pcie_frac', 'pool_workers', 'spec')] == [
        '6411', 'int8', '0', '0.55', '15', '1']
    engine = (p / 'engine.log').read_text()
    assert '6411 in the GPU cache; adaptive swaps off' in engine and 'mapped pinned cache complement ready' in engine
    assert ('KV streaming: 20480 of 65536' in engine) == small
    rate, = re.findall(r'PCIe probe: ([0-9.]+) GB/s', engine)
    backed, = re.findall(r"FileExpertSource: (\d+) of the prompt path's (\d+) lendable slots keep their experts in RAM too", engine)
    assert backed[0] == backed[1]
    assert int(backed[0]) == (821 if small else 792 if key[0] == 'A' else 779)
    prompts = re.findall(r'^halo serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) generated ', engine, re.M)
    groups = []
    for line in (p / 'draft.log').read_text().splitlines():
        v = line.split()
        if not v:
            continue
        if v[0] == 'R':
            assert v[2:] == ['S=1']
            groups.append([])
        else:
            assert len(v) == 8 and v[:4] == ['W', '1', '0', '0']
            groups[-1].append(float(v[5]))
    samples = [line.split() for line in engine.splitlines() if line.startswith('S ')]
    assert len(samples) == sum(map(len, groups)) and all(len(s) == 18 for s in samples)
    phases = [json.loads(s) for s in (p / 'phases.jsonl').read_text().splitlines()]
    assert [k for k, _ in phases] == ['ready'] + [t[0] for t in tests]
    assert len({(v['pid'], v['start_ticks']) for _, v in phases}) == 1
    rows = report['results']
    assert len(rows) == len(groups) == len(prompts) == len(tests) + 1 and rows[-1]['test'].startswith('pp')
    assert len(groups[-1]) == int(prompts[-1][2]) and rows[-1]['reused_tokens'] == 0
    print(key, 'RAM-backed lendable slots', backed[0], 'excluded PP tail', len(groups[-1]))
    offset = 0
    for i, (name, prompt, count, hits, lookups, finish) in enumerate(tests):
        r = rows[i]
        assert prompts[i] == (str(prompt), '0', str(count)) and r['test'] == 'tg ' + name and r['finish'] == finish
        assert r['tokens'] == r['windows'] == len(groups[i]) == count and (r['hits'], r['lookups']) == (hits, lookups)
        seg = samples[offset:offset+count]
        offset += count
        if i != selected:
            continue
        assert [int(x) for x in seg[-1][-4:]] == [lookups-hits, lookups-hits, hits, 0]
        trace[key] = [(s[1], *s[-4:]) for s in seg]
        times[key] = groups[i]
        wait, pool, stage, plan, actq, jobs, run = [float(x)/count for x in seg[-1][7:14]]
        assert 0 < run <= run + jobs + actq + plan <= pool
        verify = mean(groups[i])
        values[key] = [r['ms_per_window'], verify, wait, pool, run, stage, verify-wait-pool, r['passes_per_s']]
        print(key, info['arena_mib'], rate, *(f'{x:.6f}' for x in values[key]))
        a, b = phases[i][1], phases[i+1][1]
        assert a['allowed'] == b['allowed'] and all(t['mask'] == a['allowed'] for v in (a, b) for t in v['threads'].values())
        assert set(a['pages']) == set(b['pages']) == {'N0'}
        assert all(int(s[2]) in a['allowed'] for s in seg)
        common = [(v, b['threads'][tid], tid == str(a['pid'])) for tid, v in a['threads'].items()
                  if tid in b['threads'] and v['start'] == b['threads'][tid]['start']]
        active = [(x, y, main) for x, y, main in common if y['schedstat'][0] - x['schedstat'][0] > 5e8*(b['time']-a['time'])]
        assert len(active) == 16 and sum(main for _, _, main in active) == 1
        print('  masks', len(a['allowed']), 'CPUs. Thread counts', len(a['threads']), len(b['threads']),
              'exited during read', len(a['exited']), len(b['exited']))
        for flag in (True, False):
            subset = [(x, y) for x, y, main in active if main == flag]
            print('  main' if flag else '  other hot threads', len(subset), 'migrations', sum(y['migrations']-x['migrations'] for x,y in subset),
                  'involuntary switches', sum(y['switches']-x['switches'] for x,y in subset), 'runqueue ms sum',
                  round(sum(y['schedstat'][1]-x['schedstat'][1] for x,y in subset)/1e6, 3))
        print('  VmSwap KiB', a['memory']['VmSwap'], b['memory']['VmSwap'], 'process major faults', b['engine_majflt']-a['engine_majflt'],
              'read bytes', b['engine_read_bytes']-a['engine_read_bytes'])
        quiet[key] = {j for j in range(1, count) if seg[j][2:7] == seg[j-1][2:7]}
        domains[key] = [int(s[2]) in large for s in seg]
        cumulative = [0.0] + [float(s[13]) for s in seg]
        cpu[key] = [y-x for x, y in zip(cumulative, cumulative[1:])]
        print('  windows ending on CPUs 0-7 or 16-23', sum(domains[key]))
        for field, label in [(2, 'end CPU changed'), (4, 'involuntary switch'), (6, 'major fault')]:
            idx = [j for j in range(1, count) if seg[j][field] != seg[j-1][field]]
            print(' ', label, len(idx), 'windows, verify mean', round(mean(groups[i][j] for j in idx), 5) if idx else 'n/a')
assert all(x == inputs[0] for x in inputs) and all(t == trace['A1'] for t in trace.values())
print('Matched picks and routing counts:', len(trace['A1']), hashlib.sha256(json.dumps(trace['A1']).encode()).hexdigest())
a, b = [[mean(pair) for pair in zip(values[k+'1'], values[k+'2'])] for k in 'AB']
for label, v in [('A', a), ('B', b), ('B-A', [y-x for x, y in zip(a, b)])]:
    print(label, *(f'{x:.6f}' for x in v))
print('Both B verifier times above both A:', sum(min(x,y)>max(u,v) for x,u,v,y in zip(*(times[k] for k in order))))
for label in 'AB':
    a, b = values[label+'1'], values[label+'2']
    print('Same binary', label, 'second minus first', *(f'{y-x:.6f}' for x,y in zip(a,b)))
    u, v = label+'1', label+'2'
    dv = [y-x for x,y in zip(times[u], times[v])]
    dc = [y-x for x,y in zip(cpu[u], cpu[v])]
    print('  matched verifier and pool-run deltas: medians', round(median(dv), 6), round(median(dc), 6),
          'Pearson r', round(correlation(dv, dc), 6))
    mask = [i for i in sorted(quiet[u] & quiet[v]) if domains[u][i] == domains[v][i]]
    if mask:
        print('  unchanged main counters and same final L3 domain:', len(mask), 'mean deltas',
              round(mean(dv[i] for i in mask), 6), round(mean(dc[i] for i in mask), 6))
subset = sorted(set.intersection(*quiet.values()))
print('Common positions with unchanged main CPU, switch counts and page-fault counts:', len(subset))
if subset:
    for key in order:
        print(key, 'verify at common positions', round(mean(times[key][i] for i in subset), 6))
