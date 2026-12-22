"""Run in the extracted evidence directory. Report adverse results as well as passes."""
import ast
import json
from pathlib import Path
import re
from statistics import mean

job = json.loads(Path('job.json').read_text())
for part in job['parts']:
    lease = Path(part[0] + '.lease').read_text()
    assert lease.count('released ActiveState=inactive') == 1 and 'status=0/SUCCESS' in lease
    assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
    assert set(re.findall(r'^ActiveState=(\w+)', lease, re.M)) == {'inactive'}
    assert lease.count('Gen1 x16') == len(part)
    for key in part:
        code = int((Path(key) / 'exit').read_text())
        assert code in job['commands'][key]['codes']
        assert len(re.findall('^' + key + ' ' + str(code) + ' ', lease, re.M)) == 1

logs = [Path(key, 'log') for key in job['commands'] if key.startswith('gpu')]
if Path('initial/gpu/log').exists():
    logs.insert(0, Path('initial/gpu/log'))
results = []
for log in logs:
    text = log.read_text()
    cases = re.findall(r'^\s*\d+/\d+ Test\s+#\d+: (\S+)\s+\.+ *(\S+)', text, re.M)
    print(log, len(cases))
    results.extend(cases)
assert len(results) == len(job['gpu']) and sorted(name for name, _ in results) == sorted(job['gpu'])
print('GPU', len(results), 'passed', sum(status == 'Passed' for _, status in results))
for name, status in results:
    if status != 'Passed' or name in job['required']:
        print(name, status)


def placement(path):
    line, = re.findall(r'expert cache: (\d+ slots per layer \(\d+ slots, [\d.]+ GiB\))', path.read_text())
    return line


for label in job['commands']:
    if label.startswith('identity'):
        logs, = Path(label).glob('greedy-identity-*')
        print(label, (Path(label) / 'log').read_text().strip())
        print(placement(logs / 'ref.err'), placement(logs / 'new.err'))
        assert placement(logs / 'ref.err') == placement(logs / 'new.err')

work, times, rates = [], [], []
previous_end = 0
for key in ('A1', 'B1', 'B2', 'A2'):
    arm = Path(key)
    result = json.loads((arm / 'result.json').read_text())
    assert result['power_limit'] == '450 W' and result['repetitions'] == 1
    info = result['engine_info']
    assert info['kv'] == 'bf16' and info['context'] == '8192' and info['lookup'] == '0'
    row, = result['results']
    assert row['test'] == 'tg conv' and row['tokens'] > 0
    engine = (arm / 'engine.log').read_text()
    assert 'prompt 33 tokens = 0 reused + 33 read' in engine
    assert f"{row['tokens']} generated in " in engine
    assert f"drafts accepted {row['accepted']} of {row['drafted']}," in engine
    assert f"({row['hits']} hits / {row['lookups']} lookups)" in engine
    assert info['spec'] == ('0' if job['tag'] == '139' else '4') and result['model'] == job['model']['path']
    host, = re.findall(r'^host (\{.*?\}) (\{.*?\})$', (arm / 'log').read_text(), re.M)
    start, end = map(ast.literal_eval, host)
    assert previous_end < start['time'] < end['time']
    previous_end = end['time']
    print(key, 'host deltas', {k: end[k] - start[k] for k in ('pgmajfault', 'pswpin', 'pswpout', 'pgscan_direct')})
    lines = [s.split() for s in (arm / 'draft.log').read_text().splitlines() if s.strip()]
    assert lines[0][0] == 'R' and all(x[0] == 'W' and len(x) >= 12 for x in lines[1:])
    windows = lines[1:]
    assert len(windows) == row['windows'] > 0
    assert abs(row['decode_ms'] / len(windows) - row['ms_per_window']) < 0.001
    assert abs(1000 * len(windows) / row['decode_ms'] - row['passes_per_s']) < 0.002
    print(key, lines[0], 'verify ms', mean(float(x[5]) for x in windows),
          'window offers and accepts', sum(int(x[1]) - 1 for x in windows), sum(int(x[2]) for x in windows))
    work.append((placement(arm / 'engine.log'), info['spec'], *(row[k] for k in ('finish', 'tokens', 'windows', 'drafted', 'accepted', 'hits', 'lookups'))))
    print('placement spec finish tokens windows drafted accepted hits lookups', work[-1])
    times.append(row['ms_per_window'])
    rates.append(row['passes_per_s'])
print('matched counts', len(set(work)) == 1)
for label, rows in [('ms/window', times), ('passes/s', rates)]:
    a, b = mean(rows[::3]), mean(rows[1:3])
    print(label, rows, 'A', a, 'B', b, 'B-A', b-a, 'A span', abs(rows[-1] - rows[0]))
