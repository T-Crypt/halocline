"""Compare each tensor-core mode with its own reference. Run inside the extracted archive."""
from pathlib import Path
import hashlib
import json
import math
import re


def lines(path, tag):
    return [line.split() for line in path.read_text().splitlines() if line.startswith(tag + ' ')]


def job(name, parts):
    root = Path(name)
    data = json.loads((root/'job.json').read_text())
    assert data['tag'] == name and data['parts'] == parts
    for part in parts:
        log = (root/(part[0]+'.lease')).read_text()
        assert log.count('status=0/SUCCESS') == log.count('released ActiveState=inactive') == 1
        assert re.findall(r'^(\w+) 0 ', log, re.M) == part and log.count('Gen1 x16') == len(part)
        assert set(re.findall(r'^NRestarts=(\d+)', log, re.M)) == {'0'}
    return data


def arm(data, mode, test, key):
    name = test + str(mode) + key
    root = Path(data['tag']) / name
    task = data['commands'][name]
    exe = data['pair'][key]
    args = task['argv']
    assert task['exe'] == exe and args[4:6] == [str(mode), test]
    assert args[7+int(args[6]):][:14] == [exe, '--serve', '--model', data['model']['path'], '--max-context', '8192',
                                        '--expert-cache', '500', '--spec', '4', '--draft-window', '4', '--kv', 'bf16']
    assert (root/'exit').read_text() == '0\n'
    assert lines(root/'log', 'native') == [['native', 'exit', '3' if test == 'before' else '0']]
    log = (root/'engine.log').read_text()
    assert log.count('HALO_MISTRAL_TC=1:') == mode
    slots, = re.findall(r'expert cache: (\d+) slots per layer', log)
    return root, slots


def calls(cells, mode):
    widths = []
    while cells:
        size = 1 if mode or cells < 4 else min(8, cells)
        widths.append(size)
        cells -= size
    return widths


def replies(root, greedy):
    path = root/'stdout'
    lens = [38, 98, 19] if greedy else [33]
    assert lines(path, 'READY') == [['READY', '8192', 'stop']]
    assert lines(path, 'RESUME') == [['RESUME', '0']] * len(lens)
    assert lines(path, 'REUSED') == [['REUSED', '0']] * len(lens)
    assert not lines(path, 'ERR')
    results, tokens = [], []
    for line in path.read_text().splitlines():
        if line.startswith('T '):
            assert re.fullmatch(r'T \d+', line)
            tokens.append(int(line[2:]))
        if line.startswith('DONE '):
            v = line.split()
            assert len(v) == 16 and len(tokens) == int(v[1]) and len(set(tokens)) > 4
            assert int(v[2]) == int(v[14]) == lens[len(results)] and v[8] == '0'
            if greedy:
                assert len(tokens) == 300 and v[5] == 'length'
            else:
                assert 0 < len(tokens) < 1200 and v[5] == 'stop' and tokens[-1] == 2 and 2 not in tokens[:-1]
            assert 0 < int(v[6]) <= int(v[7])
            results.append((tokens, int(v[6]), int(v[7])))
            tokens = []
    assert not tokens and len(results) == len(lens)
    return results


def drafts(root, reply):
    ids, accepted, offered = reply
    draws = lines(root/'engine.log', 'DRAFT')
    assert len(draws) == offered
    log = (root/'draft.log').read_text().splitlines()
    assert log[0] == 'R temp=0.6 S=4' and len(log) > 2
    windows = []
    pos = offset = total = 0
    for j, line in enumerate(log[1:]):
        v = line.split()
        n = 3 if j else 0
        assert len(v) == 12 + n and v[:2] == ['W', str(n+1)] and v[3] == '0' and v[8:10] == [str(n)] * 2
        a = int(v[2])
        assert 0 <= a <= n and pos < len(ids)
        group = draws[offset:offset+n]
        assert [int(row[1]) for row in group] == list(range(n))
        for k, row in enumerate(group):
            assert len(row) == 5 and 0 <= int(row[2]) < 262144
            lp, conf = map(float.fromhex, row[3:])
            assert math.isfinite(lp) and 0 < conf <= 1 and format(conf, '.4f') == v[12+k]
        assert ids[pos:pos+a] == [int(row[2]) for row in group[:a]]
        windows.append((pos, v[1:4], v[8:10], v[12:]))
        total += a
        offset += n
        pos += a if pos + a == len(ids) else a + 1
    assert offset == offered and total == accepted and pos == len(ids)
    return windows, draws


red = job('red138tc', [['before1NEW']])
old, _ = arm(red, 1, 'before', 'NEW')
err = old/'engine.log'
assert 'history rows=32 tc=1 enabled=1 tile=1' in err.read_text()
assert err.read_text().splitlines()[-1] == 'history check failed at line 1306'
row, = lines(err, 'CHECK')
assert row[:3] == ['CHECK', '32', '32'] and row[13:] == ['calls', '8', '8', '8', '7']
changes = list(map(int, row[3:13]))
assert changes[0] == changes[-1] == 0 and all(i > 0 for i in changes[1:-1])
print('Before: changed elements in cat, linear, norm, K, V, raw index, index, stored K/V, stored index, tail:', changes)
probe = job('both138tc', [['probe0NEW', 'probe1NEW']])
stream = job('stream138tc', [[f'greedy{i}REF', f'greedy{i}NEW', f'draft{i}AREF', f'draft{i}BNEW'] for i in (0, 1)])
assert red['model'] == probe['model'] == stream['model']
assert red['pair']['NEW'] == probe['pair']['REF']
for mode in (0, 1):
    path, slots = arm(probe, mode, 'probe', 'NEW')
    err = path/'engine.log'
    assert f'history rows=32 tc={mode} enabled={mode} tile={1-mode}' in err.read_text()
    assert err.read_text().splitlines()[-1] == 'history complete'
    cases = [(32, 32)] + [case for n in range(1, 32) for case in [(n, n), (32, n)]]
    for (n, split), row in zip(cases, lines(err, 'CHECK'), strict=True):
        expected = calls(split-1, mode)
        if split < n:
            expected += [1] + calls(n-split-1, mode)
        assert row[:14] == ['CHECK', str(n), str(split)] + ['0']*10 + ['calls']
        assert list(map(int, row[14:])) == expected
    print('TC', mode, 'tile', 1-mode, 'prefixes 32 splits 31 exact, reset and guards passed, slots/layer', slots)
    for test, keys in [('greedy', ['REF', 'NEW']), ('draft', ['AREF', 'BNEW'])]:
        pair = [arm(stream, mode, test, key) for key in keys]
        (a, sa), (b, sb) = pair
        outputs = replies(a, test == 'greedy')
        assert outputs == replies(b, test == 'greedy')
        print(test, 'slots/layer', sa, sb, 'matched (tokens, accepted, offered)', [(len(t), x, y) for t, x, y in outputs])
        if test == 'draft':
            windows, draws = drafts(a, outputs[0])
            assert (windows, draws) == drafts(b, outputs[0])
            payload = ''.join(' '.join(draw) + '\n' for draw in draws)
            print('Matched windows', len(windows), 'draft IDs, log probabilities and confidences', len(draws),
                  hashlib.sha256(payload.encode()).hexdigest())
