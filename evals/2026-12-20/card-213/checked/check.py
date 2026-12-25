import json
from pathlib import Path
import re
import statistics
import sys
import xml.etree.ElementTree as ET


def suite(root):
    cases = json.loads((root / 'selection.json').read_text())
    expected = {case['name'] for case in cases}
    assert len(cases) == len(expected) > 0
    passed, skipped = [], []
    for key in ('layout', '0', '1', '2'):
        tests = ET.parse(root / key / 'cases.xml').findall('testcase')
        names = [t.get('name') for t in tests]
        if key == 'layout':
            assert sorted(names) == sorted(n for n in expected if n.startswith('prefill_layout_'))
        else:
            assert sorted(names) == (root / key / 'names').read_text().splitlines()
        for test in tests:
            assert test.find('failure') is None and test.find('error') is None
            if test.find('skipped') is not None:
                skipped.append(test.get('name'))
            else:
                assert test.get('status') == 'run'
                passed.append(test.get('name'))
    assert sorted(passed + skipped) == sorted(expected)
    print('Selection', len(cases), 'passed', len(passed), 'skipped', skipped)


def order(root):
    for key in ('base', 'none', 'some', 'off'):
        d = root / 'order' / key
        rows = [list(map(int, line.split()[1:])) for line in (d / 'result').read_text().splitlines() if line.startswith('ORDER ')]
        counts = re.findall(r'prefill (\d+) tokens in (\d+) chunks, .*?on the CPU (\d+) ', (d / 'stderr').read_text())
        assert len(counts) == 1 and counts[0][:2] == ('97', '2'), counts
        layers = [r[2] for r in rows if r[0] == 0]
        assert layers and layers == list(range(len(layers)))
        assert [r[:3] for r in rows] == [[p, n, layer] for p, n in [(0, 64), (64, 33)] for layer in layers]
        assert all(r[3:6] == [key != 'base', key != 'off', key != 'off'] for r in rows)
        assert sum(r[8] for r in rows) == int(counts[0][2])
        for size in (64, 33):
            chunk = [r for r in rows if r[1] == size]
            before, after, experts, selected = [sum(col) for col in list(zip(*chunk))[6:]]
            print(key, size, len(chunk), before, after, experts, selected)
            assert (before > 0) == (key != 'off') and (after > 0) == (key == 'base')
            assert (experts > 0) == (selected > 0) == (key == 'some')


def cold(root):
    rows = []
    for arm in ('A1', 'B1', 'B2', 'A2'):
        x = json.loads((root / 'cold' / arm / 'result').read_text())
        info = x['engine_info']
        r, p = x['results']
        assert x['power_limit'] == '450 W'
        assert (r['finish'], r['tokens'], p['prompt_tokens'], p['reused_tokens']) == ('stop', 957, 16676, 0)
        print(arm, *(info[k] for k in ('expert_slots', 'pcie_frac', 'spill_experts', 'arena_mib', 'kv_resident', 'spec')),
              *(r[k] for k in ('windows', 'accepted', 'drafted', 'hits')))
        rows.append((r['ms_per_window'], r['passes_per_s'], p['engine_tok_s']))
        print(arm, *rows[-1])
    for name, values in zip(('ms/window', 'passes/s', 'prefill tokens/s'), zip(*rows)):
        a, b = statistics.mean(values[::3]), statistics.mean(values[1:3])
        print(name, 'control', a, 'candidate', b, 'change', round(b - a, 6), 'control span', round(abs(values[0] - values[3]), 6))


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        {'suite': suite, 'order': order, 'cold': cold}[arg](Path.cwd())
