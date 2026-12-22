import gzip
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def read(name):
    path = Path(name)
    if path.exists():
        return path.read_text()
    return gzip.open(name + '.gz', 'rt').read()


def suite():
    for selection, files in [('cpu.json', ['cpu.xml']), ('selection.json', [f'{i}/cases.xml' for i in range(3)])]:
        expected = sorted(t['name'] for t in json.loads(read(selection)))
        passed, skipped = [], []
        for file in files:
            for case in ET.fromstring(read(file)).findall('testcase'):
                assert case.find('failure') is None and case.find('error') is None
                if case.find('skipped') is not None:
                    skipped.append(case.get('name'))
                else:
                    assert case.get('status') == 'run'
                    passed.append(case.get('name'))
        assert expected and expected == sorted(set(expected)) == sorted(passed + skipped)
        if selection == 'selection.json':
            assert 'prefill_mmq_kq_test' in passed
            assert all('prefill_layout_' + name in passed for name in ['nvfp4', 'mixed', 'kquant', 'q2'])
        print(selection, len(passed), 'passed, skipped:', skipped)
    lines = read('0/probe/result').splitlines()
    assert [line.split(':')[0] for line in lines] == ['mixed', 'ahead', 'streamed']
    assert all(line.endswith('bytes match') and 'pending before flush' in line for line in lines)
    print(*lines, sep='\n')
    print(read('0/tools/stderr').split('----------------------------------------------------------------------')[-1])


def cold():
    assert read('identity/result').splitlines() == ['ref: 900 tokens, 3 requests', 'new: 900 tokens, 3 requests', 'GREEDY IDENTICAL']
    logs = sorted(Path('identity').glob('*/[nr]*.err*'))
    assert len(logs) == 2
    for log in logs:
        text = read(str(log).removesuffix('.gz'))
        assert 'pcie_frac 0.55 ' in text and 'pre-filled 6411 of 6411 slots' in text
        assert 'file (SSD) 0.0 GiB' in text and text.count('300 generated in') == 3
    print(read('identity/result').strip())
    ref, new = json.loads(read('identity/command.json'))[3:5]
    assert ref != new
    rows = []
    for key in ('A1', 'B1', 'B2', 'A2'):
        prefix = 'cold/' + key + '/'
        cmd = json.loads(read(prefix + 'command.json'))
        assert cmd[2] == (ref if key.startswith('A') else new)
        x = json.loads(read(prefix + 'result'))
        r, p = x['results']
        info = x['engine_info']
        assert x['power_limit'] == '450 W' and x['repetitions'] == 1
        assert (info['expert_slots'], info['spill_experts'], info['pcie_frac'], info['kv_resident']) == ('6411', '0', '0.55', '0')
        assert (r['test'], r['finish'], r['tokens']) == ('tg conv', 'stop', 957)
        assert (p['test'], p['prompt_tokens'], p['reused_tokens']) == ('pp16384', 16676, 0)
        print(key, x['power_limit'], info['expert_slots'], info['spill_experts'], info['pcie_frac'], r['finish'],
              r['tokens'], r['windows'], r['accepted'], r['drafted'], p['prompt_tokens'], p['reused_tokens'])
        rows.append((r['ms_per_window'], r['passes_per_s'], p['engine_tok_s']))
        print(key, *rows[-1])
    for name, values in zip(('ms/window', 'passes/s', 'prefill tokens/s'), zip(*rows)):
        a, b = statistics.mean(values[::3]), statistics.mean(values[1:3])
        print(name, 'control', a, 'candidate', b, 'change', round(b - a, 6), 'control span', round(abs(values[0] - values[3]), 6))


for case in sys.argv[1:]:
    {'suite': suite, 'cold': cold}[case]()
