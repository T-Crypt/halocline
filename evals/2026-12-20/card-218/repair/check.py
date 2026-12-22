"""Check native A3B traces. Use uncompressed outputs from steps.sh."""
import json
from pathlib import Path
import re
import statistics
import sys
import xml.etree.ElementTree as ET


def draft(lines):
    ready, = [i for i, s in enumerate(lines) if s == 'READY 8192 stop']
    done, = [i for i, s in enumerate(lines) if s.startswith('DONE ')]
    entry, mix = [i for i, s in enumerate(lines) if s.startswith('TRACE209 ')]
    assert lines[entry] == 'TRACE209 entry' and lines[mix] == 'TRACE209 mix'
    assert re.match(r'#0\s+.*halo::prefill::detail::up_mix\(', lines[mix + 1])
    assert re.match(r'#1\s+.*halo::prefill::Prefill::draft_kv\(', lines[mix + 2])
    records = [i for i, s in enumerate(lines) if s.startswith(('T ', 'P '))]
    assert ready < entry < mix < mix + 2 < records[0] < records[-1] < done
    fields = lines[done].split()
    assert fields[2] == '4095' and fields[5] == 'stop' and int(fields[7]) > 0 and fields[8] == '0'
    assert len(records) == 2 * int(fields[1])
    for left, right in zip(records[::2], records[1::2]):
        assert lines[left].startswith('P ') and lines[right] == 'T ' + lines[left].split()[1]
    info = dict(x.split('=', 1) for line in lines if line.startswith('INFO ') for x in line.split()[1:] if '=' in x)
    assert info['expert_slots'] == '5000' and info['spill_experts'] == '0'
    return info['pcie_frac'], fields[6:8], [lines[i] for i in records]


def suite():
    expected = sorted(t['name'] for t in json.loads(Path('selection.json').read_text()))
    passed, skipped = [], []
    for group in ('0', '1', '2'):
        for test in ET.parse(Path(group) / 'cases.xml').findall('testcase'):
            assert test.find('failure') is None and test.find('error') is None
            if test.find('skipped') is not None:
                skipped.append(test.get('name'))
            else:
                assert test.get('status') == 'run'
                passed.append(test.get('name'))
    assert expected and sorted(passed + skipped) == expected and 'prefill_layout_a3b' in passed
    print(len(passed), 'passed, skipped:', skipped)


def cold():
    rows = []
    for key in ('A1', 'B1', 'B2', 'A2'):
        x = json.loads((Path('cold') / key / 'result').read_text())
        r, p = x['results']
        info = x['engine_info']
        print(key, x['power_limit'], info['expert_slots'], info['spill_experts'], info['pcie_frac'], r['finish'],
              r['tokens'], r['windows'], r['accepted'], r['drafted'], p['prompt_tokens'], p['reused_tokens'])
        rows.append((r['ms_per_window'], r['passes_per_s'], p['engine_tok_s']))
        print(key, *rows[-1])
    for name, values in zip(('ms/window', 'passes/s', 'prefill tokens/s'), zip(*rows)):
        a, b = statistics.mean(values[::3]), statistics.mean(values[1:3])
        print(name, 'control', a, 'candidate', b, 'change', round(b - a, 6), 'control span', round(abs(values[0] - values[3]), 6))


if __name__ == '__main__':
    for case in sys.argv[1:]:
        if case == 'draft':
            base, candidate = [draft((Path('draft') / k / 'result').read_text().splitlines()) for k in ('REF0', 'NEW1')]
            assert base == candidate
            print(len(base[2]) // 2, 'matching tokens and probability rows, accepted and offered:', *base[1])
        else:
            {'suite': suite, 'cold': cold}[case]()
