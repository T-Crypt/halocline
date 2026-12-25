"""Check the paired layout test's readiness transitions in one CTest report."""
import itertools
import re
import sys
import xml.etree.ElementTree as ET

arm, report = sys.argv[1:]
if not __debug__ or arm not in ('base', 'candidate'):
    raise SystemExit('Use python3 check.py base|candidate layout.xml without -O')
base = arm == 'base'
cases = ET.parse(report).findall('testcase')
modes = ('nvfp4', 'mixed', 'kquant', 'q2')
assert sorted(t.get('name') for t in cases) == sorted('prefill_layout_' + m for m in modes)
keys = list(itertools.product(('0', '1'), ('1', '63'), ('0', '1')))
for case in cases:
    assert case.get('status') == ('fail' if base else 'run')
    assert (case.find('failure') is not None) == base
    assert case.find('skipped') is None and case.find('error') is None
    text = case.findtext('system-out')
    failures = re.findall(r'^FAIL ready PLE changed workspace kv=(\d+) T=(\d+) src=(\d+)$', text, re.M)
    assert failures == (keys if base else [])
    rows = re.findall(r'^PLE kv=(\d+) T=(\d+) src=(\d+) (\w+) needed=(\d+) used=(\d+) cap=(\d+) fits=1$', text, re.M)
    assert [r[:4] for r in rows] == [(*k, s) for k in keys for s in ('disabled', 'incomplete', 'ready')]
    disabled = {}
    for kv, length, src, state, needed, used, cap in rows:
        key = kv, length, src
        values = tuple(map(int, (needed, used, cap)))
        assert values[0] == values[2] + (8 << 20) and 0 < values[1] <= values[2]
        assert src == '0' or values[1] == values[2]
        if state == 'disabled':
            disabled[key] = values
        # Both row sizes are multiples of 256. Each independent allocation adds a guard.
        extra = 4 * (int(length) * 2560 + 10240) + 2 * 256 if base and state == 'ready' else 0
        assert values == tuple(v + extra for v in disabled[key]), (arm, key, state, values)
    print(arm, case.get('name'), len(rows), 'state rows matched')
