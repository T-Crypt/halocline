"""Use the PR's card driver with the expected allocation for each diagnostic. Run in a fresh output directory."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import sys

root = Path(sys.argv[1]).resolve()
label = sys.argv[2]
folder = Path(sys.argv[3]).resolve()
cmd = sys.argv[4:]
assert label in ('EA', 'EB', 'PA', 'PB') and Path(cmd[0]).is_absolute() and cmd[1] == '--serve'
script = root / 'branches/halo-mistral/evals/2026-12-19/verifier-staging/run_card_coverage.py'
spec = importlib.util.spec_from_file_location('coverage189', script)
coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coverage)
assert coverage.ROOT == root
expected = {'PA': 'proxy', 'PB': 'proxy', 'EA': 'exact-control', 'EB': 'no-proxy'}[label]
coverage.HEAD_RECORDS['exact-control'] = 'halo verify: head proxy=0 logits=separate ple=1'
model = cmd[cmd.index('--model') + 1]
profile = cmd[cmd.index('--expert-profile') + 1]
sys.argv = [str(script), cmd[0], '--model', model, '--expect-head', expected, '--tokens', '16',
            '--prompts', 'prose,conv', '--profile', profile, '--log-dir', str(folder), '--report', str(folder/'report.json')]
if os.environ.get('CUDA_VISIBLE_DEVICES') == '-1':
    class Offline:
        def __init__(self, actual, log):
            assert actual == cmd and log == folder / 'verifier_staging_card.log'
            print('offline command matched', label, actual)
            raise SystemExit(0)
    coverage.Engine = Offline
    coverage.main()
    raise AssertionError('engine command missing')

gpu = sp.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks_event_reasons.active',
                       '--format=csv,noheader,nounits'], text=True).strip().split(', ')
assert float(gpu[0]) == 450 and not int(gpu[1], 16) & 0xcc
assert int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))) >= 52 * 1048576
os.chdir(folder)
assert not Path('report.json').exists() and not Path('rows.bin').exists()
if label.startswith('E'):
    Path('rows.bin').touch(exist_ok=False)
print('diagnostic', label, gpu, os.getloadavg(), flush=True)
rc = coverage.main()
assert rc == 0, rc
report = json.loads(Path('report.json').read_text())
assert report['command'] == cmd and report['expected_head'] == expected and report['engine_rc'] == 0
lines = Path('verifier_staging_card.log').read_text().splitlines()
assert [l for l in lines if l.startswith('halo verify: q6 ')] == [
    f"halo verify: q6 weights=1 vhead={int(label.startswith('P'))} vocab=248320"]
rows = [line.split()[1:] for line in lines if line.startswith('ROW ')]
if label.startswith('E'):
    import numpy as np
    assert rows and any(r[0] == 'batch' and r[3] == '2' for r in rows) and any(r[0] == 'solo' for r in rows)
    with Path('rows.bin').open('rb') as raw, Path('rows.tsv').open('x') as evidence:
        for row in rows:
            data = raw.read(248320 * 4)
            assert len(data) == 248320 * 4 and len(row) == 8
            values = np.frombuffer(data, dtype='<f4')
            assert np.isfinite(values).all() and values[int(row[-1])] == values.max() and values.min() < values.max()
            print(*row, hashlib.sha256(data).hexdigest(), sep='\t', file=evidence)
        assert not raw.read(1)
    print('complete vocabulary rows', len(rows), flush=True)
else:
    assert not rows and not Path('rows.bin').exists()
