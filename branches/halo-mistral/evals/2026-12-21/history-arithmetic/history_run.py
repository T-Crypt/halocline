"""Run the selected engine on the same inputs with one explicit tensor-core setting under exclusive GPU admission."""
from pathlib import Path
import os
import subprocess as sp
import sys

out = Path(sys.argv[1])
mode, test, count = sys.argv[2:5]
assert mode in ('0','1') and test in ('before','probe','greedy','draft')
inputs = [Path(p).read_text().strip() for p in sys.argv[5:5+int(count)]]
cmd = sys.argv[5+len(inputs):]
assert cmd[1] == '--serve' and cmd[cmd.index('--spec')+1] == '4'
assert all(len(line.splitlines()) == 1 and all(x.isdigit() for x in line.split(',')) for line in inputs)
if test == 'greedy':
    assert len(inputs) == 3
    requests = ['GEN 300 temperature=0 ' + line for line in inputs]
else:
    assert len(inputs) == 1 and len(inputs[0].split(',')) == 33
    requests = [('GEN 1200 temperature=0.6 top_p=0.95 top_k=20 seed=43 ' if test == 'draft' else 'GEN 1 ') + inputs[0]]
gpu = sp.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks_event_reasons.active',
                       '--format=csv,noheader,nounits'], text=True).strip().split(', ')
assert float(gpu[0]) == 450 and not int(gpu[1], 16) & 0xcc
assert int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))) >= 52 * 1048576
print('HALO_MISTRAL_TC', mode, cmd, os.getloadavg(), gpu, flush=True)
with (out / 'engine.log').open('x') as err:
    p = sp.run(cmd, input='\n'.join(requests + ['QUIT', '']), stdout=sp.PIPE, stderr=err, text=True,
               env=dict(os.environ, HALO_MISTRAL_TC=mode), timeout=140)
(out/'stdout').write_text(p.stdout)
print('native exit',p.returncode,flush=True)
log = (out/'engine.log').read_text().splitlines()
print(log[-3:])
assert sum('HALO_MISTRAL_TC=1:' in l for l in log) == int(mode)
assert sum('slots per layer (' in l for l in log) == 1
assert not any(l.startswith('ERR') for l in p.stdout.splitlines())
if test == 'before':
    assert p.returncode == 3 and log[-1].startswith('history check failed at line ')
    row, = [s.split() for s in log if s.startswith('CHECK ')]
    assert row[1:4] == ['32','32','0'] and int(row[4]) > 0 and int(row[10]) > 0
    print('negative control: different FP32 projections and stored K/V')
else:
    p.check_returncode()
    if test == 'probe':
        assert log.count('history complete') == 1
    else:
        done = [l.split() for l in p.stdout.splitlines() if l.startswith('DONE ')]
        print(done)
        assert len(done) == len(requests) and all(int(x[7]) > 0 for x in done)
