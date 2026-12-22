"""Run the history fixture on the archived conv.ids. Use only under exclusive GPU admission."""
from pathlib import Path
import hashlib
import os
import subprocess as sp
import sys

exe, model, fixture, dest = map(Path, sys.argv[1:])
assert hashlib.sha256(fixture.read_bytes()).hexdigest() == 'b7895c26c6893ffeba69a48a840a2ad703f66c5a1f4c600bf834c0b32ad4df39'
ids = fixture.read_text().strip()
assert len(ids.split(',')) == 33
cmd = [str(exe), '--serve', '--model', str(model), '--max-context', '8192', '--expert-cache', '500',
       '--spec', '4', '--draft-window', '4', '--kv', 'bf16', '--gpu', '0']
gpu = sp.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks_event_reasons.active',
                        '--format=csv,noheader,nounits'], text=True).strip().split(', ')
assert float(gpu[0]) == 450 and not int(gpu[1], 16) & 0xcc
assert int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))) >= 52 * 1048576
print(cmd, os.getloadavg(), gpu, flush=True)
with (dest / 'engine.log').open('x') as err:
    p = sp.run(cmd, input='GEN 1 ' + ids + '\n', stdout=sp.PIPE, stderr=err, text=True, timeout=115)
print(p.stdout)
p.check_returncode()
lines = (dest / 'engine.log').read_text().splitlines()
assert sum('124 slots per layer (3596 slots' in s for s in lines) == 1
assert lines.count('history complete') == 1 and not any(s.startswith('ERR') for s in p.stdout.splitlines())
