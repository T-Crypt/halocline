"""Keep stdin open through each reply. EOF cancels an active request."""
from pathlib import Path
import os
import signal
import subprocess as sp
import sys

out = Path(sys.argv[1])
mode, test, count = sys.argv[2:5]
assert mode in ('0', '1') and test in ('greedy', 'draft')
inputs = [Path(p).read_text().strip() for p in sys.argv[5:5+int(count)]]
cmd = sys.argv[5+len(inputs):]
assert cmd[1] == '--serve' and cmd[cmd.index('--spec')+1] == '4'
assert [len(s.split(',')) for s in inputs] == ([38, 98, 19] if test == 'greedy' else [33])
assert all(all(x.isdigit() for x in s.split(',')) for s in inputs)
prefix = 'GEN 300 temperature=0 ' if test == 'greedy' else 'GEN 1200 temperature=0.6 top_p=0.95 top_k=20 seed=43 '


def receive(tag):
    for line in engine.stdout:
        reply.write(line)
        assert not line.startswith('ERR'), line
        if line.startswith(tag + ' '):
            return line.split()
    raise EOFError(tag)


def expired(*_):
    raise TimeoutError(test)


gpu = sp.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks_event_reasons.active',
                       '--format=csv,noheader,nounits'], text=True).strip().split(', ')
assert float(gpu[0]) == 450 and not int(gpu[1], 16) & 0xcc
assert int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))) >= 52 * 1048576
print('HALO_MISTRAL_TC', mode, cmd, os.getloadavg(), gpu, flush=True)
signal.signal(signal.SIGALRM, expired)
with (out/'engine.log').open('x') as err, (out/'stdout').open('x') as reply:
    engine = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, text=True, bufsize=1,
                      env=dict(os.environ, HALO_MISTRAL_TC=mode))
    try:
        signal.alarm(140)
        assert receive('READY')[1] == '8192'
        for ids in inputs:
            print(prefix + ids, file=engine.stdin, flush=True)
            result = receive('DONE')
            print(result, flush=True)
            assert len(result) == 16 and result[5] in ('length', 'stop') and int(result[7]) > 0
        print('QUIT', file=engine.stdin, flush=True)
        engine.wait(timeout=15)
        print('native exit', engine.returncode)
        assert engine.returncode == 0 and not engine.stdout.read()
    finally:
        signal.alarm(0)
        if engine.poll() is None:
            engine.kill()
            engine.wait()
log = (out/'engine.log').read_text().splitlines()
assert sum('HALO_MISTRAL_TC=1:' in l for l in log) == int(mode)
assert sum('slots per layer (' in l for l in log) == 1
