"""Run from the PR root under an exclusive lease. Supply engine, pack, destination and mode."""
from pathlib import Path
import subprocess as sp
import sys

steps = 'branches/halo-mistral/evals/2026-12-19/history-active/steps.py'


def command(exe, model):
    return [exe, '--model', model, '--serve', '--max-context', '8192', '--expert-cache', '500',
            '--spec', '4', '--kv', 'bf16', '--gpu', '0']


def run(exe, model, dest, mode):
    assert mode in ('normal', 'diagnostic')
    gen = sp.check_output([sys.executable, '-B', steps, 'draft'], text=True).splitlines()
    assert len(gen) == 4 and gen[-1] == 'QUIT'
    cmd = command(exe, model)
    print(cmd, mode, flush=True)
    with (dest / 'stdout').open('x') as out, (dest / 'engine.log').open('x') as err:
        with sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, text=True) as proc:
            def receive(tag):
                for line in proc.stdout:
                    out.write(line)
                    if line.startswith('ERR'):
                        raise RuntimeError(line)
                    if line.startswith(tag + ' '):
                        print(line.strip(), flush=True)
                        return
                raise RuntimeError('missing ' + tag)

            receive('READY')
            for line in gen:
                proc.stdin.write(line + '\n')
                proc.stdin.flush()
                if mode == 'diagnostic':
                    out.write(proc.stdout.read())
                    break
                if line != 'QUIT':
                    receive('DONE')
            assert proc.wait(timeout=30) == 0
    log = (dest / 'engine.log').read_text()
    assert '124 slots per layer (3596 slots' in log
    if mode == 'diagnostic':
        assert log.count('history: complete') == 1
        print(*[s for s in log.splitlines() if s.startswith('history:')], sep='\n')
    else:
        result = sp.run([sys.executable, '-B', steps, 'draft', dest / 'stdout', dest / 'engine.log'])
        print('identity exit', result.returncode)
        sys.exit(result.returncode)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4])
