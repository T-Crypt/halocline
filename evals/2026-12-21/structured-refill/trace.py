"""Run one diagnostic engine from the repository root under an exclusive GPU lease."""
import subprocess
import sys
from pathlib import Path


def command(exe, pack, dest):
    return [exe, '--serve', '--model', pack, '--spec', '0', '--adapt-swaps', '0', '--expert-profile',
            'data/profiles/qwen4exp-48x512.prof', '--kv', 'int8', '--expert-cache', '5500', '--max-context',
            '32768', '--prefill', '4096', '--resident-experts', '--gpu', '0', '--draft-log', str(dest / 'draft.log')]


def run(exe, pack, dest):
    cmd = command(exe, pack, dest)
    print(cmd, flush=True)
    with (dest / 'engine.log').open('x') as err, (dest / 'stdout').open('x') as out:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True) as proc:
            def receive(tag):
                for line in proc.stdout:
                    out.write(line)
                    fields = line.split()
                    if not fields:
                        continue
                    if fields[0] == 'ERR':
                        raise RuntimeError(line)
                    if fields[0] == tag:
                        return fields
                raise RuntimeError('No ' + tag)

            receive('READY')
            for name, size, cap, temp in [('conv', 38, 1200, ' temperature=0.59999999999999998'), ('struct', 98, 1, '')]:
                ids = Path('data/bench', name + '.ids').read_text().strip()
                assert len(ids.split(',')) == size
                proc.stdin.write(f'GEN {cap}{temp} top_p=0.95 top_k=20 seed=7 {ids}\n')
                proc.stdin.flush()
                done = receive('DONE')
                print(name, done, flush=True)
                assert len(done) == 16 and int(done[2]) == size and done[8] == '0'
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            assert proc.wait(timeout=25) == 0
    traces = [l for l in (dest / 'engine.log').read_text().splitlines() if l.startswith('trace:')]
    print(*traces, sep='\n')
    assert any('restored=' in l for l in traces)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
