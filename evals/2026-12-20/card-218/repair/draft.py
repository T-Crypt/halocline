"""Exercise the batched A3B draft path through the native serving protocol."""
import hashlib
from pathlib import Path
import subprocess
import sys


def request(fixture):
    first, body, last = [line.split(',') for line in fixture.read_text().splitlines()]
    prefix = first + ['1001', '2002', '3003', '4004']
    prompt = ','.join(prefix + body[:4095 - len(prefix) - len(last)] + last)
    assert hashlib.sha256(prompt.encode()).hexdigest() == 'e49a76260317d19c19264b23532abf811295c207cacf705b658c414553b7de8c'
    return 'GEN 32 logprobs=5 temperature=0 ' + prompt + '\n'


def run(fixture, command):
    msg = request(fixture)
    script = Path(__file__).with_name('draft.gdb')
    assert hashlib.sha256(script.read_bytes()).hexdigest() == '7343e3517d7664bea25a53efb966b589d142ed345314d46db4065a768b0b593f'
    cmd = ['gdb', '-q', '-nx', '--batch', '--return-child-result', '-iex', 'set auto-load off',
           '-iex', 'set debuginfod enabled off', '-x', str(script), '--args', *command]
    ready = done = False
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            if line.startswith('READY '):
                assert not ready and line.strip() == 'READY 8192 stop'
                ready = True
                proc.stdin.write(msg)
                proc.stdin.flush()
            elif line.startswith('DONE '):
                assert ready and not done
                done = True
                proc.stdin.write('QUIT\n')
                proc.stdin.flush()
            elif line.startswith('ERR'):
                proc.stdin.close()
        assert proc.wait(timeout=15) == 0 and done


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:])
