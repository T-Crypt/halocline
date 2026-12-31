"""Run one cold arm from the repository root under an exclusive GPU lease."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time


def prompt():
    fixtures = Path('data/bench')
    first, body, last = [s.split(',') for s in (fixtures / 'prefill.ids').read_text().splitlines()]
    conv = (fixtures / 'conv.ids').read_text().strip().split(',')
    assert first[:3] == conv[:3] and last[-9:] == conv[-9:]
    ids = first + ['1001', '2002', '3003', '4004'] + body * 4 + ['271'] + conv[3:]
    assert len(ids) == 66634 and ids.count('248045') == 2
    return ids


def command(engine, model, dest):
    return [engine, '--serve', '--model', model, '--gpu', '0', '--spec', '0', '--adapt-swaps', '0',
            '--expert-profile', 'data/profiles/qwen4exp-48x512.prof', '--kv', 'int8', '--expert-cache', '5500',
            '--prefill', '4096', '--resident-experts', '--resident-budget-gib', '35', '--max-context', '262144', '--kv-resident', '20480',
            '--draft-log', str(dest / 'draft.log')]


def run(engine, model, dest):
    ids = prompt()
    cmd = command(engine, model, dest)
    dest.mkdir(exist_ok=True)
    (dest / 'command.json').write_text(json.dumps(cmd) + '\n')
    (dest / 'load').write_text(f'{time.time()} {os.getloadavg()}\n')
    with (dest / 'engine.log').open('x') as err, (dest / 'engine.stdout').open('x') as out:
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
                        return
                raise RuntimeError('No ' + tag)

            receive('READY')
            proc.stdin.write('GEN 1536 temperature=0.6 top_p=0.95 top_k=20 seed=7 ' + ','.join(ids) + '\n')
            proc.stdin.flush()
            receive('DONE')
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            assert proc.wait(timeout=25) == 0


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
