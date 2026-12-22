"""Run one cold greedy request per engine under an exclusive GPU lease."""
import argparse
import json
from pathlib import Path
import subprocess


def request(size):
    first, body, last = [row.split(',') for row in Path('data/bench/prefill.ids').read_text().splitlines()]
    ids = first + ['1001', '2002', '3003', '4004'] + body * 4 + last
    if len(ids) < size:
        raise ValueError('short fixture')
    return 'GEN 32 logprobs=5 temperature=0 ' + ','.join(ids[:size]) + '\n'


def run(engine, pack, size, dest):
    dest.mkdir()
    cmd = [engine, '--serve', '--model', pack, '--spec', '0', '--gpu', '0', '--adapt-swaps', '0',
           '--prompt-cache', '0', '--prompt-cache-every', '0', '--expert-profile', 'data/profiles/qwen4exp-48x512.prof',
           '--kv', 'int8', '--expert-cache', '5500', '--prefill', '4096', '--resident-experts', '--max-context', '32768']
    (dest / 'command.json').write_text(json.dumps(cmd) + '\n')
    tokens = []
    info = {}
    finish = None
    ready = False
    with (dest / 'engine.err').open('x') as err, (dest / 'engine.out').open('x') as out:
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc:
            for line in proc.stdout:
                out.write(line)
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == 'INFO':
                    info.update(item.split('=', 1) for item in fields[1:] if '=' in item)
                elif fields[0] == 'READY':
                    assert not ready
                    ready = True
                    proc.stdin.write(request(size))
                    proc.stdin.flush()
                elif fields[0] == 'T':
                    assert ready and finish is None and len(fields) == 2
                    tokens.append(int(fields[1]))
                elif fields[0] == 'DONE':
                    assert finish is None and len(fields) == 16
                    assert int(fields[1]) == len(tokens) and int(fields[2]) == size
                    finish = fields[5]
                    proc.stdin.write('QUIT\n')
                    proc.stdin.flush()
                elif fields[0] == 'ERR':
                    raise RuntimeError(line)
            assert proc.wait(timeout=15) == 0
    assert tokens and ((len(tokens) == 32 and finish == 'length') or (len(tokens) <= 32 and finish == 'stop'))
    log = (dest / 'engine.err').read_text()
    assert 'PLE on, table ' in log and 'error:' not in log and info['spill_experts'] == '0'
    return tokens, finish, {name: info[name] for name in ('expert_slots', 'expert_cache_mib', 'kv', 'spec', 'context')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('pack')
    parser.add_argument('size', type=int, choices=(4095, 4097, 4159))
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.engine, args.pack, args.size, args.dest)))
