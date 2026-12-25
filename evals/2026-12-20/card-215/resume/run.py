"""Run under a GPU lease from a Halocline checkout. Use a fresh destination."""
import argparse
import json
from pathlib import Path
import subprocess


def prompts():
    first, body, last = [line.split(',') for line in Path('data/bench/prefill.ids').read_text().splitlines()]
    prefix = first + ['1001', '2002', '3003', '4004'] + body * 2
    return prefix[:24577 - len(last)] + last, body[:4097 - len(last)] + last


def run(engine, model, kv, dest):
    dest.mkdir()
    prefix, suffix = prompts()
    cmd = [engine, '--serve', '--model', model, '--gpu', '0', '--max-context', '65536', '--kv-resident', '20480',
           '--prefill', '4096', '--expert-cache', '5500', '--resident-experts', '--expert-profile',
           'data/profiles/qwen4exp-48x512.prof', '--adapt-swaps', '0', '--spec', '0', '--kv', kv,
           '--prompt-cache', '1', '--prompt-cache-every', '0']
    (dest / 'command.json').write_text(json.dumps(cmd) + '\n')
    info = {}
    replies = []
    with (dest / 'stderr').open('x') as err, (dest / 'stdout').open('x') as out:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True) as engine_proc:
            def receive():
                for line in engine_proc.stdout:
                    out.write(line)
                    fields = line.split()
                    if not fields:
                        continue
                    if fields[0] == 'ERR':
                        raise RuntimeError(line)
                    yield fields
                raise RuntimeError('Engine stopped before the reply')

            for fields in receive():
                if fields[0] == 'INFO':
                    info.update(word.split('=', 1) for word in fields[1:] if '=' in word)
                if fields[0] == 'READY':
                    break
            for cap in (1, 32):
                ids = prefix if not replies else prefix + replies[0]['tokens'] + suffix
                engine_proc.stdin.write(f'GEN {cap} temperature=0 ' + ','.join(ids) + '\n')
                engine_proc.stdin.flush()
                tokens = []
                for fields in receive():
                    if fields[0] == 'T':
                        tokens.append(fields[1])
                    if fields[0] == 'DONE':
                        assert len(fields) == 16 and int(fields[2]) == len(ids)
                        assert 0 < len(tokens) == int(fields[1]) <= cap
                        assert fields[5] == 'stop' or (fields[5] == 'length' and len(tokens) == cap)
                        replies.append(dict(tokens=tokens, finish=fields[5], reused=int(fields[8])))
                        break
            engine_proc.stdin.write('QUIT\n')
            engine_proc.stdin.flush()
            assert engine_proc.wait(timeout=20) == 0
    assert replies[0]['reused'] == 0 and replies[1]['reused'] >= len(prefix)
    assert info['kv'] == kv and info['kv_resident'] == '20480' and info['spill_experts'] == '0'
    assert 'KV streaming: 20480 of 65536' in (dest / 'stderr').read_text()
    return dict(replies=replies, slots=info['expert_slots'], cache=info['expert_cache_mib'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('model')
    parser.add_argument('kv', choices=['int8', 'fp16', 'q4_0'])
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.engine, args.model, args.kv, args.dest)))
