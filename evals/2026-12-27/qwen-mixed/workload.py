"""Four-slot native Qwen reads. Use one fresh process per arm."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time


def fixtures(pack):
    source = Path(__file__).resolve().parent.parent / 'qwen-prompt-batches' / 'requests.py'
    groups = runpy.run_path(str(source))['fixtures'](pack)
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import Tokenizer

    files = tokenizer_files(ModelFile(str(pack)))
    vocab = json.loads(files['vocab.json'])
    tok = Tokenizer(sorted(vocab, key=vocab.get), files['merges.txt'].decode().split('\n'),
                    json.loads(files['token_type.json']), pre=json.loads(files['tokenizer.json'])['pre'])
    answer = ','.join(map(str, range(501, 629)))
    ids = tok.encode('<|im_start|>user\n', parse_special=True)
    ids += tok.encode('Copy this line exactly. Use only digits and commas. No spaces or explanation.\n' + answer)
    ids += tok.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', parse_special=True)
    expected = tok.encode(answer) + tok.encode('<|im_end|>', parse_special=True)
    assert len(expected) == 512 and tok.decode(expected[:-1]) == answer
    groups['staggered'] = [{'ids': ids, 'expected': expected}, *groups['mixed'][1:]]
    return groups


def arguments(model, pack, profile):
    flags = ['--serve', '--model', str(pack), '--gpu', '0', '--kv', 'int8', '--max-context', '4096']
    if model == 'sparse':
        flags += ['--resident-experts', '--expert-cache', '6000', '--expert-profile', str(profile), '--adapt-swaps', '0',
                  '--prefill', '4096', '--suffix-draft', '0', '--pool-affinity', 'all', '--pool-workers', '12']
    else:
        assert model == 'dense'
    return flags + ['--prompt-cache', '0', '--batch', '4', '--spec', '4']


def run(child, groups, trace):
    def send(text):
        child.stdin.write(text)
        child.stdin.flush()

    def receive():
        while True:
            line = child.stdout.readline()
            now = time.monotonic_ns()
            if not line:
                raise EOFError('engine exited')
            trace.write(f'{now} {line}')
            fields = line.split()
            if fields and fields[0] in ('ERR', 'BERR'):
                raise RuntimeError(line)
            if fields and fields[0] in ('INFO', 'READY', 'BADM', 'BR', 'T', 'BT', 'DONE', 'BDONE'):
                return now, fields

    meta = {}
    while True:
        _, f = receive()
        if f[0] == 'INFO':
            meta.update(word.split('=', 1) for word in f[1:] if '=' in word)
        else:
            assert f == ['READY', '4096', 'stop']
            break
    assert meta['batch_slots'] == '4' and meta['slot_cache'] == '0'
    scheduled = meta.get('batch_prefill') == '1'
    result = {}
    for name, tasks in groups.items():
        solo = name == 'solo'
        late = name == 'staggered'
        cmds = [('GEN' if solo else f'BGEN {i}') + (' 640 ' if late and i == 0 else ' 192 ')
                + ','.join(map(str, task['ids'])) + '\n' for i, task in enumerate(tasks)]
        slots = [{'prompt': len(t['ids']), 'tokens': [], 'bursts': [], 'progress': []} for t in tasks]
        active = set(range(len(tasks)))
        admitted = 0
        origin = time.monotonic_ns()
        trace.write(f'{origin} START {name}\n')
        send(cmds[0] if late else ''.join(cmds))
        join = None
        while active:
            now, f = receive()
            ms = (now - origin) / 1e6
            tag = f[0]
            if tag == 'BADM':
                assert not solo and int(f[1]) == admitted and f[2] in ('1', '2')
                if scheduled:
                    assert f[2:] == ['2', str(slots[admitted]['prompt']), '0']
                admitted += 1
                continue
            if tag == 'DONE' and not solo:
                assert not scheduled and f[5] == 'length'
                continue
            i = admitted if tag in ('T', 'DONE') else int(f[1])
            assert i in active
            slot = slots[i]
            if tag == 'BR':
                pos = int(f[2])
                assert i < admitted and 0 < pos < slot['prompt'] and not slot['tokens']
                assert not slot['progress'] or pos > slot['progress'][-1][1]
                slot['progress'].append([ms, pos])
            elif tag in ('T', 'BT'):
                if scheduled and not solo:
                    assert i < admitted and slot['progress'][-1][1] == slot['prompt'] - 1
                ids = list(map(int, f[1 if tag == 'T' else 2:]))
                assert ids
                slot['tokens'].extend(ids)
                slot['bursts'].append([ms, len(ids)])
                if late and join is None and len(slot['tokens']) >= 96:
                    assert i == 0 and admitted == 1
                    stamp = time.monotonic_ns()
                    join = (stamp - origin) / 1e6
                    trace.write(f'{stamp} JOIN {name}\n')
                    send(''.join(cmds[1:]))
            else:
                assert tag == ('DONE' if solo else 'BDONE')
                assert int(f[1 if solo else 2]) == len(slot['tokens'])
                slot.update(end=ms, finish=f[5 if solo else 3])
                active.remove(i)
        assert admitted == (0 if solo else len(tasks)) and (join is not None) == late
        result[name] = {'slots': slots, 'join': join}
        trace.flush()
    send('QUIT\n')
    return result


if __name__ == '__main__':
    model, binary, pack, profile, folder = sys.argv[1:]
    jobs = fixtures(pack)
    out = Path(folder)
    out.mkdir()
    with (out / 'engine.log').open('w') as log, (out / 'trace').open('w') as trace:
        with subprocess.Popen([binary, *arguments(model, pack, profile)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log, text=True) as engine:
            try:
                rows = run(engine, jobs, trace)
                assert engine.wait(timeout=20) == 0
            finally:
                if engine.poll() is None:
                    engine.kill()
    (out / 'rows.json').write_text(json.dumps(rows))
    for name, case in rows.items():
        for slot, task in zip(case['slots'], jobs[name], strict=True):
            assert slot['finish'] == 'stop' and slot['tokens'] == task['expected']
