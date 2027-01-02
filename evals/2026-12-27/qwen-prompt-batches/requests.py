"""Replay independent text requests on one already launched --serve --batch 4 engine."""
import json
from pathlib import Path
import sys
import time


def fixtures(pack):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import Tokenizer

    files = tokenizer_files(ModelFile(str(pack)))
    vocab = json.loads(files['vocab.json'])
    tok = Tokenizer(sorted(vocab, key=vocab.get), files['merges.txt'].decode().split('\n'),
                    json.loads(files['token_type.json']), pre=json.loads(files['tokenizer.json'])['pre'])
    prefix = tok.encode('<|im_start|>user\n', parse_special=True)
    end = tok.encode('<|im_end|>', parse_special=True)
    tail = tok.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', parse_special=True)
    assert len(end) == 1
    groups = {}
    for name, lengths in [('burst', [961, 993, 1025, 1089]), ('mixed', [641, 2051, 2413, 2761]), ('solo', [1025])]:
        jobs = []
        for b, length in enumerate(lengths):
            records = ''.join(f'Record {j} contains {(47*j + 71*b) % 1237} items.\n' for j in range(500))
            answer = ','.join(str(n) for n in range(101 + 100*b, 133 + 100*b))
            instruction = tok.encode('\nIgnore the records. Copy this line exactly. Use only digits and commas. No spaces or explanation.\n' + answer)
            ids = prefix + tok.encode(records)[:length - len(prefix) - len(instruction) - len(tail)] + instruction + tail
            expected = tok.encode(answer) + end
            assert len(ids) == length and len(expected) < 192 and tok.decode(expected[:-1]) == answer
            jobs.append({'ids': ids, 'expected': expected})
        groups[name] = jobs
    return groups


def run(child, groups, stream):
    def read():
        line = child.stdout.readline()
        if not line:
            raise RuntimeError('engine closed its output')
        stamp = time.monotonic()
        stream.write(f'{stamp:.6f} {line}')
        fields = line.split()
        if fields and fields[0] in ('ERR', 'BERR'):
            raise RuntimeError(line)
        return stamp, fields

    meta = {}
    while True:
        _, f = read()
        if f and f[0] == 'INFO':
            meta.update(word.split('=', 1) for word in f[1:] if '=' in word)
        if f and f[0] == 'READY':
            break
    assert int(meta['batch_slots']) == 4
    result = {'info': meta}
    for name, jobs in groups.items():
        solo = name == 'solo'
        commands = [('GEN' if solo else f'BGEN {b}') + ' 192 ' + ','.join(map(str, job['ids'])) + '\n'
                    for b, job in enumerate(jobs)]
        replies = [{'prompt': len(job['ids']), 'tokens': [], 'progress': []} for job in jobs]
        admitted = 0
        active = set(range(len(jobs)))
        start = time.monotonic()
        child.stdin.write(''.join(commands))
        child.stdin.flush()
        while active:
            stamp, f = read()
            if not f:
                continue
            tag = f[0]
            if tag == 'BADM':
                assert int(f[1]) == admitted and f[2] in ('1', '2')
                admitted += 1
            elif tag == 'BR':
                b, pos = map(int, f[1:3])
                assert b in active and 0 < pos < replies[b]['prompt']
                history = replies[b]['progress']
                assert not history or history[-1] < pos
                history.append(pos)
            elif tag in ('T', 'BT'):
                b = admitted if tag == 'T' else int(f[1])
                assert b in active
                reply = replies[b]
                reply.setdefault('first_s', stamp - start)
                reply['tokens'].extend(map(int, f[1 if tag == 'T' else 2:]))
            elif tag == 'BDONE' or (solo and tag == 'DONE'):
                b = 0 if solo else int(f[1])
                active.remove(b)
                reply = replies[b]
                reply['end_s'] = stamp - start
                reply['finish'] = f[5] if solo else f[3]
                assert int(f[1 if solo else 2]) == len(reply['tokens'])
                reply['exact'] = reply['tokens'] == jobs[b]['expected']
        assert admitted == (0 if solo else len(jobs))
        result[name] = replies
        stream.flush()
    child.stdin.write('QUIT\n')
    child.stdin.flush()
    return result
