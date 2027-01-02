#!/usr/bin/env python3
"""Check simultaneous Flash-Next reads and late arrivals during decode on a GPU.

Set HALO_QWEN4EXP_PACK or pass --model. The test exits 77 without a pack.
"""
import argparse
import os
from pathlib import Path
import subprocess


def request(slot, rows):
    ids = ','.join(str(1000 + (i * 37) % 20000) for i in range(rows + 1))
    return f'BGEN {slot} 1 temperature=0 {ids}\n'


def copy_request():
    # Arbitrary input IDs can reach EOS before the late prompt's second read.
    numbers = ','.join(map(str, range(501, 569)))
    text = ('<|im_start|>user\nPlease copy this line exactly. Use only digits and commas. No spaces or explanation.\n'
            + numbers + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    return f'BGENT 0 384 temperature=0 {len(text.encode())}\n{text}'


def check(child, mixed):
    rows = [300, 3072] if mixed else [1500, 1500]
    first = copy_request() if mixed else request(0, rows[0])
    second = request(1, rows[1])
    reached, produced = [0, 0], [0, 0]
    admitted, done = set(), set()
    between, windows = 0, 0
    for line in child.stdout:
        f = line.split()
        if not f:
            continue
        tag = f[0]
        if tag in ('ERR', 'BERR'):
            raise RuntimeError(line)
        if tag == 'READY':
            child.stdin.write(first if mixed else first + second)
            child.stdin.flush()
            continue
        if tag not in ('BADM', 'BR', 'BT', 'BDONE'):
            continue
        b = int(f[1])
        assert b in (0, 1) and b not in done, line
        if tag == 'BADM':
            assert b not in admitted and f[2:] == ['2', str(rows[b] + 1), '0'], line
            admitted.add(b)
            continue
        assert b in admitted, line
        if tag == 'BR':
            pos = int(f[2])
            assert reached[b] < pos <= rows[b] and not produced[b], line
            if mixed and b == 1:
                assert produced[0] and 0 not in done, 'late prompt did not overlap the first stream'
                between += pos - reached[b]
                assert between <= 1024, f'{between} prompt rows between decode windows'
            reached[b] = pos
        elif tag == 'BT':
            assert reached[b] == rows[b] and len(f) > 2, line
            if not mixed:
                assert reached == rows, f'decode before equal reads completed: {reached}'
            elif b == 0:
                if not produced[0]:
                    child.stdin.write(second)
                    child.stdin.flush()
                if between and reached[1] < rows[1]:
                    windows += 1
                between = 0
            produced[b] += len(f) - 2
        else:
            assert produced[b] == int(f[2]) > 0 and f[3] in ('stop', 'length'), line
            if mixed and b == 0:
                assert f[3] == 'stop', 'copy did not stop naturally'
                assert reached[1] == rows[1], 'copy ended before the late prompt finished reading'
            done.add(b)
            if len(done) == 2:
                break
    assert done == {0, 1} and reached == rows, (done, reached)
    if mixed:
        assert windows >= 2, 'the original decoder did not advance between reads'
    print(f'mixed={mixed} rows={reached} tokens={produced} intervening_windows={windows}')
    child.stdin.write('QUIT\n')
    child.stdin.flush()
    assert child.wait(timeout=30) == 0


def command(engine, model, mixed):
    return [engine, '--serve', '--model', model, '--gpu', '0', '--batch', '2', '--max-context', '16384',
            '--kv', 'int8', '--prefill', '4096' if mixed else '1024', '--short-read', '0', '--spec', '0']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', default=os.environ.get('HALO_QWEN4EXP_PACK', ''))
    args = parser.parse_args()
    if not args.model or not Path(args.model).is_file():
        print('skip: no Flash-Next pack in HALO_QWEN4EXP_PACK or --model')
        return 77
    for mixed in (False, True):
        with subprocess.Popen(command(args.engine, args.model, mixed), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            try:
                check(child, mixed)
            finally:
                if child.poll() is None:
                    child.kill()
    print('PASS: Flash-Next burst and bounded mixed reads')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
