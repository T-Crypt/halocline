"""Print a request, check a fresh pair of streams or score the retained DONE rows."""

import hashlib
import math
from pathlib import Path
from statistics import mean
import sys


PROMPT = ('1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,159287,4087,36864,'
          '17996,1320,3309,1032,2270,12003,1046,11624,1263,8383,36842,1320,42182,12938,1046,4')
PREFIX = '63b8fec24a3b14f0da35f2e49391756cf1f80dd3ebed79267f7df7b395381d2a'


def rate(line, natural):
    row = line.split()
    if not (len(row) == 16 and row[0] == 'DONE' and row[2] == row[14] == '33' and row[8] == '0'
            and 0 < int(row[6]) <= int(row[7]) and math.isfinite(float(row[4])) and float(row[4]) > 0):
        raise ValueError(line)
    if (row[1], row[5]) != (('518', 'stop') if natural else ('160', 'length')):
        raise ValueError(line)
    return 1000 * int(row[1]) / float(row[4])


def check(out, err, natural):
    slots, = [s for s in Path(err).read_text().splitlines() if 'slots per layer' in s]
    if '124 slots per layer (3596 slots,' not in slots:
        raise ValueError(slots)
    lines = Path(out).read_text().splitlines(keepends=True)
    info = {p for s in lines if s.startswith('INFO ') for p in s.split()}
    if not {'spec=4', 'lookup=0', 'kv=bf16', 'drafter=mtp', 'context=8192'} <= info:
        raise ValueError('unexpected engine settings')
    if lines.count('READY 8192 stop\n') != 1 or any(s.startswith('ERR') for s in lines):
        raise ValueError('engine error or missing READY')
    done, = [s for s in lines if s.startswith('DONE ')]
    rate(done, natural)
    tokens = [s for s in lines if s.startswith('T ')]
    if len(tokens) != int(done.split()[1]) or ('T 2\n' in tokens) != natural:
        raise ValueError('unexpected reply length or stop token')
    if natural and (tokens[-1] != 'T 2\n' or tokens.count('T 2\n') != 1):
        raise ValueError('invalid natural stop')
    prefix = tokens[:160]
    if hashlib.sha256(''.join(prefix).encode()).hexdigest() != PREFIX:
        raise ValueError('token prefix differs')
    if len(set(prefix)) != 103 or len({tuple(prefix[i:i + 5]) for i in range(156)}) != 156:
        raise ValueError('unexpected diversity')
    print(done.strip())


def score():
    lines = Path(__file__).with_name('run-record.txt').read_text().splitlines()
    labels = [s.split()[1] for s in lines if s.startswith('run ')]
    if labels != ['natural', 'A0', 'B1', 'B2', 'A3']:
        raise ValueError(labels)
    rows = [s for s in lines if s.startswith('DONE ')]
    if len(rows) != len(labels):
        raise ValueError('incomplete record')
    rate(rows[0], True)
    rates = [rate(row, False) for row in rows[1:]]
    print('prompt ms', [float(row.split()[3]) for row in rows[1:]])
    print('decode tokens/s', rates)
    print(f'control spread {100 * abs(rates[0] - rates[-1]) / mean(rates[::3]):.2f}%')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        score()
    elif sys.argv[1] in ('natural', 'timed') and len(sys.argv) in (2, 4):
        natural = sys.argv[1] == 'natural'
        if len(sys.argv) == 2:
            print(f'GEN {768 if natural else 160} temperature=0 seed=43 {PROMPT}')
        else:
            check(sys.argv[2], sys.argv[3], natural)
    else:
        sys.exit('usage: steps.py [natural|timed [OUT ERR]]')
