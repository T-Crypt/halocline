"""From the extracted archive: python3 check189.py CHECKOUT BF16_REFERENCE FRESH_OUTPUT."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

root, base, out = map(Path, sys.argv[1:])
first = root / 'evals/2026-12-20/verifier-staging'
with base.open('rb') as f:
    ref = hashlib.file_digest(f, 'sha256').hexdigest()
assert ref == 'c4e0221632607324d314556b8813d772867c300454ecdea37f1bf9d5555cf1a9'
with base.open('rb') as f:
    assert struct.unpack('<8sIii', f.read(20)) == (b'_logits_', 512, 248320, 100)
    ids = list(struct.iter_unpack('<512i', f.read(512 * 4 * 100)))
assert len(ids) == 100
out.mkdir()
records = []
for letter, arm in zip('AB', ('REF', 'NEW')):
    prior = json.loads((first / (arm + '-checked.json')).read_text())
    records.append(prior)
    assembled = out / (letter + '.tsv')
    with assembled.open('xb') as stream:
        for start, end in ((0, 20), (20, 47), (47, 74), (74, 100)):
            if start == 0:
                check = prior
                data = gzip.open(first / (arm + '-rows.tsv.gz'), 'rb').read()
                native = gzip.open(first / (arm + '-native.out.gz'), 'rt').read()
            else:
                part = Path(letter + str(start))
                assert (part / 'exit').read_text() == '0\n'
                check = json.loads((part / 'checked.json').read_text())
                data = (part / 'rows.tsv').read_bytes()
                native = (part / 'native.out').read_text()
            assert check['reference'] == ref and check['arm'] == arm and check['exit'] == 0
            assert check['placement'] == records[0]['placement'] and check['engine'] == prior['engine']
            assert check['argv'][:-1] == prior['argv'][:-1]
            assert hashlib.sha256(data).hexdigest() == check['rows']
            lines = data.decode().splitlines()
            assert len(lines) == (end - start) * 255 and data.endswith(b'\n')
            emitted = []
            chunk = start
            for line in native.splitlines():
                fields = line.split()
                if not fields:
                    continue
                assert fields[0] != 'ERR'
                if fields[0] == 'T':
                    assert len(fields) == 2
                    emitted.append(int(fields[1]))
                if fields[0] == 'DONE':
                    assert fields[1:3] == ['255', '257'] and fields[5] == 'length' and fields[8] == '0'
                    assert fields[14] == '257' and emitted == list(ids[chunk][257:])
                    chunk += 1
                    emitted.clear()
            assert chunk == end and not emitted
            for i, line in enumerate(lines):
                k, p = start + i // 255, 256 + i % 255
                row = line.split('\t')
                assert len(row) == 10 and row[:3] == [str(k), str(p), str(ids[k][p + 1])]
                assert all(math.isfinite(float(row[j])) for j in (3, 4, 5, 9))
                top, target = map(int, row[7:9])
                assert 0 <= top < 248320 and 0 <= target < 248320 and row[6] == str(int(top == target))
            stream.write(data)
    print(arm, prior['engine'], 'rows', hashlib.sha256(assembled.read_bytes()).hexdigest(), flush=True)
assert records[0]['argv'][1:-1] == records[1]['argv'][1:-1]
print(records[0]['placement'], flush=True)
for label in 'AB':
    print(label, flush=True)
    subprocess.run([sys.executable, '-B', root / 'tools/ppl_gate.py', '--report', out / (label + '.tsv')], check=True)
subprocess.run([sys.executable, '-B', root / 'tools/ppl_gate.py', '--diff', out / 'A.tsv', out / 'B.tsv'], check=True)
