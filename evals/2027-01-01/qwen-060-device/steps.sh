#!/usr/bin/env bash
# Use a free GPU. This script neither stops nor restarts services.
set -euo pipefail
export HERE=$(cd "$(dirname "$0")" && pwd)
cd "${PR:?}"
mkdir "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1
export IDS="$OUT/ids"
"$PYTHON" -B "$HERE/qfixture.py" "$DENSE" "$SPARSE" "$IDS"
exec taskset -c 2-7,10-15 "$PYTHON" -B - <<'PY'
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess

here = Path(os.environ['HERE'])
out = Path(os.environ['OUT'])
assert __debug__ and out.is_absolute()


def expand(value):
    name, _, tail = value.partition('/')
    if not (name.isidentifier() and name.isupper()):
        return value
    path = Path(os.environ[name])
    assert path.is_absolute(), name
    return str(path / tail)


with (here / 'gpu.csv').open() as file:
    cases = list(csv.DictReader(file))
with (here / 'starts.jsonl').open() as file:
    launches = [json.loads(line) for line in file]
for row in sorted(launches, key=lambda r: r['start']):
    folder = out / row['id']
    folder.mkdir(parents=True)
    cmd = [expand(value) for value in row['argv']]
    env = {k: expand(v) for k, v in row['env'].items()}
    if '--tests-from-file' in cmd:
        names = [r['case'] for r in cases if r['group'] == folder.parent.name]
        assert names
        (folder.parent / 'names').write_text(''.join(n + '\n' for n in names))
    print(row['id'], env, shlex.join(cmd), flush=True)
    with (folder / 'stdout').open('xb') as stdout, (folder / 'stderr').open('xb') as stderr:
        subprocess.run(cmd, check=True, stdout=stdout, stderr=stderr,
                       env=dict(os.environ, HOME=str(folder), TMPDIR=str(folder), **env))
PY
