"""Replay the reviewed groups with the active-stream case first and fixed draft costs in every arm."""
import json
from pathlib import Path
import runpy
import subprocess
import sys


PRIOR = Path(__file__).resolve().parents[2] / '2026-12-27/qwen-mixed/workload.py'
workload = runpy.run_path(str(PRIOR))


def arguments(model, pack, profile):
    return workload['arguments'](model, pack, profile) + ['--draft-costs', 'fixed']


def main():
    model, binary, pack, profile, folder = sys.argv[1:]
    fixtures = workload['fixtures'](pack)
    groups = {name: fixtures[name] for name in ('staggered', 'mixed', 'burst', 'solo')}
    out = Path(folder)
    out.mkdir()
    with (out / 'engine.log').open('x') as log, (out / 'trace').open('x') as trace:
        with subprocess.Popen([binary, *arguments(model, pack, profile)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log, text=True) as engine:
            try:
                rows = workload['run'](engine, groups, trace)
                if engine.wait(timeout=20):
                    raise RuntimeError('engine failed')
            finally:
                if engine.poll() is None:
                    engine.kill()
    (out / 'rows.json').write_text(json.dumps(rows) + '\n')
    for name, case in rows.items():
        for slot, task in zip(case['slots'], groups[name], strict=True):
            if slot['finish'] != 'stop' or slot['tokens'] != task['expected']:
                raise ValueError(f'{name}: answer or stop token differs')


if __name__ == '__main__':
    main()
