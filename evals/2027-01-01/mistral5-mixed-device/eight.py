"""Replay the eight-slot workload using the PR tokenizer and a fixed, isolated expert profile."""
import json
from pathlib import Path
import runpy
import subprocess
import sys


def command(source, engine, pack, profile, trace, adaptive):
    base = Path(source) / 'evals/2027-01-01/mistral5-mixed-gguf'
    args = runpy.run_path(str(base / 'batch.py'))['command'](engine, pack, profile)
    if adaptive:
        args[args.index('--adapt-swaps') + 1] = '16'
        if adaptive == 'learned':
            i = args.index('--expert-profile')
            args[i:i + 2] = ['--expert-profile-save', str(Path(trace).with_name('learned.prof'))]
    return args


def main(source, engine, pack, profile, trace, mode):
    base = Path(source) / 'evals'
    run = runpy.run_path(str(base / '2026-12-26/mistral5-eight/workload.py'))['run']
    check = runpy.run_path(str(base / '2027-01-01/mistral5-mixed-gguf/batch.py'))['check']
    tok = runpy.run_path(str(base / '2026-12-29/nemochonk-review/answers.py'))['load_tokenizer'](pack)
    assert mode in ('fixed', 'explicit', 'learned')
    argv = command(source, engine, pack, profile, trace, '' if mode == 'fixed' else mode)
    if mode == 'learned':
        save = Path(argv[argv.index('--expert-profile-save') + 1])
        with save.open('xb') as f:
            f.write(Path(profile).read_bytes())
        assert save.read_bytes() == Path(profile).read_bytes()
    with Path(trace).open('xb') as log, subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            rows, ids = run(proc, log, 'adaptive')
            assert proc.wait(timeout=20) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    print(json.dumps(dict(rows=rows, ids=ids), sort_keys=True))
    check(tok, ids)
    if mode == 'learned':
        assert save.stat().st_size == Path(profile).stat().st_size
        assert save.read_bytes() != Path(profile).read_bytes()


if __name__ == '__main__':
    assert __debug__
    main(*sys.argv[1:])
