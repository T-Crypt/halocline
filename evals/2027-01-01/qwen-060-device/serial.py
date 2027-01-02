"""Score a range of the Qwen baseline through native GEN, without sharing a previous prompt."""
from pathlib import Path
import runpy
import subprocess
import sys


packed = runpy.run_path('evals/2026-12-29/packed-review/packed.py')


def arguments(pack, base, output, sparse):
    args = packed['arguments'](pack, base, output, sparse)
    args[args.index('--prompt-cache') + 1] = '0'
    return args


def main(engine, model, pack, base, path, lo, hi):
    start, end = int(lo), int(hi)
    assert 0 <= start < end <= 100 and model in ('dense', 'sparse')
    n, v, count, offset, chunks = packed['ppl_gate'].read_base(base)
    assert (n, v, count, offset) == (512, 248320, 100, 256)
    folder = Path(path)
    folder.mkdir()
    output = folder / 'rows.tsv'
    args = arguments(pack, base, output, model == 'sparse')
    with (folder / 'engine.log').open('x') as log, (folder / 'protocol.txt').open('x') as raw:
        with subprocess.Popen([engine, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, text=True) as child:
            def read():
                for line in child.stdout:
                    raw.write(line)
                    f = line.split()
                    if f and f[0] in ('ERR', 'BERR'):
                        raise RuntimeError(line)
                    if f and f[0] in ('READY', 'T', 'DONE'):
                        return f
                raise EOFError('engine stopped')
            try:
                assert read() == ['READY', '4096', 'stop']
                for k in range(start, end):
                    ids = ','.join(map(str, chunks[k][:257]))
                    child.stdin.write(f'GEN 255 ppl={k} ppl_t=3 {ids}\n')
                    child.stdin.flush()
                    out = []
                    while (f := read())[0] == 'T':
                        out.extend(map(int, f[1:]))
                    assert f[0:3] == ['DONE', '255', '257'] and f[5] == 'length', f
                    assert f[8] == '0' and f[12] == '0' and f[14] == '257', f
                    assert out == list(chunks[k][257:])
                    raw.flush()
                child.stdin.write('QUIT\n')
                child.stdin.flush()
                assert child.wait(timeout=20) == 0
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
    packed['validate'](output, chunks, start, end)
    print(model, start, end, 'serial', (end - start) * 255, 'scored rows')


if __name__ == '__main__':
    assert __debug__
    main(*sys.argv[1:])
