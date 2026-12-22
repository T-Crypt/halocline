"""Compare the same layout test built against the two production trees."""
import hashlib
import itertools
from pathlib import Path
import subprocess
import sys


def check(binary, base):
    print('base' if base else 'candidate', hashlib.sha256(binary.read_bytes()).hexdigest())
    chunks = (1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 6145, 8192, 16383, 16384, 16385, 32768)
    for mode in ('nvfp4', 'mixed', 'kquant', 'q2', 'fused_iq'):
        sources = (1,) if mode == 'fused_iq' else (1, 0)
        keys = list(itertools.product((0, 1), (1024, 6144), (9, 40, 256, 384), chunks, sources))
        run = subprocess.run([str(binary), mode], capture_output=True, text=True, timeout=30)
        lines = run.stdout.splitlines()
        errors = len(keys) if base else 0
        if run.returncode != int(base) or run.stderr or len(lines) != errors + 1:
            raise ValueError((mode, run.returncode, run.stderr, lines[-3:]))
        if base:
            for key, line in zip(keys, lines[:-1], strict=True):
                kv, minimum, depth, chunk, src = key
                prefix = (f'  FAIL layout={mode} kv_mode={kv} stream_min={minimum} '
                          f'ring={depth} T={chunk} src={src}: used ')
                if not line.startswith(prefix):
                    raise ValueError(line)
                sizes, planned = line[len(prefix):].split(', planned ')
                used, capacity = map(int, sizes.split(' of '))
                if not 0 < used <= capacity or (src and used != capacity) or int(planned) - capacity != 8 << 20:
                    raise ValueError(line)
                if key == (1, 6144, 384, 16384, 1):
                    print(line)
        if lines[-1] != f'layout {mode}: {len(keys)} cases, {errors} failed, least headroom 0 B':
            raise ValueError(lines[-1])
        print(lines[-1])


if __name__ == '__main__':
    old, new = map(Path, sys.argv[1:])
    check(old.resolve(strict=True), True)
    check(new.resolve(strict=True), False)
