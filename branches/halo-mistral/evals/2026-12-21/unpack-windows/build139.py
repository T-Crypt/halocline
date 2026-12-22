from pathlib import Path
import gzip
import hashlib
import shlex
import subprocess as sp
import sys
import time

base, pr, out = map(Path, sys.argv[1:])
assert all(p.is_absolute() for p in (base, pr, out))
here = Path(__file__).resolve().parent
sys.path.insert(0, str(pr / 'tools/halocline'))
import sass_gate


def pin(path):
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


def build(root, target, source, dest, flags):
    b = root / 'build'
    cache = (b / 'CMakeCache.txt').read_text().splitlines()
    assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache and 'CMAKE_BUILD_TYPE:STRING=Release' in cache
    cmds = sp.check_output(['ninja', '-t', 'commands', target], text=True, cwd=b).splitlines()
    link = shlex.split(cmds[-1])
    assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
    link = [s for s in link[2:-2] if not s.startswith('-Wl,--dependency-file=')]
    idx = link.index('-o')
    old = link[idx - 1]
    print('link', b, link[idx + 1])
    assert (b / link[idx + 1]).resolve() == b / target
    cc, = [shlex.split(line) for line in cmds[:-1] if '-o ' + old in line]
    cc = cc[:cc.index('-MD')]
    obj = out / (dest + '.o')
    link[idx - 1], link[idx + 1] = str(obj), str(out / dest)
    assert not obj.exists() and not (out / dest).exists()
    if source.suffix == '.cu':
        assert '--generate-code=arch=compute_89,code=[sm_89]' in cc
        cc[2:2] = flags
        cc += ['-Werror=cross-execution-space-call,reorder,deprecated-declarations', '-Xcompiler=-Werror']
    else:
        assert 'libmodel_mistral5.a' in link
        for member in ('mxfp4.cu.o', 'mxfp4_group.cu.o'):
            path = b / 'CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels' / member
            assert sp.check_output(['ar', 'p', b / 'libmodel_mistral5.a', member]) == path.read_bytes()
            pin(path)
        cc += ['-Werror']
    pin(source)
    for cmd in (cc + ['-c', str(source), '-o', str(obj)], link):
        print(shlex.join(cmd), flush=True)
        start = time.monotonic()
        sp.run(cmd, cwd=b, check=True)
        print('seconds', round(time.monotonic() - start, 3))
    pin(out / dest)
    return obj


def sass(obj):
    pin(obj)
    funcs = sass_gate.func_hashes(obj)
    dump = sp.check_output(['cuobjdump', '-sass', obj], text=True)
    names = [m[1] for line in dump.splitlines() if (m := sass_gate.FUNC.match(line))]
    assert names and len(names) == len(funcs)
    print('object', sass_gate.sass_hash(obj))
    for name in names:
        print('function', funcs[sass_gate.ANON_FULL.sub('_ANON_', name)], name)
    return funcs


out.mkdir()
header = Path('halo/kernels/narrow_bf16.cuh')
text = (pr / 'include' / header).read_text()
old = 'lo = __uint_as_float(p << 16);'
new = 'lo = c == 0x08u ? 0.0f : __uint_as_float(p << 16);'
assert text.count(old) == 1 and new not in text
(out / header).parent.mkdir(parents=True)
(out / header).write_text(text.replace(old, new))
test = 'narrow_bf16_parity'
source = pr / 'tests/kernels/narrow_bf16_parity.cu'
original = pr / 'build/CMakeFiles/narrow_bf16_parity.dir/tests/kernels/narrow_bf16_parity.cu.o'
before = sass(original)
negative = build(pr, test, source, 'negative', ['-I' + str(out)])
sass(negative)
clean = build(pr, test, source, 'pairs', [])
after = sass(clean)
assert len(before) == 2 and before.items() <= after.items() and len(after) == 3
added, = after.keys() - before.keys()
assert 'unscaled_pairs' in added
for root, arm in ((base, 'parent'), (pr, 'candidate')):
    build(root, 'mistral5_prefill_parity_test', here / 'windows.cpp', arm, [])
archive = pr / 'branches/halo-mistral/evals/2026-12-21/unpack-standalone/burst/control0.bin.gz'
(out / 'frozen').write_bytes(gzip.decompress(archive.read_bytes()))
pin(out / 'frozen')
