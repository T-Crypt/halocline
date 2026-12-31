"""Rebuild one C++ member of a Release Ninja engine without changing the original build."""
import hashlib
from pathlib import Path
import shlex
import subprocess as sp
import sys


def build(root, out, name, source, code=None, extra=()):
    root, out = Path(root).resolve(), Path(out).resolve()
    assert Path(name).name == name
    base = root / 'build'
    cache = (base / 'CMakeCache.txt').read_text().splitlines()
    assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache and 'CMAKE_BUILD_TYPE:STRING=Release' in cache
    src = root / source
    lines = sp.check_output(['ninja', '-t', 'commands', 'bin/halocline'], cwd=base, text=True).splitlines()
    cc, = [shlex.split(x) for x in lines if x.endswith(str(src))]
    member = cc[cc.index('-o') + 1]
    ar, = [shlex.split(x.split(' && ')[2]) for x in lines if 'ar qc ' in x and member in x]
    ld = shlex.split(lines[-1])
    assert ld[:2] == [':', '&&'] and ld[-2:] == ['&&', ':'] and ar[1] == 'qc'
    ld = [x for x in ld[2:-2] if not x.startswith('-Wl,--dependency-file=')]
    i = ld.index('-o') + 1
    print('link', base, ld[i], (base / ld[i]).resolve())
    assert ld[i] == 'bin/halocline' and (base / ld[i]).is_file()
    exe = out / name
    temp = out / (name + '.inputs')
    temp.mkdir(parents=True)
    obj = temp / Path(member).name
    lib = temp / ar[2]
    assert not exe.exists() and ar.count(member) == 1 and ld.count(ar[2]) == 1
    ld[i] = str(exe)
    ld[ld.index(ar[2])] = str(lib)
    for word in extra:
        if word.endswith('.o'):
            ld.insert(ld.index(str(lib)), word)
        else:
            ld.append(word)
    ar[2] = str(lib)
    ar[ar.index(member)] = str(obj)
    probe = src
    if code is not None:
        probe = temp / src.name
        probe.write_text(code)
    cc = cc[:cc.index('-MD')] + ['-Werror', '-I' + str(src.parent), '-c', str(probe), '-o', str(obj)]
    for cmd in [cc, ar, ['ranlib', str(lib)], ld]:
        print(shlex.join(cmd), flush=True)
        r = sp.run(cmd, cwd=base, capture_output=True, text=True)
        print(r.stdout, r.stderr)
        r.check_returncode()
        assert not r.stderr and 'warning' not in r.stdout.lower()
    for p in (base / lib.name, src, probe, obj, lib, exe):
        print(p, hashlib.sha256(p.read_bytes()).hexdigest())


def change(text, a, b):
    assert text.count(a) == 1 and b not in text, a
    return text.replace(a, b)
