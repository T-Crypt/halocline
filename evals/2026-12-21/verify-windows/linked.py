"""Compare native build inputs and the executable sections of every embedded sm_89 image."""
from hashlib import sha256
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile


def digest(data):
    return sha256(data).hexdigest()


def command(*args, cwd=None):
    return subprocess.check_output(args, text=True, cwd=cwd).splitlines()


def inputs(root):
    assert command('git', '-C', root, 'rev-parse', '--show-toplevel') == [str(root)]
    b = root / 'build'
    assert f'CMAKE_HOME_DIRECTORY:INTERNAL={root}\n' in (b / 'CMakeCache.txt').read_text()
    assert command('ninja', '-C', b, '-n', 'halocline')[-1] == 'ninja: no work to do.'
    lines = [shlex.split(c) for c in command('ninja', '-C', b, '-t', 'commands', 'halocline')]
    link = lines[-1]
    target = link[link.index('-o') + 1]
    assert target == 'bin/halocline'
    binary = (b / target).resolve()
    print('link -o', target, binary, digest(binary.read_bytes()))
    objects = set(v for v in link if v.endswith('.o'))
    libs = {}
    for cmd in lines:
        if 'qc' not in cmd:
            continue
        i = cmd.index('qc') + 1
        name = cmd[i]
        members = cmd[i+1:cmd.index('&&', i)]
        assert name in link and name not in libs and members
        assert command('ar', 't', b / name) == [Path(m).name for m in members]
        objects.update(members)
        libs[name] = digest((b / name).read_bytes())
    assert set(libs) == {v for v in link if not v.startswith('/') and v.endswith('.a')}
    host = {f: digest((b / f).read_bytes()) for f in sorted(objects) if not f.endswith('.cu.o')}
    return binary, libs, host


def code(cubin):
    header = struct.unpack_from('<16sHHIQQQIHHHHHH', cubin)
    assert header[0][:6] == b'\x7fELF\x02\x01' and header[2] == 190 and header[-3] == 64
    sections = [struct.unpack_from('<IIQQQQIIQQ', cubin, header[6] + i * 64) for i in range(header[-2])]
    start, size = sections[header[-1]][4:6]
    names = cubin[start:start + size]
    functions = {}
    for off, kind, flags, _, start, size, *_ in sections:
        if not flags & 4:
            continue
        name = names[off:names.index(0, off)].decode()
        assert kind == 1 and name.startswith('.text.') and size > 0 and start + size <= len(cubin)
        assert name not in functions
        functions[name] = cubin[start:start + size]
    return functions


def images(binary, dest):
    dest.mkdir()
    lines = command('cuobjdump', '-xelf', 'all', binary, cwd=dest)
    names = [f'halocline.{i}.sm_89.cubin' for i in range(1, len(lines) + 1)]
    assert names and {f.name for f in dest.iterdir()} == set(names)
    for i, (line, name) in enumerate(zip(lines, names), 1):
        assert line.split() == ['Extracting', 'ELF', 'file', f'{i}:', name]
    return names


def compare(a, b):
    tag = re.compile(r'_GLOBAL__N__([0-9a-f]{8})_(\d+_\w+?_cu_[0-9a-f]{8})')
    with tempfile.TemporaryDirectory() as tmp:
        left, right = Path(tmp, 'A'), Path(tmp, 'B')
        names = images(a, left)
        assert images(b, right) == names
        count = total = empty = renamed = 0
        for name in names:
            x, y = [code((d / name).read_bytes()) for d in (left, right)]
            empty += not x
            mapping = {}
            if x.keys() != y.keys():
                old, new = [{m.groups() for s in arm for m in tag.finditer(s)} for arm in (x, y)]
                (src, unit), = old
                (dst, other), = new
                assert src != dst and unit == other
                mapping = {s: tag.sub(lambda m: m[0].replace(src, dst, 1), s) for s in x}
                assert len(set(mapping.values())) == len(x) and set(mapping.values()) == y.keys()
            for original, data in x.items():
                mapped = mapping.get(original, original)
                assert data == y[mapped], (name, original, mapped)
                print('text', name, original, mapped, len(data), digest(data))
                count += 1
                renamed += original != mapped
                total += len(data)
        print('images, empty, executable sections, renamed, identical bytes:', len(names), empty, count, renamed, total)


if __name__ == '__main__':
    control, candidate = map(lambda p: Path(p).resolve(), sys.argv[1:])
    a, la, ha = inputs(control)
    b, lb, hb = inputs(candidate)
    assert la.keys() == lb.keys() and ha.keys() == hb.keys()
    for label, x, y in [('archive', la, lb), ('host', ha, hb)]:
        for key in x:
            print(label, key, x[key], y[key])
        print(label, 'different', sum(x[k] != y[k] for k in x), 'of', len(x))
    compare(a, b)
