"""Compare all CUDA objects that include a changed header, plus directly changed translation units."""
from pathlib import Path
import subprocess as sp
import sys

reference, candidate, dest = map(Path, sys.argv[1:])
sys.path.insert(0, str(candidate / 'tools/halocline'))
import sass_gate as gate

for repo in (reference, candidate):
    assert sp.check_output(['git', '-C', repo, 'rev-parse', '--show-toplevel'], text=True).strip() == str(repo)
base = sp.check_output(['git', '-C', reference, 'rev-parse', 'HEAD'], text=True).strip()
changed = set(sp.check_output(['git', '-C', candidate, 'diff', '--name-only', base, '--', 'src', 'include', 'tests'], text=True).splitlines())


def affected(repo):
    build = repo / 'build'
    objs = gate.cuda_objects(str(build))
    deps = sp.check_output(['ninja', '-C', build, '-t', 'deps', *objs], text=True)
    found, seen = set(), set()
    for line in deps.splitlines():
        if not line:
            continue
        if not line.startswith(' '):
            obj = line.split(':', 1)[0]
            assert '(VALID)' in line and obj in objs, line
            seen.add(obj)
        elif line.strip().removeprefix(str(repo) + '/') in changed:
            found.add(obj)
    assert sorted(seen) == objs and found
    return found


objects = sorted(affected(reference) | affected(candidate))
dest.mkdir()
for label, repo in [('old', reference), ('new', candidate)]:
    with (dest / f'sass-{label}.txt').open('x') as out, (dest / f'sass-{label}.funcs.txt').open('x') as funcs:
        for obj in objects:
            path = str(repo / 'build' / obj)
            print(gate.sass_hash(path), obj, file=out)
            rows = gate.func_hashes(path)
            text = sp.check_output(['cuobjdump', '-sass', path], text=True)
            names = [m[1] for line in text.splitlines() if (m := gate.FUNC.match(line))]
            assert len(rows) == len(names) and set(rows) == {gate.ANON_FULL.sub('_ANON_', s) for s in names}
            for key, value in sorted(rows.items()):
                print(value, obj, key, file=funcs)
for mode, suffix in [('compare', ''), ('compare-funcs', '.funcs')]:
    result = sp.run([sys.executable, gate.__file__, mode, dest / ('sass-old' + suffix + '.txt'), dest / ('sass-new' + suffix + '.txt')], capture_output=True, text=True)
    assert not result.stderr and result.returncode == int('DIFFERS:' in result.stdout)
    (dest / (mode + '.txt')).write_text(result.stdout)
    print(result.stdout, end='')
