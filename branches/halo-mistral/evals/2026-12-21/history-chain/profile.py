"""Build the selected fixture in a fresh directory. Supply root, output directory and executable name."""
import hashlib
from pathlib import Path
import shlex
import subprocess as sp
import sys

root = Path(sys.argv[1]).resolve()
folder, name = sys.argv[2:]
out = Path(folder).resolve()
here = Path(__file__).resolve().parent
assert Path(name).name == name
build = root / 'build'
assert (build / 'build.ninja').is_file()
cache = (build / 'CMakeCache.txt').read_text().splitlines()
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache and 'CMAKE_BUILD_TYPE:STRING=Release' in cache
target = 'bin/halocline'
src = root / 'src/models/mistral5/model.cpp'
commands = sp.check_output(['ninja', '-t', 'commands', target], cwd=build, text=True).splitlines()
cc, = [shlex.split(s) for s in commands if s.endswith(str(src))]
ld = shlex.split(commands[-1])
assert ld[:2] == [':', '&&'] and ld[-2:] == ['&&', ':']
ld = [x for x in ld[2:-2] if not x.startswith('-Wl,--dependency-file=')]
i = ld.index('-o') + 1
print('link', build, ld[i], (build / ld[i]).resolve())
assert ld[i] == target and (build / ld[i]).is_file()
exe = out / name
obj = out / (name + '.o')
probe = out / (name + '.cpp')
assert not any(x.exists() for x in (exe, obj, probe))
ld[i] = str(exe)
text = src.read_text()
for needle, add in [
    ('    Result prefill_chunk(const model::PrefillRequest& r) override {', (here / 'history.inc').read_text() + '\n'),
    ('                if (!ok) return fail("mistral5: the drafter history failed");',
     '                if (ok && p == 0) profile_history(r.tokens + at, n, batched);\n')]:
    assert text.count(needle) == 1 and add not in text
    text = text.replace(needle, add + needle)
ld.insert(ld.index('libmodel_mistral5.a'), str(obj))
out.mkdir(exist_ok=True)
with probe.open('x') as f:
    f.write(text)
for cmd in [cc[:cc.index('-MD')] + ['-Werror', '-I' + str(src.parent), '-c', str(probe), '-o', str(obj)], ld]:
    print(shlex.join(cmd), flush=True)
    p = sp.run(cmd, cwd=build, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    p.check_returncode()
    assert not p.stderr and 'warning' not in p.stdout.lower()
for path in (build / 'libmodel_mistral5.a', probe, exe):
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())
