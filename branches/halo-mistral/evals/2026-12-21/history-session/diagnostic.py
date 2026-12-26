"""Build a diagnostic image from the candidate without replacing the session object or any library."""
from pathlib import Path
import hashlib
import shlex
import subprocess as sp
import sys

root, build, out = map(Path, sys.argv[1:])
assert all(p.is_absolute() for p in (root, build, out)) and not out.exists()
cache = (build / 'CMakeCache.txt').read_text().splitlines()
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache and 'CMAKE_BUILD_TYPE:STRING=Release' in cache
lines = sp.check_output(['ninja', '-t', 'commands', 'bin/halocline'], cwd=build, text=True).splitlines()
source = root / 'src/models/mistral5/model.cpp'
cc, = [shlex.split(row) for row in lines if row.endswith(str(source))]
link = shlex.split(lines[-1])
assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
link = [s for s in link[2:-2] if not s.startswith('-Wl,--dependency-file=')]
i = link.index('-o') + 1
print('link', build, link[i], (build / link[i]).resolve())
assert link[i] == 'bin/halocline'
lib = 'libmodel_mistral5.a'
for member in ['model.cpp.o', 'ops.cu.o']:
    obj = build / 'CMakeFiles/model_mistral5.dir/src/models/mistral5' / ('kernels' if member == 'ops.cu.o' else '') / member
    assert sp.check_output(['ar', 'p', build / lib, member]) == obj.read_bytes()
    print(obj, hashlib.sha256(obj.read_bytes()).hexdigest())
text = source.read_text()
for needle, add in [
    ('    Result prefill_chunk(const model::PrefillRequest& r) override {', Path(__file__).with_name('history.inc').read_text() + '\n'),
    ('                if (!ok) return fail("mistral5: the drafter history failed");',
     '                if (ok && p == 0) compare_history(r.tokens + at, n, batched);\n'),
    ('            embed_rmsnorm2_rows(m.tok_emb, mtp_hist_tokens_',
     '            std::fprintf(stderr, "history: tile cell=%lld n=%d\\n", (long long) cell, n);\n')]:
    assert text.count(needle) == 1 and add not in text
    text = text.replace(needle, add + needle)
probe = out.with_suffix('.cpp')
obj = out.with_suffix('.o')
assert not probe.exists() and not obj.exists()
probe.write_text(text)
link[i] = str(out)
link.insert(link.index(lib), str(obj))
for cmd in [cc[:cc.index('-MD')] + ['-Werror', '-I' + str(source.parent), '-c', str(probe), '-o', str(obj)], link]:
    print(shlex.join(cmd), flush=True)
    sp.run(cmd, cwd=build, check=True)
for path in (source, probe, out):
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())
