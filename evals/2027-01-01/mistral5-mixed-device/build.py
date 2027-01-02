"""Use the PR tree's release compile flags and Mistral test link line."""
import hashlib
from pathlib import Path
import shlex
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
build = Path.cwd() / 'build'
target = 'mistral5_sparse_bypass_gpu_test'
assert 'no work to do' in sp.check_output(['ninja', '-C', build, '-n', target], text=True)
lines = sp.check_output(['ninja', '-C', build, '-t', 'commands', target], text=True).splitlines()
cc, = [shlex.split(x) for x in lines if ' -c ' in x and 'sparse_bypass_gpu_test.cpp' in x]
link = shlex.split(lines[-1])
assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'] and link[2] == cc[0]
obj = cc[cc.index('-o') + 1]
assert link.count(obj) == 1 and link[link.index('-o') + 1] == target
for name in sys.argv[2:]:
    assert name == 'product'
    out = Path(sys.argv[1]).resolve() / name
    assert not out.exists()
    args = [word for word in link[3:-2] if not word.startswith('-Wl,--dependency-file=')]
    args[args.index(obj)] = here / (name + '.cpp')
    args[args.index('-o') + 1] = out
    sp.run([*cc[:cc.index('-MD')], '-Werror', *args], cwd=build, check=True)
    print(name, hashlib.sha256(out.read_bytes()).hexdigest())
