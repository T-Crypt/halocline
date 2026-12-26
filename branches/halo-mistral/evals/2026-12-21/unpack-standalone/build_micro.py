"""Build the microbench against one Release tree. Supply the tree root and a new absolute output path."""
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
build = root / 'build'
target = 'mistral5_prefill_parity_test'
source = Path(__file__).resolve().with_name('micro139.cpp')
exe = Path(sys.argv[2])
cache = (build / 'CMakeCache.txt').read_text().splitlines()
assert (build / 'build.ninja').exists() and 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache
assert 'CMAKE_BUILD_TYPE:STRING=Release' in cache
commands = subprocess.check_output(['ninja', '-t', 'commands', target], cwd=build, text=True).splitlines()
cc, = [shlex.split(line) for line in commands if line.endswith('/prefill_parity_test.cpp')]
link = shlex.split(commands[-1])
print('link', link[link.index('-o') + 1], flush=True)
assert link[link.index('-o') + 1] == target and link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
link = [s for s in link[2:-2] if not s.startswith('-Wl,--dependency-file=')]
obj = Path(str(exe) + '.o')
assert link[link.index('-o') - 1].endswith('/prefill_parity_test.cpp.o')
link[link.index('-o') - 1] = str(obj)
link[link.index('-o') + 1] = str(exe)
print('fixture', link[link.index('-o') + 1], flush=True)
assert exe.is_absolute() and not exe.exists() and not obj.exists()
subprocess.run(cc[:cc.index('-MD')] + ['-Werror', '-c', source, '-o', obj], cwd=build, check=True)
subprocess.run(link, cwd=build, check=True)
print(exe, hashlib.sha256(exe.read_bytes()).hexdigest())
