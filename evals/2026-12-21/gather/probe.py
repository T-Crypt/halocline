import shlex
import subprocess as sp
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root, build, output = map(Path, sys.argv[1:])
assert (build / 'build.ninja').exists()
assert f'CMAKE_HOME_DIRECTORY:INTERNAL={root}\n' in (build / 'CMakeCache.txt').read_text()
text = (root / 'src/models/qwen4exp/prefill/expert_mmq.cpp').read_text()
start = 'void Prefill::Run::Chunk::Experts::Group::flush()'
assert text.count(start) == 1
body = text[text.index(start):text.index('\n}', text.index(start)) + 2]
source = output / 'streams.cpp'
source.write_text((here / 'streams.cpp.in').read_text().replace('PRODUCTION_FLUSH', body.replace(start, 'void Group::flush()')))
commands = sp.check_output(['ninja', '-C', build, '-t', 'commands', 'prefill_mmq_kq_test'], text=True).splitlines()
line, = [line for line in commands if line.endswith('/prefill_mmq_kq_test.cpp')]
compiler = shlex.split(line)
link = shlex.split(commands[-1])
assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'] and link[link.index('-o') + 1] == 'prefill_mmq_kq_test'
exe = output / 'streams'
cmd = compiler[:compiler.index('-MD')] + [str(source), '-o', str(exe)] + link[link.index('-o') + 2:-2]
print(shlex.join(cmd), flush=True)
assert (build / cmd[cmd.index('-o') + 1]).resolve() == exe and exe.name == 'streams'
sp.run(cmd, cwd=build, check=True)
