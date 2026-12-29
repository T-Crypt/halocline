import shlex
import subprocess as sp
import sys
from pathlib import Path

root = Path.cwd()
build, out = (Path(s).resolve() for s in sys.argv[1:])
assert (build / 'build.ninja').is_file()
assert f'CMAKE_HOME_DIRECTORY:INTERNAL={root}\n' in (build / 'CMakeCache.txt').read_text()
unit = root / 'src/models/qwen4exp/decode/verify/lifecycle.cpp'
original = unit.read_text()
anchor = '    if (!dm_init(err)) return false;\n'
witness = '''    if (head_ && staging_ && head_logits_)
        halo::log::info("halo verify", "head proxy=%d logits=%s ple=%d",
                        int(head_->vproxy() != nullptr),
                        head_logits_ == reinterpret_cast<float*>(staging_) ? "staging" : "separate", int(ple_on));
'''
assert original.count(anchor) == 1 and 'head proxy=' not in original
out.mkdir()
source, obj, exe = out / 'lifecycle.cpp', out / 'lifecycle.o', out / 'halocline'
source.write_text(original.replace(anchor, anchor + witness))
lines = sp.check_output(['ninja', '-C', build, '-t', 'commands', 'halocline'], text=True).splitlines()
command, = [shlex.split(s) for s in lines if s.endswith(' -c ' + str(unit))]
link = shlex.split(lines[-1])
assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
link = [s for s in link[2:-2] if not s.startswith('-Wl,--dependency-file=')]
index = link.index('-o')
assert link[index + 1] == 'bin/halocline'
link[index:index + 2] = [str(obj), '-o', str(exe)]
compile_cmd = command[command.index(link[0]):command.index('-MD')] + [
    '-Werror', '-iquote', str(unit.parent), '-o', str(obj), '-c', str(source)]
for cmd, target in [(compile_cmd, obj), (link, exe)]:
    assert (build / cmd[cmd.index('-o') + 1]).resolve() == target
    print(shlex.join(cmd), flush=True)
    sp.run(cmd, cwd=build, check=True)
