"""Build the trial variants outside a Ninja build of 6176ea14. No engine option selects a trial."""
from pathlib import Path
import hashlib
import json
import lzma
import shlex
import shutil
import subprocess as sp
import sys

from score import POLICIES, orders


HERE = Path(__file__).resolve().parent
ARCHIVE = 'libserve_shared.a'
MEMBER = 'commands.cpp.o'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(source, dest, selected):
    if not __debug__:
        raise RuntimeError('Run Python without optimization to enable the checks.')
    source = source.resolve()
    ninja = source / 'build'
    dest = dest.resolve()
    manifest = json.loads((HERE / 'manifest.json').read_text())
    orders()
    if len(POLICIES) != 41 or set(manifest['arms']) != set(POLICIES):
        raise ValueError('Expected exactly the 41 scheduled builds.')
    assert not dest.is_relative_to(source)
    assert sp.check_output(['git', '-C', source, 'rev-parse', 'HEAD'], text=True).strip() == manifest['revision']
    sp.run(['git', '-C', source, 'diff', '--exit-code', 'HEAD', '--', 'src', 'include', 'tests', 'CMakeLists.txt'], check=True)
    targets = ['halocline', 'prompt_match_test']
    assert 'no work to do' in sp.check_output(['ninja', '-n', *targets], cwd=ninja, text=True)
    commands = sp.check_output(['ninja', '-t', 'commands', *targets], text=True, cwd=ninja).splitlines()
    dest.mkdir()

    def prepare(name, path, patch):
        diff = lzma.decompress((HERE / patch).read_bytes())
        trial = dest / name
        sp.run(['patch', '--batch', '--silent', '--fuzz=0', '-o', trial, source / path], input=diff, check=True)
        assert digest(trial) == manifest['inputs'][name]
        line, = (shlex.split(s) for s in commands if s.endswith(' -c ' + str(source / path)))
        return [*line[:line.index('-MD')], '-I' + str((source / path).parent), '-c', trial]

    def link(target, output, archive):
        line, = (shlex.split(s) for s in commands if s.startswith(': &&') and f' -o {target} ' in s)
        assert line[-2:] == ['&&', ':'] and ARCHIVE in line
        args = [archive if a == ARCHIVE else a for a in line[2:-2] if not a.startswith('-Wl,--dependency-file=')]
        args[args.index('-o') + 1] = output
        if target == 'prompt_match_test':
            args[args.index('CMakeFiles/prompt_match_test.dir/tests/program/prompt_match_test.cpp.o')] = dest / 'policy_test.o'
            args.append('-Wl,--wrap=_ZNSt6chrono3_V212steady_clock3nowEv')
        sp.run(args, cwd=ninja, check=True)

    trial = prepare('commands.cpp', 'src/program/serve/commands.cpp', 'policy.patch.xz')
    test = prepare('policy_test.cpp', 'tests/program/prompt_match_test.cpp', 'test.patch.xz')
    sp.run([*test, '-o', dest / 'policy_test.o'], cwd=ninja, check=True)
    link('prompt_match_test', dest / 'stock', ninja / ARCHIVE)
    sp.run([dest / 'stock', '1024', '1', '0'], check=True)
    cadence = 'run the requested decode interval without counting idle time'
    for name, reason in [('drain', 'finish all prompt reads before decode'), ('r2048w1', 'enforce the shared row cap'),
                         ('r1024w2', cadence), ('r1024t500', cadence)]:
        result = sp.run([dest / 'stock', *map(str, manifest['arms'][name]['parameters'])], capture_output=True, text=True)
        errors = [s for s in result.stderr.splitlines() if s.startswith('FAIL:')]
        assert result.returncode == 1 and errors == ['FAIL: ' + reason], (name, result)
        print('stock rejects', name, reason)
    members = sp.check_output(['ar', 't', ninja / ARCHIVE], text=True).splitlines()
    assert members.count(MEMBER) == 1
    for name in selected or manifest['arms']:
        arm = manifest['arms'][name]
        directory = dest / name
        directory.mkdir()
        obj = directory / MEMBER
        sp.run([*trial, *arm['flags'], '-o', obj], cwd=ninja, check=True)
        lib = directory / ARCHIVE
        shutil.copyfile(ninja / ARCHIVE, lib)
        sp.run(['ar', 'rcs', lib, obj], check=True)
        assert members == sp.check_output(['ar', 't', lib], text=True).splitlines()
        link('prompt_match_test', directory / 'test', lib)
        sp.run([directory / 'test', *map(str, arm['parameters'])], check=True)
        link('bin/halocline', directory / 'halocline', lib)
        if name == 'r1024w1':
            assert digest(directory / 'halocline') == digest(ninja / 'bin/halocline')
        print(name, digest(directory / 'halocline'))


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
