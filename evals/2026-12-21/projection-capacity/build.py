"""Build one sizing probe against a configured, current Release build with tests enabled."""
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
import sys


def build(root, dest):
    b = root / 'build'
    cache = (b / 'CMakeCache.txt').read_text()
    assert f'CMAKE_HOME_DIRECTORY:INTERNAL={root}\n' in cache and 'CMAKE_BUILD_TYPE:STRING=Release\n' in cache
    assert not dest.exists() and (b / 'build.ninja').is_file()
    print('root', root, 'revision', subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip())
    commands = [shlex.split(x) for x in subprocess.check_output(
        ['ninja', '-C', b, '-t', 'commands', 'prefill_layout_test'], text=True).splitlines()]
    cc, = [a for a in commands if a[-1].endswith('/prefill_layout_test.cpp')]
    ld, = [a for a in commands if '-o' in a and a[a.index('-o') + 1] == 'prefill_layout_test']
    assert ld[:2] == [':', '&&'] and ld[-2:] == ['&&', ':']
    print('original output', ld[ld.index('-o') + 1], (b / ld[ld.index('-o') + 1]).resolve())
    src = root / 'src/models/qwen4exp/prefill'
    extra = ',prefix' if 'prefix_cells' in (src / 'layout.cpp').read_text() else ''
    driver = Path(__file__).resolve().with_name('size.cpp')
    flags = cc[next(i for i, w in enumerate(cc) if w.endswith('/c++')):cc.index('-MD')]
    cmd = flags + ['-Werror', '-DPREFIX_ARG=' + extra, '-I' + str(src), str(driver), '-o', str(dest)]
    cmd += ld[ld.index('-o') + 2:-2]
    for name in cmd:
        if name.startswith('lib') and name.endswith('.a'):
            print(name, sha256((b / name).read_bytes()).hexdigest())
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=b, check=True)
    print('probe', dest, sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
