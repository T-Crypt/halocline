"""Relink two instrumented objects outside each existing qwen4exp Release build."""
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys


def insert(text, anchor, addition):
    assert text.count(anchor) == 1 and addition not in text
    return text.replace(anchor, anchor + addition)


def probe(source, dest):
    build = source / 'build'
    cache = (build / 'CMakeCache.txt').read_text().splitlines()
    assert f'CMAKE_HOME_DIRECTORY:INTERNAL={source}' in cache
    assert 'HALO_MODELS:STRING=qwen4exp' in cache
    lines = subprocess.check_output(['ninja', '-C', build, '-t', 'commands', 'halocline'], text=True).splitlines()
    folder = source / 'src/models/qwen4exp/prefill'
    cpu = insert((folder / 'cpu_experts.cpp').read_text(), 'cudaEventCreate(&m.cpu_gev[1]);\n        }', '''
        if (cudaLaunchHostFunc(m.cpu_s, [](void*) {
                std::this_thread::sleep_for(std::chrono::milliseconds(8));
            }, nullptr) != cudaSuccess) std::abort();''')
    route = insert((folder / 'routing.cpp').read_text(), '    cudaStreamSynchronize(m.cs);', '''
    auto pending = [&] {
        if (!cpu_maybe) return false;
        const auto status = cudaEventQuery(m.cpu_ev_x);
        if (status != cudaSuccess && status != cudaErrorNotReady) std::abort();
        return status == cudaErrorNotReady;
    };
    const bool before = pending();''')
    route = insert(route, '    cpu_select();', '''
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) std::abort();
    const bool after = pending();
    const bool tail = m.mixed == m.Dm + m.T * (K - 1) * N;
    std::printf("ORDER %lld %lld %lld %d %d %d %d %d %lld %lld\\n", (long long) p0, (long long) T,
                (long long) l, tail, cpu_maybe, m.cpu_s != nullptr, before, after,
                (long long) n_cpu, (long long) rows_cpu);
    if (after && cudaStreamSynchronize(m.cpu_s) != cudaSuccess) std::abort();''')
    dest.mkdir()
    objects = []
    for name, contents in [('cpu_experts.cpp', cpu), ('routing.cpp', route)]:
        file = dest / name
        file.write_text('#include <cstdio>\n#include <cstdlib>\n' + contents)
        obj = str(file) + '.o'
        cmd, = [shlex.split(line) for line in lines if line.endswith(' -c ' + str(folder / name))]
        cmd = cmd[cmd.index('/usr/bin/c++'):cmd.index('-MD')] + ['-Werror', '-I', str(folder), '-o', obj, '-c', str(file)]
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=build, check=True)
        objects.append(obj)
    link = shlex.split(lines[-1])
    assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
    link = [x for x in link[2:-2] if not x.startswith('-Wl,--dependency-file=')]
    at = link.index('-o')
    assert (build / link[at + 1]).resolve() == build / 'bin/halocline'
    link[at:at + 2] = objects + ['-o', str(dest / 'halocline')]
    print(shlex.join(link), flush=True)
    subprocess.run(link, cwd=build, check=True)
    print(dest / 'halocline', hashlib.sha256((dest / 'halocline').read_bytes()).hexdigest())


if __name__ == '__main__':
    probe(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
