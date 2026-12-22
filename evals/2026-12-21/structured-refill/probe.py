"""Build a diagnostic copy from a clean Release build. Never install this binary."""
from pathlib import Path
import hashlib
import shlex
import subprocess
import sys


segment = '''
    halo::log::info("trace", "n=%lld from=%lld to=%lld windows=%d mtp=%d", (long long)n, (long long)at,
                    (long long)to, (int)win, (int)runtime_.mtp_on);
    const auto& part = runtime_.pf_parts.at(0);
    const auto pending = part.lent;
'''
check = '''
    if (win && !pending.empty()) {
        size_t total = 0;
        std::vector<uint8_t> copy;
        for (const auto& [index, slot] : pending) {
            const auto layer = index / runtime_.g.n_expert;
            const auto* source = runtime_.srcp->blob(layer, index % runtime_.g.n_expert);
            copy.resize(halo::kernels::cpu::expert_layout().blob_bytes(layer));
            if (runtime_.host_res.at(index) != slot || !source || copy.empty() ||
                cudaMemcpy(copy.data(), part.cache->device_slot(slot), copy.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                std::memcmp(copy.data(), source, copy.size()) != 0) std::abort();
            total += copy.size();
        }
        halo::log::info("trace", "restored=%zu bytes=%zu", pending.size(), total);
    }
    if (!win) halo::log::info("trace", "chunk=%lld first=%d lent=%zu", (long long)part.lent_chunk,
                              part.first_now, part.lent.size());
'''
region = '''
        halo::log::info("trace", "T=%zu region=%llu", T, (unsigned long long)region);
'''


def build(root, dest):
    build_dir = root / 'build'
    assert not dest.exists() and f'CMAKE_HOME_DIRECTORY:INTERNAL={root}\n' in (build_dir / 'CMakeCache.txt').read_text()
    commands = subprocess.check_output(['ninja', '-C', build_dir, '-t', 'commands', 'halocline'], text=True).splitlines()
    commands = [shlex.split(line) for line in commands]
    extra = []
    for path, edits in [('serve/qfn_prompt.cpp', [('    const bool win = windows_ok(at, to);', segment),
                                                  ('    // beside slots:', check)]),
                        ('prefill/layout.cpp', [('        m.region_bytes = region;', region)])]:
        src = root / 'src/models/qwen4exp' / path
        cmd, = [cmd for cmd in commands if cmd[-1:] == [str(src)]]
        text = src.read_text()
        for anchor, add in edits:
            assert text.count(anchor) == 1
            at = text.index(anchor) + (0 if '//' in anchor else len(anchor))
            text = text[:at] + add + text[at:]
        obj = dest.with_suffix('.' + src.stem + '.o')
        assert not obj.exists()
        compile_cmd = cmd[cmd.index('/usr/bin/c++'):cmd.index('-MD')] + ['-Werror', '-I' + str(src.parent), '-c', '-x', 'c++', '-', '-o', str(obj)]
        print(shlex.join(compile_cmd), flush=True)
        subprocess.run(compile_cmd, cwd=build_dir, input='#include <cstring>\n' + text, text=True, check=True)
        extra.append(str(obj))
    link, = [c for c in commands if '-o' in c and c[c.index('-o') + 1] == 'bin/halocline']
    print('original output', link[link.index('-o') + 1], (build_dir / 'bin/halocline').resolve())
    cmd = [w for w in link[2:-2] if not w.startswith('-Wl,--dependency-file=')]
    cmd[cmd.index('-o') + 1] = str(dest)
    pos = cmd.index('libmodels.a')
    cmd[pos:pos] = extra
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=build_dir, check=True)
    print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
