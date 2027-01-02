"""Exercise the CLI emission code on the host with a synchronous copy in place of CUDA."""
from pathlib import Path
import struct
import subprocess
import tempfile


def fragments():
    src = Path('src/models/qwen4exp/load')
    decode = (src / 'decode.cpp').read_text()
    prefill = (src / 'prefill.cpp').read_text()
    loop = decode[decode.index('            bool eos = false;'):decode.index('            if (eos) {')]
    if 'std::FILE* final_r =' in prefill:
        # Run the same byte assertion against the original file creation at fbf8c608.
        start = prefill.index('    std::FILE* final_r =')
        return prefill[start:prefill.index('    std::vector<std::pair<int32_t, int32_t>> lent')], loop, ''
    start = decode.index('    std::unique_ptr<std::FILE')
    end = decode.index('    // ================================ SPECULATIVE DECODING')
    close = decode.index('    if (final_r && std::fclose')
    return decode[start:end], loop, decode[close:decode.index('    if (routing != nullptr)')]


def main():
    opening, loop, closing = fragments()
    source = '''#include "halo/platform/file.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <thread>
namespace halo::log { template<class... Ts> void error(Ts...) {} }
constexpr int cudaMemcpyDeviceToHost = 0, cudaSuccess = 0;
int cudaMemcpy(void* dst, const void* src, size_t n, int) { std::memcpy(dst, src, n); return 0; }
struct Ver { float buf[24]; const float* final_R_all() const { return buf; } };
int main(int argc, char** argv) {
    struct Options {
        std::string dump_final_r;
        int spec = 4, suffix_draft = 0;
        bool stop_eos = true;
        std::vector<int64_t> eos_ids = {2};
        int64_t max_new = 7;
    } o;
    o.dump_final_r = argv[1];
    if (argc > 2) o.max_new = 4;
    struct State { long hc = 2, n_embd = 3; } g;
    struct Sfx { void append(int) {} } sfx;
    Ver ver;
    std::vector<int64_t> produced;
    std::thread adapt_thr;
''' + opening + '''
    for (int window = 0; window < 2; ++window) {
        int a = window ? 3 : 1;
        std::vector<int> outv = window ? std::vector<int>{4,5,2,99} : std::vector<int>{7,8,9,10};
        for (int i = 0; i < 24; ++i) ver.buf[i] = 100 * window + i;
''' + loop + '''
        if (eos) break;
    }
''' + closing + '''
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        exe = directory / 'dump'
        subprocess.run(['c++', '-std=c++20', '-Iinclude', '-x', 'c++', '-', '-x', 'none',
                        'build/libplatform.a', '-o', exe], input=source, text=True, check=True)
        for name, count in [('eos', 5), ('limit', 4)]:
            path = directory / name
            subprocess.run([exe, path, *(['limit'] if name == 'limit' else [])], umask=0, check=True)
            expected = struct.pack(f'={6 * count}f', *range(12), *range(100, 100 + 6 * (count - 2)))
            raw = path.read_bytes()
            mode = path.stat().st_mode & 0o777
            print(name, len(raw), 'expected', len(expected), 'mode', oct(mode))
            if raw != expected or mode != 0o600:
                raise ValueError('Expected a private dump with one residual per emitted token.')
        for path in [directory / 'missing' / 'dump', Path('/dev/full')]:
            rc = subprocess.run([exe, path]).returncode
            print(path.name, rc)
            if rc != 1:
                raise ValueError('Expected an output error.')


if __name__ == '__main__':
    main()
