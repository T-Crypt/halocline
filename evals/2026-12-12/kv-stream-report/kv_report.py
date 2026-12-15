"""Run the native KV report on CPU with a fixed counter sample instead of a device read."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[3]
text = (root / 'src/models/qwen4exp/serve/qfn_finish.cpp').read_text()
block = text[text.index('    if (runtime_.g.n_qsa_layers()'):text.index('    if (sfx_windows')]
assert block.count('kv_stream_counters(') == 1
program = '''#include "halo/models/qwen4exp/decode/session.hpp"
namespace halo::kernels {
KvStreamCounters fixture(const KvStreamMap&) { return {1024, 2048, 1, false}; }
}
int main() {
    struct { halo::core::ModelGeometry g; halo::core::SessionState ss; } runtime_{};
    halo::core::QsaState layer{};
    layer.kv_mode = 1;
    runtime_.ss.qsa_alloc = 1;
    runtime_.ss.qsa_states = &layer;
    for (int i = 0; i < 4; ++i) {
        layer.kv_int8 = i == 1;
        layer.kv_q4 = i == 2;
        runtime_.g.n_head_kv = i == 3 ? 1 : 2;
''' + block.replace('kv_stream_counters(', 'fixture(') + '''
    }
}
'''
with tempfile.TemporaryDirectory() as directory:
    binary = str(Path(directory) / 'report')
    subprocess.run(['c++', '-std=c++20', '-Iinclude', '-isystem', '/opt/cuda/targets/x86_64-linux/include',
                    '-x', 'c++', '-', '-Lbuild', '-L/opt/cuda/targets/x86_64-linux/lib',
                    '-lmodel_qwen4exp_kernels', '-lcudart', '-o', binary],
                   cwd=root, input=program, text=True, check=True, timeout=20)
    messages = subprocess.run([binary], text=True, capture_output=True, check=True, timeout=5).stderr.splitlines()
assert len(messages) == 4, messages
for line, mib in zip(messages, ['8.0', '4.1', '2.2', '4.0']):
    assert f'50.00% of 2048 block reads hit VRAM, {mib} MiB read from RAM' in line, (line, mib)
    print(line)
