"""Build the single-layer timing probe from the existing parity fixture, without changing the checkout."""
from pathlib import Path
import shlex
import subprocess
import sys

root = Path(__file__).resolve().parents[3]
build = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
source = root / 'tests/models/qwen4exp/kernels/mflashkv_kv_parity.cpp'
code = source.read_text()
start = 'const int64_t pages = 8, slots = k::kKvStreamMinSlots;'
end = '    core::mflashkv_layer_release(st);'
assert code.count(start) == code.count(end) == 1
code = code.replace(start, 'const int64_t pages = 106496 / 4, slots = 20480 / 4;')
probe = r'''
    constexpr int64_t tokens = 102399;
    std::vector<int32_t> positions(tokens * k::kStepCount);
    for (int64_t i = 0; i < tokens; ++i) k::qsa_step_fill(positions.data() + i * k::kStepCount, i, s);
    auto* device_steps = dalloc<int32_t>(positions.size());
    ck(cudaMemcpy(device_steps, positions.data(), positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "steps");
    cudaEvent_t begin, finish;
    ck(cudaEventCreate(&begin), "begin");
    ck(cudaEventCreate(&finish), "finish");
    auto measure = [&](const char* name, auto body) {
        ck(cudaEventRecord(begin), "start");
        body();
        ck(cudaEventRecord(finish), "end");
        ck(cudaEventSynchronize(finish), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, begin, finish), "elapsed");
        std::printf("%s %.3f ms\n", name, ms);
    };
    measure("append", [&] {
        for (int64_t i = 0; i < tokens; ++i)
            core::mflashkv_append(st, s, buffers, nullptr, device_steps + i * k::kStepCount);
    });
    for (int64_t chunk : {4096, 8192}) {
        measure(chunk == 4096 ? "prefix4096" : "prefix8192", [&] {
            for (int64_t at = chunk; at < tokens; at += chunk)
                core::mflashkv_read_range(st, s, 0, at / s.page_size, range, nullptr);
        });
    }
    ck(cudaEventDestroy(begin), "destroy");
    ck(cudaEventDestroy(finish), "destroy");
    ck(cudaFree(device_steps), "free steps");
'''
out.mkdir()
cpp = out / 'one_layer.cpp'
cpp.write_text(code.replace(end, probe + end))
commands = subprocess.check_output(['ninja', '-C', build, '-t', 'commands', 'mflashkv_kv_parity'], text=True).splitlines()
compile_line, = [shlex.split(c) for c in commands if c.endswith(' -c ' + str(source))]
link = shlex.split(commands[-1])
obj = compile_line[compile_line.index('-o') + 1]
assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'] and link.count(obj) == 1
flags = compile_line[:compile_line.index('-MD')]
subprocess.run(flags + ['-Werror', '-c', cpp, '-o', out / 'probe.o'], cwd=build, check=True)
link = [x for x in link[2:-2] if not x.startswith('-Wl,--dependency-file=')]
link[link.index(obj)] = str(out / 'probe.o')
link[link.index('-o') + 1] = str(out / 'probe')
print(shlex.join(link))
subprocess.run(link, cwd=build, check=True)
