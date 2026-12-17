# FP16 batch KV: build checks

Base: `4de8705fd41afe78f46cfb2faa240445eb1656ea`. Candidate: the FP16 batch KV patch alone.
Linux x64, Ryzen 9 7950X3D, GCC 16.2.1, CUDA 13.5.79, Ninja Release, sm_89.
No GPU execution, model or power setting involved. The numbers are compile times.

Run this Python block from the candidate's Ninja build directory after the Release build. It uses each
object's compile command in isolation, with separate output and dependency files. Times are wall seconds.

```python
from pathlib import Path
import shlex, shutil, subprocess, time
assert shutil.which('ninja')
print(Path('/proc/loadavg').read_text().strip())
for name in ('kv_stream', 'qsa', 'qsa_dec_fused'):
    obj = f'CMakeFiles/model_qwen4exp_kernels.dir/src/models/qwen4exp/kernels/{name}.cu.o'
    commands = subprocess.check_output(['ninja', '-t', 'commands', obj], text=True)
    args = shlex.split(commands.splitlines()[-1])
    assert shutil.which(args[0]) and args[-2:] == ['-o', obj]
    out = f'timed-{name}.cu.o'
    assert not Path(out).exists() and not Path(out + '.d').exists()
    start = time.monotonic()
    subprocess.run([arg.replace(obj, out) for arg in args], check=True)
    print(name, round(time.monotonic() - start, 3))
```

```text
4.57 3.45 2.74 1/1431 3491505
kv_stream 1.546
qsa 1.479
qsa_dec_fused 1.675
```

`gates/fp16-batch/sass-{old,new}.funcs.txt` records the functions in these three objects, with paths
relative to the source root. The changes are `copy_seg_kernel`, `kv_append_kernel` and both table
specializations of `kv_post_seg_kernel`.

Output parity and model quality were still open after this build check. The [checks on PR #98](https://github.com/T-Crypt/halocline/pull/98)
report the later `kv_stream_parity` and `qsa_seg_parity` runs, pinned greedy comparison and solo FP16 KLD gate.
The KLD gate covers the shared writer. It does not score concurrent batches or long contexts.
