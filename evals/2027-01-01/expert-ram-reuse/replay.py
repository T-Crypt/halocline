"""Run the same host replay from the root of either built checkout."""
from pathlib import Path
import shlex
import subprocess
import tempfile


build = Path.cwd() / 'build'
fixture = Path(__file__).resolve().with_name('reuse.cpp')
lines = subprocess.check_output(['ninja', '-t', 'commands', 'file_expert_homes_test'], cwd=build, text=True)
compile_cmd, = [shlex.split(line) for line in lines.splitlines() if line.endswith('/file_expert_homes_test.cpp')]
link, = [shlex.split(line) for line in lines.splitlines() if ' -o file_expert_homes_test ' in line]
flags = compile_cmd[:compile_cmd.index('-MD')]
libraries = link[link.index('-o') + 2:]
if libraries[-2:] == ['&&', ':']:
    del libraries[-2:]
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'reuse'
    subprocess.run([*flags, '-Werror', fixture, '-Wl,--wrap=cudaDeviceSynchronize', '-o', exe, *libraries],
                   cwd=build, check=True)
    raise SystemExit(subprocess.run([exe], cwd=tmp, timeout=30).returncode)
