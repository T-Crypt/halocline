#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
out=$(realpath -m "$2")
mkdir "$out"
src=$root/src/models/mistral5/kernels/ops.cu
patched=$out/ops-barrier.cu
python3 - "$src" "$patched" <<'PY'
from pathlib import Path
import sys
src, dst = map(Path, sys.argv[1:])
b = src.read_bytes()
store = b'    for (int j = tid; j < kk; j += 256) probs[j] = ss[j] * inv;\n'
assert b.count(store) == 1
at = b.index(store) + len(store)
assert b[at:].startswith(b'\n    float acc = 0.f;')
with dst.open('xb') as f:
    f.write(b[:at] + b'    __syncthreads();\n' + b[at:])
assert dst.read_bytes().replace(store + b'    __syncthreads();\n', store) == b
PY
for arm in original barrier; do
    file=$src
    if [[ $arm == barrier ]]; then file=$patched; fi
    echo "$file -o $out/$arm"
    nvcc -std=c++20 -O3 -lineinfo -arch=sm_89 -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror \
        -I"$root/include" -I"$root/src" "$file" "$here/sync_control.cpp" -o "$out/$arm"
    sha256sum "$file" "$out/$arm"
done
