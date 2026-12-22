#!/usr/bin/env bash
# Run from each prepared source root under an exclusive sm_89 lease.
set -euo pipefail
case ${1:-} in
  base) expected=8 ;;
  candidate) expected=0 ;;
  *) echo 'usage: bash steps.sh base|candidate' >&2; exit 2 ;;
esac
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DWERROR=ON -DBUILD_TESTING=ON
ninja -C build -j3 prefill_layout_test ple_bf16_parity
sha256sum build/prefill_layout_test
ctest --test-dir build -R '^(prefill_ple_fixture|ple_bf16_parity)$' --no-tests=error -V
log=$PWD/build/$1.txt
rc=0
ctest --test-dir build -L gpu -R '^prefill_layout_(nvfp4|mixed|kquant|q2)$' --no-tests=error \
  -j1 -V --test-output-size-passed 65536 --output-junit "$PWD/build/layout.xml" >"$log" 2>&1 || rc=$?
cat "$log"
[[ $rc == "$expected" ]]
python3 "$(dirname "$0")/check.py" "$1" "$PWD/build/layout.xml"
