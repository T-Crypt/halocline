#!/usr/bin/env bash
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
python=$("${PYTHON:-python3}" -c 'import sys; print(sys.executable)')
parent=e9d51bfc74a48880071371224dae556689eb7436
prev=$(mktemp -d)
trap 'rm -r -- "$prev"' EXIT
git -C "$root" archive "$parent" serve | tar -x -C "$prev"
cp serve/tests/test_prefill.py "$prev/serve/tests/"
cases=(serve.tests.test_prefill.PrefillRequests.test_final_read_is_sampled_once_even_if_decode_waits
       serve.tests.test_prefill.PrefillRequests.test_single_block_between_samples)
rc=0
(cd "$prev" && "$python" -B -m unittest -v "${cases[@]}") >"$prev/parent.log" 2>&1 || rc=$?
cat "$prev/parent.log"
test "$rc" -eq 1
grep -Fq 'FAILED (failures=2)' "$prev/parent.log"
grep -Fq 'AssertionError: None != 4096' "$prev/parent.log"
grep -Fq 'AssertionError: Lists differ:' "$prev/parent.log"
"$python" -B -m unittest -v "${cases[@]}"
