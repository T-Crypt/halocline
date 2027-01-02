#!/usr/bin/env bash
set -euo pipefail
root=$(git -C "$PWD" rev-parse --show-toplevel)
cd "$root"
base=107ff0c6954ec1885970a2fda50bfec1cc302f5d
python=$(command -v python3)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git -C "$root" archive "$base" serve | tar -xf - -C "$tmp"
cp serve/tests/test_parallel.py serve/tests/test_stream_work.py "$tmp/serve/tests/"
cases=(
  serve.tests.test_parallel.ParallelService.test_plain_batch_windows_skip_logprob_conversion
  serve.tests.test_stream_work
)
run() {
    (cd "$1" && PYTHONPATH= "$python" -B -m unittest -v "${cases[@]}") 2>"$tmp/results" >/dev/null
}
show() {
    sed -E 's@File ".*/(serve/tests/|unittest/)@File "\1@' "$tmp/results"
    grep -q '^Ran 5 tests ' "$tmp/results"
}
echo "Base: $base with these tests"
rc=0
run "$tmp" || rc=$?
show
[[ $rc == 1 ]]
grep -Fxq 'FAILED (failures=5)' "$tmp/results"
echo 'Candidate'
run "$root"
show
grep -Fxq OK "$tmp/results"
