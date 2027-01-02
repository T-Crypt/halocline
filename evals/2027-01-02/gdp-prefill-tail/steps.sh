#!/usr/bin/env bash
set -euo pipefail
if (( $# != 5 )); then
    echo 'Usage: steps.sh BASE_BUILD NEW_BUILD PACK PROFILE OUT' >&2
    exit 2
fi
base=$1
new=$2
pack=$3
profile=$4
out=$5
mkdir -- "$out"
test=mistral5_gdp_window_test
ctest --test-dir "$new" -R "^$test\$" -V --no-tests=error
for tool in memcheck initcheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "$new/$test"
done
set -- --expert-profile "$profile" --expert-cache 6300 --resident-experts --spec 4 --adapt-swaps 0 \
    --trunk bf16 --kv bf16 --suffix-draft 0 --draft-window 4 --short-read 0 --prefill 512 --prompt-cache 0
python3 tools/greedy_identity.py "$base/bin/halocline" "$new/bin/halocline" --model "$pack" \
    --tokens 300 -- "$@" --max-context 8192
for arm in A1 B1 B2 A2; do
    build=$base
    if [[ $arm == B* ]]; then build=$new; fi
    "$build/bin/halocline-bench" --logs "$out/$arm" --model "$pack" --engine "$build/bin/halocline" \
        --fixtures data/bench -t struct -p 16384 -o json --seed 7 -- "$@" > "$out/$arm.json"
done
