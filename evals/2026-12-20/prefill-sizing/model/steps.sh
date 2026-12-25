#!/bin/bash
set -euo pipefail
# Run from the candidate checkout with exclusive GPU access and absolute paths.
: "${A:?base engine}" "${B:?candidate engine}" "${PACK:?model}" "${OUT:?fresh directory}"
mkdir "$OUT"
flags=(--gpu 0 --spec 7 --adapt-swaps 0 --expert-profile "$PWD/data/profiles/qwen4exp-48x512.prof"
       --kv int8 --expert-cache 5500 --prefill 4096 --resident-experts --max-context 32768)
TMPDIR="$OUT" python3 -B tools/greedy_identity.py "$A" "$B" --model "$PACK" --tokens 300 -- "${flags[@]}" > "$OUT/identity-result.txt"
for key in A1 B1 B2 A2; do
    engine=$A
    if [[ $key == B* ]]; then engine=$B; fi
    mkdir "$OUT/$key"
    cat /proc/loadavg
    nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
    "$A-bench" --engine "$engine" --model "$PACK" --fixtures data/bench -t conv -p 16384 -r 1 --seed 7 -o json \
        --logs "$OUT/$key" -- "${flags[@]}" > "$OUT/$key-result.json" 2> "$OUT/$key-stderr"
done
