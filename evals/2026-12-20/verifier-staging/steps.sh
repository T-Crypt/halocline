#!/bin/bash
set -euo pipefail
# Use absolute paths from the candidate checkout. Each model run needs an exclusive GPU lease.
: "${A:?control engine}" "${B:?candidate engine}" "${PACK:?model}" "${BASE:?BF16 reference}" "${OUT:?fresh directory}"
mkdir "$OUT"
profile=$PWD/data/profiles/qwen4exp-48x512.prof
for arm in A B; do
    python3 tools/ppl_gate.py --engine-bin "${!arm}" --model "$PACK" --base "$BASE" --out "$OUT/$arm" --chunks 20 --t 3 \
        --gpu 0 --spec 5 --adapt-swaps 0 --max-context 4096 --expert-cache 500 --kv int8 --prefill auto \
        --resident-experts --resident-budget-gib 32 --expert-profile "$profile" --suffix-draft 0 --prompt-cache 0 --prompt-cache-every 0
done
python3 tools/ppl_gate.py --diff "$OUT/A/rows.tsv" "$OUT/B/rows.tsv"
flags=(--expert-cache 5500 --expert-profile "$profile" --resident-experts --kv int8 --spec 5 --max-context 32768 --prefill 4096 --suffix-draft 0)
python3 tools/greedy_identity.py "$A" "$B" --model "$PACK" -- "${flags[@]}"
for key in A1 B1 B2 A2; do
    arm=${key:0:1}
    cat /proc/loadavg
    nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
    "$A-bench" --engine "${!arm}" --model "$PACK" -t conv -p 16384 -r 1 --seed 7 -o json \
        --logs "$OUT/$key" -- --adapt-swaps 0 "${flags[@]}" > "$OUT/$key-result.json"
done
