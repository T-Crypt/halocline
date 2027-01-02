#!/usr/bin/env bash
set -euo pipefail
# Run from the PR root on an idle card. Use absolute paths for all four arguments.
tree=$1 dense=$2 sparse=$3 out=$4
here=$PWD/evals/2026-12-29/qwen-ratios
profile=$tree/data/profiles/qwen4exp-48x512.prof
sha256sum --check "$here/inputs.sha256"
mkdir "$out"
mkdir "$out/runs"
python3 -B "$here/build.py" "$tree" "$out/bin"
cat "$here/order.txt" "$here/confirmation-order.txt" > "$out/order.txt"
while read -r model label rep; do
    dest=$out/runs/$model-$label-$rep
    taskset -c 2-7,10-15 python3 -B "$here/replay.py" "$model" "$out/bin/$label/halocline" "${!model}" "$profile" "$label" "$dest"
    xz -k "$dest/rows.json"
done < "$out/order.txt"
python3 -B "$here/score.py" "$out/runs" > "$out/scores.csv"
python3 -B "$here/confirm.py" "$out/runs" > "$out/confirmation.csv"
