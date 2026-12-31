#!/usr/bin/env bash
set -euo pipefail
# Run from the tested source root with a free RTX 4090. Pass a new output directory.
out=${1:?output directory}
mkdir "$out"
for mode in nvfp4 mixed kquant q2 fused_iq; do
    taskset -c 2-7,10-15 build/prefill_layout_test "$mode" > "$out/$mode.txt"
    tail -n 1 "$out/$mode.txt" >> "$out/results.txt"
done
