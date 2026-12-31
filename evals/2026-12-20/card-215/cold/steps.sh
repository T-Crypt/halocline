#!/bin/bash
set -eu
# From the checkout root inside one exclusive lease. Supply absolute paths:
# reference bench, reference engine, candidate engine, pack, fresh output directory.
mkdir "$5"
for key in A1 B1 B2 A2; do
    engine=$2
    if [[ $key == B* ]]; then engine=$3; fi
    if [[ $key != A1 ]]; then sleep 5; fi
    deadline=$((SECONDS+15))
    until [[ $(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader) == '1, 16' ]]; do
        (( SECONDS < deadline )) || exit 1
        sleep 1
    done
    dir=$5/$key
    mkdir "$dir"
    cat /proc/loadavg > "$dir/load"
    "$1" --engine "$engine" --model "$4" --fixtures data/bench -t conv -p 32768 -r 1 --seed 7 -o json --logs "$dir" -- \
        --gpu 0 --spec 0 --adapt-swaps 0 --expert-profile data/profiles/qwen4exp-48x512.prof --kv int8 \
        --expert-cache 5500 --prefill 4096 --resident-experts --max-context 65536 --kv-resident 20480 \
        > "$dir/result.json" 2> "$dir/stderr"
done
