#!/bin/bash
set -eu
# From the checkout root under an exclusive GPU lease. Supply absolute paths.
# Arguments: reference engine, candidate engine, pack, new output directory.
here=$(dirname "$(realpath "$0")")
mkdir "$4"
for kv in int8 fp16 q4_0
do
    python3 "$here/run.py" "$1" "$3" "$kv" "$4/$kv-ref" > "$4/$kv-ref.json"
    python3 "$here/run.py" "$2" "$3" "$kv" "$4/$kv-new" > "$4/$kv-new.json"
    cmp "$4/$kv-ref.json" "$4/$kv-new.json"
    grep -F 'pcie_frac=0.55 ' "$4/$kv-ref/stdout"
    grep -F 'pcie_frac=0.55 ' "$4/$kv-new/stdout"
done
