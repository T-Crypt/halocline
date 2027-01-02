#!/usr/bin/env bash
set -euo pipefail
# Start at this PR root with an idle GPU. Pass absolute paths to A, B and C source trees,
# the two packs, the two BF16 bases and a new result directory. Use the builds in run-record.txt.
a=$1 b=$2 c=$3 dense=$4 sparse=$5 dense_base=$6 sparse_base=$7 out=$8
here=$PWD/evals/2026-12-29/qwen-scheduling
prior=$PWD/evals/2026-12-29/packed-review
profile=$PWD/data/profiles/qwen4exp-48x512.prof
mkdir "$out"
mkdir "$out/runs"
cp "$here/analyze.py" "$out/"
run=(taskset -c 2-7,10-15)
"${run[@]}" build/qwen35_prefill_batch_test "$dense"
"${run[@]}" python3 -B tests/program/qwen4exp_batch_prefill_test.py --engine "$PWD/build/bin/halocline" --model "$sparse"
for model in dense sparse; do
    pack=${!model}
    for arm in A1 B1 C1 D1 D2 C2 B2 A2; do
        case $arm in A*) tree=$a ;; B*) tree=$b ;; C*) tree=$c ;; D*) tree=$PWD ;; esac
        dest=$out/runs/$model-$arm
        "${run[@]}" python3 -B "$here/cases.py" "$model" "$tree/build/bin/halocline" "$pack" "$profile" "$dest"
        xz -k "$dest/rows.json"
    done
done
python3 -B "$out/analyze.py" > "$out/timings.txt"
for model in dense sparse; do
    base=${model}_base
    for span in 0_32 32_66 66_100; do
        dest=$out/runs/quality-$model-$span
        "${run[@]}" python3 -B "$prior/packed.py" "$PWD/build/bin/halocline" "$model" "${!model}" "${!base}" "$dest" "${span%_*}" "${span#*_}"
        cat "$dest/rows.tsv" >> "$out/$model-packed.tsv"
    done
    python3 -B tools/ppl_gate.py --report "$out/$model-packed.tsv"
    python3 -B tools/ppl_gate.py --diff "$prior/$model-packed.tsv.xz" "$out/$model-packed.tsv"
done
HALO_QWEN35_PACK=$dense HALO_QWEN4EXP_PACK=$sparse "${run[@]}" ctest --test-dir build -L gpu -j 1 --no-tests=error --output-on-failure \
    -E '^(qwen35_prefill_batch_test|qwen4exp_batch_prefill_test)$'
