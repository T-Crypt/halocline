#!/usr/bin/env bash
set -euo pipefail
# From the PR root, with test dependencies installed. Use absolute paths for all arguments.
# A: 7556bf5b source and build. B: the PR with the corrected dense test.
a=$1 b=$PWD dense=$2 sparse=$3 dense_base=$4 sparse_base=$5 out=$6
here=$b/evals/2026-12-29/packed-review
prior=$b/evals/2026-12-27
profile=$b/data/profiles/qwen4exp-48x512.prof
mkdir "$out"
run=(taskset -c 2-7,10-15)
"${run[@]}" "$b/build/qwen35_prefill_batch_test" "$dense"
"${run[@]}" python3 -B tests/program/qwen4exp_batch_prefill_test.py --engine "$b/build/bin/halocline" --model "$sparse"
for series in batch bench; do
    for model in dense sparse; do
        pack=${!model}
        for arm in A1 B1 B2 A2; do
            case $arm in A*) root=$a ;; B*) root=$b ;; esac
            bin=$root/build/bin
            if [[ $series == batch ]]; then
                "${run[@]}" python3 -B "$prior/qwen-mixed/workload.py" "$model" "$bin/halocline" "$pack" "$profile" "$out/batch-$model-$arm"
                "${run[@]}" python3 -B "$here/solo.py" "$root" "$model" "$bin/halocline" "$pack" "$profile" "$out/solo-$model-$arm"
            else
                "${run[@]}" bash "$prior/qwen-prompt-batches/steps.sh" bench "$model" "$arm" "$bin" "$pack" "$out/bench-$model-$arm"
            fi
        done
    done
done
for model in dense sparse; do
    key=${model}_base
    for span in 0_32 32_66 66_100; do
        "${run[@]}" python3 -B "$here/packed.py" "$b/build/bin/halocline" "$model" "${!model}" "${!key}" \
            "$out/packed-$model-$span" "${span%_*}" "${span#*_}"
    done
    cat "$out/packed-$model-"{0_32,32_66,66_100}/rows.tsv >"$out/$model.tsv"
    python3 tools/ppl_gate.py --report "$out/$model.tsv"
    python3 tools/ppl_gate.py --diff "$prior/qwen-prompt-batches/$model-rows.tsv.xz" "$out/$model.tsv"
done
