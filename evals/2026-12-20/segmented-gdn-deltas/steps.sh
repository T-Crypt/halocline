#!/bin/bash
set -eu
# Run one phase under an exclusive GPU lease. Use absolute paths.
# Arguments: phase, reference checkout, candidate checkout, candidate build, pack, output directory.
here=$(dirname "$(realpath "$0")")
mkdir -p "$6"
cd "$6"
ref=$2/build/bin/halocline
new=$4/bin/halocline
common=(--gpu 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 --expert-profile "$2/data/profiles/qwen4exp-48x512.prof" --kv int8 --max-context 8192 --expert-cache 500 --prefill 4096 --resident-experts --resident-budget-gib 32)
spec=(--spec 8 --suffix-draft 0)
case $1 in
    parity)
        "$4/dec_commit_parity" --bench > commit.stdout
        "$4/dec_gdn_parity" --bench > gdn.stdout
        "$4/dec_gdn_parity" --a3b --bench > a3b.stdout
        ;;
    identity)
        python3 "$3/tools/greedy_identity.py" "$ref" "$new" --model "$5" --fixtures "$2/data/bench" --tokens 300 -- "${common[@]}" "${spec[@]}" > identity.stdout
        ;;
    natural|batch|solo)
        for key in REF0 NEW1 NEW2 REF3; do
            engine=$ref
            if [[ $key == NEW* ]]; then engine=$new; fi
            if [[ $key != REF0 ]]; then sleep 5; fi
            if [[ $1 == solo ]]; then
                "$engine-bench" --engine "$engine" --model "$5" --fixtures "$2/data/bench" -p 1024 -t conv --seed 7 -r 1 -o json --logs "$6/solo$key" -- "${common[@]}" --spec 0 > "solo$key.stdout"
            else
                if [[ $1 == natural ]]; then key=natural$key; fi
                python3 "$here/batch.py" "$key" "$2/data/bench/prose.ids" "$engine" --serve --model "$5" "${common[@]}" "${spec[@]}" --batch 8 --decode-timing > "$key.stdout"
                if [[ $key == naturalNEW1 ]]; then break; fi
            fi
        done
        if [[ $1 == batch ]]; then python3 "$here/check_batch.py" .; fi
        ;;
    *) exit 2 ;;
esac
