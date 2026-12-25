#!/bin/bash
set -eu
# Run one phase under an exclusive GPU lease. Use absolute paths.
# Arguments: phase, reference checkout, candidate checkout, candidate build, pack, output directory.
here=$(dirname "$(realpath "$0")")
mkdir -p "$6"
cd "$6"
ref=$2/build/bin/halocline
new=$4/bin/halocline
common=(--gpu 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 --expert-profile "$2/data/profiles/qwen4exp-48x512.prof" --kv int8 --max-context 8192 --prefill 4096 --resident-experts)
spec=(--spec 8 --suffix-draft 0)
case $1 in
    identity)
        python3 "$3/tools/greedy_identity.py" "$ref" "$new" --model "$5" --fixtures "$2/data/bench" --tokens 300 -- "${common[@]}" --expert-cache 5500 "${spec[@]}" > identity.stdout
        ;;
    natural|batch)
        pause=12
        if [[ $1 == natural ]]; then pause=5; fi
        for key in REF0 NEW1 NEW2 REF3; do
            engine=$ref
            if [[ $key == NEW* ]]; then engine=$new; fi
            if [[ $key != REF0 ]]; then sleep "$pause"; fi
            if [[ $1 == natural ]]; then key=natural$key; fi
            python3 "$here/batch.py" "$key" "$2/data/bench/prose.ids" "$engine" --serve --model "$5" "${common[@]}" "${spec[@]}" --expert-cache 4900 --batch 8 --decode-timing > "$key.stdout"
            if [[ $key == naturalNEW1 ]]; then break; fi
        done
        if [[ $1 == batch ]]; then python3 "$here/compare.py" .; fi
        ;;
    *) exit 2 ;;
esac
