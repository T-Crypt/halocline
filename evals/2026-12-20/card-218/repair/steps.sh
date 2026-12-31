#!/bin/bash
set -euo pipefail
# Supply the phase and absolute paths: base checkout, candidate checkout, pack, fresh work directory.
# Use Python with requirements-test.txt. Prepare offline. Run each GPU phase under its own exclusive lease.
here=$(dirname "$(realpath "$0")")
work=$5
build=$work/default
ref=$work/base/bin/halocline
new=$work/candidate/bin/halocline
fixtures=$2/data/bench
common=(--gpu 0 --spec 8 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 --expert-profile "$2/data/profiles/qwen4exp-40x256.prof" --kv int8 --expert-cache 5000 --prefill 4096 --resident-experts --resident-budget-gib 16 --suffix-draft 0)
case $1 in
    prepare)
        mkdir "$work"
        flags=(-G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DWERROR=ON -DPython3_EXECUTABLE="$(command -v python3)")
        cmake -S "$3" -B "$build" "${flags[@]}"
        ninja -C "$build" -j16
        ctest --test-dir "$build" -L gpu --show-only=json-v1 | python3 -c 'import json,sys; json.dump(json.load(sys.stdin)["tests"], sys.stdout)' > "$work/selection.json"
        cmake -S "$2" -B "$work/base" "${flags[@]}" -DHALO_MODELS=qwen4exp
        ninja -C "$work/base" -j16 halocline halocline-bench
        cmake -S "$3" -B "$work/candidate" "${flags[@]}" -DHALO_MODELS=qwen4exp
        ninja -C "$work/candidate" -j16 halocline
        ;;
    0|1|2)
        mkdir "$work/$1"
        ctest --test-dir "$build" -L gpu -j1 --no-tests=error --tests-from-file "$here/$1/names" -V --output-junit "$work/$1/cases.xml" > "$work/$1/result"
        ;;
    identity)
        mkdir "$work/identity"
        TMPDIR=$work/identity python3 "$3/tools/greedy_identity.py" "$ref" "$new" --model "$4" --fixtures "$fixtures" --tokens 300 -- "${common[@]}" --max-context 8192 > "$work/identity/result"
        ;;
    draft|cold)
        if [[ $1 == draft ]]; then keys=(REF0 NEW1); else keys=(A1 B1 B2 A2); fi
        mkdir "$work/$1"
        for key in "${keys[@]}"; do
            if [[ $key != "${keys[0]}" ]]; then sleep 10; fi
            deadline=$((SECONDS+15))
            until [[ $(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader) == '1, 16' ]]; do
                (( SECONDS < deadline )) || exit 1
                sleep 1
            done
            engine=$ref
            if [[ $key == NEW1 || $key == B* ]]; then engine=$new; fi
            dir=$work/$1/$key
            mkdir "$dir"
            cat /proc/loadavg > "$dir/load"
            if [[ $1 == draft ]]; then
                python3 "$here/draft.py" "$fixtures/prefill.ids" "$engine" --serve --model "$4" "${common[@]}" --max-context 8192 > "$dir/result" 2> "$dir/stderr"
            else
                "$work/base/bin/halocline-bench" --engine "$engine" --model "$4" --fixtures "$fixtures" -t conv -p 16384 -r 1 --seed 43 -o json --logs "$dir" -- "${common[@]}" --max-context 32768 > "$dir/result" 2> "$dir/stderr"
            fi
        done
        ;;
    *) exit 2 ;;
esac
