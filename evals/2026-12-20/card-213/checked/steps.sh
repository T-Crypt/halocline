#!/bin/bash
set -eu
# Supply the phase and absolute paths: base source, candidate source, pack, work directory.
# Use existing Release sm_89 qwen4exp builds in each checkout's build/ directory.
# Prepare offline. Run each other phase in a separate exclusive GPU lease.
here=$(dirname "$(realpath "$0")")
cd "$3"
work=$5
gpu=$work/gpu
common=(--gpu 0 --adapt-swaps 0 --expert-profile "$3/data/profiles/qwen4exp-48x512.prof" --kv int8 --expert-cache 5500 --resident-experts --max-context 32768)
case $1 in
    prepare)
        mkdir "$work"
        cmake -S . -B "$gpu" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DWERROR=ON -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$(command -v python3)"
        mapfile -t targets < "$here/targets"
        ninja -C "$gpu" -j16 "${targets[@]}"
        ctest --test-dir "$gpu" -L gpu --show-only=json-v1 | python3 -c 'import json,sys; json.dump(json.load(sys.stdin)["tests"], sys.stdout)' > "$work/selection.json"
        mkdir "$work/layout"
        gzip -dc "$here/layout/cases.xml.gz" > "$work/layout/cases.xml"
        python3 "$here/probe.py" "$2" "$work/ref"
        python3 "$here/probe.py" "$3" "$work/new"
        ;;
    0|1|2)
        mkdir "$work/$1"
        cp "$here/$1/names" "$work/$1/"
        ctest --test-dir "$gpu" -L gpu -j1 --no-tests=error --tests-from-file "$here/$1/names" -V --output-junit "$work/$1/cases.xml" > "$work/$1/result"
        ;;
    order|cold)
        if [[ $1 == order ]]; then keys=(base none some off); else keys=(A1 B1 B2 A2); fi
        mkdir "$work/$1"
        for key in "${keys[@]}"; do
            if [[ $key != "${keys[0]}" ]]; then sleep 10; fi
            deadline=$((SECONDS+15))
            until [[ $(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader) == '1, 16' ]]; do
                (( SECONDS < deadline )) || exit 1
                sleep 1
            done
            dir=$work/$1/$key
            mkdir "$dir"
            cat /proc/loadavg > "$dir/load"
            if [[ $1 == order ]]; then
                engine=$work/new/halocline
                case $key in
                    base) engine=$work/ref/halocline; share=0.0001 ;;
                    none) share=0.0001 ;;
                    some) share=0.25 ;;
                    off) share=0 ;;
                esac
                "$engine" --model "$4" --tokens-file data/bench/struct.ids --max-new 1 --greedy "${common[@]}" --spec 7 --prefill 64 --prefill-cpu-share "$share" > "$dir/result" 2> "$dir/stderr"
            else
                engine=$2/build/bin/halocline
                if [[ $key == B* ]]; then engine=$3/build/bin/halocline; fi
                "$2/build/bin/halocline-bench" --engine "$engine" --model "$4" --fixtures data/bench -t conv -p 16384 -r 1 --seed 7 -o json --logs "$dir" -- "${common[@]}" --spec 7 --prefill 4096 > "$dir/result" 2> "$dir/stderr"
            fi
        done
        ;;
    *) exit 2 ;;
esac
