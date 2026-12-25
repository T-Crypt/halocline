#!/bin/bash
set -euo pipefail
# From the candidate root: phase, reference engine, candidate engine, pack, strict build, fresh output directory.
# Use absolute paths. Run prepare offline. Use a separate exclusive GPU lease for each other phase.
here=$(dirname "$(realpath "$0")")
ref=$2
new=$3
pack=$4
build=$5
out=$6
mkdir "$out"
common=(--gpu 0 --spec 7 --adapt-swaps 0 --expert-profile "$PWD/data/profiles/qwen4exp-48x512.prof" --kv int8 --expert-cache 5500 --prefill 4096 --resident-experts --max-context 32768)
case $1 in
    prepare)
        cmake -S . -B "$build" -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON \
            -DWERROR=ON -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python3)"
        ninja -C "$build" -j16
        CUDA_VISIBLE_DEVICES=-1 ctest --test-dir "$build" -L cpu --no-tests=error -j4 --output-on-failure --output-junit "$out/cpu.xml"
        python3 -B "$PWD/tests/models/qwen4exp/prefill/prefill_gather_schedule_test.py" "${CXX:-c++}" "$PWD"
        python3 -B "$here/probe.py" "$PWD" "$build" "$out"
        ;;
    0|1|2)
        if [[ $1 == 0 ]]; then
            # Argument seven is the output directory from prepare.
            "$7/streams" > "$out/probe.txt"
            HALO_BIN="$build/bin/halocline" HALO_BENCH_BIN="$build/bin/halocline-bench" python3 -B -m unittest -v \
                tools.test_bench_flags tools.test_config_examples tools.test_bench_fixtures tools.test_serve_launcher \
                tools.test_tokenizer tools.test_greedy_identity tools.test_package_release tools.test_halo_card \
                tools.test_window_stats tools.test_kld_bootstrap tools.test_batch_identity tools.test_day0_config \
                >"$out/tools.out" 2>"$out/tools.err"
        fi
        ctest --test-dir "$build" -L gpu -j1 --no-tests=error --tests-from-file "$here/$1/names" -V --output-junit "$out/cases.xml" > "$out/result"
        ;;
    identity)
        TMPDIR="$out" python3 -B tools/greedy_identity.py "$ref" "$new" --model "$pack" --tokens 300 -- "${common[@]}" > "$out/result"
        ;;
    cold)
        for key in A1 B1 B2 A2; do
            if [[ $key != A1 ]]; then sleep 5; fi
            deadline=$((SECONDS+15))
            until [[ $(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader) == '1, 16' ]]; do
                if ((SECONDS >= deadline)); then exit 1; fi
                sleep 1
            done
            if [[ $key == A* ]]; then engine=$ref; else engine=$new; fi
            mkdir "$out/$key"
            TMPDIR="$out/$key" "$(dirname "$ref")/halocline-bench" --engine "$engine" --model "$pack" \
                --fixtures data/bench -t conv -p 16384 -r 1 --seed 7 -o json --logs "$out/$key" -- "${common[@]}" \
                > "$out/$key/result" 2> "$out/$key/stderr"
        done
        ;;
    *) exit 2 ;;
esac
