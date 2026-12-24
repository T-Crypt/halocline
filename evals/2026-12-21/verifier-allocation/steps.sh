#!/bin/bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
driver=branches/halo-mistral/evals/2026-12-19/verifier-staging/run_card_coverage.py
out=$2
case $1 in
    prepare)
        mkdir "$out"
        python3 -B "$here/control.py" "$driver"
        cmake -S . -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
        ninja -C "$out/build" halocline
        python3 -B "$here/build_probe.py" "$out/build" "$out/diagnostic"
        ;;
    card)
        case $4 in proxy|no-proxy) ;; *) exit 2 ;; esac
        python3 -B "$driver" "$out/diagnostic/halocline" --model "$3" --expect-head "$4" \
            --tokens 16 --prompts prose,conv --log-dir "$out/$4" --report "$out/$4/report.json"
        ;;
    *) exit 2 ;;
esac
