#!/bin/bash
set -eu
# Run one phase per exclusive GPU lease from the candidate source root.
# Supply the phase, both engines, the pack, the control checkout and a fresh output directory.
here=$(dirname "$(realpath "$0")")
phase=$1
ref=$2
new=$3
pack=$4
base=$5
out=$6
mkdir "$out"
case "$phase" in
    full)
        cd "$base"
        "$new" --serve --model "$pack" --spec 0 --expert-cache 500 --gpu-only-full --gpu 0 \
            --max-context 8192 --draft-log "$out/NEW.draft" </dev/null >"$out/NEW.out" 2>"$out/NEW.err"
        ;;
    greedy|auto)
        python3 -B "$here/normal.py" "$phase" "$ref" "$new" "$pack" "$base" "$out"
        ;;
    0|1|2)
        # Supply the strict build directory as argument seven.
        if [ "$phase" = 0 ]; then
            HALO_BIN="$7/bin/halocline" HALO_BENCH_BIN="$7/bin/halocline-bench" python3 -B -m unittest -v \
                tools.test_bench_flags tools.test_config_examples tools.test_bench_fixtures tools.test_serve_launcher \
                tools.test_tokenizer tools.test_greedy_identity tools.test_package_release tools.test_halo_card \
                tools.test_window_stats tools.test_kld_bootstrap tools.test_batch_identity tools.test_day0_config \
                >"$out/tools.out" 2>"$out/tools.err"
        fi
        ctest --test-dir "$7" -L gpu -j1 --no-tests=error --tests-from-file "$here/$phase/names" -V \
            --output-junit "$out/cases.xml" >"$out/suite.out" 2>"$out/suite.err"
        ;;
    *) exit 2 ;;
esac
