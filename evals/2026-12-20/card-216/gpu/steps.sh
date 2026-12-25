#!/bin/bash
set -euo pipefail
# Run from the checkout under an exclusive GPU lease with a fresh output directory.
: "${BUILD:?build directory}" "${OUT:?fresh output directory}"
mkdir "$OUT"
for group in 0 1 2; do
    ctest --test-dir "$BUILD" -L gpu -j1 --no-tests=error --tests-from-file "$PWD/evals/2026-12-20/card-216/gpu/$group.names" \
        -V --output-junit "$OUT/$group.xml" > "$OUT/$group.log" 2>&1
done
