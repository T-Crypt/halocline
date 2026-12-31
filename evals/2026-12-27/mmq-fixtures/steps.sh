#!/bin/sh
set -eu
before=$1/prefill_mmq_nvfp4_test
after=$2/prefill_mmq_nvfp4_test
sha256sum "$before" "$after"
rc=0
compute-sanitizer --tool memcheck --error-exitcode 99 "$before" --no-bench >before-memcheck.txt 2>&1 || rc=$?
test "$rc" = 99
grep -q 'Invalid __global__ read' before-memcheck.txt
gzip -n before-memcheck.txt
for tool in memcheck initcheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "$after" --no-bench >"$tool.txt" 2>&1
    grep -q 'parity: PASS' "$tool.txt"
    grep -q 'ERROR SUMMARY: 0 errors' "$tool.txt"
done
