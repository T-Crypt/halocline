#!/usr/bin/env bash
# Host checks for evals/2027-01-01/mistral5-water-column. Run from the repository root.
set -u
PY=${PYTHON:-/home/tcrypt/.venvs/halo/bin/python3}
B=${1:-/mnt/build/rc062}
E=evals/2027-01-01/mistral5-water-column
"$B/telemetry_m5_test" > "$E/host/telemetry_m5_test.txt" 2>&1; echo "telemetry_m5_test rc=$?"
"$B/telemetry_shm_test" > "$E/host/telemetry_shm_test.txt" 2>&1; echo "telemetry_shm_test rc=$?"
tools/check_platform_boundary.sh > "$E/host/platform-boundary.txt" 2>&1; echo "platform rc=$?"
TMPDIR=/var/tmp "$PY" -m unittest console.tests.test_console -q > "$E/console-tests.txt" 2>&1; echo "console rc=$?"
TMPDIR=/var/tmp "$PY" -m unittest discover -s tools/convert -p 'test_*.py' -q > "$E/converter-tests.txt" 2>&1; echo "convert rc=$?"
TMPDIR=/var/tmp "$PY" -m unittest discover -s serve/tests -t . -q > "$E/server-suite.txt" 2>&1; echo "server rc=$?"
TMPDIR=/dev/shm/rc062-ctest ctest --test-dir "$B" -L cpu -j 6 --output-on-failure > "$E/ctest-cpu.txt" 2>&1; echo "ctest rc=$?"
TMPDIR=/var/tmp PYTHON="$PY" tools/verify.sh "$B" > "$E/verify.txt" 2>&1; echo "verify rc=$?"
