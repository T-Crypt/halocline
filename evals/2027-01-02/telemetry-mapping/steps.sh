#!/usr/bin/env bash
set -euo pipefail
tools/check_platform_boundary.sh
ctest --test-dir build -R '^telemetry_shm_test$' -V --no-tests=error
python3 -B -m unittest -v console.tests.test_console.TelemetryDeltaCase
python3 -B "$(dirname "$0")/check.py"
