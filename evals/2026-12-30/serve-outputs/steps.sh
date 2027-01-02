#!/usr/bin/env bash
set -euo pipefail
here=evals/2026-12-30/serve-outputs
out=$1
mkdir "$out"
build/platform_file_write_test
c++ -std=c++20 -Wall -Wextra -Werror -Iinclude "$here/open_failure.cpp" build/libplatform.a -Wl,--wrap=fdopen -o "$out/probe"
"$out/probe" "$out"
python3 -B "$here/rows.py"
