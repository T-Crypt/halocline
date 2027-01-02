#!/usr/bin/env bash
# Host evidence for evals/2027-01-01/mistral5-swap-reliability. Run from the repository root.
set -u
here=$(cd "$(dirname "$0")" && pwd)
git show 107ff0c6:src/models/mistral5/model.cpp > /tmp/main-model.cpp
python3 tests/models/mistral5/adapt_swap_test.py c++ > "$here/host/head.txt" 2>&1; echo "head rc=$?"
python3 tests/models/mistral5/adapt_swap_test.py c++ --base --resize-model /tmp/main-model.cpp > "$here/host/main.txt" 2>&1; echo "main rc=$?"
python3 evals/2027-01-01/mistral5-expert-placement/resize_host.py /var/tmp/halo-cuda/p135/nvidia/cu13/include > "$here/host/resize.txt" 2>&1; echo "resize rc=$?"
