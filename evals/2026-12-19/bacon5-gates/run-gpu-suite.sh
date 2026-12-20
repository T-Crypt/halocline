#!/usr/bin/env bash
# GPU ctest suite for one Halocline build tree built on omarchy at the same path.
# Usage: run-gpu-suite.sh TREE LABEL [CTEST ARGS...]
# Run it under a berth training lease so nothing else takes the card:
#   ~/.local/bin/berth train --as halocline-gates -- run-gpu-suite.sh TREE LABEL
set -u
TREE=$1; LABEL=$2; shift 2
LOG=/home/tcrypt/halo-gates/logs/$LABEL
mkdir -p "$LOG"
export LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export HALO_QWEN35_PACK=/data/models/halocline/packs/Qwen3.8-27B-UD-Q4_K_XL-vision.halo
unset CUDA_VISIBLE_DEVICES
{
  date -Is
  git -C "$TREE" log --oneline -1
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,power.limit,temperature.gpu --format=csv
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv
} > "$LOG/env.txt" 2>&1
cd "$TREE/build" || exit 2
ctest -L gpu -j 1 --output-on-failure --timeout 1800 "$@" > "$LOG/ctest.log" 2>&1
rc=$?
date -Is >> "$LOG/env.txt"
tail -40 "$LOG/ctest.log"
echo "ctest rc=$rc"
exit $rc
