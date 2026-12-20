#!/usr/bin/env bash
# Greedy identity between two build trees on one or more packs.
# Usage: run-identity.sh REF_TREE NEW_TREE LABEL PACK [PACK ...]
# Run under a berth training lease.
set -u
REF=$1; NEW=$2; LABEL=$3; shift 3
OUT=/home/tcrypt/halo-gates/logs/$LABEL
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset CUDA_VISIBLE_DEVICES
bin() { [ -x "$1/build/bin/halocline" ] && echo "$1/build/bin/halocline" || echo "$1/bin/halocline"; }
rc=0
for PACK in "$@"; do
  name=$(basename "$PACK" .halo)
  echo "$(date +%T) $name" >> "$OUT/env.txt"
  T=$NEW/tools; [ -f "$T/greedy_identity.py" ] || T=/home/tcrypt/halo-gates/main-4275fc5/tools
  python3 "$T/greedy_identity.py" "$(bin "$REF")" "$(bin "$NEW")" --model "$PACK" ${IDENTITY_ARGS:+-- $IDENTITY_ARGS} > "$OUT/$name.txt" 2>&1
  r=$?; [ $r -ne 0 ] && rc=1
  echo "$name rc=$r: $(tail -1 "$OUT/$name.txt")"
done
exit $rc
