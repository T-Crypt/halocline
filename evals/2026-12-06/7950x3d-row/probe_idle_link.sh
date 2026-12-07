#!/bin/bash
# each case in a fresh process after the link idles back to Gen1
cd "$(dirname "$0")"
for c in "startup 256 4" "probe 64 6" "cold 1 6" "cold 4 6" "cold 16 6" "cold 64 6" "cold 256 4" "pageable 256 4"; do
  for rep in 1 2 3; do
    sleep 6; g0=$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader)
    out=$(./probe $c); echo "idle_gen=$g0 $out"
  done
done
