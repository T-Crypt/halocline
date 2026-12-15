#!/usr/bin/env bash
# Five-domain S2 floors (operator note 2026-12-10): one arithmetic change from the locked
# 2048 shape (-b 1024 -ub 1024), 20 chunks per domain, Q8_0 vs its own bases.
# Reuses the G4 S2 logs for security and code; runs the other three. Results go to
# logs/s2-summary.txt. These are floor bands for the 2b chart, NOT the G5 threshold.
set -euo pipefail
cd "$(dirname "$0")/.."

export BERTH_PRIORITY=batch BERTH_NEEDS_MIB=22000 BERTH_WAIT=15m0s BERTH_AS=quantlab-s2

P=berth-bin/llama-perplexity
Q8=/data/models/qwen4-base/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
CD=calibration/qwen4-35b-a3b-base-B
K=results/qwen4-35b-a3b-base

for d in security code agentic systems general; do
  log="logs/g4-S2-$d.log"
  if [ -s "$log" ]; then
    echo "[reuse] $d"
    continue
  fi
  echo "[run] S2 $d chunks=20 b=1024"
  "$P" -m "$Q8" -f "$CD/eval-$d.txt" --kl-divergence-base "$K/kldbase-B-$d.bin" \
    --kl-divergence -c 512 --chunks 20 -b 1024 -ub 1024 -ngl 99 -t 16 \
    --n-cpu-moe 24 -fa on -ot per_layer_token_embd=CPU > "$log" 2>&1
done

: > logs/s2-summary.txt
for d in security code agentic systems general; do
  log="logs/g4-S2-$d.log"
  m=$(grep -m1 -E '^Mean +KLD:' "$log" | awk '{print $3}')
  p=$(grep -m1 -E '^Same top p:' "$log" | awk '{print $4}')
  printf '%-8s %s %s\n' "$d" "${m:-MISSING}" "${p:-MISSING}" | tee -a logs/s2-summary.txt
done
echo S2_ALL_DONE | tee -a logs/s2-summary.txt
