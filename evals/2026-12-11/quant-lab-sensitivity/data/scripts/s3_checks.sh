#!/usr/bin/env bash
# G4 S3: BF16 shards scored against the Q8_0 domain bases, 16 chunks, security+code.
# Run alone (no other batch job): Berth drained this step once when the S2 jobs queued.
set -euo pipefail
cd "$(dirname "$0")/.."

export BERTH_PRIORITY=batch BERTH_NEEDS_MIB=22000 BERTH_WAIT=15m0s BERTH_AS=quantlab-g4-s3

P=berth-bin/llama-perplexity
BF=/data/models/qwen4-base/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf
CD=calibration/qwen4-35b-a3b-base-B
K=results/qwen4-35b-a3b-base
SUM=logs/g4-s3-summary.txt
: > "$SUM"

for d in security code; do
  log="logs/g4-S3-$d.log"
  echo "[run] S3 $d chunks=16 b=2048" | tee -a "$SUM"
  "$P" -m "$BF" -f "$CD/eval-$d.txt" --kl-divergence-base "$K/kldbase-B-$d.bin" \
    --kl-divergence -c 512 --chunks 16 -b 2048 -ub 2048 -ngl 99 -t 16 \
    --n-cpu-moe 40 -fa on -ot per_layer_token_embd=CPU > "$log" 2>&1
  m=$(grep -m1 -E '^Mean +KLD:' "$log" | awk '{print $3}')
  x=$(grep -m1 -E '^Maximum KLD:' "$log" | awk '{print $3}')
  p=$(grep -m1 -E '^Same top p:' "$log" | awk '{print $4}')
  printf 'S3  %-8s mean=%s max=%s same_top=%s%%\n' "$d" "${m:-MISSING}" "${x:-MISSING}" "${p:-MISSING}" | tee -a "$SUM"
done
echo S3_DONE | tee -a "$SUM"
