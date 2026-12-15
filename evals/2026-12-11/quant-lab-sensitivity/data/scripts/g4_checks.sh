#!/usr/bin/env bash
# G4 self-checks for base Qwen4-35B-A3B phase 2 (handoff section 6).
# Run after step 3 writes the five domain bases. Batch Berth lease, not pinned.
# Locked domain shape is -b 2048 -ub 2048 (F3 fallback: the Q8_0 OOMs at 8192).
# S1: Q8_0 vs its own bases, 16 chunks per domain. Pass = mean KLD 0.000000 at six
#     decimals and same top-1 >= 99.9% on every domain. Max KLD is recorded but is not a
#     pass condition: the BF16 self-check on 2026-12-09 read mean 0, max 0.000058.
# S2: Q8_0 vs its bases with one arithmetic change (-b 1024), 20 chunks, security+code.
# S3: BF16 shards vs the Q8_0 bases, 16 chunks, security+code, --n-cpu-moe 40.
set -euo pipefail
cd "$(dirname "$0")/.."

# One copy at a time: the 4h watch and a manual start may race.
mkdir -p logs
exec 8>logs/g4-checks.lock
flock -n 8 || { echo "g4_checks.sh is already running"; exit 0; }

export BERTH_PRIORITY=batch BERTH_NEEDS_MIB=22000 BERTH_WAIT=15m0s BERTH_AS=quantlab-g4

P=berth-bin/llama-perplexity
Q8=/data/models/qwen4-base/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
BF=/data/models/qwen4-base/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf
CD=calibration/qwen4-35b-a3b-base-B
K=results/qwen4-35b-a3b-base
OUT=logs/g4-checks.log
SUM=logs/g4-summary.txt
S1V=logs/g4-s1-values.txt

mkdir -p logs
: > "$OUT": > "$SUM"
: > "$S1V"

run_one() { # tag model domain chunks batch ncpu
  local tag=$1 model=$2 dom=$3 ch=$4 b=$5 n=$6
  local log="logs/g4-$tag-$dom.log"
  echo "=== $tag $dom chunks=$ch b=$b ===" | tee -a "$OUT"
  "$P" -m "$model" -f "$CD/eval-$dom.txt" --kl-divergence-base "$K/kldbase-B-$dom.bin" \
    --kl-divergence -c 512 --chunks "$ch" -b "$b" -ub "$b" -ngl 99 -t 16 \
    --n-cpu-moe "$n" -fa on -ot per_layer_token_embd=CPU > "$log" 2>&1
  local m s p x
  m=$(grep -m1 -E '^Mean +KLD:' "$log" | awk '{print $3}')
  s=$(grep -m1 -E '^Mean +KLD:' "$log" | awk '{print $5}')
  p=$(grep -m1 -E '^Same top p:' "$log" | awk '{print $4}')
  x=$(grep -m1 -E '^Maximum KLD:' "$log" | awk '{print $3}')
  printf '%-3s %-8s chunks=%-2s b=%-4s mean=%s se=%s max=%s same_top=%s%%\n' \
    "$tag" "$dom" "$ch" "$b" "${m:-MISSING}" "${s:-MISSING}" "${x:-MISSING}" "${p:-MISSING}" | tee -a "$SUM"
  if [ "$tag" = "S1" ]; then printf '%s %s\n' "${m:-MISSING}" "${p:-MISSING}" >> "$S1V"; fi
}

for d in security code agentic systems general; do run_one S1 "$Q8" "$d" 16 2048 24; done
for d in security code; do run_one S2 "$Q8" "$d" 20 1024 24; done
for d in security code; do run_one S3 "$BF" "$d" 16 2048 40; done

awk 'BEGIN { bad = 0 }
  { if ($1 !~ /^-?[0-9]+(\.[0-9]+)?$/ || $2 !~ /^-?[0-9]+(\.[0-9]+)?$/) bad = 1;
    else if (($1 + 0) != 0 || ($2 + 0) < 99.9) bad = 1 }
  END { if (bad) print "S1 FAIL: mean must be 0.000000 and same top-1 >= 99.9% on all five domains";
        else print "S1 PASS: mean 0.000000 and same top-1 >= 99.9% on all five domains (max KLD is not gated)" }' \
  "$S1V" | tee -a "$SUM"

echo "G4_CHECKS_DONE" | tee -a "$SUM"
