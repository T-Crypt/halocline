#!/bin/bash
# The five profile-B domain bases and their checks (quant-lab phase 2, 2026-12-10).
# The bases were written by step 3 of quant-lab's scripts/run_phase2_qwen4.sh with --chunks 64 -b 2048 -ub 2048;
# this script reproduces the S1 self-check (writer's shape, 16 chunks) and the S2 floor (arithmetic changed, 20 chunks).
# Build: llama.cpp fb8774a79, the build that wrote the bases. Berth batch lease.
set -u
M=/data/models/qwen4-base/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
K=/data/quant-lab/calibration/qwen4-35b-a3b-base-B
R=/data/quant-lab/results/qwen4-35b-a3b-base
LP=llama.cpp-fb8774a79/build/bin/llama-perplexity
ARGS="-c 512 -ngl 99 -t 16 --n-cpu-moe 24 -fa on -ot per_layer_token_embd=CPU"
for d in security code agentic systems general; do
  # S1: the base's own shape; mean KLD 0 at six decimals
  $LP -m $M -f $K/eval-$d.txt --kl-divergence-base $R/kldbase-B-$d.bin $ARGS --chunks 16 -b 2048 -ub 2048 \
    > g4-S1-$d.log 2>&1
  # S2: only the arithmetic changed; the floor
  $LP -m $M -f $K/eval-$d.txt --kl-divergence-base $R/kldbase-B-$d.bin $ARGS --chunks 20 -b 1024 -ub 1024 \
    > g4-S2-$d.log 2>&1
done
