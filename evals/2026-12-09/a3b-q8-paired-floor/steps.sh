#!/bin/bash
# Q8 against BF16 with the batch shape AND the expert placement matched (operator 2026-12-09, after R1).
# The 12-09 BF16 floor (evals/2026-12-09/a3b-bf16-same-weights) ran at --n-cpu-moe 40, the 12-07 Q8 arms at 26.
# With llama.cpp's op offload (GGML_OP_OFFLOAD_MIN_BATCH, default 32, ggml-cuda.cu:194 at fb8774a79) a batch of
# >= 32 tokens computes the CPU-resident experts on the GPU anyway, so the BF16 arms BZ/BB ran every expert on the
# GPU and only BN (--no-op-offload) ran them on the CPU. These Q8 arms repeat the BF16 arms' exact flags:
#   QZ  -b 8192 -ub 8192, the base's shape and placement: the Q8 weights are the only difference from the base
#   QB  -b 2048 -ub 2048: pairs with BF16 BB (0.016183)
#   QN  -b 8192 -ub 8192 --no-op-offload: experts on the CPU, pairs with BF16 BN (0.013585)
# BF16 at --n-cpu-moe 26 (the other way to pair) does not fit: 14 layers of BF16 experts are ~37 GB.
# Then, with no BF16 in the comparison (operator 12:55): Halocline at 4,600 slots, R1's exact flags and pinned
# placement, is scored against the llama.cpp base written from the same Q8 GGUF (12-07 arm L2; 12-07 arm H1 scored
# Halocline against it with auto placement, 0.021165). The weights
# are the same, so that KLD is the engine and kernel difference: it is the measurement. R1 4600-512 minus QZ is only
# a cross-check (KLD does not add along a chain); a disagreement above ~0.002 means the two error sources correlate.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd $D
export PATH=$HOME/.local/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
G=/data/models/halocline/gguf-src/qwen4-a3b-85a51187/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
KB=/data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld
LP=$HOME/wt/llama.cpp-b13001/build/bin/llama-perplexity            # fb8774a79, the build that wrote the base
log() { echo "== $(date '+%F %T') $*" | tee -a run.log; }
echo "ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641  $KB" | sha256sum -c || { log "base changed"; exit 2; }
lp() { local tag=$1; shift; log "llama $tag $*"
  timeout 2400 $LP -m "$G" -ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 40 -c 512 -t 16 \
    --kl-divergence-base $KB --kl-divergence "$@" > llama-$tag.txt 2>&1; log "$tag rc=$?"; }
lp QZ -b 8192 -ub 8192 --chunks 40   # 40: the same chunks as R1 and the Halocline arm below
lp QB -b 2048 -ub 2048 --chunks 20
lp QN -b 8192 -ub 8192 --chunks 20 --no-op-offload
# The same-weights Q8 base exists: evals/2026-12-07/a3b-q8kxl-same-weights arm L2 wrote it with these weights, this
# llama.cpp build, -b 8192 -ub 8192 (--n-cpu-moe 26, which at this batch size computes on the GPU as 40 does).
Q8B=/data/models/halocline/kld-bases/qwen4-35b-a3b-ud-q8kxl-llamacpp-fb8774a79-base.kld
echo "207b462b3c796192a8bc7a99733f48c519f94e784cec69665ed5a5a65cc3b113  $Q8B" | sha256sum -c || { log "Q8 base changed"; exit 2; }
H=/home/tcrypt/wt/halocline-gates
log "halocline 4600 slots against the llama.cpp Q8 base"
TMPDIR=/var/tmp/halocline/tmp-gates python3 $H/tools/ppl_gate.py --model /data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo \
  --base $Q8B --out $D/halo4600-vs-q8 --engine-bin /home/tcrypt/halocline/releases/gates-3ee64fa0/bin/halocline \
  --chunks 40 --t 3 --progress 0 --kv int8 --ple-io ram \
  --draft-vocab $H/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin --expert-cache 4600 \
  --prefill-cpu-share 0 > halo4600-vs-q8.txt 2>&1; log "halo4600-vs-q8 rc=$?"; tail -3 halo4600-vs-q8.txt | tee -a run.log
for f in llama-Q*.txt; do echo "$f"; grep -E "Mean    KLD|Same top p|Median  KLD|computing over" $f | sort -u; done > summary.txt
cat summary.txt; log done
