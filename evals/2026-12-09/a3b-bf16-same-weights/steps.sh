#!/bin/bash
# The BF16 floor (Halocline #42; operator 2026-12-07 "book the bf16 floor run"). Originally Tue 2026-12-08 08:45-10:45,
# Berth halocline-kld-validate. MOVED (operator 2026-12-08) to Wed 2026-12-09 06:10-08:40, Berth b291 down + b292 run. BF16 GGUF (unsloth/Qwen4-35B-A3B-GGUF BF16 @ 85a51187) scored against its own base
# qwen4-35b-a3b-bf16-base.kld (recipe -b 8192 -ub 8192, wikitext-2, 100 x 512), as the 12-07 Q8 arms did:
#   BZ  the base's batch shape, chunks 1-16: the zero control (expected 0)
#   BB  -b 2048 -ub 2048, 20 chunks: another batch shape for every chunk
#   BN  --no-op-offload, 20 chunks: the CPU's experts computed on the CPU
# Then the BF16 GGUF (scratch, 113 GB) is deleted so no later engine start fights its page cache (2026-12-04 rule).
set -u
D=.; cd $D
export PATH=$HOME/.local/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
GD=BF16
KB=qwen4-35b-a3b-bf16-base.kld
LP=llama.cpp-fb8774a79/build/bin/llama-perplexity            # fb8774a79, the build that wrote the base
END=$(date -d '08:35' +%s)
log() { echo "== $(date '+%F %T') $*"; }
fits() { [ $(( END - $(date +%s) )) -ge $1 ] || { log "SKIP $2: needs $1 s"; return 1; }; }
G=$(/bin/ls $GD/*-00001-of-*.gguf 2>/dev/null | head -1)
[ -n "$G" ] || { log "no BF16 GGUF in $GD"; exit 2; }
echo "ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641  $KB" | sha256sum -c || { log "base changed"; exit 2; }
(while sleep 10; do echo "$(date +%T) $(free -m | awk '/Mem:/{print "used",$3,"avail",$7}') vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; done) > mem.log & MP=$!
lp() { local tag=$1 to=$2; shift 2; log "llama $tag"
  timeout $to $LP -m "$G" -ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 40 -c 512 -t 16 \
    --kl-divergence-base $KB --kl-divergence "$@" > llama-$tag.txt 2>&1; echo "$tag rc=$?"; }
fits 1500 BZ && lp BZ 1800 -b 8192 -ub 8192 --chunks 16
fits 1800 BB && lp BB 2400 -b 2048 -ub 2048 --chunks 20
fits 1500 BN && lp BN 2400 -b 8192 -ub 8192 --chunks 20 --no-op-offload
kill $MP
for f in llama-B*.txt; do echo "$f"; grep -E "Mean    KLD|Same top p|Median  KLD|computing over" $f | sort -u; done > summary.txt
echo "RAM avail min MiB $(awk '{print $5}' mem.log | sort -n | head -1)" >> summary.txt
rm -rf "$GD" .cache/huggingface/download/BF16 && log "BF16 GGUF deleted"
cat summary.txt; log done
