#!/bin/bash
# #104 pilot: is a greedy loops run reproducible? Arms: unpinned (as the calibration ran) and pinned experts
# (--adapt-swaps 0 --expert-cache 3900, below the 5600-1661 slots auto leaves when KV takes its share). Each arm runs
# twice; 32,768 bucket, 2 chunks, seeds 0-1, 512 new tokens. Run inside a Berth lease.
set -u
G=/home/tcrypt/wt/halocline-gates-main
O=/var/tmp/halocline/gates-1213/pilot
export TMPDIR=/var/tmp/halocline/tmp-gates
mkdir -p $O $TMPDIR
PACK=/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
BASE=/data/models/halocline/kld-bases/depth-a3b/qwen4-35b-a3b-bf16-depth32768-w512-c8.kld
BIN=/home/tcrypt/halocline/releases/v0.5.1/bin/halocline
REF="--kv fp16 --ple-io ram --draft-vocab $G/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin"
run() { # name, extra flags
  echo "== $(date '+%F %T') $1" | tee -a $O/pilot.log
  /home/tcrypt/wt/halocline-gates/.venv/bin/python $G/tools/longctx/longctx_gate.py loops --profile qwen4-35b-a3b \
    --model $PACK --engine-bin $BIN --bases $BASE --chunks 2 --seeds 0-1 --max-new 512 --out $O/$1 $REF "${@:2}" \
    >> $O/pilot.log 2>&1
  echo "== $(date '+%F %T') $1 rc=$?" | tee -a $O/pilot.log
}
run unpinned-a
run unpinned-b
run pinned-a --adapt-swaps 0 --expert-cache 3900
run pinned-b --adapt-swaps 0 --expert-cache 3900
