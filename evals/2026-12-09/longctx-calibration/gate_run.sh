#!/bin/bash
# One calibration run of tools/longctx on main for one model (docs/longctx-gates.md, "Calibrating the provisional
# limits"). Run 1 and run 2 differ only where the calibration asks them to:
#   run 1: invariance at widths 1,3,8 on the served KV (its T=3 rows are the depth-KLD baseline; T=1 against T=3 is the
#          arithmetic noise floor), loops on the reference KV with seeds 0-3, RULER on the reference KV with seed 0
#   run 2: kld at T=3 on the served KV again (run-to-run), loops seeds 4-7, RULER seed 1
# usage: gate_run.sh MODEL_KEY RUN   (MODEL_KEY: a3b | 27b | flash; RUN: 1 | 2)
# Run inside a Berth lease. Every engine call is main's build at $G/build/bin/halocline.
set -eu
KEY=$1; RUN=$2
G=/home/tcrypt/wt/halocline-gates
HERE=$G/evals/2026-12-09/longctx-calibration
O=${O_ROOT:-/var/tmp/halocline/gates-1209/runs}/$KEY/run$RUN
GATE="$G/.venv/bin/python $G/tools/longctx/longctx_gate.py"
export TMPDIR=/var/tmp/halocline/tmp-gates
case $KEY in
  a3b)
    PROF=qwen4-35b-a3b
    PACK=/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
    BASES=$(ls /data/models/halocline/kld-bases/depth-a3b/qwen4-35b-a3b-bf16-depth{32768,131072,261616}-w512-c8.kld)
    TOK=/data/models/halocline/gguf-src/qwen4-a3b-85a51187/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
    COMMON="--ple-io ram --draft-vocab $G/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin"
    SERVED="--kv int8 $COMMON"; REF="--kv fp16 $COMMON" ;;
  27b)
    PROF=qwen4-27b
    PACK=/data/models/halocline/packs/Qwen3.8-27B-UD-Q4_K_XL-vision.halo
    BASES=$(ls /data/models/halocline/kld-bases/depth-27b/qwen38-27b-bf16-depth{32768,65536,140288,174080,261616}-w512-c8.kld)
    TOK=/data/models/halocline/bf16-src/qwen38-27b-4af51b35/BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf
    COMMON=""
    SERVED="--long-context"; REF="--kv int8 --kv-resident 131072" ;;
  flash)
    PROF=qwen4-flash
    PACK=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo
    BASES=$(ls /data/models/halocline/kld-bases/depth-flash/qfn-ud-iq4xs-depth{32768,131072,261616}-w512-c8.kld)
    TOK=${FLASH_TOK:?the Flash GGUF first shard}
    COMMON="--ple-io ram"
    SERVED="--kv int8 $COMMON"; REF="--kv fp16 $COMMON" ;;
  *) echo "unknown model $KEY"; exit 2 ;;
esac
P="--profile $PROF --model $PACK --engine-bin /home/tcrypt/halocline/releases/gates-3ee64fa0/bin/halocline"
mkdir -p $O
echo "== $(date '+%F %T') $KEY run $RUN: $(git -C $G rev-parse HEAD), bin $(sha256sum /home/tcrypt/halocline/releases/gates-3ee64fa0/bin/halocline | cut -c1-16)" | tee -a $O/run.log
nvidia-smi --query-gpu=name,power.limit --format=csv,noheader | tee -a $O/run.log
step() {
  echo "== $(date '+%F %T') $*" | tee -a $O/run.log
  local rc=0
  "$@" >> $O/run.log 2>&1 || rc=$?
  echo "== $(date '+%F %T') rc=$rc" | tee -a $O/run.log
  return $rc
}
if [ "$RUN" = 1 ]; then
  step $GATE invariance $P --bases $BASES --widths 1,3,8 --out $O/inv $SERVED
  step $GATE loops $P --bases $BASES --seeds 0-3 --max-new 2048 --out $O/loops-ref $REF
  step $GATE ruler $P --tokenizer $TOK --seed 0 --out $O/ruler-ref $REF
else
  step $GATE kld $P --bases $BASES --t 3 --out $O/kld $SERVED
  step $GATE loops $P --bases $BASES --seeds 4-7 --max-new 2048 --out $O/loops-ref $REF
  step $GATE ruler $P --tokenizer $TOK --seed 1 --out $O/ruler-ref $REF
fi
echo "== $(date '+%F %T') $KEY run $RUN done" | tee -a $O/run.log
