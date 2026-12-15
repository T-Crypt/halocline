#!/bin/bash
# One calibration run of tools/longctx on public main for one model (docs/longctx-gates.md, "Calibrating the
# provisional limits", as changed by PR #105). Run 1 and run 2 are the same commands except the KLD arm:
#   run 1: invariance at widths 1,3,8 on the served KV (T=3 rows: the depth-KLD baseline; T=1 against T=3: the
#          arithmetic floor), loops and RULER on the reference KV
#   run 2: kld at T=3 on the served KV (run to run), loops and RULER again with the same seeds
# Loops: greedy, seeds 0-1 (greedy ignores the seed; the second seed checks that inside one run). On a sparse model
# loops and RULER pin the experts: --expert-cache M from probe_m (auto's pick minus what it lends to KV, minus 64).
# usage: gate_run.sh MODEL_KEY RUN   (a3b | 27b | flash; 1 | 2). Run inside a Berth lease.
set -eu
KEY=$1; RUN=$2
T=/home/tcrypt/wt/halocline-gates-tools          # tools: PR #105 (longctx/pin-experts)
OLD=/home/tcrypt/wt/halocline-gates              # tools at 3ee64fa0: their loops still take --expert-cache auto (probe)
PY=/home/tcrypt/wt/halocline-gates/.venv/bin/python
BIN=$(ls -d /home/tcrypt/halocline/releases/gates-4fdc1a95)/bin/halocline
O=/var/tmp/halocline/gates-1213/runs/$KEY/run$RUN
export TMPDIR=/var/tmp/halocline/tmp-gates
mkdir -p $TMPDIR
case $KEY in
  a3b)
    PROF=qwen4-35b-a3b
    PACK=/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
    BASES=$(ls /data/models/halocline/kld-bases/depth-a3b/qwen4-35b-a3b-bf16-depth{32768,131072,261616}-w512-c8.kld)
    TOK=/data/models/halocline/gguf-src/qwen4-a3b-85a51187/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
    COMMON="--ple-io ram --draft-vocab $T/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin"
    SERVED="--kv int8 $COMMON"; REF="--kv fp16 $COMMON"; SPARSE=1 ;;
  27b)
    PROF=qwen4-27b
    PACK=/data/models/halocline/packs/Qwen3.8-27B-UD-Q4_K_XL-vision.halo
    BASES=$(ls /data/models/halocline/kld-bases/depth-27b/qwen3.8-27b-bf16-depth{32768,65536,140288,174080,261616}-w512-c8.kld)
    TOK=/data/models/halocline/bf16-src/qwen38-27b-4af51b35/BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf
    SERVED="--long-context"; REF="--kv int8 --kv-resident 98304"; SPARSE=0 ;;   # 131072 is 144 MiB short at 262,144 cells (2026-12-13)
  flash)
    PROF=qwen4-flash
    PACK=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo
    BASES=$(ls /data/models/halocline/kld-bases/depth-flash/qfn-ud-iq4xs-depth{32768,131072,261616}-w512-c8.kld)
    TOK=/mnt/models/halocline/gguf-src/qfn-ud-iq4xs/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
    COMMON="--ple-io ram"
    SERVED="--kv int8 $COMMON"; REF="--kv fp16 $COMMON"; SPARSE=1 ;;
  *) echo "unknown model $KEY"; exit 2 ;;
esac
P="--profile $PROF --model $PACK --engine-bin $BIN"
mkdir -p $O
echo "== $(date '+%F %T') $KEY run $RUN: tools $(git -C $T rev-parse HEAD), bin $(sha256sum $BIN | cut -c1-16) ($(cat $(dirname $BIN)/../RELEASE.txt))" | tee -a $O/run.log
nvidia-smi --query-gpu=name,power.limit --format=csv,noheader | tee -a $O/run.log
step() {
  # an arm whose output directory holds a .done marker finished on an earlier try: skip it
  local out=""; local prev=""
  for x in "$@"; do [ "$prev" = "--out" ] && out=$x; prev=$x; done
  if [ -n "$out" ] && [ -e "$out/.done" ]; then echo "== skip (done) $out" | tee -a $O/run.log; return 0; fi
  [ -n "$out" ] && rm -rf "$out"
  echo "== $(date '+%F %T') $*" | tee -a $O/run.log
  local rc=0
  "$@" >> $O/run.log 2>&1 || rc=$?
  echo "== $(date '+%F %T') rc=$rc" | tee -a $O/run.log
  [ $rc -eq 0 ] && [ -n "$out" ] && touch "$out/.done"
  return $rc
}
PIN=""
if [ $SPARSE = 1 ]; then
  # The engine at the deepest base's context and the reference KV, no prompts: read auto's slots and the KV loan.
  M_FILE=/var/tmp/halocline/gates-1213/runs/$KEY/expert-cache-m
  if [ ! -s $M_FILE ]; then
    step $PY $OLD/tools/longctx/longctx_gate.py loops $P --bases $(printf '%s\n' $BASES | sort -V | tail -1) --chunks 0 \
      --seeds 0 --max-new 2048 --out $O/probe-m $REF
    auto=$(grep -o -E 'expert cache auto: .* -> [0-9]+ slots' $O/probe-m/engine.log | grep -o -E '[0-9]+ slots' | head -1 | cut -d' ' -f1)
    lent=$(grep -o -E "expert cache's last [0-9]+ slots" $O/probe-m/engine.log | grep -o -E '[0-9]+' | head -1)
    [ -n "$auto" ] && [ -n "${lent:-}" ] || { echo "probe: no auto/lent line"; exit 1; }
    echo $((auto - lent - 64)) > $M_FILE
    echo "probe: auto $auto, lent $lent -> M $(cat $M_FILE)" | tee -a $O/run.log
  fi
  PIN="--expert-cache $(cat $M_FILE)"
fi
# Preflight (2026-12-13, after the 27B loops arm failed on VRAM 3 h into stage 55): start the engine once with every
# arm's exact flags on a tiny job before any long arm runs. A flag the engine refuses or a KV that does not fit shows
# up in minutes, not after the arms before it.
DEEP=$(printf '%s\n' $BASES | sort -V | tail -1)
PF=$O/preflight
if [ ! -e $PF/.done ]; then
  rm -rf $PF; mkdir -p $PF
  step $PY $T/tools/longctx/longctx_gate.py loops $P --bases $DEEP --chunks 1 \
    --seeds 0 --max-new 16 --out $PF/loops $REF $PIN || { echo "PREFLIGHT FAILED: loops/ruler flags"; exit 3; }
  if [ "${SKIP_KLD:-0}" != 1 ]; then
    # the deepest base at the widest window: the largest context and verify width the KLD arms will ask for
    step $PY $T/tools/longctx/longctx_gate.py invariance $P --bases $DEEP --chunks 1 --widths ${WIDTHS:-1,3,8} --out $PF/inv $SERVED \
      || { echo "PREFLIGHT FAILED: kld/invariance flags"; exit 3; }
  fi
  touch $PF/.done
fi
if [ "${SKIP_KLD:-0}" = 1 ]; then
  echo "kld/invariance: not rerun (the 2026-12-09 campaign's arms stand; only loops and RULER were unpinned)" | tee -a $O/run.log
elif [ "$RUN" = 1 ]; then
  step $PY $T/tools/longctx/longctx_gate.py invariance $P --bases $BASES --widths ${WIDTHS:-1,3,8} --out $O/inv $SERVED
else
  step $PY $T/tools/longctx/longctx_gate.py kld $P --bases $BASES --t 3 --out $O/kld $SERVED
fi
step $PY $T/tools/longctx/longctx_gate.py loops $P --bases $BASES --seeds 0-1 --max-new 2048 --out $O/loops-ref $REF $PIN
step $PY $T/tools/longctx/longctx_gate.py ruler $P --tokenizer $TOK --seed 0 --out $O/ruler-ref $REF $PIN
echo "== $(date '+%F %T') $KEY run $RUN done" | tee -a $O/run.log
