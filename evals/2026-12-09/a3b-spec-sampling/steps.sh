#!/bin/bash
# Speculative sampling on the sparse path (spec/rejection-sampling) against main, Qwen4-35B-A3B UD-Q8_K_XL, the served
# flags. Three checks:
#   1. greedy: tools/longctx kld at T=3 on the three depth bases, compared with main's (the step-1 baseline) under
#      --lossless: rows byte-identical
#   2. sampled, unseeded: tools/sampling_dist --no-seed, main repeats 0-31 (A) and 32-63 (B), this build 0-31 (cand),
#      plus main at --spec 0 (no drafts: plain sampling) 0-31; temperature 1.0, top_p 0.95, top_k 20, 128 tokens
#   3. sampled loops: tools/longctx loops --no-seed at temperature 1.0 / top_p 0.95 / top_k 20, 4 chunks x 4 repeats per
#      depth, main twice (spread) and this build once
# The draft acceptance of each sampled run is in its server log (`acc=` on each `done` line).
# Run inside a Berth lease. MAIN and CAND are install prefixes; the tools come from this tree.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
T=/home/tcrypt/wt/halocline-rs
MAIN=${MAIN:-/home/tcrypt/halocline/releases/gates-3ee64fa0}
CAND=${CAND:?install prefix of this branch}
MAIN_ENGINE=$MAIN/bin/halocline
CAND_ENGINE=$CAND/bin/halocline
PACK=/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
PY=/home/tcrypt/halocline/releases/b22ecbb2/.venv/bin/python
DV=$T/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin
BASES=$(ls /data/models/halocline/kld-bases/depth-a3b/qwen4-35b-a3b-bf16-depth{32768,131072,261616}-w512-c8.kld)
MAIN_KLD=${MAIN_KLD:-/var/tmp/halocline/gates-1209/runs/a3b/run2/kld}
O=${O:-/var/tmp/halocline/gates-1209/runs/a3b-spec-sampling}
PORT=8213
export TMPDIR=/var/tmp/halocline/tmp-gates
GATE="/home/tcrypt/wt/halocline-gates/.venv/bin/python $T/tools/longctx/longctx_gate.py"
SD="python3 $T/tools/sampling_dist/sampling_dist.py"
mkdir -p $O
log() { echo "== $(date '+%F %T') $*" | tee -a $O/run.log; }

health() {
  "$PY" - "$PORT" <<'E'
import json, sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as r:
        print("up" if json.loads(r.read().decode()).get("loaded") else "loading")
except Exception:
    print("down")
E
}

serve() {   # serve NAME PREFIX SPEC: start, wait until loaded
  (cd "$2" && exec ./bin/halocline serve "$PACK" --python "$PY" --host 127.0.0.1 --port $PORT --alias sd --spec "$3" \
      --prefill auto --max-context 32768 --kv int8 --ple-io ram --vision off --ram-reserve-mib 2048 \
      --draft-vocab "$DV") > $O/serve-$1.log 2>&1 &
  SPID=$!
  for i in $(seq 1 360); do
    case "$(health)" in up) return 0;; esac
    kill -0 $SPID 2>/dev/null || return 1
    sleep 5
  done
  return 1
}
unserve() { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 5; }

sd_run() {   # sd_run NAME PREFIX SPEC SEEDS
  log "sampling_dist $1: $2 spec $3 repeats $4"
  serve "$1" "$2" "$3" || { log "server $1 not up"; return 1; }
  $SD run --url http://127.0.0.1:$PORT --model sd --seeds "$4" --no-seed --max-tokens 128 \
      --extra '{"chat_template_kwargs":{"enable_thinking":false}}' --label "$1" --out $O/sd-$1.jsonl >> $O/run.log 2>&1
  local rc=$?
  unserve
  log "sampling_dist $1 rc=$rc"
  return $rc
}

log "main $(cat $MAIN/RELEASE.txt)"
log "cand $(cat $CAND/RELEASE.txt)"
nvidia-smi --query-gpu=name,power.limit --format=csv,noheader | tee -a $O/run.log

# 1. greedy identity against main's step-1 kld rows
log "kld T=3, this build"
$GATE kld --profile qwen4-35b-a3b --model $PACK --engine-bin $CAND_ENGINE --bases $BASES --t 3 --out $O/kld \
    --kv int8 --ple-io ram --draft-vocab $DV >> $O/run.log 2>&1 || exit 1
$GATE compare $MAIN_KLD $O/kld --out $O/kld-vs-main.json >> $O/run.log 2>&1
$GATE gate $O/kld-vs-main.json --profile qwen4-35b-a3b --lossless | tee $O/kld-gate.txt

# 2. the sampled distribution, unseeded
sd_run main-a $MAIN 8 0-31 || exit 1
sd_run cand $CAND 8 0-31 || exit 1
sd_run main-b $MAIN 8 32-63 || exit 1
sd_run main-spec0 $MAIN 0 0-31 || exit 1
$SD compare $O/sd-main-a.jsonl $O/sd-main-b.jsonl $O/sd-cand.jsonl | tee $O/sd-cand-vs-main.txt
$SD compare $O/sd-main-a.jsonl $O/sd-main-b.jsonl $O/sd-main-spec0.jsonl | tee $O/sd-spec0-vs-main.txt

# 3. sampled loops, unseeded
S="--temperature 1.0 --top-p 0.95 --top-k 20 --no-seed --chunks 4 --seeds 0-3 --max-new 2048"
for arm in main-a:$MAIN_ENGINE cand:$CAND_ENGINE main-b:$MAIN_ENGINE; do
  log "loops ${arm%%:*}"
  $GATE loops --profile qwen4-35b-a3b --model $PACK --engine-bin ${arm#*:} --bases $BASES $S --out $O/loops-${arm%%:*} \
      --kv int8 --ple-io ram --draft-vocab $DV >> $O/run.log 2>&1 || exit 1
done
$GATE compare $O/loops-main-a $O/loops-main-b --out $O/loops-spread.json >> $O/run.log 2>&1
$GATE compare $O/loops-main-a $O/loops-cand --out $O/loops-cand.json >> $O/run.log 2>&1
$GATE gate $O/loops-cand.json --profile qwen4-35b-a3b | tee $O/loops-gate.txt
log done
