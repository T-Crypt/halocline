#!/bin/bash
# Staged-share A/B on Qwen4-35B-A3B UD-Q8_K_XL, --max-context 262144, the served flags. The scratch build reads
# HALO_SCRATCH_STAGE_OFF=1 and turns the batch windows' staged share off (scratch-stage.patch; never merged).
# Basalt 0.7.2 (#1248) found that share slower than the CPU pool alone on one card. Arms in ABBA order per --parallel:
#   P=1: on, off, off, on      (does a lone request on the served config run batch windows at all?)
#   P=3: on, off, off, on      (1 request alone, then 3 at once; --max-context shared, 87,381 a slot)
# Run inside a Berth lease:  berth run --as halocline-gates --priority foreground --wait 60m -- ./steps.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REL=${REL:-/home/tcrypt/halocline/releases/scratch-stage-3ee64fa0}
PACK=${PACK:-/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo}
PY=${PY:-/home/tcrypt/halocline/releases/b22ecbb2/.venv/bin/python}
DV=/home/tcrypt/wt/halocline-gates/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin
PORT=${PORT:-8212}
OUT=${OUT:-$HERE}
export TMPDIR=/var/tmp/halocline/tmp-gates
log() { echo "== $(date '+%F %T') $*" | tee -a "$OUT/run.log"; }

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

snap() { for f in $HOME/.cache/halo/*/engine.log; do echo "$f $(stat -c %s "$f")"; done; }
grab() {   # grab NAME "SNAPSHOT": the engine log bytes written since the snapshot
  local name=$1 before=$2 f size old
  for f in $HOME/.cache/halo/*/engine.log; do
    size=$(stat -c %s "$f"); old=$(echo "$before" | awk -v f="$f" '$1 == f {print $2}'); old=${old:-0}
    [ "$size" -gt "$old" ] && tail -c +$((old + 1)) "$f" >> "$OUT/engine-$name.log"
  done
}

arm() {   # arm NAME PARALLEL STAGE_OFF CONCURRENCY
  local name=$1 par=$2 off=$3 conc=$4
  local slog=$OUT/serve-$name.log before
  before=$(snap)
  log "arm $name: --parallel $par HALO_SCRATCH_STAGE_OFF=$off load $conc; loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  (cd "$REL" && HALO_SCRATCH_STAGE_OFF=$off exec ./bin/halocline serve "$PACK" --python "$PY" --host 127.0.0.1 \
      --port "$PORT" --alias stageab --spec 8 --prefill auto --max-context 262144 --kv int8 --ple-io ram --vision off \
      --ram-reserve-mib 2048 --draft-vocab "$DV" --parallel "$par") > "$slog" 2>&1 &
  local pid=$! ok=0
  for i in $(seq 1 360); do
    case "$(health)" in up) ok=1; break;; esac
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  if [ $ok -ne 1 ]; then log "arm $name: server not up"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return 1; fi
  grep -E "staged share|batch windows|PCIe probe|expert cache|scratch" "$slog" | tee -a "$OUT/run.log"
  "$PY" "$HERE/load.py" --url "http://127.0.0.1:$PORT" --concurrency "$conc" --rounds 3 --max-tokens 512 \
      --out "$OUT/$name.jsonl" >> "$OUT/run.log" 2>&1
  local rc=$?
  log "arm $name rc=$rc; loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
  grab "$name" "$before"
  grep -E "staged share|batch windows|PCIe probe|expert cache [0-9]|scratch" "$OUT/engine-$name.log" | tee -a "$OUT/run.log"
  return $rc
}

log "start: $(cat "$REL/RELEASE.txt") bin sha256 $(sha256sum "$REL/bin/halocline" | cut -c1-64)"
nvidia-smi --query-gpu=name,power.limit,memory.used --format=csv,noheader | tee -a "$OUT/run.log"
arm p1-on-a  1 0 1 || exit 1
arm p1-off-a 1 1 1
arm p1-off-b 1 1 1
arm p1-on-b  1 0 1
arm p3-on-a  3 0 1,3
arm p3-off-a 3 1 1,3
arm p3-off-b 3 1 1,3
arm p3-on-b  3 0 1,3
log done
