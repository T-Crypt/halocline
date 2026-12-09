#!/bin/bash
# --kv-resident identity on Qwen4-35B-A3B: the 12 first-token probes of kv_probe.py over a 249,752-token document,
# with the whole K/V in VRAM and with --kv-resident 20480 / 65536 / 131072. Logprobs must be byte-identical.
# Pinned placement (docs/precision/quality.md, "Greedy identity"): every arm takes PIN, a fixed expert cache and
# no adaptive swaps, so the only difference between arms is where the K/V lives.
# Arms run in this order, one restart each: full-a, r20480, r65536, r131072, full-b (full-b checks the engine repeats).
# Run inside a Berth lease:  berth run --as halocline-gates --priority foreground --wait 30m -- ./steps.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REL=${REL:-/home/tcrypt/halocline/releases/gates-3ee64fa0}
PACK=${PACK:-/data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo}
PY=${PY:-/home/tcrypt/halocline/releases/b22ecbb2/.venv/bin/python}
PORT=${PORT:-8211}
OUT=${OUT:-$HERE/pinned}
PIN=${PIN:---expert-cache 4600 --adapt-swaps 0}
export TMPDIR=/var/tmp/halocline/tmp-gates
export PROMPTS=${PROMPTS:-/home/tcrypt/halocline/releases/b22ecbb2/local_bench/bench_prompts.json}
mkdir -p "$OUT"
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

arm() {
  local name=$1; shift
  local slog=$OUT/serve-$name.log before
  before=$(snap)
  log "arm $name: $*"
  (cd "$REL" && exec ./bin/halocline serve "$PACK" --python "$PY" --host 127.0.0.1 --port "$PORT" --alias kvres \
      --spec 8 --prefill auto --max-context 262144 --kv int8 --ple-io ram --vision off --ram-reserve-mib 2048 \
      --draft-vocab "/home/tcrypt/wt/halocline-gates/tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin" $PIN "$@") > "$slog" 2>&1 &
  local pid=$!
  local ok=0
  for i in $(seq 1 360); do
    case "$(health)" in up) ok=1; break;; esac
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  if [ $ok -ne 1 ]; then log "arm $name: server not up"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return 1; fi
  grep -E "kv +[0-9]|KV stream|kv-resident|expert cache|experts live" "$slog" | tail -4 | tee -a "$OUT/run.log"
  "$PY" "$HERE/kv_probe.py" run --url "http://127.0.0.1:$PORT" --label "$name" --depth 15 --out "$OUT/$name.json" \
      >> "$OUT/run.log" 2>&1
  local rc=$?
  grep -E "s1 done" "$slog" | tail -1 | tee -a "$OUT/run.log"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
  grab "$name" "$before"
  grep -E "expert cache [0-9]+ slots|KV streaming: [0-9]+ of|adaptive" "$OUT/engine-$name.log" | head -4 | tee -a "$OUT/run.log"
  log "arm $name rc=$rc"
  return $rc
}

log "start: $(cat "$REL/RELEASE.txt") bin sha256 $(sha256sum "$REL/bin/halocline" | cut -c1-64)"
nvidia-smi --query-gpu=name,power.limit,memory.used --format=csv,noheader | tee -a "$OUT/run.log"
arm full-a || exit 1
arm r20480 --kv-resident 20480
arm r65536 --kv-resident 65536
arm r131072 --kv-resident 131072
arm full-b
"$PY" "$HERE/identity.py" "$OUT/full-a.json" "$OUT/full-b.json" "$OUT/r20480.json" "$OUT/r65536.json" \
    "$OUT/r131072.json" | tee "$OUT/identity.txt"
log done
