#!/usr/bin/env bash
# Output-law gate for drawn drafts: unseeded requests against the plain sampler (REF tree, --spec 0) and the
# candidate with drafting on (NEW tree), one engine at a time. Run under a berth training lease.
# Usage: run-sdist.sh REF_TREE NEW_TREE LABEL PACK REQUESTS [extra serve args for both...]
set -u
REF=$1; NEW=$2; LABEL=$3; PACK=$4; N=$5; shift 5; EXTRA=("$@")
OUT=/home/tcrypt/halo-gates/logs/$LABEL
SD=/home/tcrypt/halo-gates/sdist
PY=/home/tcrypt/halocline/releases/v0.5.2/.venv/bin/python
PORT=8199
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset CUDA_VISIBLE_DEVICES
{ date -Is; echo "ref=$REF new=$NEW pack=$PACK requests=$N extra=$*"; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader; } > "$OUT/env.txt"
bin() { [ -x "$1/build/bin/halocline" ] && echo "$1/build/bin/halocline" || echo "$1/bin/halocline"; }
wait_up() {
  for _ in $(seq 1 180); do
    "$PY" - "$PORT" <<'EOF' && return 0
import sys, urllib.request
try:
    urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=3).read(); sys.exit(0)
except Exception:
    sys.exit(1)
EOF
    sleep 5
  done
  return 1
}
one() {  # name tree spec
  local name=$1 tree=$2 spec=$3
  echo "$(date +%T) serve $name spec=$spec" >> "$OUT/env.txt"
  ( cd "$tree" && exec "$(bin "$tree")" serve "$PACK" --python "$PY" --host 127.0.0.1 --port $PORT --alias gate \
      --spec "$spec" --vision off "${EXTRA[@]}" ) > "$OUT/$name.serve.log" 2>&1 &
  local pid=$!
  if ! wait_up; then echo "$(date +%T) $name: server did not come up" >> "$OUT/env.txt"; kill $pid; wait $pid; return 1; fi
  "$PY" "$SD/sampling_dist.py" run --no-seed --requests "$N" --max-tokens 8 --url http://127.0.0.1:$PORT \
      --model gate --prompts "$SD/prompts.jsonl" --label "$name" ${SDIST_EXTRA:+--extra "$SDIST_EXTRA"} --out "$OUT/$name.jsonl" > "$OUT/$name.run.log" 2>&1
  echo "$(date +%T) $name run rc=$?" >> "$OUT/env.txt"
  kill $pid; wait $pid 2>/dev/null
  sleep 5
}
if [ -n "${SDIST_RUNS:-}" ]; then   # "name:tree:spec name:tree:spec ...", no compare
  for r in $SDIST_RUNS; do IFS=: read -r nm tr sp <<< "$r"; one "$nm" "$tr" "$sp"; done
  exit 0
fi
one plain "$REF" 0
one drawn "$NEW" 8
"$PY" "$SD/sampling_dist.py" compare --no-seed "$OUT/plain.jsonl" "$OUT/drawn.jsonl" > "$OUT/compare.txt" 2>&1
echo "compare rc=$?" >> "$OUT/env.txt"
cat "$OUT/compare.txt"
