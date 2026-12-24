#!/bin/bash
# Regenerate the MFlashKV #247 evidence: parity, greedy identity, and ABBA arms.
# Run under a GPU lease from the repository root. This script restarts no service.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
REFROOT=${REFROOT:-/home/sam/projects/halocline-mflashkv-ref}
PACK=${PACK:-/home/sam/projects/halocline/models/QFN-UD-IQ4_XS-draft64.halo}
PROFILE=${PROFILE:-$ROOT/data/profiles/qwen4exp-48x512.prof}
FIXTURES=${FIXTURES:-$ROOT/data/bench}
KO=${KO:-$ROOT/third_party/mflashkv/target/mflashkv_target.ko}
CTL=${CTL:-$ROOT/third_party/mflashkv/target/target_ctl}
PY=${PY:-/usr/bin/python3}
SUDO=${SUDO:-sudo -n}
OUT=${OUT:-$HERE}
COMMON=(--gpu 0 --spec 7 --adapt-swaps 0 --expert-profile "$PROFILE" --kv int8
        --expert-cache 5500 --prefill 4096 --resident-experts --resident-budget-gib 35
        --max-context 32768)

reload_target() {
  if [ -e /sys/module/mflashkv_target ]; then
    $SUDO "$CTL" stop 0 || return 1
    $SUDO rmmod mflashkv_target || return 1
  fi
  $SUDO insmod "$KO" bdfs=0000:0c:00.0 serials=PHBT83700G5Q016N queue_count=1 queue_depth=128
}

run_capture() {
  local out=$1; shift
  mkdir -p "$out"
  "$PY" -c 'import json,sys; open(sys.argv[1],"w").write(json.dumps(sys.argv[2:])+"\n")' \
      "$out/command.json" "$@"
  { date -u +%FT%TZ; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader; } \
      > "$out/host.txt"
  "$@" > "$out/stdout" 2> "$out/stderr"
  local rc=$?
  { date -u +%FT%TZ; grep -E 'MemAvailable' /proc/meminfo; cat /proc/loadavg; echo rc=$rc; } \
      >> "$out/host.txt"
  return $rc
}

parity() {
  rm -rf "$OUT/parity"
  reload_target || return 1
  run_capture "$OUT/parity" $SUDO "$ROOT/build/mflashkv_kv_parity"
}

identity() {
  local name=$1 new_args=$2; shift 2
  local dest="$OUT/$name"
  rm -rf "$dest"; mkdir -p "$dest"
  if [ -n "$new_args" ]; then
    reload_target || return 1
    run_capture "$dest/python" $SUDO "$PY" -B "$HERE/identity.py" \
      "$ROOT/build/bin/halocline" "$ROOT/build/bin/halocline" --model "$PACK" \
      --fixtures "$FIXTURES" --tokens 300 --out "$dest" --new-args="$new_args" -- "$@"
  else
    run_capture "$dest/python" "$PY" -B "$HERE/identity.py" \
      "$REFROOT/build/bin/halocline" "$ROOT/build/bin/halocline" --model "$PACK" \
      --fixtures "$FIXTURES" --tokens 300 --out "$dest" -- "$@"
  fi
}

bench_arm() {
  local dest=$1 tree=$2 prefill=$3 sudo_run=$4; shift 4
  rm -rf "$dest"; mkdir -p "$dest"
  local cmd=("$PY" -B "$HERE/bench.py" "$dest" "$tree/build/bin/halocline-bench" --engine
      "$tree/build/bin/halocline" --model "$PACK" --fixtures "$FIXTURES" -t conv -p "$prefill"
      -r 1 --seed 7 --logs "$dest" -o json -- "${CUR_COMMON[@]}" "$@")
  if [ "$sudo_run" = 1 ]; then
    reload_target || return 1
    run_capture "$dest" $SUDO "${cmd[@]}"
  else
    run_capture "$dest" "${cmd[@]}"
  fi
}

case "${1:-all}" in
  parity) parity ;;
  identity-default) identity identity-default "" "${COMMON[@]}" ;;
  identity-mflash) identity identity-mflash "--mflashkv" "${COMMON[@]}" --kv-resident 20480 ;;
  abba-default)
    rm -rf "$OUT/prefill-abba"
    CUR_COMMON=("${COMMON[@]}")
    bench_arm "$OUT/prefill-abba/A1" "$REFROOT" 16384 0 || exit 1
    bench_arm "$OUT/prefill-abba/B1" "$ROOT" 16384 0 || exit 1
    bench_arm "$OUT/prefill-abba/B2" "$ROOT" 16384 0 || exit 1
    bench_arm "$OUT/prefill-abba/A2" "$REFROOT" 16384 0 ;;
  abba-mflash)
    rm -rf "$OUT/mflash-abba"
    CUR_COMMON=(--gpu 0 --spec 7 --adapt-swaps 0 --expert-profile "$PROFILE" --kv int8
        --expert-cache 5500 --prefill 4096 --resident-experts --resident-budget-gib 35
        --max-context 65536)
    bench_arm "$OUT/mflash-abba/A1" "$REFROOT" 32768 0 --kv-resident 20480 || exit 1
    bench_arm "$OUT/mflash-abba/B1" "$ROOT" 32768 1 --kv-resident 20480 --mflashkv || exit 1
    bench_arm "$OUT/mflash-abba/B2" "$ROOT" 32768 1 --kv-resident 20480 --mflashkv || exit 1
    bench_arm "$OUT/mflash-abba/A2" "$REFROOT" 32768 0 --kv-resident 20480 ;;
  all)
    parity || exit 1
    identity identity-default "" "${COMMON[@]}" || exit 1
    identity identity-mflash "--mflashkv" "${COMMON[@]}" --kv-resident 20480 || exit 1
    "$0" abba-default || exit 1
    "$0" abba-mflash ;;
  *) echo "unknown phase $1" >&2; exit 2 ;;
esac
