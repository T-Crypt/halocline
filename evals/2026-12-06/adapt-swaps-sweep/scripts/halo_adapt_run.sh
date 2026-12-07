#!/bin/bash
# One fresh engine launch at a chosen adapt-swaps, one community bench, then the unit serving again.
#
# The conversation that runs this script is served by that engine, so every exit path brings the unit back and waits
# for a completion: the stop is never the last thing the script does.  The temp engine takes the card from the unit
# under the same berth lease, with the same CPU mask and state directories the unit sets, so the only difference
# between two runs of this script is the config file it is given.
#
# The engine sizes the RAM copy and the expert cache from the RAM free at its start, so a launch taken the instant the
# unit let go of 41 GiB of page-locked RAM gets a smaller cache than production and measures a different thing.  The
# arm therefore waits for that RAM to come back and then refuses to bench unless the tier sizes it reports are the
# ones asked for.
#
#   halo_adapt_run.sh <config file> <out json> <want places> <want slots> <want complement GiB>
set -u
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
export TMPDIR=/home/sam/projects/halocline/state/tmp
export XDG_CACHE_HOME=/home/sam/projects/halocline/state/cache
export CUDA_CACHE_PATH=/home/sam/projects/halocline/state/cuda-cache

REPO=/home/sam/projects/halocline
UNIT=halocline.service
ENGINE_PAT="$REPO/bin/halocline --serve"
LOGDIR=/home/sam/.cache/halo
CONF=${1:-}
OUT=${2:-}
WANT_PLACES=${3:-}
WANT_SLOTS=${4:-}
WANT_GIB=${5:-}
PID=""

restore() {
  local rc=$?
  [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null
  if ! systemctl --user is-active --quiet "$UNIT"; then
    pkill -f -- "-m serve.server --config" 2>/dev/null
    pkill -f -- "$ENGINE_PAT" 2>/dev/null
  fi
  for _ in $(seq 1 40); do
    pgrep -f -- "$ENGINE_PAT" >/dev/null || break
    sleep 1
  done
  systemctl --user is-active --quiet "$UNIT" || systemctl --user start "$UNIT"
  "$REPO/.venv/bin/python" /var/tmp/halo_ready.py 240
  exit $rc
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -z "$CONF" || ! -f "$CONF" || -z "$OUT" || -z "$WANT_PLACES" || -z "$WANT_SLOTS" || -z "$WANT_GIB" ]]; then
  echo "usage: halo_adapt_run.sh <config> <out json> <want places> <want slots> <want complement GiB>" >&2
  exit 2
fi

systemctl --user stop "$UNIT"
AVAIL_KB_WANT=$((46 * 1048576))
for _ in $(seq 1 120); do
  AVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  (( AVAIL_KB >= AVAIL_KB_WANT )) && break
  sleep 1
done
echo "ram       MemAvailable $((AVAIL_KB / 1048576)) GiB after the stop"
if (( AVAIL_KB < AVAIL_KB_WANT )); then
  echo "the RAM the unit held has not come back after 120 s: no measurement taken"
  exit 4
fi

LOG=$(ls -t "$LOGDIR"/*/engine.log 2>/dev/null | head -1)
OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
taskset -c 0-7 "$HOME/.local/bin/berth" run \
  --config "$HOME/projects/Homelab/config/berth/berth.toml" \
  --socket /run/user/1000/berth.sock --as halocline --wait=-1s --fail-closed \
  -- "$REPO/bin/halo" serve --config "$CONF" > /var/tmp/halo_adapt_serve.log 2>&1 &
PID=$!

if ! "$REPO/.venv/bin/python" /var/tmp/halo_ready.py 240; then
  echo "the temp engine never answered a completion; server output follows"
  tail -n 40 /var/tmp/halo_adapt_serve.log
  exit 1
fi

ENG=$(pgrep -f -- "$ENGINE_PAT" | head -1)
tr '\0' '\n' < "/proc/$ENG/cmdline" > /var/tmp/halo_engine_argv.txt
NEW=$(tail -c +"$((OFF + 1))" "$LOG")
echo "engine    pid $ENG, $(taskset -pc "$ENG" 2>/dev/null | sed 's/.*list: //'), $(tr '\0' ' ' < "/proc/$ENG/cmdline" | grep -Eo -- '--adapt-swaps [0-9]+' || echo 'no --adapt-swaps flag')"
PLACES=$(printf '%s\n' "$NEW" | grep -Eo '[0-9]+ free places for the adaptive swaps' | tail -1 | grep -Eo '^[0-9]+')
SLOTS=$(printf '%s\n' "$NEW" | grep -Eo 'expert cache [0-9]+ slots' | tail -1 | grep -Eo '[0-9]+')
GIB=$(printf '%s\n' "$NEW" | grep -Eo 'cache complement ready: resident [0-9.]+ GiB' | tail -1 | grep -Eo '[0-9.]+ GiB' | cut -d' ' -f1)
VRAM=$(printf '%s\n' "$NEW" | grep -Eo 'expert cache [0-9]+ slots, [0-9.]+ GiB of VRAM' | tail -1 | grep -Eo '[0-9.]+ GiB')
printf 'tiers     places %s (want %s), slots %s (want %s), RAM copy %s GiB (want %s), VRAM %s\n' \
       "${PLACES:-none}" "$WANT_PLACES" "${SLOTS:-none}" "$WANT_SLOTS" "${GIB:-none}" "$WANT_GIB" "${VRAM:-none}"
# The GPU cache is what has to match between arms.  The RAM copy figure is the experts the cache does not hold plus the
# free places, so it grows with the pool by design and is reported, not gated.
if [[ "${PLACES:-}" != "$WANT_PLACES" || "${SLOTS:-}" != "$WANT_SLOTS" ]]; then
  echo "the expert cache is not the same size as the other arm's: no measurement taken"
  exit 3
fi

"$REPO/.venv/bin/python" "$REPO/tools/bench/engine_bench.py" --url http://127.0.0.1:9931 --tests community --out "$OUT"
