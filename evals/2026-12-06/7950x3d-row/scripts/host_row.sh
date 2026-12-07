#!/bin/bash
# One GPU window on this host for the maintainer's host row: --hardware, halocline-probe, one --decode-timing run,
# and the idle-link probe.
#
# The card belongs to halocline.service, and the conversation that runs this script is served by that engine, so the
# stop is paired with a restore on every exit path and a completion poll: the stop is never the last thing the script
# does.  The same berth lease the unit uses is taken for the measurements, with the unit's own state directories, so
# the run sees the same environment it would see serving.
#
# The engine also holds tens of GiB of page-locked RAM.  A run taken before that comes back gets a smaller expert
# cache than the serving engine has, and measures a different thing, so the window waits for it and refuses otherwise.
set -u
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
export TMPDIR=/home/sam/projects/halocline/state/tmp
export XDG_CACHE_HOME=/home/sam/projects/halocline/state/cache
export CUDA_CACHE_PATH=/home/sam/projects/halocline/state/cuda-cache

REPO=/home/sam/projects/halocline
D=$REPO/evals/2026-12-06/7950x3d-row
UNIT=halocline.service
ENGINE_PAT="$REPO/bin/halocline --serve"
READY="$REPO/evals/2026-12-06/adapt-swaps-sweep/scripts/halo_ready.py"
WANT_AVAIL_GIB=40
PID=""

restore() {
  local rc=$?
  [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null
  if ! systemctl --user is-active --quiet "$UNIT"; then
    pkill -f -- "-m serve.server --config" 2>/dev/null
    pkill -f -- "$ENGINE_PAT" 2>/dev/null
  fi
  for _ in $(seq 1 60); do
    pgrep -f -- "$ENGINE_PAT" >/dev/null || break
    sleep 1
  done
  systemctl --user is-active --quiet "$UNIT" || systemctl --user start "$UNIT"
  "$REPO/.venv/bin/python" "$READY" 300
  exit $rc
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

systemctl --user stop "$UNIT"
for _ in $(seq 1 180); do
  AVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  (( AVAIL_KB >= WANT_AVAIL_GIB * 1048576 )) && break
  sleep 1
done
echo "ram       MemAvailable $((AVAIL_KB / 1048576)) GiB after the stop"
if (( AVAIL_KB < WANT_AVAIL_GIB * 1048576 )); then
  echo "the RAM the unit held has not come back after 180 s: no measurement taken"
  exit 4
fi

mkdir -p "$D/timing"
# The mask is the unit's own (`CPUAffinity=0-7` in ~/.config/systemd/user/halocline.service), so the row describes
# this host as it serves.  What that mask costs decode is priced in ../cpu-mask-decode-cost/README.md.
taskset -c 0-7 "$HOME/.local/bin/berth" run \
  --config "$HOME/projects/Homelab/config/berth/berth.toml" \
  --socket /run/user/1000/berth.sock --as halocline --wait=-1s --fail-closed \
  -- bash "$D/scripts/host_row_inner.sh" &
PID=$!
wait "$PID"
RC=$?
echo "inner     exit=$RC"
exit $RC
