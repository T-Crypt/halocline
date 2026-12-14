#!/bin/bash
# Runs the stage scripts in queue/ in name order, one at a time. A stage is done when queue/NAME.done exists and
# failed when queue/NAME.failed exists; the driver stops at the first failure and waits for new stages otherwise.
# Each GPU stage takes its own Berth lease inside its script. Add a stage by dropping an executable into queue/.
set -u
Q=/var/tmp/halocline/gates-1213/queue
export PATH=$HOME/.local/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
export TMPDIR=/var/tmp/halocline/tmp-gates
log() { echo "== $(date '+%F %T') $*"; }
idle=0
while :; do
  next=""
  for s in $(ls "$Q" | grep -v -E '\.(done|failed|log)$' | sort); do
    [ -x "$Q/$s" ] || continue
    [ -e "$Q/$s.done" ] && continue
    [ -e "$Q/$s.failed" ] && { log "stopped: $s failed earlier"; exit 1; }
    next=$s; break
  done
  if [ -z "$next" ]; then
    idle=$((idle + 1))
    [ $idle -gt 720 ] && { log "idle 12 h, exiting"; exit 0; }
    sleep 60; continue
  fi
  idle=0
  while [ -e /var/tmp/halocline/gates-1213/PAUSE ]; do sleep 60; done
  log "stage $next start"
  "$Q/$next" > "$Q/$next.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] && [ ! -e "$Q/$next.retried" ]; then
    touch "$Q/$next.retried"; mv "$Q/$next.log" "$Q/$next.try1.log"
    log "stage $next failed rc=$rc, retrying once in 10 min"; sleep 600
    "$Q/$next" > "$Q/$next.log" 2>&1
    rc=$?
  fi
  if [ $rc -eq 0 ]; then
    touch "$Q/$next.done"; log "stage $next done"
    notify-phone --level done "Halocline gates: stage $next done (aphotic /var/tmp/halocline/gates-1213)" >/dev/null 2>&1 || true
  else
    echo $rc > "$Q/$next.failed"; log "stage $next failed rc=$rc"
    notify-phone --level alert "Halocline gates: stage $next failed rc=$rc (aphotic $Q/$next.log)" >/dev/null 2>&1 || true
    exit 1
  fi
done
