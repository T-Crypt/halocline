#!/bin/bash
# Gate campaign watcher (every 5 min, timer gates-watch-1213): phone the operator once per new failure.
# A failure is a nonzero "rc=" line in any run.log, a queue/*.failed file, or the driver unit not running while
# stages remain. Each alert is remembered in alerted.txt so it fires once.
C=/var/tmp/halocline/gates-1213
SEEN=$C/alerted.txt; touch $SEEN
N=/home/tcrypt/.local/bin/notify-phone
alert() {  # key, message
  grep -qxF "$1" $SEEN && return
  echo "$1" >> $SEEN
  $N --level alert "halocline gates: $2" || true
}
for f in $C/runs/*/run*/run.log; do
  [ -f "$f" ] || continue
  while IFS= read -r line; do
    alert "$f:$line" "$(echo $f | cut -d/ -f7-8) arm failed ($line); see $f"
  done < <(grep -n -E '^== .* rc=[1-9]' "$f" | cut -d: -f1)
  grep -q 'PREFLIGHT FAILED' "$f" && alert "$f:preflight" "$(echo $f | cut -d/ -f7-8) preflight failed; see $f"
done
for f in $C/queue/*.failed; do
  [ -e "$f" ] && alert "$f" "stage $(basename $f .failed) failed after its retry"
done
left=$(ls $C/queue | grep -v -E '\.' | while read s; do [ -e $C/queue/$s.done ] || echo $s; done | wc -l)
if [ "$left" -gt 0 ] && [ ! -e $C/PAUSE ] && ! systemctl --user is-active -q gates-driver-1213; then
  alert "driver-down-$(date +%F-%H)" "driver unit is not running with $left stages left"
fi
if [ "$left" -eq 0 ]; then
  alert "all-done" "all stages done"
fi
