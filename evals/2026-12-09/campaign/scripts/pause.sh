#!/bin/bash
# Pause and resume the 2026-12-09 campaign.
#   pause.sh          pause at the next stage boundary: the running stage finishes and is saved, then the queue holds
#   pause.sh now      stop the running stage now (frees the card in seconds). Finished files are kept and saved; a
#                     reference file the stop cut off is moved to *.partial, so the stage redoes only that file
#   pause.sh resume   clear the pause and restart the driver if it is not running
#   pause.sh status   show the pause state, the driver and the last stage lines
set -u
S=/var/tmp/halocline/gates-1209
Q=$S/queue
B=/data/models/halocline/kld-bases
G=/home/tcrypt/wt/halocline-gates
export PATH=$HOME/.local/bin:/usr/bin:/bin
case "${1:-boundary}" in
  boundary)
    touch $S/PAUSE; echo "paused at the next boundary; the running stage finishes first" ;;
  now)
    touch $S/PAUSE
    cur=$(journalctl --user -u gates-driver-1209 -o cat | grep -E 'stage .* start' | tail -1 | awk '{print $4}')
    systemctl --user stop gates-driver-1209
    echo "stopped the driver during stage ${cur:-none}"
    for d in depth-27b depth-a3b depth-flash; do
      for k in $B/$d/*.kld; do
        [ -f "$k" ] || continue
        python3 $G/tools/depth_kld/depth_kld.py check "$k" >/dev/null 2>&1 || { mv "$k" "$k.partial"; echo "cut off: $k -> .partial"; }
      done
    done
    # the stage that was cut off is neither done nor failed, so resume reruns it
    [ -n "${cur:-}" ] && rm -f $Q/$cur.failed
    $S/save.sh ;;
  resume)
    rm -f $S/PAUSE
    if systemctl --user is-active -q gates-driver-1209; then echo "driver running; the hold stage continues within 60 s"
    else
      systemctl --user reset-failed gates-driver-1209 2>/dev/null
      systemd-run --user --unit=gates-driver-1209 $S/driver.sh >/dev/null && echo "driver restarted"
    fi ;;
  status)
    [ -e $S/PAUSE ] && echo "PAUSE set $(stat -c %y $S/PAUSE | cut -c1-19)" || echo "not paused"
    systemctl --user is-active gates-driver-1209
    journalctl --user -u gates-driver-1209 -o cat | grep stage | tail -3 ;;
  *) sed -n 2,8p $0; exit 2 ;;
esac
