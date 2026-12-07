#!/bin/bash
# Install one Halocline build and bring the serving unit back up, in one command.
#
# The conversation this script runs in is served by that engine, so every exit path starts the unit again: the stop is
# never the last thing the script does.  Readiness means a one-token completion answered, not just a listening port.
#
#   halo_swap.sh <path to the halocline build to serve>
set -u
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

REPO=/home/sam/projects/halocline
UNIT=halocline.service
DST=$REPO/bin/halocline
SRC=${1:-}

if [[ -z "$SRC" || ! -f "$SRC" ]]; then
  echo "usage: halo_swap.sh <build to serve>; no such file: '$SRC'" >&2
  exit 2
fi
if [[ "$(sha256sum "$DST" | cut -d' ' -f1)" == "$(sha256sum "$SRC" | cut -d' ' -f1)" ]]; then
  echo "same build already installed; restarting it for a fresh launch"
fi

restore() {
  systemctl --user is-active --quiet "$UNIT" || systemctl --user start "$UNIT"
}
trap restore EXIT

echo "before: $(sha256sum "$DST" | cut -d' ' -f1)"
systemctl --user stop "$UNIT"
cp "$SRC" "$DST"
chmod 775 "$DST"
echo "after:  $(sha256sum "$DST" | cut -d' ' -f1)  (want $(sha256sum "$SRC" | cut -d' ' -f1))"
systemctl --user start "$UNIT"
trap - EXIT

echo -n "unit:   "
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID --value | tr '\n' ' '
echo
"$REPO/.venv/bin/python" /var/tmp/halo_ready.py 240
