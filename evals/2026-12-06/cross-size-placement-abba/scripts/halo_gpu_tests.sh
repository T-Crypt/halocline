#!/bin/bash
# Run the three gpu-labelled expert-cache tests, then bring the serving unit back up.
#
# Those tests need the card, and the card is what halocline.service holds under a berth lease, so the unit is stopped
# for the length of one ctest run.  Every exit path starts the unit again, and the lease attempt is bounded by timeout
# so a card that cannot be acquired cannot leave the engine down.
set -u
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

REPO=/home/sam/projects/halocline
UNIT=halocline.service
BERTH=/home/sam/.local/bin/berth
TESTS='^(expert_cache_per_layer_test|file_expert_homes_test|file_expert_repin_test)$'

restore() {
  systemctl --user is-active --quiet "$UNIT" || systemctl --user start "$UNIT"
}
trap restore EXIT

systemctl --user stop "$UNIT"
timeout 420 "$BERTH" run --config /home/sam/projects/Homelab/config/berth/berth.toml \
    --socket /run/user/1000/berth.sock --as halocline --wait=-1s --fail-closed -- \
    ctest --test-dir "$REPO/build" -R "$TESTS" --no-tests=error --output-on-failure
ctest_status=$?
systemctl --user start "$UNIT"
trap - EXIT

echo -n "unit:   "
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID --value | tr '\n' ' '
echo
"$REPO/.venv/bin/python" /var/tmp/halo_ready.py 240
ready_status=$?
echo "ctest exit:  $ctest_status"
echo "ready exit:  $ready_status"
exit "$ctest_status"
