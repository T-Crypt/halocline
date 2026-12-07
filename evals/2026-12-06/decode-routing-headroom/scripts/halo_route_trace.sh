#!/bin/bash
# Capture a decode routing trace with --dump-routing, then bring the serving unit back up.
#
# halocline-bench starts the engine as `halocline --serve ...`, the code path the live unit runs, and the trace is
# opened by load/token_path.cpp from the same load that pre-fills the expert cache, so the ids are the ones a serving
# decode routed. Engine flags mirror the live engine's argv (read from /proc/<MainPID>/cmdline) except --max-context,
# which bench sizes to the fixtures, and --gpu, which bench owns.
#
# The card is what halocline.service holds under a berth lease, and the agent's tokens are served by that engine, so
# the unit is stopped for the run: every exit path starts it again and proves a one-token completion.
#
#   scripts/halo_route_trace.sh                      # trace to $TRACE, bench rows to $BENCH_JSON
#   TRACE=/path/to/trace.bin scripts/halo_route_trace.sh
set -u
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/1000}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/1000/bus}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
UNIT=halocline.service
MODEL=$REPO/models/QFN-UD-IQ3_XXS-draft64.halo
TRACE=${TRACE:-/var/tmp/halo_routing.bin}
LOGS=${LOGS:-/var/tmp/halo_bench_logs}

restore() {
  systemctl --user is-active --quiet "$UNIT" || systemctl --user start "$UNIT"
  "$REPO/.venv/bin/python" "$HERE/halo_ready.py" 300
  echo "restore: ready exit $?"
}
trap restore EXIT

rm -f "$TRACE"
mkdir -p "$LOGS"
systemctl --user stop "$UNIT"
sleep 3
echo "unit: $(systemctl --user show "$UNIT" -p ActiveState --value)"

timeout 1500 "$REPO/build/upstream-stage/bin/halocline-bench" \
    --model "$MODEL" \
    -t conv,struct,prose --seed 7 --logs "$LOGS" -- \
    --resident-experts --pool-affinity all --prefill-cpu-share 0 --spec 8 \
    --vram-reserve-mib 1000 --ram-reserve-mib 0 --prompt-cache-every 8192 --prompt-cache 3 \
    --kv int8 --short-read 64 --prefill auto:4096 --kv-resident 32768 --batch 3 --vision \
    --grammar on --dump-routing "$TRACE" 2>&1 | tail -14
bench_status=${PIPESTATUS[0]}

systemctl --user start "$UNIT"
trap - EXIT

echo -n "unit:   "
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID --value | tr '\n' ' '
echo
"$REPO/.venv/bin/python" "$HERE/halo_ready.py" 240
ready_status=$?
echo "trace:  $(ls -la "$TRACE" 2>/dev/null || echo missing)"
echo "bench exit:  $bench_status"
echo "ready exit:  $ready_status"
exit "$bench_status"
