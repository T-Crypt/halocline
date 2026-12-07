#!/bin/bash
# Price the CPU mask the serving unit runs under: ABBA of the decode fixtures with the engine pinned to the unit's
# CPUAffinity=0-7 and to 0-15, with nothing else changed.
#
# The pool size comes from the mask: detect_cpu_topology() in src/platform/cpu.cpp reads this process's allowed CPUs
# (detail::get_thread_affinity), keeps one logical CPU per physical core and drops one for the host thread, and
# auto_pool_workers() in src/program/auto_plan.cpp sizes the expert pool from that. So a wider mask changes the worker
# count by itself, and the engine's startup line reports it. The mask is what is being priced, so it is reproduced here
# by pinning the engine process with taskset: the unit, its fragment and halo_config.json are left exactly as they are.
#
# OMP_PLACES / OMP_PROC_BIND are exported because the live engine carries them in its environment and they are what
# pins the OpenMP master thread to one core; every arm gets them, so only the mask differs.
#
# The card is what halocline.service holds under a berth lease, and an agent session's tokens are served by that
# engine, so the unit is stopped for the run: every exit path starts it again and proves a one-token completion.
#
#   scripts/halo_aff_abba.sh                       # arms a1=0-7 b1=0-15 b2=0-15 a2=0-7 into $OUT
#   ARMS="c1=0-15 c2=0-7" OUT=/var/tmp/other scripts/halo_aff_abba.sh
set -u
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/1000}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/1000/bus}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
UNIT=halocline.service
BIN=${BIN:-$REPO/build/upstream-stage/bin}
MODEL=${MODEL:-$REPO/models/QFN-UD-IQ3_XXS-draft64.halo}
OUT=${OUT:-/var/tmp/halo_aff_abba}
ARMS=${ARMS:-a1=0-7 b1=0-15 b2=0-15 a2=0-7}
FIXTURES=${FIXTURES:-conv,struct,prose}
SEED=${SEED:-7}

# environment the serving unit gives its engine (its fragment's Environment= lines), plus the OpenMP placement it carries
export TMPDIR=$REPO/state/tmp
export XDG_CACHE_HOME=$REPO/state/cache
export CUDA_CACHE_PATH=$REPO/state/cuda-cache
export OMP_PLACES=cores
export OMP_PROC_BIND=true

restore() {
  pkill -f 'halocline-bench' 2>/dev/null
  pkill -f "$BIN/halocline --serve" 2>/dev/null
  sleep 2
  systemctl --user is-active --quiet "$UNIT" || systemctl --user start "$UNIT"
  "$REPO/.venv/bin/python" "$HERE/halo_ready.py" 300
  echo "restore: ready exit $?"
}
trap restore EXIT

systemctl --user stop "$UNIT"
sleep 3
echo "unit: $(systemctl --user show "$UNIT" -p ActiveState --value)"

# the live engine's argv (read from /proc/<MainPID>/cmdline), less what the bench owns: --serve, --model, --gpu, and
# --max-context, which the bench sizes to the fixtures
ENGINE_FLAGS=(--resident-experts --pool-affinity all --prefill-cpu-share 0 --spec 8
              --vram-reserve-mib 1000 --ram-reserve-mib 0 --prompt-cache-every 8192 --prompt-cache 3
              --kv int8 --short-read 64 --prefill auto:4096 --kv-resident 32768 --batch 3 --vision
              --grammar on)

run_arm() {
  local tag=$1 mask=$2
  local ldir="$OUT/$tag"
  rm -rf "$ldir"
  mkdir -p "$ldir"
  echo "=== arm $tag: taskset -c $mask"
  taskset -c "$mask" sh -c 'grep Cpus_allowed_list /proc/self/status'
  timeout 1200 taskset -c "$mask" "$BIN/halocline-bench" \
      --model "$MODEL" -t "$FIXTURES" --seed "$SEED" -o json --logs "$ldir" -- \
      "${ENGINE_FLAGS[@]}" > "$OUT/$tag.json" 2> "$OUT/$tag.err"
  local status=$?
  echo "bench exit: $status"
  grep -a -m1 'expert-pool workers' "$ldir/engine.log" 2>/dev/null || echo "(no pool line)"
  tail -1 "$OUT/$tag.err"
}

for arm in $ARMS; do
  run_arm "${arm%%=*}" "${arm#*=}"
done

systemctl --user start "$UNIT"
trap - EXIT
echo -n "unit:   "
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID --value | tr '\n' ' '
echo
"$REPO/.venv/bin/python" "$HERE/halo_ready.py" 240
echo "ready exit: $?"
ls -la "$OUT"
