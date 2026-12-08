#!/usr/bin/env bash
# The --vision-weights A/B, run 2026-12-08 on the host that serves the pack in README.md.
#
#   steps.sh                      phases 1 to 4, then the cpu suite with the engine down
#
# Four phases in the order CONTRIBUTING §6 asks for: resident, on-demand, on-demand, resident.  One restart per
# arm; the arm is the `vision-weights` key of the served halo_config.json and nothing else differs.  Each phase
# prints measure.py's raw output to abba-<phase>.txt here and appends its environment block (arm proof from the
# engine's own `image encoder ready` line, the engine's sha256, the branch sha, load average, power limit) to
# abba-run-record.txt.  Fresh seed images per phase: one that has already been encoded is answered from the
# encoded-image disk cache and never reaches the encoder.
#
# The engine is the served user unit, so the run restores halo_config.json and bin/halocline on any exit path and
# leaves the host with the engine answering.  NEWBIN=<path> installs that engine binary first (skipped when it
# already matches bin/halocline byte for byte).
set -uo pipefail

repo=${REPO:-$HOME/projects/halocline}
out=${OUT:-/var/tmp/halo-pr56}          # scratch: pristine copies, the raw phase files before they land here
evaldir=$(cd "$(dirname "$0")" && pwd)
raw=$out/raw
unit=halocline.service
api=http://127.0.0.1:9931
mkdir -p "$out/tmp" "$raw"

export TMPDIR=$out/tmp                  # the conversation-store test keeps 4 GiB of its volume free: /tmp is tmpfs
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/1000}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/1000/bus}

sc() { systemctl --user "$@"; }
loaded() { curl -s -m 5 "$api/health" | grep -q '"loaded": true'; }
set_arm() {   # one key of the served config, everything else left alone
    "$repo/.venv/bin/python" - "$repo/halo_config.json" "$1" <<'PY'
import json, sys
path, arm = sys.argv[1], sys.argv[2]
with open(path) as f:
    cfg = json.load(f)
cfg["engine"]["vision-weights"] = arm
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
}

[[ -f $out/halo_config.pristine.json ]] || cp -p "$repo/halo_config.json" "$out/halo_config.pristine.json"

# build the tree as it stands, so the engine that runs the phases is the engine these sources produce
cmake --build "$repo/build" --parallel 8 > "$out/build-final.log" 2>&1
build_rc=$?
echo "build-final exit=$build_rc $(date -Is)" >> "$out/run-record.txt"
[[ $build_rc -eq 0 ]] || exit 1

swap_bin=0
if [[ -n ${NEWBIN:-} && -f ${NEWBIN:-} ]] && ! cmp -s "$NEWBIN" "$repo/bin/halocline"; then
    [[ -f $out/halocline.pristine ]] || cp -p "$repo/bin/halocline" "$out/halocline.pristine"
    cp -f "$NEWBIN" "$repo/bin/halocline.new" && mv -f "$repo/bin/halocline.new" "$repo/bin/halocline"
    swap_bin=1
    echo "installed ${NEWBIN} as bin/halocline $(date -Is)" >> "$out/run-record.txt"
fi

wait_ready() {   # loaded, then one text completion through the served model's own id
    local i model
    for i in $(seq 1 120); do loaded && break; sleep 10; done
    loaded || return 1
    model=$(curl -s -m 10 "$api/v1/models" | grep -o '"id": "[^"]*"' | head -1 | cut -d'"' -f4)
    for i in $(seq 1 12); do
        if curl -s -m 60 -H 'content-type: application/json' \
             -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}],\"max_tokens\":4,\"temperature\":0}" \
             "$api/v1/chat/completions" | grep -q '"choices"'; then return 0; fi
        sleep 5
    done
    return 1
}

restore() {   # the config the host came with, the binary it came with, and a live engine
    cp -f "$out/halo_config.pristine.json" "$repo/halo_config.json"
    if [[ $swap_bin -eq 1 && -f $out/halocline.pristine ]]; then
        cp -f "$out/halocline.pristine" "$repo/bin/halocline.new" && mv -f "$repo/bin/halocline.new" "$repo/bin/halocline"
        echo "restored the previous bin/halocline $(date -Is)" >> "$out/run-record.txt"
    fi
    sc restart "$unit" || true
    wait_ready || echo "WARNING: the engine was not confirmed ready by the restore $(date -Is)" >> "$out/run-record.txt"
}
trap restore EXIT

record() {   # one phase's environment block
    local name=$1 arm=$2 secs=$3
    {
        echo "== phase $name arm=$arm restart-to-ready=${secs}s  $(date -Is)"
        echo "   head $(git -C "$repo" rev-parse --short HEAD)  engine sha256 $(sha256sum "$repo/bin/halocline" | cut -d' ' -f1)"
        echo "   config vision-weights: $(grep -o '"vision-weights": "[a-z-]*"' "$repo/halo_config.json")"
        curl -s -m 10 "$api/api/logs?after=0&limit=500" | grep -o 'image encoder ready[^"]*' | tail -1 | sed 's/^/   engine line: /'
        echo "   loadavg $(cat /proc/loadavg)"
        nvidia-smi --query-gpu=power.limit,clocks_event_reasons.active,memory.used,utilization.gpu,temperature.gpu \
                   --format=csv,noheader | sed 's/^/   gpu: /'
    } >> "$out/run-record.txt"
}

phase() {   # name arm seed-base count restart?(1|0)
    local name=$1 arm=$2 seed=$3 count=$4 restart=$5 t0 t1
    if [[ $restart -eq 1 ]]; then
        set_arm "$arm"
        sc restart "$unit"
        t0=$(date +%s)
        wait_ready || { echo "phase $name: the engine did not come ready" >> "$out/run-record.txt"; exit 1; }
        t1=$(date +%s)
    else
        t0=$(date +%s); t1=$(date +%s)
    fi
    record "$name" "$arm" "$((t1 - t0))"
    ( cd "$evaldir" && "$repo/.venv/bin/python" measure.py "$seed" "$count" ) > "$raw/$name.txt" 2>&1
    echo "   measure.py exit=$?  $(date -Is)" >> "$out/run-record.txt"
}

phase 1-resident      resident   4100000 2  1
phase 2-on-demand     on-demand  4100100 2  1
phase 3-on-demand-20  on-demand  4100200 20 0
phase 4-resident      resident   4100300 2  1

# The cpu suite last, and a second time with the engine stopped.  It passes both ways; an earlier run of the same
# command was refused the staging cudaHostAlloc in tests/core/file_expert_source_test.cpp ("cannot allocate pinned
# memory") by an engine that had been up since the previous evening, so the second condition is recorded too.
sc stop "$unit"
{
    echo "=== ctest -L cpu with the engine down $(date -Is)"
    ctest --test-dir "$repo/build" -L cpu -j "$(nproc)" --output-on-failure
    echo "=== ctest exit=$? $(date -Is)  load $(cat /proc/loadavg)"
} > "$out/cpu-suite-engine-down.log" 2>&1

echo "ALL PHASES DONE $(date -Is)" >> "$out/run-record.txt"
printf 'rc=0\n' > "$out/phases.done"
