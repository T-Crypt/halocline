#!/bin/bash
# The measurements, run under the berth lease by host_row.sh with the serving unit stopped.
#
# Every artifact is a file in the record's directory, in the same shapes as ../pcie-frac-cpu-matrix/ so the two rows
# can be read side by side.  Nothing here changes configuration: HALO_SCRATCH_PCIE_FRAC stays unset, so the share is
# the one the startup probe decides.
set -u
D=/home/sam/projects/halocline/evals/2026-12-06/7950x3d-row
REPO=/home/sam/projects/halocline
BIN=$REPO/build/upstream-stage/bin
PACK=$REPO/models/QFN-UD-IQ3_XXS-draft64.halo
unset HALO_SCRATCH_PCIE_FRAC

echo "== what runs =="                     | tee "$D/runs.txt"
sha256sum "$BIN"/halocline "$BIN"/halocline-bench "$BIN"/halocline-probe | tee -a "$D/runs.txt"
ls -l "$PACK" | tee -a "$D/runs.txt"
echo "taskset $(taskset -pc $$ 2>/dev/null | sed 's/.*list: //')" | tee -a "$D/runs.txt"
echo "berth lease held as halocline, unit stopped" | tee -a "$D/runs.txt"

echo "== gpu.txt =="
{
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,power.max_limit,pcie.link.gen.max, \
pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.sm \
    --format=csv
  for d in /sys/bus/pci/devices/*:01:00.0; do
    echo "sysfs dir $d"
    for f in max_link_speed current_link_speed max_link_width current_link_width; do
      printf '%s %s\n' "$f" "$(cat "$d/$f" 2>/dev/null)"
    done
  done
} > "$D/gpu.txt" 2>&1

echo "== hardware.txt (halocline-bench --hardware) =="
"$BIN/halocline-bench" --hardware > "$D/hardware.txt" 2>&1
echo "hardware exit=$?"

echo "== probe.txt (halocline-probe --model) =="
mkdir -p "$D/probe-logs"
"$BIN/halocline-probe" --model "$PACK" --logs "$D/probe-logs" > "$D/probe.txt" 2>&1
echo "probe exit=$?"

echo "== one --decode-timing run (the reference bench form, share auto) =="
mkdir -p "$D/timing/frac-auto"
"$BIN/halocline-bench" --model "$PACK" -t conv,struct,prose --seed 1 -o json \
  --logs "$D/timing/frac-auto" -- --kv int8 --decode-timing \
  > "$D/timing/frac-auto/bench.json" 2> "$D/timing/frac-auto/bench.err"
echo "timing exit=$?"
grep -o 'PCIe probe: [^;]*' "$D/timing/frac-auto"/*.log 2>/dev/null | tail -2

echo "== probe_idle_link.sh (the reference loop, 6 s idle per case) =="
[ -x "$D/probe" ] || /opt/cuda/bin/nvcc -O2 -arch=sm_89 "$D/scripts/probe.cu" -o "$D/probe"
bash "$D/probe_idle_link.sh" > "$D/probe_idle_link.txt" 2>&1
echo "idle-link exit=$?"

echo "== long idle (this host parks after minutes of quiet, not seconds) =="
sleep 200
G0=$(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader)
{
  echo "idle_gen,width=$G0"
  for c in "startup 256 4" "probe 64 6" "cold 64 6"; do
    echo "$(cd "$D" && eval ./probe $c)"
  done
} > "$D/probe_idle_link_long.txt" 2>&1
echo "long idle done: $(head -1 "$D/probe_idle_link_long.txt")"
