#!/usr/bin/env bash
# Phase 2 on base Qwen/Qwen4-35B-A3B (aphotic, 2026-12-10; retargeted per handoff section 5a).
# Every step skips existing outputs, so this is resumable after a restart.
# Gates: the script stops after step 3 (gates/g4.ok) and after the G5 plan (gates/g5.ok).
# Check the gate, write STATUS-phase2.md, then create the marker to continue.
# Dry run: PHASE2_DRY_RUN=1 bash scripts/run_phase2_qwen4.sh  (prints commands, changes nothing)
set -euo pipefail
cd "$(dirname "$0")/.."

DRY=${PHASE2_DRY_RUN:-0}
unset PHASE2_DRY_RUN

# Every GPU llama.cpp step must run under a Berth lease, not as a stowaway.
export BERTH_PRIORITY=batch
export BERTH_NEEDS_MIB=22000
export BERTH_WAIT=15m0s
export BERTH_AS=quantlab-phase2
BERTH=/home/tcrypt/.local/bin/berth

mkdir -p logs gates
if [ "$DRY" != "1" ]; then
  # one run at a time; a second copy exits instead of stepping on outputs
  exec 9>logs/phase2.lock
  flock -n 9 || { echo "another phase-2 run holds logs/phase2.lock"; exit 1; }
  # F5: record the lease id of every grant and drain for the whole run.
  if ! pgrep -f "[b]erth events -f" >/dev/null 2>&1; then
    # 9>&- so the logger does not inherit the phase-2 flock and hold it after an exit
    nohup setsid "$BERTH" events -f >> logs/berth-events.log 2>&1 9>&- &
  fi
fi

. .venv/bin/activate
Q="python -m quantlab -c configs/recipe-qwen4-35b-base.yaml"
[ "$DRY" = "1" ] && Q="$Q --dry-run"
M=qwen4-35b-a3b-base
BASE="quants/$M/$M-Q4_K_M-mixB.gguf"

gate() {
  local name=$1 why=$2
  if [ "$DRY" = "1" ]; then
    echo "[dry-run] would stop at gate $name: $why"
    return 0
  fi
  echo "[gate] $name: $why"
  echo "[gate] waiting for gates/$name.ok (write the result in STATUS-phase2.md first)"
  while [ ! -f "gates/$name.ok" ]; do sleep 60; done
  echo "[gate] $name passed"
}

# 1. per-bucket imatrices on the Q8_0 proxy, 200 x 512 each (~4 h each, ~21 h total).
# Pinned only for this step: a drain would leave a partial file (F5).
export BERTH_PINNED=1
$Q imatrix collect --profile B --chunks 200 \
  --files calib-security.txt calib-code.txt calib-agentic.txt calib-systems.txt calib-general.txt
unset BERTH_PINNED

# F1: a resume after a drain or kill must not keep a partial imatrix.
if [ "$DRY" != "1" ]; then
  python - <<'PY'
from pathlib import Path
from quantlab.imatrix_io import read_imatrix

M, N = "qwen4-35b-a3b-base", 200
bad = []
for p in sorted(Path(f"imatrices/{M}").glob(f"B-*-c512-n{N}.imatrix.gguf")):
    got = read_imatrix(p).chunk_count
    print(f"[check] {p.name}: chunk_count={got}")
    if got != N:
        bad.append((str(p), got))
if bad:
    raise SystemExit(f"incomplete imatrices: {bad}; collect again")
PY
fi

# 2. lambda-mixed profile B (seconds)
$Q imatrix profile --profile B --source-profile B
# general-heavy profile G for the 7a rungs (same per-bucket files, seconds)
$Q imatrix profile --profile G --source-profile B

# 3. Q8_0 reference log-probs per domain (~40-50 GB on disk)
$Q eval base --profile B

gate g4 "G4: S1 reference read-back, S2 domain floor and S3 BF16 self-check before any tier is scored"

# 4. Q6_K and Q4_K_M with the mix-B imatrix, the Qwen4 floors and the Q8_0 extras
$Q quantize --imatrix "imatrices/$M/mix-B.imatrix.gguf" --tag mixB

# 5. fidelity of those tiers
if [ "$DRY" = "1" ]; then
  MODELS="quants/$M/$M-Q6_K-mixB.gguf quants/$M/$M-Q4_K_M-mixB.gguf"
else
  MODELS="$(ls quants/$M/*mixB.gguf)"
fi
$Q eval kld $MODELS --profile B

# G5: print groups, base types and the run count; compare with F4 before the sweep.
# Set sensitivity.noise_floor to 2 x the SE printed by step 5 (unless smaller than 0.0005).
if [ "$DRY" != "1" ]; then
  $Q sens sweep --imatrix "imatrices/$M/mix-B.imatrix.gguf" --profile B --name q4km-mixB \
    --base-quant "$BASE" --plan
fi
gate g5 "G5: confirm the printed groups, base types and run count, then continue"

# 6. measured-KLD role sweep around the Q4_K_M tier (F4 skip; expected ~44 runs)
$Q sens sweep --imatrix "imatrices/$M/mix-B.imatrix.gguf" --profile B --name q4km-mixB \
  --base-quant "$BASE"

# 7. equal-size allocation; the command to build the assembled model is printed
if [ "$DRY" != "1" ]; then
  $Q sens allocate --profile B --name q4km-mixB --delta-mb 0 --out "experiments/alloc-$M-q4km-same.txt"
fi
echo "PHASE2_SWEEP_DONE"
