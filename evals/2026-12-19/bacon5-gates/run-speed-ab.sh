#!/usr/bin/env bash
# Speed ABBA: REF, NEW, NEW, REF with the standard fixtures. Run under a berth training lease.
# Usage: run-speed-ab.sh REF_TREE NEW_TREE LABEL [PACK] [extra engine args...]
set -u
REF=$1; NEW=$2; LABEL=$3
PACK=${4:-/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo}
shift 4 2>/dev/null || shift $#
OUT=/home/tcrypt/halo-gates/logs/$LABEL
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/var/tmp/halo-cuda/p135/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset CUDA_VISIBLE_DEVICES
{
  date -Is; echo "ref=$REF new=$NEW pack=$PACK extra=$*"
  nvidia-smi --query-gpu=name,driver_version,memory.used,power.limit,temperature.gpu,clocks.sm --format=csv
} > "$OUT/env.txt" 2>&1
for run in ref1 new1 new2 ref2; do
  case $run in ref*) T=$REF ;; *) T=$NEW ;; esac
  B=$T/build/bin; [ -x "$B/halocline-bench" ] || B=$T/bin
  echo "$(date +%T) start $run $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C" >> "$OUT/env.txt"
  "$B/halocline-bench" --model "$PACK" -t conv,struct,prose -p 32768 --seed 1 --logs "$OUT/$run" -o json \
      -- --kv int8 "$@" > "$OUT/$run.json" 2> "$OUT/$run.err"
  echo "$(date +%T) end $run rc=$?" >> "$OUT/env.txt"
done
python3 - "$OUT" <<'EOF'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, f"{p}.{k}" if p else k)
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o
rows = {}
for r in ("ref1", "new1", "new2", "ref2"):
    try:
        j = json.loads((d / f"{r}.json").read_text())
    except Exception as e:
        print(r, "unreadable:", e); continue
    for k, v in flat(j):
        if isinstance(v, (int, float)) and any(s in k.lower() for s in ("tps", "tok_s", "tokens_per_s", "decode", "prefill")):
            rows.setdefault(k, {})[r] = v
with open(d / "summary.md", "w") as f:
    f.write("| metric | ref1 | new1 | new2 | ref2 | new/ref |\n|---|---|---|---|---|---|\n")
    for k, v in sorted(rows.items()):
        if len(v) < 4: continue
        ref = (v["ref1"] + v["ref2"]) / 2; new = (v["new1"] + v["new2"]) / 2
        ratio = f"{new / ref:.3f}" if ref else "-"
        f.write(f"| {k} | {v['ref1']:.4g} | {v['new1']:.4g} | {v['new2']:.4g} | {v['ref2']:.4g} | {ratio} |\n")
print((d / "summary.md").read_text())
EOF
