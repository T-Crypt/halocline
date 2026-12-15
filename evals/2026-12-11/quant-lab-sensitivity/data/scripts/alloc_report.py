#!/usr/bin/env python3
"""Allocator report: the chosen type per group next to the raw per-domain deltas.

Reads the sensitivity sweep rows, the base row, the recipe floors and the allocator's
tensor-type file. Writes a markdown report with the per-domain deltas, each domain's floor,
the clearing domains, and a flag when a pick rests on one domain just over its floor.

    .venv/bin/python scripts/alloc_report.py > logs/alloc-report-q4km-same.md
"""
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
NAME = "q4km-same"
rows_path = ROOT / f"results/qwen4-35b-a3b-base/sens-{NAME.split('-')[0]}-mixB.jsonl"
base_path = ROOT / f"results/qwen4-35b-a3b-base/sens-{NAME.split('-')[0]}-mixB-base.json"
alloc_path = ROOT / f"experiments/alloc-qwen4-35b-a3b-base-{NAME}.txt"

cfg = yaml.safe_load((ROOT / "configs/recipe-qwen4-35b-base.yaml").read_text())
S = cfg["sensitivity"]
floors = S["noise_floor"]
tail_weight = S.get("tail_weight", 0.0)
weights = cfg["profiles"]["B"]
candidates = {"Q3_K", "IQ4_XS", "Q5_K", "Q6_K"}
base_types = {
    "attn_output": "Q8_0", "attn_qkv_gate": "Q8_0", "attn_qkv_split": "Q8_0", "attn_v": "Q8_0",
    "ffn_down_exps": "Q4_K + Q6_K", "ffn_down_shexp": "Q4_K + Q6_K",
    "ffn_gate_up_exps": "Q4_K", "ffn_gate_up_shexp": "Q4_K",
    "ple_key": "Q8_0", "ple_value": "Q8_0", "ssm_out": "Q8_0",
}
ROLE_GROUP = {"attn_k": "attn_qkv_split", "attn_q": "attn_qkv_split",
              "ffn_gate_exps": "ffn_gate_up_exps", "ffn_up_exps": "ffn_gate_up_exps",
              "ffn_gate_shexp": "ffn_gate_up_shexp", "ffn_up_shexp": "ffn_gate_up_shexp"}
pairs = {"ffn_gate_up_exps": [(9, 131), (9, 215), (10, 8), (11, 193), (13, 177)],
         "ffn_down_exps": [(9, 131), (9, 215), (10, 8), (11, 193), (13, 177)]}


def group_of(tensor: str) -> str:
    t = tensor.replace("\\.", ".")
    parts = t.split(".")
    role = parts[2] if parts[0] == "blk" else parts[0]
    return ROLE_GROUP.get(role, role)


def main() -> None:
    base = json.loads(base_path.read_text())
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    chosen_types: dict[str, set[str]] = {}
    for line in alloc_path.read_text().splitlines():
        m = re.match(r"^\^\((.*)\)\$=(\S+)$", line.strip())
        if not m:
            continue
        for tensor in m.group(1).split("|"):
            chosen_types.setdefault(group_of(tensor), set()).add(m.group(2).upper())

    print("# Allocator report: Q4_K_M base, same-size budget (`--delta-mb 0`)")
    print()
    print("Built by `scripts/alloc_report.py` from the 44-row sensitivity sweep. The allocator")
    print("changed one group: `attn_qkv_split` from Q8_0 to Q5_K, freeing 66.8 MB, with a")
    print("predicted weighted dKLD of -0.00046 (negative means lower). That number is inside the")
    print("per-domain floors; it is a tail-driven size swap, not a quality win.")
    print()
    print("## Picks and deltas")
    print()
    print("| group | base | chosen | security | code | agentic | systems | clearing | flag |")
    print("|---|---|---|---:|---:|---:|---:|---|---|")
    groups = sorted(g for g in chosen_types if g in base_types)
    for group in groups:
        types = chosen_types[group]
        if len(types) == 1 and next(iter(types)) in candidates:
            chosen = next(iter(types))
            row = next((r for r in rows if r["group"] == group and r["type"] == chosen), None)
            if row is None:
                continue
            cells = []
            clear = []
            ratios = []
            for d in ["security", "code", "agentic", "systems"]:
                delta = row["domains"][d]["kld_mean"] - base["domains"][d]["kld_mean"]
                floor = floors.get(d, 0.0)
                hit = abs(delta) >= floor
                if hit:
                    clear.append(d)
                    ratios.append(abs(delta) / floor if floor else 0)
                cells.append(f"{delta:+.6f}" + (" !" if hit else ""))
            flag = ""
            if len(clear) == 1 and ratios and 1 <= ratios[0] < 1.2:
                flag = "one domain just over its floor"
            elif not clear:
                flag = "tail only"
            print(f"| `{group}` | {base_types.get(group, '?')} | {chosen} | " +
                  " | ".join(cells) + f" | {', '.join(clear) or 'none'} | {flag} |")
        else:
            print(f"| `{group}` | {base_types.get(group, '?')} | base | - | - | - | - | - | no change |")
    print()
    print("`!` marks a delta at or above that domain's floor: " +
          ", ".join(f"{d} {floors[d]:.6f}" for d in ["security", "code", "agentic", "systems"]) + ".")
    print()
    print("Floors are `2x` the largest step-5 SE per domain, a noise gate, not a significance test.")
    print()
    print("## The one change, per domain")
    print()
    row = next(r for r in rows if r["group"] == "attn_qkv_split" and r["type"] == "Q5_K")
    total = 0.0
    total_w = 0.0
    for d in ["security", "code", "agentic", "systems"]:
        v = row["domains"][d]
        b = base["domains"][d]
        delta = v["kld_mean"] - b["kld_mean"]
        gated = 0.0 if abs(delta) < floors.get(d, 0.0) else delta
        tail = tail_weight * (v["kld_p99"] - b["kld_p99"]) if tail_weight else 0.0
        total += weights.get(d, 0.0) * (gated + tail)
        total_w += weights.get(d, 0.0)
        print(f"- {d}: mean delta {delta:+.6f}, floor {floors.get(d, 0.0):.6f}, "
              f"tail {tail:+.6f}, gated mean {gated:+.6f}")
    print()
    print(f"Weighted cost: {total / max(total_w, 1e-12):+.6f} (profile B weights, four domains).")
    print("The mean delta clears the floor only on systems (+0.002619 against 0.002220, 1.18x).")
    print("The pick is negative because the p99 tail improves on code and agentic, not because")
    print("the mean KLD improves. Treat it as a size swap inside the noise.")
    print()
    print("## Uncalibrated expert pairs")
    print()
    print("The mix-B imatrix has zero counts for these (layer, expert) pairs, so llama-quantize")
    print("`fb8774a79` fills them with flat weights (15 zero rows of 30,720):")
    print()
    for group, plist in pairs.items():
        print(f"- `{group}`: " + ", ".join(f"layer {l} expert {e}" for l, e in plist))
    print()
    print("Any borderline pick in these groups or layers stays a quantization artifact, not an")
    print("allocator preference.")


if __name__ == "__main__":
    main()
