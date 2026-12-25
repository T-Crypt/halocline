from pathlib import Path
import json

root = Path(__file__).parent
for arm in ("A1", "B1", "B2", "A2"):
    report = json.loads((root / f"abbaB-{arm}-bench.json").read_text())
    print(arm, report["power_limit"], report["engine_info"]["expert_slots"])
    for row in report["results"]:
        if "engine_tok_s" in row:
            print(row["test"], row["engine_tok_s"], "tokens/s")
        else:
            print(row["test"], row["ms_per_window"], "ms/window", row["passes_per_s"], "passes/s", row["finish"])
