"""Berth lease state for the Console's fleet blades.

The console already knows each model's Berth name (its fleet entry's `lease`, or `engine`); this reads what Berth
says it is doing now, without importing Berth:

* gateway mode (`[console] gateway = ...`): GET /v1/berth/board, the switchboard's read side (holders per card);
* console mode under Berth (`[console] berth = "berth"`): `berth status --format json` (the CLI contract in
  Berth's docs/interfaces.md).

Every field the source does not carry stays None: the pill shows what is known and a dash for the rest.
"""
from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request

FIELDS = ("state", "priority", "pinned", "turn_s", "age_s", "used_bytes", "needs_bytes", "training", "position",
          "estimate_s", "engine")


def _pill(row: dict, source: str) -> dict:
    """One lease row (proto.Lease) as the pill's fields."""
    out = {k: None for k in FIELDS}
    out.update({
        "state": row.get("state"), "priority": row.get("priority"), "pinned": bool(row.get("pinned")),
        "turn_s": row.get("turn_s", row.get("min_turn_s")),
        "age_s": row.get("age_seconds"), "used_bytes": row.get("used"),
        "needs_bytes": row.get("needs"), "training": bool(row.get("training")),
        "position": row.get("position") or None, "estimate_s": row.get("estimate_start_s"),
        "engine": row.get("engine"), "source": source,
    })
    return out


def _holder_matches(holder: str, *names: str | None) -> bool:
    if not holder:
        return False
    for n in names:
        if not n:
            continue
        if holder == n or holder.endswith(f"({n})") or holder.startswith(n + " "):
            return True
    return False


def parse_status(doc: dict, name: str) -> dict | None:
    """`name`'s lease from `berth status --format json` (proto.Status), active lease first, then a waiter."""
    if not isinstance(doc, dict):
        return None
    for key in ("leases", "waiting"):
        rows = doc.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if row.get("engine") == name or row.get("group") == name or row.get("id") == name:
                return _pill(row, "cli")
    return None


def parse_board(doc: dict, name: str) -> dict | None:
    """`name`'s holder row from GET /v1/berth/board: the card's holders, then the engine row."""
    if not isinstance(doc, dict):
        return None
    for card in doc.get("cards") or []:
        if not isinstance(card, dict):
            continue
        for h in card.get("holders") or []:
            if isinstance(h, dict) and _holder_matches(str(h.get("name") or ""), name):
                pill = _pill({"engine": name, "state": h.get("state"), "pinned": h.get("pinned")}, "board")
                pill["card"] = card.get("card")
                return pill
    for e in doc.get("engines") or []:
        if isinstance(e, dict) and (e.get("name") == name or e.get("engine") == name):
            return _pill({"engine": name, "state": e.get("state")}, "board")
    return None


def _gateway_board(fleet) -> dict | None:
    key = fleet.gateway_key() if hasattr(fleet, "gateway_key") else None
    url = fleet.gateway.rstrip("/") + "/v1/berth/board"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=2.0) as r:
            return json.loads(r.read())
    except (OSError, ValueError, urllib.error.HTTPError):
        return None


def _cli_status(berth: str) -> dict | None:
    try:
        out = subprocess.run([berth, "status", "--format", "json"], capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        return json.loads(out.stdout)
    except ValueError:
        return None


def read_pills(fleet) -> dict[str, dict]:
    """{model name: pill} for models that name a Berth lease/engine.  Empty when Berth is absent or silent."""
    wanted = [(m.name, m.lease or getattr(m, "engine", None) or m.name) for m in fleet.models
              if getattr(m, "lease", None) or getattr(m, "engine", None)]
    if not wanted:
        return {}
    if getattr(fleet, "gateway", None):
        doc, parser = _gateway_board(fleet), parse_board
        source = "gateway"
    elif getattr(fleet, "berth", None):
        doc, parser = _cli_status(fleet.berth), parse_status
        source = "cli"
    else:
        return {}
    if not doc:
        return {}
    out = {}
    for model_name, berth_name in wanted:
        pill = parser(doc, berth_name) or (parser(doc, model_name) if berth_name != model_name else None)
        if pill:
            out[model_name] = pill
    return {k: {**v, "source": source} for k, v in out.items()}
