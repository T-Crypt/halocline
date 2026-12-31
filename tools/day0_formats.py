#!/usr/bin/env python3
"""day0_formats - will this GGUF tier run on Halocline's fast kernels?  The day-0 check for a new Qwen4 release.

Reads only the GGUF headers (local files, or http(s) URLs by range request: a few MiB, the weights are not fetched),
groups the tensors by the role the qwen4exp engine gives them, and checks each role's types against the support
tables parsed from this checkout's own sources, so the answer is the build's and cannot drift from it:

  routed experts   gate/up in DM_GU_FMTS, down in DM_D_FMTS, the (gate/up, down) pair in DM_PAIRS (dec_moe.cuh);
                   the grouped glue's full-width kernels are built for n_ff == 640 and other widths need the generic
                   down formats (dec_moe_host.cuh dm_ff_ok), reported as a shape note
  dense projections and the shared expert
                   native_dense_supported: native_mmvq_supported (native_mmvq.cu) or BF16 (type 30)
  hyper-connections  Q8_0 (8-bit copy, value for value) or BF16 up matrices (kept BF16); others are cast to 8 bits
  output head      Q8_0 / Q5_K / Q6_K have the fast heads (bit-plane, proxy); other types take the generic head
  token embedding  Q8_0 (native) or embed_type_supported (iq_kernels.cu)

    python3 tools/day0_formats.py SHARD [SHARD ...]          every shard of one tier (split GGUFs: list them all)
    python3 tools/day0_formats.py --json SHARD ...           machine-readable

Exit 0 when every role has a fast path, 1 when something falls back or is refused, 2 on a read error.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import struct
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 40: "Q4_TL", 42: "Q2_0"}


def tname(t: int) -> str:
    return NAMES.get(t, f"type{t}")


# ---------------------------------------------------------------------------------------------- the engine's tables
def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def tables() -> dict:
    moe = _src("src/models/qwen4exp/kernels/dec_moe.cuh")

    def macro(name: str) -> str:
        m = re.search(rf"#define {name}\(X\)((?:[^\n]*\\\n)*[^\n]*)", moe)
        if not m:
            raise RuntimeError(f"{name} not found in dec_moe.cuh")
        return m.group(1)

    gu = {int(x) for x in re.findall(r"X\((\d+)\)", macro("DM_GU_FMTS"))}
    down = {int(x) for x in re.findall(r"X\((\d+)\)", macro("DM_D_FMTS"))}
    pairs = {(int(a), int(b)) for a, b in re.findall(r"X\((\d+),\s*(\d+)\)", macro("DM_PAIRS"))}
    mm = _src("src/kernels/cuda/native_mmvq.cu")
    body = re.search(r"bool native_mmvq_supported\(int ggml_type\) noexcept \{(.*?)\}", mm, re.S).group(1)
    dense = {int(x) for x in re.findall(r"ggml_type == (\d+)", body)}
    if re.search(r"native_dense_supported\(int ggml_type\) noexcept \{[^}]*ggml_type == 30", mm):
        dense.add(30)
    iq = _src("src/kernels/cuda/iq_kernels.cu")
    emb = re.search(r"bool embed_type_supported\(int t\) noexcept \{ return ([^;]*);", iq).group(1)
    embed = {int(x) for x in re.findall(r"t == (\d+)", emb)} | ({16, 17, 18, 19, 20, 21, 22, 23, 29} if "is_iq" in emb else set())
    embed.add(8)   # the native Q8_0 embedding (core/native_embed)
    host = _src("src/models/qwen4exp/kernels/dec_moe_host.cuh")
    glue_ff = re.search(r"static bool dm_ff_ok\(int d_type, int64_t n_ff\) \{\s*if \(n_ff == (\d+)\) return true;", host)
    return {"gu": gu, "down": down, "pairs": pairs, "dense": dense, "embed": embed, "head": {8, 13, 14},
            "hc": {8, 30}, "glue_n_ff": int(glue_ff.group(1)) if glue_ff else None}


# ---------------------------------------------------------------------------------------------- GGUF headers
class Reader:
    def __init__(self, src: str):
        self.src, self.buf, self.pos = src, b"", 0
        self.fh = None if src.startswith(("http://", "https://")) else open(src, "rb")

    def _more(self, n: int) -> None:
        if self.fh is not None:
            chunk = self.fh.read(n)
        else:
            req = urllib.request.Request(self.src, headers={"Range": f"bytes={len(self.buf)}-{len(self.buf) + n - 1}",
                                                            "User-Agent": "gguf-header-reader"})
            chunk = urllib.request.urlopen(req, timeout=60).read()
        if not chunk:
            raise EOFError(f"{self.src}: header ends early")
        self.buf += chunk

    def take(self, n: int) -> bytes:
        while self.pos + n > len(self.buf):
            self._more(max(n, 8 << 20))
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u(self, f: str):
        return struct.unpack("<" + f, self.take(struct.calcsize(f)))[0]

    def s(self) -> str:
        return self.take(self.u("Q")).decode("utf-8", "replace")

    def value(self, vt: int):
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if vt in fmt:
            return self.u(fmt[vt])
        if vt == 8:
            return self.s()
        if vt == 9:
            et, n = self.u("I"), self.u("Q")
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"GGUF value type {vt}")


def read_header(src: str) -> tuple[dict, list[tuple[str, list[int], int]]]:
    r = Reader(src)
    if r.take(4) != b"GGUF":
        raise ValueError(f"{src}: not a GGUF file")
    r.u("I")
    n_t, n_kv = r.u("Q"), r.u("Q")
    kv = {}
    for _ in range(n_kv):
        k = r.s()
        v = r.value(r.u("I"))
        if not isinstance(v, list) or len(v) <= 16:
            kv[k] = v
    tensors = []
    for _ in range(n_t):
        name = r.s()
        dims = [r.u("Q") for _ in range(r.u("I"))]
        t = r.u("I")
        r.u("Q")
        tensors.append((name, dims, t))
    if r.fh is not None:
        r.fh.close()
    return kv, tensors


# ---------------------------------------------------------------------------------------------- roles
def role(name: str, mtp_from: int | None = None) -> str | None:
    if name.startswith("blk.") and mtp_from is not None and int(name.split(".")[1]) >= mtp_from:
        return "mtp" if name.endswith(".weight") and "norm" not in name else None   # the drafter's own loader
    if name == "output.weight":
        return "head"
    if name == "token_embd.weight":
        return "embed"
    if not name.endswith(".weight") or "norm" in name or "ssm_conv1d" in name:   # the conv filter is not a projection
        return None
    if re.search(r"\.ffn_(gate|up|down)_exps\.", name):
        return "experts." + re.search(r"ffn_(gate|up|down)_exps", name).group(1)
    if "hc_" in name:
        return "hc." + ("up" if "_up" in name else "down" if "_down" in name else "other")
    if re.search(r"\.ffn_(gate|up|down)_shexp\.", name):
        return "shared_expert"
    if name.startswith("blk.") and re.search(r"\.(attn_|ssm_|ffn_gate\.|ffn_up\.|ffn_down\.)", name):
        return "dense"
    return None


def _as_int(v):
    if isinstance(v, bool) or v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def shape_values(kv: dict) -> dict:
    """The shape keys of a GGUF header, named as tools/day0_config.py names them."""
    from day0_config import ORDER  # deferred: day0_config imports read_header from this file
    arch = kv.get("general.architecture")
    prefix = f"{arch}." if isinstance(arch, str) else ""
    values = {}
    if not prefix:
        return {key: None for key in ORDER}
    for key in ORDER:
        if key == "feed_forward_length":
            raw = kv.get(prefix + "feed_forward_length", kv.get(prefix + "expert_feed_forward_length"))
        elif key == "context_length":
            raw = kv.get(prefix + "context_length")
        else:
            raw = kv.get(prefix + key)
        values[key] = _as_int(raw)
    return values


def shape_report(kv: dict) -> dict:
    """Which known shape the header matches, or its first refusing shape key against the closest shape."""
    from day0_config import ORDER, SHAPES
    values = shape_values(kv)
    differs = {}
    for name, shape in SHAPES.items():
        bad = [(key, values.get(key), want) for key, want in shape.items() if values.get(key) != want]
        if bad:
            differs[name] = bad
    matched = next((name for name in SHAPES if name not in differs), None)
    first = None
    if matched is None:
        closest = min(differs, key=lambda name: len(differs[name]))
        key, have, want = differs[closest][0]
        first = {"shape": closest, "key": key, "have": have, "want": want}
    return {"matched": matched, "differs": {k: [list(x) for x in v] for k, v in differs.items()}, "first": first}


def check(paths: list[str]) -> dict:
    tb = tables()
    kv, tensors = {}, []
    for p in paths:
        k, t = read_header(p)
        kv.update({a: b for a, b in k.items() if a not in kv})
        tensors += t
    arch = kv.get("general.architecture", "?")
    nextn, blocks = kv.get(f"{arch}.nextn_predict_layers") or 0, kv.get(f"{arch}.block_count")
    mtp_from = blocks - nextn if nextn and blocks else None
    roles: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    dims2: dict[str, set] = collections.defaultdict(set)
    layer_exp: dict[int, dict[str, int]] = collections.defaultdict(dict)
    for name, dims, t in tensors:
        r = role(name, mtp_from)
        if r is None:
            continue
        if r == "dense" and len(dims) != 2:
            continue
        roles[r][t] += 1
        if r.startswith("experts."):
            layer_exp[int(name.split(".")[1])][r.split(".")[1]] = t
            dims2[r].add(tuple(dims))
    findings = []

    def bad(role_: str, types: set, ok: set, what: str) -> None:
        for t in sorted(types - ok):
            findings.append({"role": role_, "type": tname(t), "count": roles[role_][t], "issue": what})

    bad("experts.gate", set(roles["experts.gate"]), tb["gu"], "no fast gate/up kernel (DM_GU_FMTS)")
    bad("experts.up", set(roles["experts.up"]), tb["gu"], "no fast gate/up kernel (DM_GU_FMTS)")
    bad("experts.down", set(roles["experts.down"]), tb["down"], "no fast down kernel (DM_D_FMTS)")
    pairs = collections.Counter((e.get("gate"), e.get("down")) for e in layer_exp.values() if "gate" in e and "down" in e)
    for (g, d), n in sorted(pairs.items()):
        if (g, d) not in tb["pairs"] and g in tb["gu"] and d in tb["down"]:
            findings.append({"role": "experts.pair", "type": f"{tname(g)}/{tname(d)}", "count": n,
                             "issue": "gate/up and down each supported, the pair is not in DM_PAIRS"})
    bad("dense", set(roles["dense"]), tb["dense"], "no native dense kernel (generic arena path)")
    bad("shared_expert", set(roles["shared_expert"]), tb["dense"], "no native dense kernel")
    for part in ("up", "down", "other"):
        bad(f"hc.{part}", set(roles[f"hc.{part}"]), tb["hc"], "cast to an 8-bit copy (rounds the matrix)")
    bad("head", set(roles["head"]), tb["head"], "generic head (no bit-plane/proxy fast path)")
    bad("embed", set(roles["embed"]), tb["embed"], "embedding type not supported")
    n_ff = kv.get(f"{arch}.expert_feed_forward_length")
    notes = []
    if mtp_from is not None:
        notes.append(f"blocks {mtp_from}..{blocks - 1} are the MTP drafter ({dict(sorted((tname(t), n) for t, n in roles['mtp'].items()))}); "
                     "checked by the drafter's loader, not the tables above")
    if n_ff and tb["glue_n_ff"] and n_ff != tb["glue_n_ff"]:
        notes.append(f"expert n_ff {n_ff}: the grouped MoE glue's full-width kernels are built for n_ff == {tb['glue_n_ff']} "
                     "(dec_moe_host.cuh dm_ff_ok); this width runs the Q8_0, Q4_K and Q6_K down types' generic branch")
    geo = {k.split(".", 1)[1]: v for k, v in kv.items() if k.startswith(arch + ".") and not isinstance(v, list)}
    return {"files": paths, "architecture": arch, "geometry": geo,
            "roles": {r: {tname(t): n for t, n in sorted(c.items())} for r, c in sorted(roles.items()) if c},
            "findings": findings, "notes": notes, "shape": shape_report(kv)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", help="GGUF files or http(s) URLs of one tier (every shard)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        rep = check(a.shards)
    except (OSError, ValueError, EOFError, RuntimeError) as e:
        print(f"day0_formats: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        g = rep["geometry"]
        print(f"architecture {rep['architecture']}: n_embd {g.get('embedding_length')}, layers {g.get('block_count')}, "
              f"experts {g.get('expert_count')} x n_ff {g.get('expert_feed_forward_length')} top-{g.get('expert_used_count')}")
        for r, types in rep["roles"].items():
            print(f"  {r:16} " + ", ".join(f"{t} x{n}" for t, n in types.items()))
        sh = rep["shape"]
        if sh["matched"] is not None:
            print(f"shape: {sh['matched']} (all shape keys match)")
        else:
            first = sh["first"]
            print("shape: none of the known shapes")
            print(f"first refusing key ({first['shape']}): {first['key']} is {first['have']}, expected {first['want']}")
        for n in rep["notes"]:
            print("note: " + n)
        if rep["findings"]:
            print("GAPS:")
            for f in rep["findings"]:
                print(f"  {f['role']:16} {f['type']:10} x{f['count']:<4} {f['issue']}")
        else:
            print("every role has a fast path")
    return 1 if rep["findings"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
