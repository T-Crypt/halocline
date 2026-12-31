#!/usr/bin/env python3
"""The preservation card: what a pack's weights are, bit for bit, and how far they sit from their BF16 parent.

A card is a JSON file published beside a pack (docs/preservation-card.md). The bit counts in it are not claims: this
tool recomputes them from the pack's own tensor table and expert layout, and a card whose numbers differ does not
verify. The quality numbers are claims with their eval directories; `remeasure` checks one against a fresh
tools/ppl_gate.py run.

  python3 tools/halo_card.py bpw PACK.halo [--json]                  # per-component bits per weight, from the pack
  python3 tools/halo_card.py init PACK.halo --kind quant-lab|unsloth --repo ORG/NAME --revision REV --base SHA256 \\
                             [--target-bpw 3.5] [--recipe RECIPE.json] --out CARD.json
  python3 tools/halo_card.py quality CARD.json --reference LLAMA_PERPLEXITY.txt --reference-args "ARGS" \\
                             --engine DIR/rows.tsv --engine-build COMMIT [--control CONTROL_ROWS.tsv --control-card C.json] \\
                             --eval evals/DATE/NAME
  python3 tools/halo_card.py check PACK.halo CARD.json               # binding, bit counts, types, source, base, D1
  python3 tools/halo_card.py remeasure CARD.json DIR/rows.tsv        # a fresh engine run against the card's claim
  python3 tools/halo_card.py compare A/rows.tsv B/rows.tsv           # paired per-position KLD difference
  python3 tools/halo_card.py graph CARD.json ... --out kld-vs-bpw.svg [--metric mean_kld|p99_kld] [--arm engine|reference]

Nothing here changes a pack or the engine. Exit 1 when a check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402
from model_file import ModelFile  # noqa: E402

CARD_FORMAT = "halo-preservation-card"
CARD_VERSION = 1
SOURCES = ROOT / "data" / "packs" / "sources.json"
BASES = ROOT / "data" / "packs" / "kld-bases.json"
# A ladder rung's body bpw must land within this of its target. GGUF types are discrete (IQ3_XXS 3.06, IQ3_S 3.44,
# IQ4_XS 4.25, Q4_K 4.5, ...), so a rung is a per-tensor mix; at 35B parameters one tensor's type step moves the body
# by far less than this.
LADDER_TOLERANCE = 0.02
# Types a card may carry: the GGUF encodings the engine's kernels decode (src/kernels/cuda/iq_kernels.cu dq_dispatch,
# src/prefill/mmq/instances/) plus the float forms and F8_E4M3 (type 44, MXFP8/FP8 codes: a block-32 `.weight` with an
# I8 `.qscale_weight` UE8M0 companion counts the scale byte inside the weight's bpw; see tensor_rows). NVFP4 and Q2_0
# are Halocline conversions, not GGUF weights a recipe or Unsloth ships, so D1 rules them out of a carded pack.
CARD_TYPES = {"F32", "F16", "BF16", "F8_E4M3", "Q8_0", "Q6_K", "Q5_K", "Q5_1", "Q5_0", "Q4_K", "Q3_K",
              "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"}
# The headline is `body`: the decoder's weights, the way EXL3 states bpw without the head. `head` (token embedding and
# output) and `ple` (the per-layer n-gram table, read from storage) are their own lines; the drafter is not counted.
BODY = ("attn", "ssm", "ffn", "experts", "shared", "router", "hc", "norm")
COMPONENTS = BODY + ("embed", "output", "ple", "drafter", "other")
BINDING_SECTIONS = ("meta", "gguf", "experts", "experts.layout", "dense.index")
ROW_FIELDS = 10   # tools/ppl_gate.py rows.tsv: chunk pos ... nll nll_base kld same_top1 ...


class CardError(Exception):
    pass


# ------------------------------------------------------------------ bit counts
def component(name: str, gdn_layers: set[int]) -> str:
    """The component a tensor's weights count toward. A GDN layer names its projections attn_qkv / attn_gate (the
    qwen35 GGUF naming), so a layer that holds ssm_* tensors puts its attn_* tensors under ssm."""
    if name.startswith(("mtp.", "dflash.")) or ".nextn." in name:
        return "drafter"
    if name == "token_embd.weight":
        return "embed"
    if name == "output.weight":
        return "output"
    if name == "per_layer_token_embd.weight":
        return "ple"
    if name.startswith("output_hc_"):
        return "norm" if "norm" in name else "hc"
    if name == "output_norm.weight":
        return "norm"
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if not m:
        return "other"
    layer, rest = int(m.group(1)), m.group(2)
    if "norm" in rest:
        return "norm"
    if rest.startswith("ple_"):
        return "ple"
    if rest.startswith("hc_"):
        return "hc"
    if rest.startswith("ffn_gate_inp"):
        return "router"
    if "_exps" in rest:
        return "experts"
    if "_shexp" in rest:
        return "shared"
    if rest.startswith("ssm_"):
        return "ssm"
    if rest.startswith(("attn_", "indexer.")):
        return "ssm" if layer in gdn_layers else "attn"
    if rest.startswith("ffn_"):
        return "ffn"
    return "other"


def elements(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def type_bytes(type_name: str, n: int) -> int:
    block, nbytes = BLOCK_GEOMETRY[type_name]
    if n % block:
        raise CardError(f"{n} values are not whole {type_name} blocks of {block}")
    return n // block * nbytes


def expert_rows(pack: ModelFile, kv: dict) -> list[tuple[str, str, int, int]]:
    """(name, type, elements, bytes) for each routed-expert tensor, from `experts.layout` (v5 or v7) and the pack's
    widths. The per-expert blob size the layout states must equal the three roles' sizes, or the widths are wrong."""
    if "experts.layout" not in pack.sections:
        return []
    text = pack.read("experts.layout").decode("utf-8")
    head, *lines = [l for l in text.splitlines() if l.strip()]
    m = re.match(r"# experts v(\d+):.*\(n_expert (\d+), total (\d+)\)", head)
    if not m:
        raise CardError(f"experts.layout: unrecognized header {head!r}")
    version, n_expert = int(m.group(1)), int(m.group(2))
    if version not in (5, 7):
        raise CardError(f"experts.layout v{version}: not GGUF experts (v6 is NVFP4), so it carries no card (D1)")
    arch = kv.get("general.architecture", "")
    n_embd = kv.get(f"{arch}.embedding_length")
    n_ff = kv.get(f"{arch}.expert_feed_forward_length")
    if not n_embd or not n_ff:
        raise CardError(f"gguf_kv lacks {arch}.embedding_length or {arch}.expert_feed_forward_length")
    per_role = n_embd * n_ff
    rows = []
    for line in lines:
        f = [int(x) for x in line.split()]
        layer, gu, d, _off, blob = f[:5]
        up = f[5] if version == 7 else gu
        types = [GGML_TYPES[gu], GGML_TYPES[up], GGML_TYPES[d]]
        sizes = [type_bytes(t, per_role) for t in types]
        if sum(sizes) != blob:
            raise CardError(f"experts.layout layer {layer}: blob {blob} bytes, the widths give {sum(sizes)}")
        for role, t, nb in zip(("gate", "up", "down"), types, sizes):
            rows.append((f"blk.{layer}.ffn_{role}_exps.weight", t, per_role * n_expert, nb * n_expert))
    return rows


def tensor_rows(pack: ModelFile) -> tuple[dict, list[tuple[str, str, int, int]]]:
    """(meta, [(name, type, elements, bytes)]) over every weight the pack's source GGUF holds.

    An MXFP8 F8_E4M3 `.weight` (type 44) with an I8 `.qscale_weight` (type 24) companion gets the one UE8M0 byte per
    32 values added to its bytes: 33/32 = 1.03125 bytes per weight, 8.25 bpw, and its parameters are not double counted."""
    meta = json.loads(pack.read("meta"))
    tensors = meta.get("tensors", {})
    qscales = {}
    for name, t in tensors.items():
        if t["type"] != "I8":
            continue
        if not name.endswith(".qscale_weight"):
            raise CardError(f"{name}: I8 tensor is not a .qscale_weight block-32 scale")
        qscales[name] = t
    rows = []
    used = set()
    for name, t in tensors.items():
        if t["type"] == "I8":
            continue
        n = elements(t["shape"])
        if t["type"] not in BLOCK_GEOMETRY:
            raise CardError(f"{name}: type {t['type']} has no block geometry")
        nb = type_bytes(t["type"], n)
        if nb != int(t["bytes"]):
            raise CardError(f"{name}: {t['bytes']} bytes in meta, {t['type']} x {t['shape']} gives {nb}")
        if t["type"] == "F8_E4M3" and name.endswith(".weight"):
            qname = name[:-len(".weight")] + ".qscale_weight"
            q = qscales.get(qname)
            if q is not None:
                qn = elements(q["shape"])
                if n % 32 or qn != n // 32 or int(q["bytes"]) != n // 32:
                    raise CardError(f"{qname}: {q['shape']} / {q['bytes']} bytes is not one UE8M0 byte per 32 values "
                                    f"of {name} ({n} values)")
                nb += int(q["bytes"])
                used.add(qname)
        rows.append((name, t["type"], n, nb))
    unused = sorted(set(qscales) - used)
    if unused:
        raise CardError(f"{unused[0]}: qscale_weight tensor has no paired F8_E4M3 .weight")
    rows += expert_rows(pack, meta.get("gguf_kv", {}))
    return meta, rows


def bpw(pack: ModelFile) -> dict:
    meta, rows = tensor_rows(pack)
    gdn = {int(m.group(1)) for name, *_ in rows if (m := re.match(r"blk\.(\d+)\.ssm_", name))}
    comp = {c: {"params": 0, "bytes": 0, "types": {}} for c in COMPONENTS}
    tensors = {}
    for name, t, n, nb in rows:
        c = comp[component(name, gdn)]
        c["params"] += n
        c["bytes"] += nb
        c["types"][t] = c["types"].get(t, 0) + n
        tensors[name] = t
    for c in comp.values():
        c["bpw"] = round(8 * c["bytes"] / c["params"], 4) if c["params"] else None
        c["types"] = dict(sorted(c["types"].items()))

    def line(names):
        p = sum(comp[c]["params"] for c in names)
        b = sum(comp[c]["bytes"] for c in names)
        return {"params": p, "bytes": b, "bpw": round(8 * b / p, 4) if p else None}

    return {
        "body": line(BODY),
        "head": line(("embed", "output")),
        "ple": line(("ple",)),
        "all_but_drafter": line(BODY + ("embed", "output", "ple", "other")),
        "components": {k: v for k, v in comp.items() if v["params"]},
        # a sparse pack's drafter lives in its own mtp/* sections, outside meta.tensors: bytes only, no bpw
        "drafter_sections": {n: pack.sections[n][1] for n in sorted(pack.sections) if n.startswith("mtp/")},
        "tensors": dict(sorted(tensors.items())),
        "_meta": meta,
    }


# ------------------------------------------------------------------ rows.tsv and llama-perplexity output
def read_rows(path: str) -> dict:
    rows = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) >= ROW_FIELDS:
            rows[(int(f[0]), int(f[1]))] = (float(f[3]), float(f[4]), float(f[5]), int(f[6]))
    if not rows:
        raise CardError(f"{path}: no rows")
    return rows


def row_stats(rows: dict) -> dict:
    kld = sorted(r[2] for r in rows.values())
    n = len(kld)
    mean = sum(kld) / n
    var = sum((k - mean) ** 2 for k in kld) / max(1, n - 1)
    pct = lambda q: kld[min(n - 1, int(round(q * (n - 1))))]
    nll = sum(r[0] for r in rows.values()) / n
    return {"rows": n, "chunks": len({k[0] for k in rows}), "mean_kld": round(mean, 6),
            "kld_se": round(math.sqrt(var / n), 6), "median_kld": round(pct(0.5), 6), "p99_kld": round(pct(0.99), 5),
            "same_top1": round(100.0 * sum(r[3] for r in rows.values()) / n, 3), "ppl": round(math.exp(nll), 4)}


def paired(a: dict, b: dict) -> dict:
    """KLD of A minus KLD of B on the positions both scored: mean, standard error, z. Both runs share the engine's
    arithmetic, so what the pairing leaves is the weights' difference, router flips it causes included."""
    keys = sorted(set(a) & set(b))
    if not keys:
        raise CardError("the two runs share no positions")
    d = [a[k][2] - b[k][2] for k in keys]
    n = len(d)
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / max(1, n - 1) / n)
    return {"rows": n, "mean_dkld": round(mean, 6), "se": round(se, 6), "z": round(mean / se, 2) if se else None}


def read_llama_perplexity(path: str) -> dict:
    text = Path(path).read_text(errors="replace")

    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    out = {
        "chunks": grab(r"computing over (\d+) chunks", int),
        "batch_size": grab(r"batch_size=(\d+)", int),
        "n_seq": grab(r"n_seq=(\d+)", int),
        "mean_kld": grab(r"Mean\s+KLD:\s+([-\d.]+)"),
        "kld_se": grab(r"Mean\s+KLD:\s+[-\d.]+\s+±\s+([\d.]+)"),
        "median_kld": grab(r"Median\s+KLD:\s+([-\d.]+)"),
        "p99_kld": grab(r"99\.0%\s+KLD:\s+([-\d.]+)"),
        "same_top1": grab(r"Same top p:\s+([\d.]+)"),
        "ppl": grab(r"Mean PPL\(Q\)\s+:\s+([\d.]+)"),
    }
    if out["mean_kld"] is None:
        raise CardError(f"{path}: no 'Mean KLD' line; not a llama-perplexity --kl-divergence run")
    return out


def batch_of(args: str) -> str:
    b = re.search(r"(?:^|\s)-b\s+(\d+)", args)
    ub = re.search(r"(?:^|\s)-ub\s+(\d+)", args)
    return f"-b {b.group(1) if b else 2048} -ub {ub.group(1) if ub else 512}"


# ------------------------------------------------------------------ policy files
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def source_allowed(kind: str, repo: str, sources: dict) -> str | None:
    """None when allowed, else the reason."""
    lane = {"unsloth": "control", "quant-lab": "recipe"}.get(kind)
    if lane is None:
        return f"source.kind {kind!r}: D1 allows 'unsloth' (the control) or 'quant-lab' (the recipe)"
    entry = sources[lane]
    if not repo.startswith(entry["org"] + "/"):
        return f"source.repo {repo}: a {kind} pack comes from the {entry['org']} org"
    if repo not in entry["repos"]:
        return f"source.repo {repo} is not in {SOURCES.relative_to(ROOT)} {lane}.repos"
    return None


def d1_violations(meta: dict) -> list[str]:
    """What in a pack's meta says its weights are not the source GGUF's bytes."""
    out = []
    if meta.get("dense_requant"):
        out.append("meta.dense_requant: dense projections were requantized (--requant-dense-q6k)")
    if meta.get("checkpoint"):
        out.append("meta.checkpoint: built from a checkpoint, not a GGUF")
    if (meta.get("conversions") or {}).get("compat_bf16"):
        out.append("meta.conversions.compat_bf16: quantized tensors were rounded to BF16 (--compat-bf16)")
    return out


def binding(pack: ModelFile) -> dict:
    return {"file_bytes": Path(pack.path).stat().st_size,
            "sections": {n: pack.sections[n][2].hex() for n in BINDING_SECTIONS if n in pack.sections}}


# ------------------------------------------------------------------ commands
def cmd_bpw(a) -> int:
    b = bpw(ModelFile(a.pack))
    b.pop("_meta")
    if a.json:
        print(json.dumps(b, indent=1))
        return 0
    print(f"{'component':<10} {'params':>15} {'bytes':>15} {'bpw':>8}  types")
    for name, c in b["components"].items():
        types = ", ".join(f"{t} {100 * n / c['params']:.1f}%" for t, n in c["types"].items())
        print(f"{name:<10} {c['params']:>15,} {c['bytes']:>15,} {c['bpw']:>8.4f}  {types}")
    for name in ("body", "head", "ple", "all_but_drafter"):
        c = b[name]
        if c["params"]:
            print(f"{name:<15} {c['params']:>15,} params  {c['bpw']:.4f} bpw")
    if b["drafter_sections"]:
        print(f"drafter sections (not counted): {sum(b['drafter_sections'].values()):,} bytes in "
              + ", ".join(b["drafter_sections"]))
    return 0


def cmd_init(a) -> int:
    pack = ModelFile(a.pack)
    b = bpw(pack)
    meta = b.pop("_meta")
    bases = load_json(BASES)
    if a.base not in bases:
        raise CardError(f"--base {a.base[:12]}...: not in {BASES.relative_to(ROOT)}")
    recipe = load_json(Path(a.recipe)) if a.recipe else None
    if a.kind == "quant-lab" and recipe is None:
        raise CardError("a quant-lab card needs --recipe (tool, version, llama.cpp build, tensor-type file hash, imatrix)")
    card = {
        "card": CARD_FORMAT, "version": CARD_VERSION,
        "name": meta.get("name"),
        "pack": binding(pack),
        "source": {"kind": a.kind, "repo": a.repo, "revision": a.revision,
                   "files": [{k: s[k] for k in ("path", "size", "fingerprint_sha256_first_last_64mib_and_size")}
                             for s in meta.get("sources", []) if str(s.get("path", "")).endswith(".gguf")]},
        "recipe": recipe,
        "ladder": {"target_bpw": a.target_bpw, "tolerance": LADDER_TOLERANCE} if a.target_bpw else None,
        "bpw": {k: b[k] for k in ("body", "head", "ple", "all_but_drafter", "components")},
        "tensors": b["tensors"],
        "base": {"sha256": a.base, **{k: bases[a.base][k] for k in ("name", "parent", "weights", "corpus", "writer")}},
        "floor": {"self_check": bases[a.base]["self_check"], "floor": bases[a.base]["floor"]},
        "quality": None,
    }
    Path(a.out).write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out}: body {b['body']['bpw']} bpw, head {b['head']['bpw']}, ple {b['ple']['bpw']}")
    return 0


def cmd_quality(a) -> int:
    card = load_json(Path(a.card))
    writer = card["base"]["writer"]
    ref = read_llama_perplexity(a.reference)
    shape = batch_of(a.reference_args)
    if shape != writer["batch"]:
        raise CardError(f"the reference ran with {shape}; the base was written with {writer['batch']}. Score in the "
                        f"base's batch shape, or the gate's floor (0.014 to 0.018 on A3B) is in the number")
    if ref["n_seq"] is not None and ref["n_seq"] != writer["n_seq"]:
        raise CardError(f"the reference ran {ref['n_seq']} sequences per batch; the base was written with {writer['n_seq']}")
    rows = read_rows(a.engine)
    q = {
        "reference": {"scorer": "llama-perplexity", "build": a.reference_build or writer["build"],
                      "args": a.reference_args, **ref},
        "engine": {"scorer": "tools/ppl_gate.py", "build": a.engine_build,
                   "rows_sha256": hashlib.sha256(Path(a.engine).read_bytes()).hexdigest(), **row_stats(rows)},
        "vs_control": None,
        "eval": a.eval,
    }
    if q["reference"]["build"] != writer["build"]:
        raise CardError(f"the reference build {q['reference']['build']} is not the base's writer {writer['build']}")
    if a.control:
        control = load_json(Path(a.control_card))
        if control["base"]["sha256"] != card["base"]["sha256"]:
            raise CardError("the control card cites another base; the pairing would compare two parents")
        q["vs_control"] = {"control": control["name"], "control_body_bpw": control["bpw"]["body"]["bpw"],
                           **paired(rows, read_rows(a.control))}
    card["quality"] = q
    Path(a.card).write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    e = q["engine"]
    print(f"{a.card}: reference KLD {ref['mean_kld']}, engine KLD {e['mean_kld']} +/- {e['kld_se']} "
          f"p99 {e['p99_kld']} top-1 {e['same_top1']}%")
    return 0


def check(pack: ModelFile, card: dict, sources: dict, bases: dict) -> list[str]:
    bad = []
    if card.get("card") != CARD_FORMAT or card.get("version") != CARD_VERSION:
        return [f"not a {CARD_FORMAT} v{CARD_VERSION}"]
    want = binding(pack)
    if card["pack"] != want:
        bad.append("pack: the card was written for another file (section hashes or size differ)")
    b = bpw(pack)
    meta = b.pop("_meta")
    bad += d1_violations(meta)
    for t in sorted({t for t in b["tensors"].values()} - CARD_TYPES):
        bad.append(f"type {t}: not a GGUF weight type the kernels read (D1)")
    if card["tensors"] != b["tensors"]:
        diff = [n for n in set(card["tensors"]) | set(b["tensors"]) if card["tensors"].get(n) != b["tensors"].get(n)]
        bad.append(f"tensors: {len(diff)} differ from the pack, first {sorted(diff)[0]}")
    for k in ("body", "head", "ple", "all_but_drafter"):
        if card["bpw"][k] != b[k]:
            bad.append(f"bpw.{k}: card {card['bpw'][k]['bpw']}, pack {b[k]['bpw']}")
    why = source_allowed(card["source"]["kind"], card["source"]["repo"], sources)
    if why:
        bad.append(why)
    if card["source"]["kind"] == "quant-lab" and not card.get("recipe"):
        bad.append("recipe: a quant-lab card names its recipe")
    if card["source"]["kind"] == "unsloth" and card.get("ladder"):
        bad.append("ladder: Unsloth packs are the control series, not rungs")
    lad = card.get("ladder")
    if lad and abs(b["body"]["bpw"] - lad["target_bpw"]) > lad["tolerance"]:
        bad.append(f"ladder: body {b['body']['bpw']} bpw is not within {lad['tolerance']} of {lad['target_bpw']}")
    base = bases.get(card["base"]["sha256"])
    if base is None:
        bad.append("base: not a registered KLD base")
    elif card["floor"] != {"self_check": base["self_check"], "floor": base["floor"]}:
        bad.append("floor: differs from the base registry")
    q = card.get("quality")
    if q is None:
        bad.append("quality: not measured")
    elif base is not None and batch_of(q["reference"]["args"]) != base["writer"]["batch"]:
        bad.append("quality.reference: not scored in the base's batch shape")
    return bad


def cmd_check(a) -> int:
    card = load_json(Path(a.card))
    bad = check(ModelFile(a.pack), card, load_json(SOURCES), load_json(BASES))
    for line in bad:
        print(f"FAIL {line}")
    if not bad:
        print(f"ok: {card['name']}, body {card['bpw']['body']['bpw']} bpw, "
              f"engine KLD {card['quality']['engine']['mean_kld']}, from {card['source']['repo']}")
    return 1 if bad else 0


def cmd_remeasure(a) -> int:
    card = load_json(Path(a.card))
    claim = (card.get("quality") or {}).get("engine")
    if not claim:
        raise CardError("the card has no engine measurement to compare with")
    got = row_stats(read_rows(a.rows))
    se = math.hypot(claim["kld_se"], got["kld_se"])
    z = (got["mean_kld"] - claim["mean_kld"]) / se if se else 0.0
    print(f"card {claim['mean_kld']} +/- {claim['kld_se']} ({claim['rows']} rows), "
          f"now {got['mean_kld']} +/- {got['kld_se']} ({got['rows']} rows), z {z:+.2f}")
    if got["rows"] != claim["rows"]:
        print("note: different row counts; run the card's chunk count for a like-for-like check")
    return 1 if abs(z) > 3 else 0


def cmd_compare(a) -> int:
    p = paired(read_rows(a.a), read_rows(a.b))
    print(f"rows {p['rows']}: KLD(A) - KLD(B) {p['mean_dkld']:+.6f} +/- {p['se']:.6f}, z {p['z']}")
    return 0


# ------------------------------------------------------------------ the graph
SERIES = {"unsloth": ("Unsloth (control)", "#f47230"), "quant-lab": ("quant-lab recipe", "#257de0")}


def svg_graph(cards: list[dict], metric: str, arm: str) -> str:
    bases = {c["base"]["sha256"] for c in cards}
    if len(bases) != 1:
        raise CardError("the cards cite different bases; one graph holds one parent")
    pts = []
    for c in cards:
        q = (c.get("quality") or {}).get(arm)
        if not q or q.get(metric) is None:
            raise CardError(f"{c['name']}: no quality.{arm}.{metric}")
        pts.append((c["bpw"]["body"]["bpw"], q[metric], c["source"]["kind"], c["name"]))
    floor = cards[0]["floor"]["floor"]
    W, H, L, R, T, B = 400, 300, 52, 96, 34, 40
    xs = [p[0] for p in pts]
    x0, x1 = math.floor(min(xs) * 2) / 2 - 0.25, math.ceil(max(xs) * 2) / 2 + 0.25
    ys = [p[1] for p in pts] + ([floor["mean_kld_min"]] if metric == "mean_kld" else [])
    y0, y1 = math.log10(min(ys) * 0.8), math.log10(max(ys) * 1.25)
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    Y = lambda v: T + (y1 - math.log10(v)) / (y1 - y0) * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="system-ui, sans-serif" font-size="11">',
         '<style>.t{fill:#191919}.s{fill:#666}.g{stroke:#e6e6e6}@media (prefers-color-scheme: dark){'
         'rect.bg{fill:#191919}.t{fill:#efefef}.s{fill:#9c9c9c}.g{stroke:#333}}</style>',
         f'<rect class="bg" width="{W}" height="{H}" fill="#fff"/>',
         f'<text class="t" x="{L}" y="16" font-size="13" font-weight="600">{"Mean" if metric == "mean_kld" else "p99"} '
         f'KLD vs body bits per weight</text>',
         f'<text class="s" x="{L}" y="28">{cards[0]["base"]["parent"]}, {arm} scorer, log scale</text>']
    for k in range(math.floor(y0), math.ceil(y1) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** k
            if y0 <= math.log10(v) <= y1:
                o.append(f'<line class="g" x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                         f'<text class="s" x="{L - 4}" y="{Y(v) + 3:.1f}" text-anchor="end">{v:g}</text>')
    step = 0.5 if x1 - x0 <= 3 else 1.0
    v = math.ceil(x0 / step) * step
    while v <= x1 + 1e-9:
        o.append(f'<text class="s" x="{X(v):.1f}" y="{H - B + 14}" text-anchor="middle">{v:g}</text>')
        v += step
    o.append(f'<text class="s" x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle">body bpw (head and PLE '
             'excluded)</text>')
    if metric == "mean_kld":
        top, bot = Y(floor["mean_kld_max"]), Y(floor["mean_kld_min"])
        o.append(f'<rect x="{L}" y="{top:.1f}" width="{W - L - R}" height="{max(1.0, bot - top):.1f}" fill="#9c9c9c" '
                 f'fill-opacity="0.25"><title>BF16 floor {floor["mean_kld_min"]} to {floor["mean_kld_max"]} '
                 f'({floor["eval"]})</title></rect>'
                 f'<text class="s" x="{W - R + 6}" y="{(top + bot) / 2 + 3:.1f}">BF16 floor</text>')
    for kind, (label, color) in SERIES.items():
        s = sorted(p for p in pts if p[2] == kind)
        if not s:
            continue
        if len(s) > 1:
            o.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="'
                     + " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in s) + '"/>')
        for p in s:
            o.append(f'<circle cx="{X(p[0]):.1f}" cy="{Y(p[1]):.1f}" r="4.5" fill="{color}" stroke="#fff" '
                     f'stroke-width="2"><title>{p[3]}: {p[0]:.4f} bpw, {metric} {p[1]}</title></circle>')
        last = s[-1]
        o.append(f'<text class="t" x="{W - R + 6}" y="{Y(last[1]) + 4:.1f}">{label}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def cmd_graph(a) -> int:
    cards = [load_json(Path(p)) for p in a.cards]
    Path(a.out).write_text(svg_graph(cards, a.metric, a.arm), encoding="utf-8")
    print(f"wrote {a.out}: {len(cards)} packs")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bpw"); p.add_argument("pack"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("init")
    p.add_argument("pack"); p.add_argument("--kind", required=True, choices=("quant-lab", "unsloth"))
    p.add_argument("--repo", required=True); p.add_argument("--revision", required=True)
    p.add_argument("--base", required=True, help="the KLD base's SHA-256, from data/packs/kld-bases.json")
    p.add_argument("--target-bpw", type=float); p.add_argument("--recipe"); p.add_argument("--out", required=True)
    p = sub.add_parser("quality")
    p.add_argument("card"); p.add_argument("--reference", required=True); p.add_argument("--reference-args", required=True)
    p.add_argument("--reference-build"); p.add_argument("--engine", required=True)
    p.add_argument("--engine-build", required=True); p.add_argument("--control"); p.add_argument("--control-card")
    p.add_argument("--eval", required=True)
    p = sub.add_parser("check"); p.add_argument("pack"); p.add_argument("card")
    p = sub.add_parser("remeasure"); p.add_argument("card"); p.add_argument("rows")
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b")
    p = sub.add_parser("graph"); p.add_argument("cards", nargs="+"); p.add_argument("--out", required=True)
    p.add_argument("--metric", default="mean_kld", choices=("mean_kld", "p99_kld"))
    p.add_argument("--arm", default="engine", choices=("engine", "reference"))
    a = ap.parse_args(argv)
    if a.cmd == "quality" and bool(a.control) != bool(a.control_card):
        ap.error("--control and --control-card go together")
    try:
        return {"bpw": cmd_bpw, "init": cmd_init, "quality": cmd_quality, "check": cmd_check,
                "remeasure": cmd_remeasure, "compare": cmd_compare, "graph": cmd_graph}[a.cmd](a)
    except CardError as e:
        print(f"halo_card: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
