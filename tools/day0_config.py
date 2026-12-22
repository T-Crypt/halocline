#!/usr/bin/env python3
"""day0_config - check a new Qwen4 release config.json against Halocline's known shapes.

Reads a Hugging Face config.json (the text config, or the top-level model when there is no text_config) and prints
each shape key next to the known shapes: released Qwen3.8-Flash-Next and Qwen4-35B-A3B, the predicted Qwen4-27B in
docs/qwen4-27b.md with the other values the public code names for it, and candidate Qwen4-Flash shapes that combine Flash-Next geometry with the variants named in
docs/internal/research/qwen4-family-2026-12/README.md (not released). It names the shape that matches, or the keys
that differ from each known shape, and also prints the architectures field, vocab size, rope settings and
max_position_embeddings.

An optional GGUF header (read only, through tools/day0_formats.py) fills shape keys the config lacks and is checked
for conflicts with the config.

    python3 tools/day0_config.py CONFIG.json [--gguf SHARD]

Exit 0 when a known shape matches, 1 when none does, 2 on a read or parse error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from day0_formats import read_header  # noqa: E402

# The three shapes from docs/qwen4-27b.md ("The shape"), docs/qwen4-a3b.md, docs/models/ and
# include/halo/models/qwen4exp/kernels/dims.hpp. None means the shape has no such key.
SHAPES = {
    "Flash-Next": {
        "block_count": 48,
        "embedding_length": 2560,
        "full_attention_interval": 4,
        "expert_count": 512,
        "expert_used_count": 10,
        "feed_forward_length": 640,
        "expert_feed_forward_length": 640,
        "expert_shared_feed_forward_length": 640,
        "attention.head_count": 24,
        "attention.head_count_kv": 2,
        "attention.key_length": 256,
        "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 2048,
        "ssm.group_count": 16,
        "ssm.time_step_rank": 48,
        "ssm.inner_size": 6144,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 320,
        "embedding_length_per_layer_input": 160,
        "context_length": 262144,
    },
    "A3B": {
        "block_count": 40,
        "embedding_length": 2048,
        "full_attention_interval": 4,
        "expert_count": 256,
        "expert_used_count": 8,
        "feed_forward_length": 512,
        "expert_feed_forward_length": 512,
        "expert_shared_feed_forward_length": 512,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": 256,
        "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 2048,
        "ssm.group_count": 16,
        "ssm.time_step_rank": 32,
        "ssm.inner_size": 4096,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 256,
        "embedding_length_per_layer_input": 128,
        "context_length": 1048576,
    },
    "27B (predicted)": {
        "block_count": 64,
        "embedding_length": 5120,
        "full_attention_interval": 4,
        "expert_count": 0,
        "expert_used_count": 0,
        "feed_forward_length": 17408,
        "expert_feed_forward_length": None,
        "expert_shared_feed_forward_length": None,
        "attention.head_count": 24,
        "attention.head_count_kv": 4,
        "attention.key_length": 256,
        "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 2048,
        "ssm.group_count": 16,
        "ssm.time_step_rank": 48,
        "ssm.inner_size": 6144,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 640,
        "embedding_length_per_layer_input": 320,
        "context_length": 1048576,
    },
}
# Qwen4-Flash is named only; its shape is not public. These candidates keep Flash-Next geometry and vary one key set
# named in docs/internal/research/qwen4-family-2026-12/README.md. They are candidates, not released shapes. The README
# names hidden 5120 for the dense 27B only, so no 5120 Flash candidate is listed.
_FLASH = SHAPES["Flash-Next"]
SHAPES.update({
    "Flash candidate (indexer 16x256)": {
        **_FLASH,
        "attention.indexer.head_count": 16,
        "attention.indexer.key_length": 256,
    },
    "Flash candidate (hc rank 640)": {
        **_FLASH,
        "hyper_connection.low_rank": 640,
    },
    "Flash candidate (256 experts, top 8)": {
        **_FLASH,
        "expert_count": 256,
        "expert_used_count": 8,
    },
})
# The 27B has no public config: a tuple holds every value the public code names for that key (docs/qwen4-27b.md).
SHAPES["27B candidate"] = {
    **SHAPES["27B (predicted)"],
    "feed_forward_length": (14336, 17408),
    "hyper_connection.low_rank": (320, 640),
    "attention.indexer.head_count": (4, 16),
    "attention.indexer.key_length": (128, 256),
    "embedding_length_per_layer_input": (None, 320),
}
INDEXERS = ((4, 128), (16, 256))   # (heads, key width): the pairs the indexer kernels are built for
INDEXER_KEYS = ("attention.indexer.head_count", "attention.indexer.key_length")
ROPE_DIMS = 64                     # the kernels rotate 64 values of a head on every shape
for _shape in SHAPES.values():
    _shape["rope.dimension_count"] = ROPE_DIMS
ORDER = list(SHAPES["Flash-Next"])


def _int(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ple_width(tc: dict):
    """The per-head PLE width: ple_embed_dim / ((ngram_size - 1) * heads_per_ngram), as ngram.cpp's PLE_N_HEADS."""
    total = _int(tc.get("ple_embed_dim"))
    ngram = _int(tc.get("ngram_size"))
    heads = _int(tc.get("heads_per_ngram"))
    if total is None or not ngram or ngram < 2 or not heads or heads < 1:
        return None
    divisor = (ngram - 1) * heads
    return total // divisor if total % divisor == 0 else None


def _rope_dims(tc: dict):
    rope = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
    head, factor = _int(tc.get("head_dim")), rope.get("partial_rotary_factor", tc.get("partial_rotary_factor"))
    if head is None or isinstance(factor, bool) or not isinstance(factor, (int, float)):
        return None
    return int(head * factor)


def _differs(values: dict, shape: dict) -> dict:
    bad = {k: (values.get(k), want) for k, want in shape.items()
           if values.get(k) not in (want if isinstance(want, tuple) else (want,))}
    if isinstance(shape[INDEXER_KEYS[0]], tuple) and tuple(values.get(k) for k in INDEXER_KEYS) not in INDEXERS:
        bad.update({k: (values.get(k), shape[k]) for k in INDEXER_KEYS})
    return bad


def from_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("config.json must hold a JSON object")
    nested = cfg.get("text_config")
    tc = nested if isinstance(nested, dict) else cfg
    moe_ff = _int(tc.get("moe_intermediate_size"))
    dense_ff = _int(tc.get("intermediate_size"))
    v_heads = _int(tc.get("linear_num_value_heads"))
    v_dim = _int(tc.get("linear_value_head_dim"))
    values = {
        "block_count": _int(tc.get("num_hidden_layers")),
        "embedding_length": _int(tc.get("hidden_size")),
        "full_attention_interval": _int(tc.get("full_attention_interval")),
        "expert_count": _int(tc.get("num_experts")) if "num_experts" in tc else 0,
        "expert_used_count": _int(tc.get("num_experts_per_tok")) if "num_experts_per_tok" in tc else 0,
        "feed_forward_length": moe_ff if moe_ff is not None else dense_ff,
        "expert_feed_forward_length": moe_ff,
        "expert_shared_feed_forward_length": _int(tc.get("shared_expert_intermediate_size")),
        "attention.head_count": _int(tc.get("num_attention_heads")),
        "attention.head_count_kv": _int(tc.get("num_key_value_heads")),
        "attention.key_length": _int(tc.get("head_dim")),
        "attention.indexer.head_count": _int(tc.get("indexer_n_heads")),
        "attention.indexer.key_length": _int(tc.get("indexer_head_dim")),
        "attention.indexer.top_k": _int(tc.get("indexer_budget")),
        "ssm.group_count": _int(tc.get("linear_num_key_heads")),
        "ssm.time_step_rank": v_heads,
        "ssm.inner_size": v_heads * v_dim if v_heads is not None and v_dim is not None else None,
        "hyper_connection.count": _int(tc.get("hc_count")),
        "hyper_connection.low_rank": _int(tc.get("hc_lowrank")),
        "embedding_length_per_layer_input": _ple_width(tc),
        "context_length": _int(tc.get("max_position_embeddings")),
        "rope.dimension_count": _rope_dims(tc),
    }
    rope = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
    extra = {
        "architectures": cfg.get("architectures", tc.get("architectures")),
        "vocab_size": _int(tc.get("vocab_size", cfg.get("vocab_size"))),
        "max_position_embeddings": _int(tc.get("max_position_embeddings", cfg.get("max_position_embeddings"))),
        "rope_parameters": rope,
        "rope_theta": rope.get("rope_theta", tc.get("rope_theta")),
        "partial_rotary_factor": rope.get("partial_rotary_factor", tc.get("partial_rotary_factor")),
    }
    return {"values": values, "extra": extra}


def from_gguf(paths: list[str]) -> tuple[dict, dict]:
    kv = {}
    for path in paths:
        header, _ = read_header(path)
        kv.update({k: v for k, v in header.items() if k not in kv})
    arch = kv.get("general.architecture")
    prefix = f"{arch}." if isinstance(arch, str) else ""
    values = {}
    if prefix:
        for key in ORDER:
            if key == "feed_forward_length":
                v = kv.get(prefix + "feed_forward_length",
                           kv.get(prefix + "expert_feed_forward_length"))
            elif key == "context_length":
                v = kv.get(prefix + "context_length")
            else:
                v = kv.get(prefix + key)
            values[key] = _int(v)
    return values, {"architecture": arch}


def check(config_path: str, gguf_paths: tuple[str, ...] | list[str] = ()) -> dict:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    loaded = from_config(cfg)
    values = dict(loaded["values"])
    gguf_values, gguf_extra = ({}, {})
    conflicts = []
    if gguf_paths:
        gguf_values, gguf_extra = from_gguf(list(gguf_paths))
        for key in ORDER:
            have, pack = values.get(key), gguf_values.get(key)
            if pack is None:
                continue
            if have is None:
                values[key] = pack
            elif have != pack:
                conflicts.append(f"{key}: config {have}, GGUF {pack}")
    differs = {}
    for name, shape in SHAPES.items():
        bad = _differs(values, shape)
        if bad:
            differs[name] = bad
    matched = next((name for name in SHAPES if name not in differs), None)
    return {"values": values, "extra": loaded["extra"], "gguf": gguf_extra,
            "matched": matched, "differs": differs, "conflicts": conflicts}


def _fmt(value) -> str:
    if isinstance(value, tuple):
        return " or ".join(_fmt(v) for v in value)
    return "-" if value is None else str(value)


def report(result: dict) -> list[str]:
    e, x = result["extra"], result["gguf"]
    lines = []
    lines.append(f"architectures: {json.dumps(e['architectures'])}")
    lines.append(f"vocab_size: {_fmt(e['vocab_size'])}")
    lines.append(f"max_position_embeddings: {_fmt(e['max_position_embeddings'])}")
    lines.append(f"rope_parameters: {json.dumps(e['rope_parameters'], sort_keys=True)}")
    lines.append(f"rope_theta: {_fmt(e['rope_theta'])}")
    lines.append(f"partial_rotary_factor: {_fmt(e['partial_rotary_factor'])}")
    if x:
        lines.append(f"gguf architecture: {_fmt(x.get('architecture'))}")
    for conflict in result["conflicts"]:
        lines.append(f"conflict: {conflict}")
    names = list(SHAPES)
    width = max(len(k) for k in ORDER) + 2
    col = max(18, max(len(n) for n in names) + 2)
    lines.append("")
    lines.append("key".ljust(width) + "config".ljust(12) + "".join(n.ljust(col) for n in names))
    for key in ORDER:
        row = key.ljust(width) + _fmt(result["values"].get(key)).ljust(12)
        row += "".join(_fmt(SHAPES[n][key]).ljust(col) for n in names)
        lines.append(row.rstrip())
    lines.append("")
    if result["matched"] is not None:
        if "candidate" in result["matched"]:
            suffix = " (all keys match; candidate shape, not released)"
        else:
            suffix = " (all keys match)"
        lines.append(f"shape: {result['matched']}{suffix}")
    else:
        lines.append("shape: none of the known shapes")
        for name in names:
            bad = result["differs"].get(name, {})
            parts = [f"{k} {_fmt(have)} (expected {_fmt(want)})" for k, (have, want) in bad.items()]
            lines.append(f"differs from {name}: " + "; ".join(parts) if parts else f"differs from {name}: -")
    return lines


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="a Hugging Face config.json")
    ap.add_argument("--gguf", action="append", default=[], help="optional GGUF file (header read only)")
    a = ap.parse_args(argv)
    try:
        result = check(a.config, a.gguf)
    except (OSError, ValueError, EOFError, RuntimeError) as exc:
        print(f"day0_config: {exc}", file=sys.stderr)
        return 2
    for line in report(result):
        print(line)
    return 0 if result["matched"] is not None else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
