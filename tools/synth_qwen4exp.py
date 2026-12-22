#!/usr/bin/env python3
"""Write a random-weight qwen4exp GGUF of another shape, to run the engine against llama.cpp before real weights exist.

The tensors and metadata come from a shipped qwen4exp pack (its meta section's tensor table and GGUF keys, the
tokenizer included), every width scaled to the target shape; the routed experts, which a pack keeps in its own
section, are added from llama.cpp's names. The weights are random (fixed seed) with fan-in scaling, so activations
stay in range through all the layers. The output is F32/F16; quantize it with llama.cpp's llama-quantize to the types
under test, convert it with tools/convert/convert.py, and score the pack with tools/ppl_gate.py against
`llama-perplexity --kl-divergence-base` run on the same GGUF.

  python3 tools/synth_qwen4exp.py --pack SHIPPED.halo --gguf-py LLAMA_CPP/gguf-py --out a3b.gguf \\
      [--shape a3b] [--experts 16] [--ple-vocab 2003] [--no-ple] [--seed 7]

`--no-ple` drops `per_layer_token_embd.weight`, every `blk.*.ple_*` tensor and the PLE keys, for a pack
whose model runs without the layer-1 PLE add.

Shapes: a3b (docs/qwen4-a3b.md: n_embd 2048, 40 layers, 256 experts x 512 of which --experts are kept, top 8,
16 query heads, 32 GDN value heads, gated-residual rank 256, PLE heads of 128); dense27b (docs/qwen4-27b.md:
n_embd 5120, 64 layers, dense SwiGLU FFN 17,408, 24 query / 4 KV heads x 256, 16 QSA layers, gated-residual rank
640, PLE 320, no routed experts or router); flash-indexer16x256, flash-hc640 and flash-256x8 are Qwen4-Flash
candidates (not released): Flash-Next geometry (48 layers, n_embd 2560, 24 query / 2 KV heads, PLE 160) with the
indexer at 16 x 256, gated-residual rank 640, or 256 experts with top 8. `--layers N` builds the first N layers for
a small test fixture; the metadata still carries the target widths and N-length QSA/recurrent arrays.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model_file import ModelFile  # noqa: E402

FLASH_BASE = {
    "qwen4exp.block_count": 48,
    "qwen4exp.embedding_length": 2560,
    "qwen4exp.feed_forward_length": 640,
    "qwen4exp.expert_count": 512,
    "qwen4exp.expert_used_count": 10,
    "qwen4exp.expert_feed_forward_length": 640,
    "qwen4exp.expert_shared_feed_forward_length": 640,
    "qwen4exp.attention.head_count": 24,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.attention.indexer.head_count": 4,
    "qwen4exp.attention.indexer.key_length": 128,
    "qwen4exp.attention.indexer.top_k": 2048,
    "qwen4exp.embedding_length_per_layer_input": 160,
    "qwen4exp.hyper_connection.count": 4,
    "qwen4exp.hyper_connection.low_rank": 320,
    "qwen4exp.ssm.group_count": 16,
    "qwen4exp.ssm.time_step_rank": 48,
    "qwen4exp.ssm.inner_size": 6144,
    "qwen4exp.full_attention_interval": 4,
}

# Flash-Next width -> target width, per shape. 512 is not mapped: it is both the expert count (ffn_gate_inp) and the
# K/V and indexer widths (2 x 256, 4 x 128), which every shape keeps; ffn_gate_inp is sized from the expert count.
SHAPES = {
    "a3b": {
        "dims": {2560: 2048, 10240: 8192, 6144: 4096, 12288: 8192, 320: 256, 640: 512, 48: 32, 160: 128},
        "kv": {
            "qwen4exp.block_count": 40,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.embedding_length_per_layer_input": 128,
        },
        "layers": 40,
    },
    "dense27b": {
        "dense": True,
        "kv": {
            "qwen4exp.block_count": 64,
            "qwen4exp.embedding_length": 5120,
            "qwen4exp.feed_forward_length": 17408,
            "qwen4exp.attention.head_count": 24,
            "qwen4exp.attention.head_count_kv": 4,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.embedding_length_per_layer_input": 320,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 640,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 48,
            "qwen4exp.ssm.inner_size": 6144,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.expert_count": 0,
            "qwen4exp.expert_used_count": 0,
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.ple.conv_kernel": 4,
        },
        "layers": 64,
    },
    # The likely 27B by the public code (docs/qwen4-27b.md): FFN 14336 and the 16 x 256 indexer. Add --no-ple.
    "dense27b-ff14336": {"dense": True, "kv": {}, "layers": 64},
    # Qwen4-Flash candidates (not released): Flash-Next geometry with one variant from the family README.
    "flash-indexer16x256": {
        "variant": "indexer16x256",
        "kv": {
            **FLASH_BASE,
            "qwen4exp.attention.indexer.head_count": 16,
            "qwen4exp.attention.indexer.key_length": 256,
        },
        "layers": 48,
    },
    "flash-hc640": {
        "variant": "hc640",
        "kv": {
            **FLASH_BASE,
            "qwen4exp.hyper_connection.low_rank": 640,
        },
        "layers": 48,
    },
    "flash-256x8": {
        "variant": "experts256x8",
        "kv": {
            **FLASH_BASE,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
        },
        "layers": 48,
    },
}
SHAPES["dense27b-ff14336"]["kv"] = {
    **SHAPES["dense27b"]["kv"],
    "qwen4exp.feed_forward_length": 14336,
    "qwen4exp.attention.indexer.head_count": 16,
    "qwen4exp.attention.indexer.key_length": 256,
}
SRC_LAYERS = 48
U64_ARRAYS = {"qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"}
F32_KEYS = {"qwen4exp.rope.freq_base", "qwen4exp.attention.layer_norm_rms_epsilon", "general.sampling.top_p",
            "general.sampling.temp"}
DROP = re.compile(r"^(split\.|quantize\.|general\.(quantized_by|repo_url|tags|file_type|quantization_version))")
LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def is_qsa(layer: int) -> bool:
    return layer % 4 == 3


def scaled(shape: list[int], name: str, dims: dict[int, int], n_expert: int, ple_rows: int) -> list[int]:
    if name.endswith("ffn_gate_inp.weight"):
        return [dims.get(shape[0], shape[0]), n_expert]
    if name == "per_layer_token_embd.weight":
        return [dims.get(shape[0], shape[0]), ple_rows]
    return [dims.get(d, d) for d in shape]


def dense27b_shape(name: str, shape: list[int], ple_rows: int) -> list[int]:
    """Target GGUF shape for a dense27b tensor, by name so 10240 and 512 are not ambiguous."""
    bare = name.split(".", 2)[-1] if name.startswith("blk.") else name
    if name in ("token_embd.weight", "output.weight"):
        return [5120, int(shape[1])] if len(shape) > 1 else [5120]
    if name == "per_layer_token_embd.weight":
        return [320, ple_rows]
    if bare in ("output_hc_down.weight", "hc_attn_down.weight", "hc_ffn_down.weight"):
        return [20480, 640]
    if bare in ("output_hc_up.weight", "hc_attn_up.weight", "hc_ffn_up.weight"):
        return [640, 20480]
    if bare in ("output_hc_norm.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight"):
        return [20480]
    if bare in ("hc_attn_inject.weight", "hc_ffn_inject.weight"):
        return [20480, 4]
    if bare == "attn_qkv.weight":
        return [5120, 10240]
    if bare == "attn_gate.weight":
        return [5120, 6144]
    if bare == "ssm_out.weight":
        return [6144, 5120]
    if bare == "ssm_conv1d.weight":
        return [4, 10240]
    if bare in ("ssm_alpha.weight", "ssm_beta.weight"):
        return [5120, 48]
    if bare in ("ssm_a", "ssm_dt.bias"):
        return [48]
    if bare == "ssm_norm.weight":
        return [128]
    if bare == "attn_q.weight":
        return [5120, 12288]
    if bare in ("attn_k.weight", "attn_v.weight"):
        return [5120, 1024]
    if bare == "attn_output.weight":
        return [6144, 5120]
    if bare == "indexer.q_proj.weight":
        return [5120, 512]
    if bare == "indexer.k_proj.weight":
        return [5120, 128]
    if bare in ("attn_q_norm.weight", "attn_k_norm.weight"):
        return [256]
    if bare in ("indexer.q_norm.weight", "indexer.k_norm.weight"):
        return [128]
    if bare == "ple_key.weight":
        return [5120, 20480]
    if bare == "ple_value.weight":
        return [5120, 5120]
    if bare == "ple_conv1d.weight":
        return [4, 20480]
    if bare in ("ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight"):
        return [20480]
    dims = {2560: 5120, 2048: 5120, 160: 320, 320: 640, 10240: 20480}
    return [dims.get(d, d) for d in shape]


def flash_candidate_shape(name: str, shape: list[int], variant: str, kv: dict, n_expert: int,
                          ple_rows: int) -> list[int]:
    """Target GGUF shape for a Flash-Next candidate tensor; variants change indexer or hc widths by name."""
    bare = name.split(".", 2)[-1] if name.startswith("blk.") else name
    n_embd = kv["qwen4exp.embedding_length"]
    if name == "per_layer_token_embd.weight":
        return [kv["qwen4exp.embedding_length_per_layer_input"], ple_rows]
    if name.endswith("ffn_gate_inp.weight"):
        return [n_embd, n_expert]
    if variant == "indexer16x256":
        n_heads = kv["qwen4exp.attention.indexer.head_count"]
        dim = kv["qwen4exp.attention.indexer.key_length"]
        if bare == "indexer.q_proj.weight":
            return [n_embd, n_heads * dim]
        if bare == "indexer.k_proj.weight":
            return [n_embd, dim]
        if bare in ("indexer.q_norm.weight", "indexer.k_norm.weight"):
            return [dim]
    elif variant == "hc640":
        hc_dim = n_embd * kv["qwen4exp.hyper_connection.count"]
        lr = kv["qwen4exp.hyper_connection.low_rank"]
        if bare in ("output_hc_down.weight", "hc_attn_down.weight", "hc_ffn_down.weight"):
            return [hc_dim, lr]
        if bare in ("output_hc_up.weight", "hc_attn_up.weight", "hc_ffn_up.weight"):
            return [lr, hc_dim]
    return list(shape)


def dense_shape(name: str, shape: list[int], kv: dict, ple_rows: int) -> list[int]:
    """dense27b_shape with the indexer's tensors at the shape's own heads and key width."""
    shape = dense27b_shape(name, shape, ple_rows)
    if ".indexer." in name:
        return flash_candidate_shape(name, shape, "indexer16x256", kv, 0, ple_rows)
    return shape


def init(name: str, shape: list[int], rng: np.random.Generator) -> np.ndarray:
    """Random weights by role; `shape` is GGUF order (ne0 first), the array is the reverse (row-major)."""
    arr_shape = tuple(reversed(shape))
    base = name.split(".", 2)[-1] if name.startswith("blk.") else name
    if re.search(r"(norm|hc_.*_norm)\.weight$", base) or base.endswith("_norm.weight"):
        return np.ones(arr_shape, np.float32)
    if base == "ssm_a":
        return -rng.uniform(0.5, 2.0, arr_shape).astype(np.float32)
    if base == "ssm_dt.bias":
        return rng.uniform(-1.0, 0.0, arr_shape).astype(np.float32)
    if "conv1d" in base:
        return (rng.standard_normal(arr_shape) * 0.3).astype(np.float32)
    fan_in = shape[0]
    # float32 throughout: a float64 scale would promote the array (NumPy 2)
    return (rng.standard_normal(arr_shape, dtype=np.float32) * np.float32(1.0 / np.sqrt(fan_in))).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True, help="a shipped qwen4exp pack: its tensor table, keys and tokenizer")
    ap.add_argument("--gguf-py", required=True, help="llama.cpp's gguf-py directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="a3b", choices=sorted(SHAPES))
    ap.add_argument("--layers", type=int, help="test build: write only the first N layers (default: the shape's layers)")
    ap.add_argument("--experts", type=int, default=16, help="routed experts kept per layer (a pruned pack)")
    ap.add_argument("--ple-vocab", type=int, default=2003, help="rows of each PLE head (the shipped heads hold 20M)")
    ap.add_argument("--no-ple", action="store_true", help="drop the PLE table and every blk.*.ple_* tensor and key")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.gguf_py).resolve()))
    import gguf  # noqa: E402

    sh = SHAPES[a.shape]
    dense = bool(sh.get("dense"))
    dims = sh.get("dims", {})
    if a.layers is not None:
        if a.layers < 1 or a.layers > sh["layers"]:
            print(f"--layers {a.layers} is outside 1..{sh['layers']} for {a.shape}", file=sys.stderr)
            return 2
        n_layers = a.layers
    else:
        n_layers = sh["layers"]
    meta = json.loads(ModelFile(a.pack).read("meta"))
    if meta["gguf_kv"].get("general.architecture") != "qwen4exp":
        print("the pack is not qwen4exp", file=sys.stderr)
        return 2
    # A source already at the target widths (the release's own tensor table) needs no width map; applying Flash-Next's
    # map to it would collapse widths the target keeps (12288 is both a source width here and a mapped one there).
    already_target = meta["gguf_kv"].get("qwen4exp.embedding_length") == sh["kv"]["qwen4exp.embedding_length"]
    variant = sh.get("variant")
    if variant and not already_target:
        print(f"--shape {a.shape} starts from a Flash-Next pack (qwen4exp.embedding_length 2560); "
              f"{a.pack} has qwen4exp.embedding_length {meta['gguf_kv'].get('qwen4exp.embedding_length')}",
              file=sys.stderr)
        return 2
    if a.shape == "dense27b-ff14336" and already_target:
        print(f"--shape {a.shape} starts from a Flash-Next or A3B pack; {a.pack} is already 5120 wide", file=sys.stderr)
        return 2
    if not dense and already_target:
        dims = {}
    kv = dict(meta["gguf_kv"])
    kv.update(sh["kv"])
    kv["qwen4exp.block_count"] = n_layers
    if dense:
        kv["qwen4exp.expert_count"] = 0
        kv["qwen4exp.expert_used_count"] = 0
        kv.pop("qwen4exp.expert_feed_forward_length", None)
        kv.pop("qwen4exp.expert_shared_feed_forward_length", None)
        kv["qwen4exp.ple.ngram_size"] = 3
        kv["qwen4exp.ple.heads_per_ngram"] = 8
        kv["qwen4exp.ple.conv_kernel"] = 4
        if len(kv.get("qwen4exp.ple.layer_multipliers") or []) != 3:
            kv["qwen4exp.ple.layer_multipliers"] = [3, 5, 7]
    else:
        kv["qwen4exp.expert_count"] = a.experts
    # the synthetic model carries no drafter layer; the release's nextn layer is not in the template's first
    # `n_layers` and must not make the converter drop a main layer
    kv["qwen4exp.nextn_predict_layers"] = 0
    if dense:
        kv["qwen4exp.attention.recurrent_layers"] = [int(not is_qsa(l)) for l in range(n_layers)]
    elif isinstance(kv.get("qwen4exp.attention.recurrent_layers"), list):
        kv["qwen4exp.attention.recurrent_layers"] = kv["qwen4exp.attention.recurrent_layers"][:n_layers]
    kv["qwen4exp.attention.compress_ratios"] = [4 if is_qsa(l) else 0 for l in range(n_layers)]
    n_heads = 16 if dense else len(kv["qwen4exp.ple.head_vocab_sizes"])
    sizes = [a.ple_vocab + 2 * h for h in range(n_heads)]
    kv["qwen4exp.ple.head_vocab_sizes"] = sizes
    kv["qwen4exp.ple.head_offsets"] = [int(x) for x in np.cumsum([0] + sizes[:-1])]
    ple_rows = sum(sizes)
    ple_layers = {int(l) for l in (kv.get("qwen4exp.ple.layers") or [1]) if 0 <= int(l) < n_layers}
    if dense:
        kv["qwen4exp.ple.layers"] = sorted(ple_layers)
    kv["general.name"] = "synthetic qwen4exp %s (random weights)" % a.shape
    kv["general.size_label"] = "dense27b" if dense else "%dx%s" % (a.experts, a.shape)
    if a.no_ple:
        for k in list(kv):
            if k.startswith("qwen4exp.ple.") or k == "qwen4exp.embedding_length_per_layer_input":
                kv.pop(k)
        ple_layers = set()

    # one tensor template per (layer kind, name): GDN layer 0, the PLE layer, QSA layer 3, and the globals
    T = meta["tensors"]
    items = T.items() if isinstance(T, dict) else ((t["name"], t) for t in T)
    per_kind: dict[str, dict[str, list[int]]] = {"gdn": {}, "qsa": {}, "ple": {}}
    globals_: dict[str, list[int]] = {}
    ffn_templates: dict[str, list[int]] = {}
    shexp_templates: dict[str, list[int]] = {}
    for name, t in items:
        m = LAYER_RE.match(name)
        if not m:
            globals_[name] = t["shape"]
            continue
        l, rest = int(m.group(1)), m.group(2)
        if l >= n_layers:          # a source's later layers (the release's nextn layer included) are not templates
            continue
        if rest in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
            ffn_templates[rest] = t["shape"]
            if dense:
                continue
        if dense and rest in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
            shexp_templates[rest.replace("_shexp", "")] = t["shape"]
            continue
        if dense and rest in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"):
            continue
        if rest.startswith("ple_"):
            per_kind["ple"][rest] = t["shape"]
        else:
            per_kind["qsa" if is_qsa(l) else "gdn"].setdefault(rest, t["shape"])

    n_embd = kv["qwen4exp.embedding_length"]
    n_ff = kv["qwen4exp.feed_forward_length"] if dense else kv["qwen4exp.expert_feed_forward_length"]
    w = gguf.GGUFWriter(a.out, "qwen4exp")
    for k, v in kv.items():
        if DROP.match(k) or k == "general.architecture":
            continue
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, float) or k in F32_KEYS:
            w.add_float32(k, float(v))
        elif isinstance(v, int):
            w.add_uint32(k, v) if 0 <= v < 2 ** 32 else w.add_int64(k, v)
        elif isinstance(v, list):
            if k in U64_ARRAYS:
                w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
            elif v and isinstance(v[0], str):
                w.add_array(k, v)
            elif v and isinstance(v[0], float):
                w.add_key_value(k, [float(x) for x in v], gguf.GGUFValueType.ARRAY,
                                sub_type=gguf.GGUFValueType.FLOAT32)
            elif k in ("qwen4exp.rope.dimension_sections", "tokenizer.ggml.token_type"):   # int32 arrays
                w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
            else:
                w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    rng = np.random.default_rng(a.seed)

    def is_f32(name: str, shape: list[int]) -> bool:
        return len(shape) == 1 or name.endswith(("ffn_gate_inp.weight", "inject.weight", "ssm_alpha.weight",
                                                 "ssm_beta.weight")) or "conv1d" in name or name.endswith("ssm_a")

    def scale_tensor(name: str, shape: list[int]) -> list[int]:
        if dense:
            if already_target:
                if name == "per_layer_token_embd.weight":
                    return [320, ple_rows]
                return list(shape)
            return dense_shape(name, shape, kv, ple_rows)
        if variant:
            return flash_candidate_shape(name, shape, variant, kv, a.experts, ple_rows)
        return scaled(shape, name, dims, a.experts, ple_rows)

    def dense_ffn_shapes() -> dict[str, list[int]]:
        names3 = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
        if already_target:
            source = ffn_templates if all(n in ffn_templates for n in names3) else \
                shexp_templates if all(n in shexp_templates for n in names3) else {}
            if source:
                return {n: list(source[n]) for n in names3}
        return {"ffn_gate.weight": [n_embd, n_ff], "ffn_up.weight": [n_embd, n_ff],
                "ffn_down.weight": [n_ff, n_embd]}

    names: list[tuple[str, list[int]]] = []
    for name, shape in sorted(globals_.items()):
        if a.no_ple and name == "per_layer_token_embd.weight":
            continue
        names.append((name, scale_tensor(name, shape)))
    for l in range(n_layers):
        kind = "qsa" if is_qsa(l) else "gdn"
        for rest, shape in sorted(per_kind[kind].items()):
            full = "blk.%d.%s" % (l, rest)
            names.append((full, scale_tensor(full, shape)))
        if l in ple_layers:
            for rest, shape in sorted(per_kind["ple"].items()):
                full = "blk.%d.%s" % (l, rest)
                names.append((full, scale_tensor(full, shape)))
        if dense:
            for rest, shape in dense_ffn_shapes().items():
                names.append(("blk.%d.%s" % (l, rest), list(shape)))
        else:
            for role, shape in (("gate", [n_embd, n_ff, a.experts]), ("up", [n_embd, n_ff, a.experts]),
                                ("down", [n_ff, n_embd, a.experts])):
                names.append(("blk.%d.ffn_%s_exps.weight" % (l, role), shape))
    # streamed: the tensor table first, then each tensor as it is drawn (the whole model never sits in memory)
    def is_bf16(name: str) -> bool:
        return name == "per_layer_token_embd.weight"

    for name, shape in names:
        if is_bf16(name):
            w.add_tensor_info(name, tuple(reversed(shape)), np.dtype(np.uint16), int(np.prod(shape)) * 2,
                              raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            dt = np.dtype(np.float32 if is_f32(name, shape) else np.float16)
            w.add_tensor_info(name, tuple(reversed(shape)), dt, int(np.prod(shape)) * dt.itemsize)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for name, shape in names:
        arr = init(name, shape, rng)
        if is_bf16(name):
            w.write_tensor_data((arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
        elif is_f32(name, shape):
            w.write_tensor_data(arr)
        else:
            w.write_tensor_data(arr.astype(np.float16))
    w.close()
    kind_label = "dense FFN (0 routed experts)" if dense else "%d experts of %d" % (a.experts, n_ff)
    print("%s: %d tensors, %d layers, n_embd %d, %s, %s" %
          (a.out, len(names), n_layers, n_embd, kind_label,
           "PLE off" if a.no_ple else "PLE %d rows" % ple_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
