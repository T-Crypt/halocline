"""Convert a NemoChonk GGUF to a compact Mistral5 `.halo` pack.

The GGUF's quantized trunk tensors and routed-expert blobs stay in their source encodings.  The
converter only rewrites the small tensors whose pack form differs: the hyper-connection logits, the
GDP A_log, and the fused SSM convolution split into its Q/K/V pieces.  The optional companion MTP
GGUF contributes `mtp_*` dense tensors and an MXFP4 expert layer in the pack's existing plane layout.
The pack therefore keeps the GGUF's size rather than expanding the trunk to BF16 or padding target
experts to MXFP4 slots.

A GGUF whose 28 target layers are all MXFP4 becomes a uniform MXFP4 pack, the expert section that
mistral5.py writes from the checkpoint: every blob is 3,342,336 bytes in the plane layout, and
`meta.native_experts` is absent. Mixed packs keep the original GGUF blocks for MXFP4 up and IQ down projections.
For a split GGUF, pass shard 1. The converter finds the other shards beside it.

    python3 tools/convert/mistral5_gguf.py --gguf MODEL.gguf --mtp-source MTP.gguf \
        --mmproj MMPROJ.gguf --out PACK.halo

`--verify` hashes every section after writing.  The pack carries the tokenizer reconstructed from
the GGUF's Tekken BPE metadata; no template pack is required.
`--mmproj` accepts the BF16 Pixtral projector GGUF, maps llama.cpp's clip tensor names to the
Mistral5 pack names, converts F32 tensors to BF16, and writes `vision/mmproj`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402
from model_file import ModelWriter, Stream, TENSOR_ALIGN, check_pack  # noqa: E402
import ggufq  # noqa: E402
import mistral5 as M5  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer as tokmod  # noqa: E402


class ConvertError(Exception):
    """The source cannot be converted."""


PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
EXPECTED_BLOCKS = 40
EXPECTED_N_EXPERT = 512
EXPECTED_LAYERS = 28
MTP_BLOCKS = 41
MTP_LAYER = 40
MTP_ORDINAL = EXPECTED_LAYERS
MXFP4_UP_BYTES = (768 // 32) * 17 * 4096
MXFP4_DOWN_BYTES = (4096 // 32) * 17 * 768
MXFP4_BLOB_BYTES = MXFP4_UP_BYTES + MXFP4_DOWN_BYTES
BF16, F32 = "BF16", "F32"
BF16_ID, F32_ID = 30, 0
MAX_READ = 64 << 20
FINGERPRINT_BYTES = 64 << 20

# Routed-expert encodings the native path computes with iq_mmvq.
NATIVE_EXPERT_TYPES = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"}
MXFP4_FORMAT = "mxfp4_e2m1_ue8m0"
MXFP4_BYTE_ORDER = ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"]
# GGUF quantized matrix encodings the runtime's iq_mmvq + MMQ path reads.
TRUNK_QUANT_TYPES = {
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
    "Q2_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q5_1", "Q8_0", "NVFP4",
}
HEAD, HOUSE = 24, 3
USER_DEFINED_SPECIALS = {"[THINK]", "[/THINK]"}
SPLIT_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _meta_int(md: dict, key: str) -> int:
    value = md.get(key)
    if not _is_int(value):
        raise ConvertError(f"{key} is {value!r}, expected an integer")
    return value


def _meta_number(md: dict, key: str) -> float:
    value = md.get(key)
    if not _is_number(value):
        raise ConvertError(f"{key} is {value!r}, expected a number")
    return float(value)


def head_house_order(i: int, heads: int = HEAD, house: int = HOUSE) -> int:
    """Existing pack block `i` comes from this GGUF source block (GGUF is house-major)."""
    return (i % house) * heads + (i // house)


def _head_house_block_order(blocks: int, heads: int = HEAD, house: int = HOUSE) -> list[int]:
    if blocks != heads * house:
        raise ConvertError(f"expected {heads * house} head/house blocks, got {blocks}")
    order = [head_house_order(i, heads, house) for i in range(blocks)]
    if sorted(order) != list(range(blocks)):
        raise ConvertError("head/house permutation is not bijective")
    return order


@dataclass(frozen=True)
class Block:
    index: int
    mix: str
    attn_sublayer: int
    ffn_kind: str | None
    ffn_sublayer: int | None


@dataclass(frozen=True)
class OutTensor:
    name: str
    shape: list[int]
    type_name: str
    type_id: int
    nbytes: int
    source_names: tuple[str, ...]
    op: str
    source_file: str = "main"


@dataclass(frozen=True)
class ExpertLayer:
    ordinal: int
    block: int
    pack_layer: int
    up_name: str
    down_name: str
    up_type: str
    up_type_id: int
    up_bytes: int
    down_type: str
    down_type_id: int
    down_bytes: int
    offset: int

    @property
    def blob_bytes(self) -> int:
        return self.up_bytes + self.down_bytes


@dataclass(frozen=True)
class MtpExpertLayer:
    ordinal: int
    up_name: str
    down_name: str
    up_bytes: int
    down_bytes: int
    offset: int = 0

    @property
    def blob_bytes(self) -> int:
        return self.up_bytes + self.down_bytes


def pattern_blocks(pattern: str = PATTERN) -> list[Block]:
    out: list[Block] = []
    s = 0
    while s < len(pattern):
        mix = pattern[s]
        attn = s
        s += 1
        ffn = None
        ffn_s = None
        if s < len(pattern) and pattern[s] in "-E":
            ffn = pattern[s]
            ffn_s = s
            s += 1
        out.append(Block(len(out), mix, attn, ffn, ffn_s))
    return out


def _int_list(md: dict, key: str, count: int) -> list[int]:
    value = md.get(key)
    if not isinstance(value, list) or len(value) != count or any(not _is_int(x) for x in value):
        raise ConvertError(f"{key} must be a list of {count} integers")
    return list(value)


def blocks_from_metadata(md: dict) -> tuple[list[Block], str]:
    """The GGUF block layout in the pack's sublayer order, checked against the engine's pattern."""
    blocks = md.get("nemochonk.block_count")
    if not _is_int(blocks) or blocks != EXPECTED_BLOCKS:
        raise ConvertError(f"nemochonk.block_count is {blocks!r}, expected {EXPECTED_BLOCKS}")
    kv = _int_list(md, "nemochonk.attention.head_count_kv", blocks)
    dense_ff = _int_list(md, "nemochonk.feed_forward_length", blocks)
    moe_ff = _int_list(md, "nemochonk.expert_feed_forward_length", blocks)
    chars: list[str] = []
    for i in range(blocks):
        if kv[i] not in (0, 1):
            raise ConvertError(f"nemochonk.attention.head_count_kv[{i}] is {kv[i]}, expected 0 or 1")
        if dense_ff[i] and moe_ff[i]:
            raise ConvertError(f"block {i} has both a dense and an expert FFN")
        if dense_ff[i] not in (0, 12288):
            raise ConvertError(f"nemochonk.feed_forward_length[{i}] is {dense_ff[i]}, expected 0 or 12288")
        if moe_ff[i] not in (0, 4096):
            raise ConvertError(f"nemochonk.expert_feed_forward_length[{i}] is {moe_ff[i]}, expected 0 or 4096")
        chars.append("*" if kv[i] else "M")
        if dense_ff[i]:
            chars.append("-")
        elif moe_ff[i]:
            chars.append("E")
    pattern = "".join(chars)
    if pattern != PATTERN:
        raise ConvertError(f"derived hybrid pattern {pattern!r} differs from the engine's {PATTERN!r}")
    return pattern_blocks(pattern), pattern


def _prod(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _bf16_bytes(values: np.ndarray) -> bytes:
    a = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.isfinite(a).all():
        raise ConvertError("non-finite value in a converted tensor")
    return ggufq.quantize(a, ggufq.GGMLQuantizationType.BF16).tobytes()


def _read_bytes(path: Path, offset: int, size: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    if len(data) != size:
        raise ConvertError(f"{path}: short read at {offset} ({len(data)} of {size} bytes)")
    return data


def _file_chunks(path: Path, offset: int, size: int, chunk: int = MAX_READ, fh=None):
    own = fh is None
    if own:
        fh = open(path, "rb")
    try:
        fh.seek(offset)
        left = size
        while left > 0:
            data = fh.read(min(chunk, left))
            if not data:
                raise ConvertError(f"{path}: short read at {offset + size - left}")
            yield data
            left -= len(data)
    finally:
        if own:
            fh.close()


def _validate_tensor_ranges(path: Path, data_start: int, tensors: dict[str, object], label: str) -> None:
    file_size = path.stat().st_size
    if data_start < 0 or data_start > file_size:
        raise ConvertError(f"{label} GGUF data start is past the end of {path}")
    for t in tensors.values():
        nbytes = t.expected_bytes()
        if nbytes is None:
            raise ConvertError(f"{label} {t.name}: unsupported type {t.type_name}")
        if t.offset < 0 or t.offset > file_size - data_start or nbytes > file_size - data_start - t.offset:
            raise ConvertError(f"{label} tensor {t.name} extends past the end of {path}")


def _by_name(tensors) -> dict[str, object]:
    """name -> tensor, its shape without the trailing 1s that some writers pad every tensor to four dimensions with."""
    out = {}
    for t in tensors:
        if len(t.shape) > 4:
            raise ConvertError(f"{t.name}: a GGUF tensor cannot have more than four dimensions")
        while len(t.shape) > 1 and t.shape[-1] == 1:
            t.shape.pop()
        out[t.name] = t
    return out


def _hyper_read(p: np.ndarray) -> np.ndarray:
    p = p.astype(np.float64)
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ConvertError("hyper-connection read factor is outside [0, 1]")
    out = np.empty_like(p, dtype=np.float32)
    lo = p <= 0.0
    hi = p >= 1.0
    mid = ~(lo | hi)
    out[lo] = -16.75
    out[hi] = 16.75
    out[mid] = np.log(p[mid] / (1.0 - p[mid])).astype(np.float32)
    return out


def _hyper_write(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.float64)
    if np.any(q < 0.0) or np.any(q > 2.0):
        raise ConvertError("hyper-connection write factor is outside [0, 2]")
    out = np.empty_like(q, dtype=np.float32)
    lo = q <= 0.0
    hi = q >= 2.0
    mid = ~(lo | hi)
    out[lo] = -16.75
    out[hi] = 16.75
    out[mid] = np.log(q[mid] / (2.0 - q[mid])).astype(np.float32)
    return out


def _hyper_retention(diag: np.ndarray) -> np.ndarray:
    d = diag.astype(np.float64)
    if diag.dtype == np.float16:
        if not np.all((d >= np.float16(0.9)) & (d <= 1)):
            raise ConvertError("FP16 hyper-connection retention factor outside [0.9, 1]")
        # The kernel rounds the reconstructed factor to BF16. Target the center
        # of its bin so rounding the stored logit cannot flip an FP16 midpoint.
        d = np.rint(d * 256) / 256
        eps = np.finfo(np.float32).eps
        d = np.clip(d, 0.9 + eps, 1.0 - eps)
    s = (1.0 - d) / 0.1
    if not np.all((s > 0.0) & (s < 1.0)):
        raise ConvertError("hyper-connection retention factor does not map to a finite logit")
    return -np.log(s / (1.0 - s)).astype(np.float32)


def _ssm_a_to_log(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    if np.any(a >= 0.0):
        raise ConvertError("ssm_a must be negative to invert -exp(A_log)")
    return np.log(-a).astype(np.float32)


MMPROJ_BASE = {
    "mm.patch_merger.weight": ("patch_merger.merging_layer.weight", [8192, 2048]),
    "mm.input_norm.weight": ("pre_mm_projector_norm.weight", [2048]),
    "v.pre_ln.weight": ("vision_encoder.ln_pre.weight", [2048]),
    "v.patch_embd.weight": ("vision_encoder.patch_conv.weight", [14, 14, 3, 2048]),
    "mm.1.weight": ("vision_language_adapter.w_in.weight", [2048, 3072]),
    "mm.2.weight": ("vision_language_adapter.w_out.weight", [3072, 3072]),
}
MMPROJ_LAYERS = {
    "attn_q": ("attention.wq", [2048, 2048]),
    "attn_k": ("attention.wk", [2048, 2048]),
    "attn_v": ("attention.wv", [2048, 2048]),
    "attn_out": ("attention.wo", [2048, 2048]),
    "ln1": ("attention_norm", [2048]),
    "ln2": ("ffn_norm", [2048]),
    "ffn_gate": ("feed_forward.w1", [2048, 6144]),
    "ffn_down": ("feed_forward.w2", [6144, 2048]),
    "ffn_up": ("feed_forward.w3", [2048, 6144]),
}
MMPROJ_LAYER_RE = re.compile(r"v\.blk\.(\d+)\.(" + "|".join(MMPROJ_LAYERS) + r")\.weight")
MMPROJ_IGNORED = {"v.token_embd.img_break": ([3072], "F32")}
MMPROJ_METADATA = {
    "clip.vision.image_size": 1540,
    "clip.vision.patch_size": 14,
    "clip.vision.embedding_length": 2048,
    "clip.vision.feed_forward_length": 6144,
    "clip.vision.block_count": 30,
    "clip.vision.attention.head_count": 16,
    "clip.vision.spatial_merge_size": 2,
    "clip.vision.projection_dim": 3072,
}
MMPROJ_HPARAMS = {
    "image_size": 1540, "patch_size": 14, "embedding_length": 2048, "feed_forward_length": 6144,
    "block_count": 30, "attention_head_count": 16, "spatial_merge_size": 2, "projection_dim": 3072,
    "layer_norm_epsilon": 1e-5, "rope_theta": 10000.0, "image_token_id": 10,
    "image_break_token_id": 12, "image_end_token_id": 13, "gelu_tanh_approximate": True,
}


def _mmproj_target(name: str) -> tuple[str, list[int]] | None:
    if name in MMPROJ_BASE:
        return MMPROJ_BASE[name]
    m = MMPROJ_LAYER_RE.fullmatch(name)
    if m is not None:
        layer = int(m.group(1))
        if layer < 30:
            suffix, shape = MMPROJ_LAYERS[m.group(2)]
            return f"vision_encoder.transformer.layers.{layer}.{suffix}.weight", shape
    return None


def _mmproj_expected() -> dict[str, list[int]]:
    out = {name: shape for name, shape in MMPROJ_BASE.values()}
    for layer in range(30):
        for suffix, shape in MMPROJ_LAYERS.values():
            out[f"vision_encoder.transformer.layers.{layer}.{suffix}.weight"] = shape
    return out


class VisionPlan:
    """The Pixtral vision/mmproj section built from a llama.cpp clip projector GGUF."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if SPLIT_SHARD_RE.search(self.path.name):
            raise ConvertError("a nemochonk mmproj GGUF is one file")
        try:
            self.gg = GGUFFile(self.path)
        except (OSError, ValueError, KeyError, IndexError, OverflowError, struct.error) as e:
            raise ConvertError(f"{self.path}: {e}") from None
        md = self.gg.metadata
        if md.get("general.architecture") != "clip" or md.get("clip.projector_type") != M5.VISION_PROJECTOR:
            raise ConvertError("mmproj is not a Pixtral clip projector GGUF")
        for key, want in MMPROJ_METADATA.items():
            if md.get(key) != want:
                raise ConvertError(f"mmproj {key} is {md.get(key)!r}, expected {want!r}")
        eps = md.get("clip.vision.attention.layer_norm_epsilon")
        if not _is_number(eps) or abs(float(eps) - 1e-5) > 1e-9:
            raise ConvertError("mmproj layer-norm epsilon does not match Pixtral")
        for key, want in (("clip.vision.image_mean", (0.48145466, 0.4578275, 0.40821073)),
                          ("clip.vision.image_std", (0.26862954, 0.26130258, 0.27577711))):
            got = md.get(key)
            if not isinstance(got, (list, tuple)) or len(got) != 3 or any(
                    not _is_number(v) or abs(float(v) - w) > 1e-6 for v, w in zip(got, want)):
                raise ConvertError(f"mmproj {key} does not match Pixtral")
        if "clip.vision.rope_theta" in md and (
                not _is_number(md["clip.vision.rope_theta"]) or abs(float(md["clip.vision.rope_theta"]) - 10000.0) > 1e-6):
            raise ConvertError("mmproj rope_theta does not match Pixtral")
        # Unsloth's mmproj leaves the key out. The model's params.json sets projector_gelu_tanh_approximate to true and
        # the engine has only the tanh form, so an absent key is that form; any other value is another projector.
        if md.get("clip.projector.gelu_tanh_approximate", True) is not True:
            raise ConvertError("mmproj clip.projector.gelu_tanh_approximate must be true")
        if "clip.vision.image_min_pixels" in md and md["clip.vision.image_min_pixels"] != 0:
            raise ConvertError("mmproj image_min_pixels must be 0")
        src = {t.name: t for t in self.gg.tensors}
        if len(src) != len(self.gg.tensors):
            raise ConvertError("duplicate tensor name in the mmproj GGUF")
        _validate_tensor_ranges(self.path, self.gg.data_start, src, "mmproj")
        expected = _mmproj_expected()
        tensors: list[dict] = []
        seen: set[str] = set()
        for info in self.gg.tensors:
            ignored = MMPROJ_IGNORED.get(info.name)
            if ignored is not None:
                if list(info.shape) != ignored[0] or info.type_name != ignored[1]:
                    raise ConvertError(f"mmproj ignored tensor {info.name} has an unexpected shape or type")
                continue
            mapped = _mmproj_target(info.name)
            if mapped is None:
                raise ConvertError(f"mmproj tensor {info.name} is not part of the Pixtral projector")
            target, shape = mapped
            if info.type_name not in ("BF16", "F32"):
                raise ConvertError(f"mmproj tensor {info.name} is {info.type_name}; use the BF16 projector")
            if list(info.shape) != shape:
                raise ConvertError(f"mmproj tensor {info.name} has shape {info.shape}, expected {shape}")
            if target in seen:
                raise ConvertError(f"duplicate mmproj tensor target {target}")
            seen.add(target)
            source_bytes = info.expected_bytes()
            if source_bytes is None:
                raise ConvertError(f"mmproj tensor {info.name} has an unsupported type {info.type_name}")
            tensors.append({
                "name": target, "source": info.name, "shape": shape, "source_type": info.type_name,
                "source_offset": info.offset, "source_bytes": source_bytes, "bytes": _prod(shape) * 2,
            })
        missing = sorted(set(expected) - seen)
        if missing:
            raise ConvertError(f"mmproj is missing tensor {missing[0]}")
        entries = []
        cur = 0
        for t in tensors:
            cur = (cur + 31) // 32 * 32
            entries.append({**t, "offset": cur})
            cur += t["bytes"]
        kv = dict(M5.VISION_HYPER)
        header = b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kv))
        header += b"".join(M5._vision_kv_bytes(k, kind, value) for k, (kind, value) in kv.items())
        directory = bytearray()
        for e in entries:
            directory += M5._gguf_str(e["name"]) + struct.pack("<I", len(e["shape"]))
            directory += struct.pack("<" + "Q" * len(e["shape"]), *e["shape"])
            directory += struct.pack("<IQ", 30, e["offset"])
        data_offset = (len(header) + len(directory) + 31) // 32 * 32
        self.head = header + bytes(directory) + b"\0" * (data_offset - len(header) - len(directory))
        self.data_offset = data_offset
        self.bytes = data_offset + cur
        self.tensors = entries
        self.src_lookup = src
        self.hparams = dict(MMPROJ_HPARAMS)
        self.metadata = {k: (list(v) if isinstance(v, tuple) else v) for k, (_, v) in kv.items()}

    def chunks(self):
        yield self.head
        pos = len(self.head)
        with open(self.path, "rb") as fh:
            for e in self.tensors:
                pad = e["offset"] + self.data_offset - pos
                if pad > 0:
                    yield b"\0" * pad
                    pos += pad
                t = self.src_lookup[e["source"]]
                off = self.gg.data_start + t.offset
                if e["source_type"] == "BF16":
                    for b in _file_chunks(self.path, off, e["source_bytes"], fh=fh):
                        yield b
                else:
                    raw = _read_bytes(self.path, off, e["source_bytes"])
                    b = _bf16_bytes(np.frombuffer(raw, dtype="<f4"))
                    if len(b) != e["bytes"]:
                        raise ConvertError(f"mmproj tensor {e['name']}: converted size differs")
                    yield b
                pos += e["bytes"]
        if pos != self.bytes:
            raise ConvertError(f"mmproj section is {pos} bytes, expected {self.bytes}")


def _conv_bf16(values: np.ndarray, op: str) -> bytes:
    if op == "conv_q":
        return _bf16_bytes(values[:4 * 3072])
    if op == "conv_k_perm":
        src = values[4 * 3072:4 * (3072 + 9216)].reshape(72, 128 * 4)
        order = _head_house_block_order(72)
        return _bf16_bytes(np.concatenate([src[i] for i in order]))
    if op == "conv_v_perm":
        src = values[4 * (3072 + 9216):].reshape(72, 64 * 4)
        order = _head_house_block_order(72)
        return _bf16_bytes(np.concatenate([src[i] for i in order]))
    raise ConvertError(f"unknown convolution split {op!r}")


def _mxfp4_plane_bytes(raw: bytes, rows: int, blocks: int) -> tuple[bytes, bytes]:
    if len(raw) != rows * blocks * 17:
        raise ConvertError(f"MXFP4 expert slice has {len(raw)} bytes, expected {rows * blocks * 17}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, blocks, 17)
    qs = arr[:, :, 1:]
    low = qs & 0x0F
    high = qs >> 4
    packed = np.empty_like(qs)
    packed[:, :, 0:8] = low[:, :, 0::2] | (low[:, :, 1::2] << 4)
    packed[:, :, 8:16] = high[:, :, 0::2] | (high[:, :, 1::2] << 4)
    return (np.ascontiguousarray(packed.reshape(rows, blocks * 16)).tobytes(),
            np.ascontiguousarray(arr[:, :, 0]).tobytes())


def _mxfp4_layer_chunks(up: tuple[Path, int], down: tuple[Path, int]):
    """One layer's 512 plane-layout blobs from its two GGUF matrices, each a (file, absolute offset)."""
    with open(up[0], "rb") as up_fh, open(down[0], "rb") as down_fh:
        for e in range(EXPECTED_N_EXPERT):
            for (path, off), fh, per, rows, blocks in ((up, up_fh, MXFP4_UP_BYTES, 4096, 24),
                                                       (down, down_fh, MXFP4_DOWN_BYTES, 768, 128)):
                raw = b"".join(_file_chunks(path, off + e * per, per, fh=fh))
                yield from _mxfp4_plane_bytes(raw, rows, blocks)


def _json_safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def _fingerprint(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def tekken_info_from_metadata(md: dict) -> dict:
    """The Mistral Tekken v15 tokenizer from the GGUF's llama.cpp BPE metadata."""
    if md.get("tokenizer.ggml.model") != "gpt2":
        raise ConvertError("the source GGUF is not a byte-level BPE (gpt2) tokenizer")
    if md.get("tokenizer.ggml.pre") not in ("tekken", "tekken-num3"):
        raise ConvertError(f"the source GGUF pretokenizer is {md.get('tokenizer.ggml.pre')!r}, expected tekken")
    tokens = md.get("tokenizer.ggml.tokens")
    types = md.get("tokenizer.ggml.token_type")
    if not isinstance(tokens, list) or not isinstance(types, list) or len(tokens) != len(types):
        raise ConvertError("the source GGUF tokenizer token/type tables are missing or differ in length")
    n_special = 0
    while n_special < len(types) and types[n_special] != 1:
        if types[n_special] not in (3, 4):
            raise ConvertError(f"token {n_special} has unsupported token_type {types[n_special]}")
        n_special += 1
    if any(t != 1 for t in types[n_special:]):
        raise ConvertError("the source GGUF tokenizer's regular tokens have a non-regular token_type")
    inner = len(tokens) - n_special
    if n_special == 0 or inner < 256:
        raise ConvertError("the source GGUF tokenizer has fewer than 256 byte tokens")
    specials = []
    for i in range(n_special):
        s = tokens[i]
        if not isinstance(s, str) or not s:
            raise ConvertError(f"special token {i} is not a non-empty string")
        specials.append({"rank": i, "token_str": s,
                         "is_control": s not in USER_DEFINED_SPECIALS})
    vocab = []
    seen = set()
    for rank in range(inner):
        s = tokens[n_special + rank]
        if not isinstance(s, str):
            raise ConvertError(f"token {n_special + rank} is not a string")
        try:
            raw = bytes(tokmod.UNICODE_TO_BYTE[c] for c in s)
        except KeyError as e:
            raise ConvertError(f"token {n_special + rank} has a character outside the byte alphabet: {e}") from None
        if raw in seen:
            raise ConvertError(f"duplicate token bytes at {n_special + rank}")
        seen.add(raw)
        if rank < 256 and raw != bytes([rank]):
            raise ConvertError(f"byte token {rank} is {raw!r}, expected {bytes([rank])!r}")
        vocab.append({"rank": rank, "token_bytes": base64.b64encode(raw).decode("ascii")})
    special_ids = {e["token_str"]: e["rank"] for e in specials}
    if len(special_ids) != n_special:
        raise ConvertError("duplicate special token strings in the source GGUF")
    for key, name in (("unknown_token_id", "<unk>"), ("bos_token_id", "<s>"),
                      ("eos_token_id", "</s>"), ("padding_token_id", "<pad>"),
                      ("image_token_id", "[IMG]"), ("image_break_token_id", "[IMG_BREAK]"),
                      ("image_end_token_id", "[IMG_END]")):
        full = "tokenizer.ggml." + key
        if full in md:
            value = md[full]
            if not _is_int(value):
                raise ConvertError(f"{full} is {value!r}, expected an integer")
            if name in special_ids and value != special_ids[name]:
                raise ConvertError(
                    f"{full} is {value}, but special token {name!r} has rank {special_ids[name]}")
    total = n_special + inner
    config = {
        "pattern": tokmod.MISTRAL_PATTERN,
        "version": "v15",
        "default_num_special_tokens": n_special,
        "default_vocab_size": total,
        "num_vocab_tokens": total,
    }
    raw = {"config": config, "vocab": vocab, "special_tokens": specials}
    return {"version": "v15", "config": config, "special_tokens": specials, "vocab": vocab,
            "n_special": n_special, "total": total, "special_ids": special_ids, "raw": raw}


def tokenizer_sections(info: dict, chat_template: str | None) -> dict[str, bytes]:
    tekken = json.dumps(info["raw"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    template = chat_template.encode("utf-8") if chat_template is not None else None
    try:
        assets = M5.tokenizer_assets(None, info, template)
    except M5.ConvertError as e:
        raise ConvertError(str(e)) from None
    return {"tokenizer/tekken.json": tekken,
            **{"tokenizer/" + name: data for name, data in assets.items()}}


def _derive_gdp(md: dict) -> dict:
    heads = md.get("nemochonk.ssm.group_count")
    inner = md.get("nemochonk.ssm.inner_size")
    embd = md.get("nemochonk.embedding_length")
    if not (_is_int(heads) and heads > 0 and _is_int(inner) and inner > 0 and _is_int(embd) and embd > 0):
        raise ConvertError("nemochonk SSE group/inner sizes are missing or not positive integers")
    if embd % heads or inner % heads:
        raise ConvertError("nemochonk SSE group/inner sizes are not divisible by the group count")
    qk_dim, v_dim = embd // heads, inner // heads
    if qk_dim != 128 or v_dim != 64:
        raise ConvertError(f"nemochonk SSE group/inner sizes give head dims {qk_dim}/{v_dim}, expected 128/64")
    conv = md.get("nemochonk.ssm.conv_kernel")
    if not _is_int(conv) or conv != 4:
        raise ConvertError(f"nemochonk.ssm.conv_kernel is {conv!r}, expected 4")
    return {"qk_head_count": heads, "v_head_count": heads, "qk_head_dim": qk_dim,
            "v_head_dim": v_dim, "conv_kernel_size": conv, "num_householder": HOUSE,
            "decay_activation": "softplus", "decay_lower_bound": "none", "output_gate": "mamba2"}


def _weight_layer_map(pattern: str) -> list[dict]:
    # Same mapping as mistral5.Geometry.weight_layer_map.
    kinds = {"M": "gdp", "*": "sparse_mqa"}
    out = []
    L = len(pattern)
    for n in range(L):
        c = pattern[n]
        entry = {"layer": n, "attention": None, "ffn": None}
        if c in "M*":
            entry["attention"] = {"sublayer": n, "kind": kinds[c], "prefix": f"layers.{n}.attention",
                                  "indexer": c == "*"}
        if n + 1 < L and pattern[n + 1] == "E":
            entry["ffn"] = {"sublayer": n + 1, "kind": "moe", "prefix": f"layers.{n}",
                            "experts_prefix": f"layers.{n}.experts"}
        if c == "-":
            entry["ffn"] = {"sublayer": n, "kind": "dense_ffn", "prefix": f"layers.{n}.ffn.ffn"}
        if entry["attention"] or entry["ffn"]:
            out.append(entry)
    return out


def build_gguf_kv(md: dict, blocks: list[Block], pattern: str, info: dict,
                  chat_template: str | None) -> dict:
    dense_raw = md.get("nemochonk.feed_forward_length")
    if not isinstance(dense_raw, list) or any(not _is_int(v) for v in dense_raw):
        raise ConvertError("nemochonk.feed_forward_length must be a list of integers")
    dense_ffs = sorted({v for v in dense_raw if v})
    if dense_ffs != [12288]:
        raise ConvertError(f"nemochonk.feed_forward_length has nonzero values {dense_ffs}, expected [12288]")
    moe_raw = md.get("nemochonk.expert_feed_forward_length")
    if not isinstance(moe_raw, list) or any(not _is_int(v) for v in moe_raw):
        raise ConvertError("nemochonk.expert_feed_forward_length must be a list of integers")
    moe_ffs = sorted({v for v in moe_raw if v})
    if moe_ffs != [4096]:
        raise ConvertError(f"nemochonk.expert_feed_forward_length has nonzero values {moe_ffs}, expected [4096]")
    gdp = _derive_gdp(md)
    router_bias_space = md.get("nemochonk.router_bias_space")
    if router_bias_space != "score":
        raise ConvertError(f"nemochonk.router_bias_space is {router_bias_space!r}, expected 'score'")
    routed_scale = _meta_number(md, "nemochonk.expert_weights_scale")
    if abs(routed_scale - 3.16) > 1e-4:
        raise ConvertError(f"nemochonk.expert_weights_scale is {routed_scale!r}, expected 3.16")
    streams = _meta_int(md, "nemochonk.hyper_connection.count")
    if streams != HOUSE:
        raise ConvertError(f"nemochonk.hyper_connection.count is {streams}, expected {HOUSE}")
    kv: dict = {}
    for key in ("general.type", "general.license", "general.license.name", "general.license.link",
                "general.sampling.temp", "general.sampling.top_p", "general.sampling.min_p",
                "general.sampling.top_k"):
        if key in md:
            kv[key] = _json_safe(md[key])
    if "general.license.name" not in kv and md.get("general.license.name"):
        kv["general.license.name"] = md["general.license.name"]
    kv["general.architecture"] = "mistral5"
    kv["general.name"] = md.get("general.name", "NemoChonk Nano")
    kv.update({
        "mistral5.block_count": len(pattern),
        "mistral5.embedding_length": _meta_int(md, "nemochonk.embedding_length"),
        "mistral5.feed_forward_length": dense_ffs[0],
        "mistral5.context_length": _meta_int(md, "nemochonk.context_length"),
        "mistral5.vocab_size": _meta_int(md, "nemochonk.vocab_size"),
        "mistral5.norm_epsilon": _meta_number(md, "nemochonk.attention.layer_norm_rms_epsilon"),
        "mistral5.hybrid_layer_pattern": pattern,
        "mistral5.position_encoding": "none",
        "mistral5.activation": "clamped_relu2",
        "mistral5.activation_tanh_clamp": 16.0,
        "mistral5.unemb_logits_in_fp32": True,
        "mistral5.gdp_layer_indices": [i for i, c in enumerate(pattern) if c == "M"],
        "mistral5.sparse_mqa_layer_indices": [i for i, c in enumerate(pattern) if c == "*"],
        "mistral5.moe_layer_indices": [i for i, c in enumerate(pattern) if c == "E"],
        "mistral5.moe_weight_layer_indices": [b.attn_sublayer for b in blocks if b.ffn_kind == "E"],
        "mistral5.dense_ffn_layer_indices": [i for i, c in enumerate(pattern) if c == "-"],
        "mistral5.gdp.qk_head_count": gdp["qk_head_count"],
        "mistral5.gdp.v_head_count": gdp["v_head_count"],
        "mistral5.gdp.qk_head_dim": gdp["qk_head_dim"],
        "mistral5.gdp.v_head_dim": gdp["v_head_dim"],
        "mistral5.gdp.conv_kernel_size": gdp["conv_kernel_size"],
        "mistral5.gdp.num_householder": gdp["num_householder"],
        "mistral5.gdp.decay_activation": gdp["decay_activation"],
        "mistral5.gdp.decay_lower_bound": gdp["decay_lower_bound"],
        "mistral5.gdp.output_gate": gdp["output_gate"],
        "mistral5.attention.head_count": _meta_int(md, "nemochonk.attention.head_count"),
        "mistral5.attention.head_count_kv": 1,
        "mistral5.attention.head_dim": _meta_int(md, "nemochonk.attention.key_length"),
        "mistral5.dsa.top_k": _meta_int(md, "nemochonk.attention.indexer.top_k"),
        "mistral5.dsa.n_heads": _meta_int(md, "nemochonk.attention.indexer.head_count"),
        "mistral5.dsa.head_dim": _meta_int(md, "nemochonk.attention.indexer.key_length"),
        "mistral5.dsa.rope_head_dim": 0,
        "mistral5.dsa.norm_epsilon": _meta_number(md, "nemochonk.attention.layer_norm_epsilon"),
        "mistral5.dsa.fp8_indexer": True,
        "mistral5.dsa.fp8_kv_cache": True,
        "mistral5.moe.expert_count": _meta_int(md, "nemochonk.expert_count"),
        "mistral5.moe.expert_used_count": _meta_int(md, "nemochonk.expert_used_count"),
        "mistral5.moe.shared_expert_count": _meta_int(md, "nemochonk.expert_shared_count"),
        "mistral5.moe.expert_feed_forward_length": moe_ffs[0],
        "mistral5.moe.expert_latent_dim": _meta_int(md, "nemochonk.moe_latent_size"),
        "mistral5.moe.routed_scale": routed_scale,
        "mistral5.moe.router_score": "sigmoid",
        "mistral5.moe.router_renorm": "normalized_sigmoid",
        "mistral5.moe.router_bias_space": router_bias_space,
        "mistral5.moe.shortcut_pos1": True,
        "mistral5.moe.latent_rms_norm": True,
        "mistral5.moe.expert_format": "native_gguf_iq",
        "mistral5.moe.expert_layer_count": EXPECTED_LAYERS,
        "mistral5.moe.expert_layers_section": "experts.layout",
        "mistral5.moe.experts_layout_version": 2,
        "mistral5.wide_residual.num_streams": streams,
        "mistral5.wide_residual.wide_embedding": False,
        "mistral5.wide_residual.write_init_scale": 0.01,
        "mistral5.wide_residual.retention_init": 0.999,
        "mistral5.wide_residual.max_forget": 0.1,
        "mistral5.vision.present": False,
        "mistral5.vision.packed": False,
    })
    kv.update(M5.tokenizer_kv(info, chat_template))
    return kv


class Plan:
    def __init__(self, gguf_path: Path, mtp_path: Path | None = None, mmproj_path: Path | None = None):
        self.gguf_path = Path(gguf_path)
        self.mtp_path = Path(mtp_path) if mtp_path is not None else None
        self.mmproj_path = Path(mmproj_path) if mmproj_path is not None else None
        try:
            self.source = S.SourceModel(S.expand_shards(self.gguf_path))
        except S.ConvertError as e:
            raise ConvertError(str(e)) from None
        except (OSError, ValueError, KeyError, IndexError, OverflowError, struct.error) as e:
            raise ConvertError(f"{self.gguf_path}: {e}") from None
        self.meta = self.source.files[0].metadata
        self.tensors: list[OutTensor] = []
        self.by_name: dict[str, OutTensor] = {}
        self.experts: list[ExpertLayer] = []
        self.mtp_expert: MtpExpertLayer | None = None
        self.mtp: GGUFFile | None = None
        self.mtp_src: dict[str, object] = {}
        self.mtp_consumed: set[str] = set()
        self.consumed: set[str] = set()
        self.vision: VisionPlan | None = None
        self._validate_metadata()
        self.blocks, self.pattern = blocks_from_metadata(self.meta)
        self.src = _by_name(t for _, t, _ in self.source.where.values())
        if self.mtp_path is not None:
            if SPLIT_SHARD_RE.search(self.mtp_path.name):
                raise ConvertError("a nemochonk MTP GGUF is one file")
            try:
                self.mtp = GGUFFile(self.mtp_path)
            except (OSError, ValueError, KeyError, IndexError, OverflowError, struct.error) as e:
                raise ConvertError(f"{self.mtp_path}: {e}") from None
            self.mtp_src = _by_name(self.mtp.tensors)
            if len(self.mtp_src) != len(self.mtp.tensors):
                raise ConvertError("duplicate tensor name in the MTP GGUF")
            _validate_tensor_ranges(self.mtp_path, self.mtp.data_start, self.mtp_src, "MTP")
        if self.mmproj_path is not None:
            self.vision = VisionPlan(self.mmproj_path)
        self._build()
        if self.mtp is not None:
            self._build_mtp()
        self._finish()

    def _validate_metadata(self) -> None:
        md = self.meta
        if md.get("general.architecture") != "nemochonk":
            raise ConvertError(f"general.architecture is {md.get('general.architecture')!r}, expected 'nemochonk'")
        want = {
            "nemochonk.block_count": 40, "nemochonk.embedding_length": 3072,
            "nemochonk.context_length": 1048576, "nemochonk.vocab_size": 262144,
            "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10,
            "nemochonk.expert_shared_count": 1, "nemochonk.moe_latent_size": 768,
            "nemochonk.hyper_connection.count": 3, "nemochonk.attention.head_count": 16,
            "nemochonk.attention.key_length": 256, "nemochonk.attention.value_length": 256,
            "nemochonk.attention.indexer.head_count": 4, "nemochonk.attention.indexer.key_length": 128,
            "nemochonk.attention.indexer.top_k": 2048, "nemochonk.ssm.conv_kernel": 4,
            "nemochonk.ssm.group_count": 24, "nemochonk.ssm.inner_size": 1536,
            "nemochonk.ssm.state_size": 128, "nemochonk.ssm.time_step_rank": 24,
        }
        for key, value in want.items():
            got = md.get(key)
            if not _is_int(got) or got != value:
                raise ConvertError(f"{key} is {got!r}, expected {value!r}")
        for key in ("nemochonk.attention.layer_norm_epsilon", "nemochonk.attention.layer_norm_rms_epsilon",
                    "nemochonk.expert_weights_scale", "nemochonk.router_bias_space"):
            if key not in md:
                raise ConvertError(f"{key} is missing from the source GGUF")
        rms_eps = md["nemochonk.attention.layer_norm_rms_epsilon"]
        layer_eps = md["nemochonk.attention.layer_norm_epsilon"]
        if not _is_number(rms_eps) or not _is_number(layer_eps) or \
                abs(float(rms_eps) - 1e-5) > 1e-9 or abs(float(layer_eps) - 1e-6) > 1e-9:
            raise ConvertError("source GGUF layer-norm epsilons do not match the Mistral5 geometry")
        scale = md["nemochonk.expert_weights_scale"]
        if not _is_number(scale) or abs(float(scale) - 3.16) > 1e-4:
            raise ConvertError(f"nemochonk.expert_weights_scale is {scale!r}, expected 3.16")
        if md["nemochonk.router_bias_space"] != "score":
            raise ConvertError(
                f"nemochonk.router_bias_space is {md['nemochonk.router_bias_space']!r}, expected 'score'")
        if "nemochonk.expert_weights_norm" in md and md["nemochonk.expert_weights_norm"] is not True:
            raise ConvertError("nemochonk.expert_weights_norm must be true")
        if "nemochonk.expert_gating_func" in md:
            gating = md["nemochonk.expert_gating_func"]
            if not _is_int(gating) or gating != 2:
                raise ConvertError(f"nemochonk.expert_gating_func is {gating!r}, expected 2")
        if not isinstance(md.get("nemochonk.feed_forward_length"), list) or \
                not isinstance(md.get("nemochonk.expert_feed_forward_length"), list):
            raise ConvertError("source FFN geometry lists are missing")
        self.token_info = tekken_info_from_metadata(md)
        if self.token_info["total"] != 262144:
            raise ConvertError("source tokenizer vocabulary must have 262144 tokens")

    def _t(self, name: str):
        t = self.src.get(name)
        if t is None:
            raise ConvertError(f"source GGUF has no tensor {name}")
        return t

    def _mtp_t(self, name: str):
        t = self.mtp_src.get(name)
        if t is None:
            raise ConvertError(f"MTP GGUF has no tensor {name}")
        return t

    def _check(self, name: str, shape: list[int], types: set[str] | None = None):
        t = self._t(name)
        if list(t.shape) != list(shape):
            raise ConvertError(f"{name}: shape {list(t.shape)}, expected {shape}")
        if types is not None and t.type_name not in types:
            raise ConvertError(f"{name}: type {t.type_name}, expected one of {sorted(types)}")
        return t

    def _add(self, name: str, t, op: str, *, shape=None, out_type=None, out_id=None, nbytes=None,
             sources=None, source_file="main"):
        if name in self.by_name:
            raise ConvertError(f"duplicate output tensor {name}")
        shape = list(t.shape) if shape is None else list(shape)
        if op == "raw" or op.startswith("raw_rows_d"):
            out_type = out_type or t.type_name
            out_id = t.type_id if out_id is None else out_id
            nbytes = t.expected_bytes() if nbytes is None else nbytes
        else:
            out_type = out_type or BF16
            out_id = out_id if out_id is not None else (F32_ID if out_type == F32 else BF16_ID)
            nbytes = _prod(shape) * (4 if out_type == F32 else 2) if nbytes is None else nbytes
        src = tuple(sources or (t.name,))
        for s in src:
            if s not in self.consumed:
                self.consumed.add(s)
        ot = OutTensor(name, shape, out_type, out_id, int(nbytes), src, op, source_file)
        self.tensors.append(ot)
        self.by_name[name] = ot
        return ot

    def _raw(self, src_name: str, out_name: str, shape=None, types=None):
        t = self._check(src_name, list(shape) if shape is not None else list(self._t(src_name).shape), types)
        if t.type_name in TRUNK_QUANT_TYPES:
            geom = BLOCK_GEOMETRY[t.type_name]
            if len(t.shape) != 2 or int(t.shape[0]) <= 0 or int(t.shape[1]) <= 0:
                raise ConvertError(f"{t.name}: {t.type_name} matrix shape {list(t.shape)} is not 2-D")
            if int(t.shape[0]) % geom[0]:
                raise ConvertError(f"{t.name}: row width {t.shape[0]} is not whole {t.type_name} blocks")
            want = (int(t.shape[0]) // geom[0]) * geom[1] * int(t.shape[1])
            if t.expected_bytes() != want:
                raise ConvertError(f"{t.name}: {t.type_name} bytes {t.expected_bytes()} != {want}")
        return self._add(out_name, t, "raw")

    def _raw_permuted(self, src_name: str, out_name: str, row_group: int, shape=None, types=None):
        t = self._check(src_name, list(shape) if shape is not None else list(self._t(src_name).shape), types)
        if t.type_name in TRUNK_QUANT_TYPES:
            geom = BLOCK_GEOMETRY[t.type_name]
            if int(t.shape[0]) % geom[0]:
                raise ConvertError(f"{t.name}: row width {t.shape[0]} is not whole {t.type_name} blocks")
        elif t.type_name not in (BF16, F32):
            raise ConvertError(f"{t.name}: cannot permute rows of type {t.type_name}")
        if len(t.shape) != 2 or int(t.shape[1]) % row_group:
            raise ConvertError(f"{src_name}: {t.shape} does not split into row groups of {row_group}")
        op = f"raw_rows_d{int(row_group)}"
        return self._add(out_name, t, op)

    def _f32_bf16(self, src_name: str, out_name: str, op="f32_to_bf16", shape=None):
        t = self._check(src_name, list(shape) if shape is not None else list(self._t(src_name).shape), {F32})
        return self._add(out_name, t, op, shape=list(t.shape))

    def _hyper(self, out_prefix: str, mix_name: str, read_name: str, write_name: str):
        mt = self._check(mix_name, [3, 3], {F32, "F16"})
        dtype = "<f2" if mt.type_name == "F16" else "<f4"
        diag = np.frombuffer(_read_bytes(*self.source.abs_range(mix_name)), dtype=dtype).reshape(3, 3)
        if not np.isfinite(diag).all() or np.max(np.abs(diag - np.diag(np.diag(diag)))) > 1e-7:
            raise ConvertError(f"{mix_name}: non-zero off-diagonal hyper-connection mixing is not supported")
        for src, suffix, op in (
            (read_name, "reader.read_logit", "hyper_read"),
            (write_name, "writer.write_logit", "hyper_write"),
            (mix_name, "writer.discount.retention_logit", "hyper_retention"),
        ):
            t = mt if src == mix_name else self._check(src, [3], {F32})
            self._add(out_prefix + suffix, t, op, shape=[3])

    def _build(self) -> None:
        matrix_types = {BF16} | TRUNK_QUANT_TYPES
        self._raw("token_embd.weight", "tok_embeddings.weight", [3072, 262144], {BF16, "Q5_K"})
        self._raw("output.weight", "output.weight", [3072, 262144], matrix_types)
        self._f32_bf16("output_norm.weight", "norm.weight", shape=[3072])
        t = self._check("hc_head_read.weight", [3], {F32, BF16})
        self._add("wide_residual_readout.read_logit", t, "hyper_read")

        moe_ord = 0
        for b in self.blocks:
            p = f"blk.{b.index}."
            a = b.attn_sublayer
            ap = f"layers.{a}."
            self._f32_bf16(p + "attn_norm.weight", ap + "attention_norm.weight", shape=[3072])
            self._hyper(ap + "attention_connection.", p + "hc_attn_mix.weight", p + "hc_attn_read.weight",
                        p + "hc_attn_write.weight")
            if b.mix == "M":
                self._raw(p + "attn_q.weight", ap + "attention.wq.weight", [3072, 3072], matrix_types)
                self._raw_permuted(p + "attn_k.weight", ap + "attention.wk.weight", 128, [3072, 9216], matrix_types)
                self._raw_permuted(p + "attn_v.weight", ap + "attention.wv.weight", 64, [3072, 4608], matrix_types)
                self._raw(p + "attn_gate.weight", ap + "attention.wo_gate.weight", [3072, 1536], matrix_types)
                self._raw(p + "attn_output.weight", ap + "attention.wo.weight", [1536, 3072], matrix_types)
                self._raw(p + "ssm_alpha.weight", ap + "attention.w_decay.weight", [3072, 24], {BF16, "Q8_0"})
                self._raw_permuted(p + "ssm_beta.weight", ap + "attention.w_beta.weight", 1, [3072, 72], {BF16, "Q8_0"})
                self._add(ap + "attention.decay.A_log", self._check(p + "ssm_a.weight", [24], {F32}),
                          "ssm_a_to_log", shape=[24])
                self._f32_bf16(p + "ssm_dt.bias", ap + "attention.decay.dt_bias", shape=[24])
                self._f32_bf16(p + "ssm_norm.weight", ap + "attention.o_norm.weight", shape=[1536])
                ct = self._check(p + "ssm_conv1d.weight", [4, 16896], {F32})
                for suffix, shape, op in (("q_conv1d.weight", [4, 3072], "conv_q"),
                                          ("k_conv1d.weight", [4, 9216], "conv_k_perm"),
                                          ("v_conv1d.weight", [4, 4608], "conv_v_perm")):
                    self._add(ap + "attention." + suffix, ct, op, shape=shape)
            elif b.mix == "*":
                for src, dst, shape in (
                    ("attn_q.weight", "attention.wq.weight", [3072, 4096]),
                    ("attn_k.weight", "attention.wk.weight", [3072, 256]),
                    ("attn_v.weight", "attention.wv.weight", [3072, 256]),
                    ("attn_output.weight", "attention.wo.weight", [4096, 3072]),
                    ("indexer.attn_q_b.weight", "attention.indexer.wq_b.weight", [3072, 512]),
                    ("indexer.attn_k.weight", "attention.indexer.wk.weight", [3072, 128]),
                ):
                    self._raw(p + src, ap + dst, shape, matrix_types)
                for src, dst, shape in (("indexer.q_norm.weight", "attention.indexer.q_input_norm.weight", [3072]),
                                        ("indexer.q_norm.bias", "attention.indexer.q_input_norm.bias", [3072]),
                                        ("indexer.k_norm.weight", "attention.indexer.k_norm.weight", [128]),
                                        ("indexer.k_norm.bias", "attention.indexer.k_norm.bias", [128]),
                                        ("indexer.proj.weight", "attention.indexer.weights_proj.weight", [3072, 4])):
                    self._f32_bf16(p + src, ap + dst, shape=shape)
            else:
                raise ConvertError(f"invalid mixer {b.mix!r}")

            if b.ffn_kind is None:
                self._check_absent(p + "ffn_norm.weight")
                continue
            if b.ffn_kind == "-":
                fp = f"layers.{b.ffn_sublayer}."
                self._raw(p + "ffn_up.weight", fp + "ffn.ffn.w1.weight", [3072, 12288], matrix_types)
                self._raw(p + "ffn_down.weight", fp + "ffn.ffn.w2.weight", [12288, 3072], matrix_types)
                self._f32_bf16(p + "ffn_norm.weight", fp + "ffn_norm.weight", shape=[3072])
                self._hyper(fp + "ffn_connection.", p + "hc_ffn_mix.weight", p + "hc_ffn_read.weight",
                            p + "hc_ffn_write.weight")
            elif b.ffn_kind == "E":
                fp = f"layers.{a}."
                self._raw(p + "ffn_up_shexp.weight", fp + "shared_experts.w1.weight", [3072, 4096], matrix_types)
                self._raw(p + "ffn_down_shexp.weight", fp + "shared_experts.w2.weight", [4096, 3072], matrix_types)
                self._raw(p + "ffn_latent_down.weight", fp + "routed_expert_down_proj.weight", [3072, 768],
                          matrix_types)
                self._raw(p + "ffn_latent_up.weight", fp + "routed_expert_up_proj.weight", [768, 3072],
                          matrix_types)
                self._f32_bf16(p + "ffn_gate_inp.weight", fp + "gate.weight", shape=[3072, 512])
                self._raw(p + "exp_probs_b.bias", fp + "router_biases", [512], {F32})
                self._f32_bf16(p + "ffn_pre_exp_norm.weight", fp + "shortcut_moe_pre_norm.weight", shape=[3072])
                self._f32_bf16(p + "ffn_routed_norm.weight", fp + "routed_expert_norm.weight", shape=[768])
                self._f32_bf16(p + "ffn_norm.weight", fp + "ffn_norm.weight", shape=[3072])
                self._hyper(fp + "ffn_connection.", p + "hc_ffn_mix.weight", p + "hc_ffn_read.weight",
                            p + "hc_ffn_write.weight")
                self._add(fp + "shortcut_moe_reader.read_logit",
                          self._check(p + "hc_moe_read.weight", [3], {F32}), "hyper_read", shape=[3])
                expert_types = NATIVE_EXPERT_TYPES | {"MXFP4"}
                up = self._check(p + "ffn_up_exps.weight", [768, 4096, 512], expert_types)
                dn = self._check(p + "ffn_down_exps.weight", [4096, 768, 512], expert_types)
                per_expert = []
                for t, width, rows in ((up, 768, 4096), (dn, 4096, 768)):
                    geom = BLOCK_GEOMETRY[t.type_name]
                    if width % geom[0]:
                        raise ConvertError(f"{t.name}: row width {width} is not whole {t.type_name} blocks")
                    want = (width // geom[0]) * geom[1] * rows
                    if t.expected_bytes() != want * EXPECTED_N_EXPERT:
                        raise ConvertError(f"{t.name}: total bytes do not match 512 experts of {rows}x{width}")
                    per_expert.append(want)
                self.consumed.update((up.name, dn.name))
                up_b, dn_b = per_expert
                self.experts.append(ExpertLayer(
                    moe_ord, b.index, a, up.name, dn.name, up.type_name, up.type_id, up_b,
                    dn.type_name, dn.type_id, dn_b, 0))
                moe_ord += 1
            else:
                raise ConvertError(f"invalid FFN kind {b.ffn_kind!r}")

        if moe_ord != EXPECTED_LAYERS:
            raise ConvertError(f"source has {moe_ord} MoE blocks, expected {EXPECTED_LAYERS}")
        matrices = [(e.up_name, e.up_type) for e in self.experts] + [(e.down_name, e.down_type) for e in self.experts]
        other = [(name, kind) for name, kind in matrices if kind != "MXFP4"]
        if other and len(other) != len(matrices):
            for e in self.experts:
                if e.down_type == 'MXFP4' or (e.up_type == 'MXFP4' and e.down_type == 'IQ4_XS'):
                    raise ConvertError(f"{len(matrices) - len(other)} of {len(matrices)} target expert matrices are MXFP4. "
                                       f"First non-MXFP4: {other[0][0]}. Unsupported pair for {e.down_name}: "
                                       f"{e.up_type}/{e.down_type}")

    def _build_mtp(self) -> None:
        assert self.mtp is not None and self.mtp_path is not None
        md = self.mtp.metadata
        if any(key in md for key in ("split.count", "split.no", "split.tensors.count")):
            raise ConvertError("a nemochonk MTP GGUF is one file")
        if md.get("general.architecture") != "nemochonk":
            raise ConvertError(
                f"MTP general.architecture is {md.get('general.architecture')!r}, expected 'nemochonk'")
        if _meta_int(md, "nemochonk.block_count") != MTP_BLOCKS:
            raise ConvertError(f"MTP nemochonk.block_count is {md.get('nemochonk.block_count')!r}, expected {MTP_BLOCKS}")
        if _meta_int(md, "nemochonk.nextn_predict_layers") != 1:
            raise ConvertError("MTP nemochonk.nextn_predict_layers must be 1")
        for key in ("nemochonk.embedding_length", "nemochonk.context_length", "nemochonk.vocab_size",
                    "nemochonk.expert_count", "nemochonk.expert_used_count",
                    "nemochonk.expert_shared_count", "nemochonk.moe_latent_size",
                    "nemochonk.hyper_connection.count", "nemochonk.attention.head_count",
                    "nemochonk.attention.key_length", "nemochonk.attention.value_length",
                    "nemochonk.attention.indexer.head_count", "nemochonk.attention.indexer.key_length",
                    "nemochonk.attention.indexer.top_k", "nemochonk.ssm.conv_kernel",
                    "nemochonk.ssm.group_count", "nemochonk.ssm.inner_size",
                    "nemochonk.ssm.state_size", "nemochonk.ssm.time_step_rank"):
            if _meta_int(md, key) != _meta_int(self.meta, key):
                raise ConvertError(f"MTP {key} differs from the main GGUF")
        for key in ("nemochonk.attention.layer_norm_epsilon", "nemochonk.attention.layer_norm_rms_epsilon",
                    "nemochonk.expert_weights_scale"):
            if abs(_meta_number(md, key) - _meta_number(self.meta, key)) > 1e-9:
                raise ConvertError(f"MTP {key} differs from the main GGUF")
        if md.get("nemochonk.router_bias_space") != self.meta.get("nemochonk.router_bias_space"):
            raise ConvertError("MTP nemochonk.router_bias_space differs from the main GGUF")
        for key in ("nemochonk.expert_weights_norm", "nemochonk.expert_gating_func"):
            if md.get(key) != self.meta.get(key):
                raise ConvertError(f"MTP {key} differs from the main GGUF")
        for key, last in (("nemochonk.attention.head_count_kv", 1),
                          ("nemochonk.feed_forward_length", 0),
                          ("nemochonk.expert_feed_forward_length", 4096)):
            got = md.get(key)
            main = self.meta.get(key)
            if not isinstance(got, list) or len(got) != MTP_BLOCKS or not isinstance(main, list) or \
                    got[:EXPECTED_BLOCKS] != main or got[MTP_LAYER] != last:
                raise ConvertError(f"MTP {key} does not match the main geometry plus MTP block {MTP_LAYER}")

        matrix_types = {BF16} | TRUNK_QUANT_TYPES
        specs = [
            ("blk.40.nextn.enorm.weight", "mtp_norm_e.weight", [3072], "f32"),
            ("blk.40.nextn.hnorm.weight", "mtp_norm_h.weight", [3072], "f32"),
            ("blk.40.nextn.eh_proj.weight", "mtp_linear.weight", [6144, 3072], "matrix"),
            ("blk.40.nextn.shared_head_norm.weight", "mtp_norm.weight", [3072], "f32"),
            ("blk.40.attn_norm.weight", "mtp_layers.0.attention_norm.weight", [3072], "f32"),
            ("blk.40.attn_q.weight", "mtp_layers.0.attention.wq.weight", [3072, 4096], "matrix"),
            ("blk.40.attn_k.weight", "mtp_layers.0.attention.wk.weight", [3072, 256], "matrix"),
            ("blk.40.attn_v.weight", "mtp_layers.0.attention.wv.weight", [3072, 256], "matrix"),
            ("blk.40.attn_output.weight", "mtp_layers.0.attention.wo.weight", [4096, 3072], "matrix"),
            ("blk.40.indexer.q_norm.weight", "mtp_layers.0.attention.indexer.q_input_norm.weight", [3072], "f32"),
            ("blk.40.indexer.q_norm.bias", "mtp_layers.0.attention.indexer.q_input_norm.bias", [3072], "f32"),
            ("blk.40.indexer.attn_q_b.weight", "mtp_layers.0.attention.indexer.wq_b.weight", [3072, 512], "matrix"),
            ("blk.40.indexer.attn_k.weight", "mtp_layers.0.attention.indexer.wk.weight", [3072, 128], "matrix"),
            ("blk.40.indexer.proj.weight", "mtp_layers.0.attention.indexer.weights_proj.weight", [3072, 4], "f32"),
            ("blk.40.indexer.k_norm.weight", "mtp_layers.0.attention.indexer.k_norm.weight", [128], "f32"),
            ("blk.40.indexer.k_norm.bias", "mtp_layers.0.attention.indexer.k_norm.bias", [128], "f32"),
            ("blk.40.ffn_norm.weight", "mtp_layers.0.ffn_norm.weight", [3072], "f32"),
            ("blk.40.ffn_pre_exp_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight", [3072], "f32"),
            ("blk.40.ffn_gate_inp.weight", "mtp_layers.0.gate.weight", [3072, 512], "f32"),
            ("blk.40.exp_probs_b.bias", "mtp_layers.0.router_biases", [512], "raw_f32"),
            ("blk.40.ffn_latent_down.weight", "mtp_layers.0.routed_expert_down_proj.weight", [3072, 768], "matrix"),
            ("blk.40.ffn_latent_up.weight", "mtp_layers.0.routed_expert_up_proj.weight", [768, 3072], "matrix"),
            ("blk.40.ffn_routed_norm.weight", "mtp_layers.0.routed_expert_norm.weight", [768], "f32"),
            ("blk.40.ffn_up_shexp.weight", "mtp_layers.0.shared_experts.w1.weight", [3072, 4096], "matrix"),
            ("blk.40.ffn_down_shexp.weight", "mtp_layers.0.shared_experts.w2.weight", [4096, 3072], "matrix"),
        ]
        expected = {s[0] for s in specs} | {"token_embd.weight", "output.weight",
                                           "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight"}
        actual = set(self.mtp_src)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            detail = []
            if missing:
                detail.append("missing " + ", ".join(missing[:4]))
            if extra:
                detail.append("unexpected " + ", ".join(extra[:4]))
            raise ConvertError("MTP GGUF tensor set mismatch: " + "; ".join(detail))
        for src, dst, shape, kind in specs:
            t = self._mtp_t(src)
            if list(t.shape) != shape:
                raise ConvertError(f"MTP {src}: shape {list(t.shape)}, expected {shape}")
            if kind == "f32":
                if t.type_name != F32:
                    raise ConvertError(f"MTP {src}: type {t.type_name}, expected F32")
                self.mtp_consumed.add(src)
                self._add(dst, t, "f32_to_bf16", shape=shape, source_file="mtp")
            elif kind == "raw_f32":
                if t.type_name != F32:
                    raise ConvertError(f"MTP {src}: type {t.type_name}, expected F32")
                self.mtp_consumed.add(src)
                self._add(dst, t, "raw", shape=shape, source_file="mtp")
            elif kind == "matrix":
                if t.type_name not in matrix_types:
                    raise ConvertError(f"MTP {src}: type {t.type_name} is not a supported matrix type")
                if t.type_name in TRUNK_QUANT_TYPES:
                    geom = BLOCK_GEOMETRY[t.type_name]
                    if int(t.shape[0]) % geom[0]:
                        raise ConvertError(f"MTP {src}: row width {t.shape[0]} is not whole {t.type_name} blocks")
                    want = (int(t.shape[0]) // geom[0]) * geom[1] * int(t.shape[1])
                    if t.expected_bytes() != want:
                        raise ConvertError(f"MTP {src}: bytes {t.expected_bytes()} != {want}")
                self.mtp_consumed.add(src)
                self._add(dst, t, "raw", shape=shape, source_file="mtp")
            else:
                raise ConvertError(f"unknown MTP tensor kind {kind!r}")
        for src in ("token_embd.weight", "output.weight"):
            t = self._mtp_t(src)
            if list(t.shape) != [3072, 262144] or t.type_name != "Q8_0":
                raise ConvertError(f"MTP {src}: expected [3072, 262144] Q8_0")
            self.mtp_consumed.add(src)
        up = self._mtp_t("blk.40.ffn_up_exps.weight")
        dn = self._mtp_t("blk.40.ffn_down_exps.weight")
        for t, shape, per in ((up, [768, 4096, 512], MXFP4_UP_BYTES),
                              (dn, [4096, 768, 512], MXFP4_DOWN_BYTES)):
            if list(t.shape) != shape or t.type_name != "MXFP4":
                raise ConvertError(f"MTP {t.name}: expected {shape} MXFP4")
            if t.expected_bytes() != per * EXPECTED_N_EXPERT:
                raise ConvertError(f"MTP {t.name}: bytes do not match 512 MXFP4 experts")
            self.mtp_consumed.add(t.name)
        if len(self.mtp_consumed) != len(expected):
            raise ConvertError("MTP GGUF has unconsumed tensors")
        self.mtp_expert = MtpExpertLayer(MTP_ORDINAL, up.name, dn.name, MXFP4_UP_BYTES, MXFP4_DOWN_BYTES)

    def _check_absent(self, name: str) -> None:
        if name in self.src:
            raise ConvertError(f"{name}: unexpected tensor on a block without an FFN")

    def _finish(self) -> None:
        extra = sorted(set(self.src) - self.consumed)
        if extra:
            raise ConvertError("source has unconverted tensors: " + ", ".join(extra[:6]) +
                               (f" (+{len(extra) - 6})" if len(extra) > 6 else ""))
        at = 0
        fixed = []
        for e in self.experts:
            if e.up_bytes == 0 or e.down_bytes == 0:
                raise ConvertError(f"expert layer {e.ordinal} has an empty matrix")
            fixed.append(ExpertLayer(e.ordinal, e.block, e.pack_layer, e.up_name, e.down_name, e.up_type,
                                     e.up_type_id, e.up_bytes, e.down_type, e.down_type_id, e.down_bytes, at))
            at += e.blob_bytes * EXPECTED_N_EXPERT
        self.experts = fixed
        if self.mtp_expert is not None:
            m = self.mtp_expert
            if m.up_bytes != MXFP4_UP_BYTES or m.down_bytes != MXFP4_DOWN_BYTES:
                raise ConvertError("MTP expert geometry does not match the MXFP4 blob layout")
            self.mtp_expert = MtpExpertLayer(m.ordinal, m.up_name, m.down_name, m.up_bytes, m.down_bytes, at)
            at += m.blob_bytes * EXPECTED_N_EXPERT
        self.expert_total = at
        blobs = [e.blob_bytes for e in self.experts]
        if self.mtp_expert is not None:
            blobs.append(self.mtp_expert.blob_bytes)
        self.max_expert_bytes = max(blobs)
        for required in ("tok_embeddings.weight", "output.weight", "norm.weight",
                         "wide_residual_readout.read_logit", "layers.5.gate.weight",
                         "layers.0.attention.wq.weight"):
            if required not in self.by_name:
                raise ConvertError(f"mapping did not produce required tensor {required}")
        if self.mtp_expert is not None and "mtp_linear.weight" not in self.by_name:
            raise ConvertError("MTP conversion did not produce mtp_linear.weight")

    @property
    def uniform_mxfp4(self) -> bool:
        return bool(self.experts) and all(e.up_type == e.down_type == 'MXFP4' for e in self.experts)

    def tensor_chunks(self, spec: OutTensor):
        is_mtp = spec.source_file == "mtp"
        src_name = spec.source_names[0]
        if is_mtp:
            if self.mtp is None or self.mtp_path is None:
                raise ConvertError(f"{spec.name}: missing MTP source file")
            t = self.mtp_src[src_name]
            path, base, size = self.mtp_path, self.mtp.data_start + t.offset, t.expected_bytes()
        else:
            t = self.src[src_name]
            path, base, size = self.source.abs_range(src_name)
        if spec.op == "raw":
            yield from _file_chunks(path, base, size)
            return
        if spec.op.startswith("raw_rows_d"):
            if is_mtp:
                raise ConvertError(f"{spec.name}: row permutation is not defined for MTP tensors")
            group = int(spec.op[len("raw_rows_d"):])
            geom = BLOCK_GEOMETRY[t.type_name]
            n_in, rows = int(t.shape[0]), int(t.shape[1])
            if n_in % geom[0] or rows % group:
                raise ConvertError(f"{t.name}: cannot permute {t.type_name} rows of shape {t.shape}")
            row_bytes = n_in // geom[0] * geom[1]
            order = _head_house_block_order(rows // group)
            with open(path, "rb") as fh:
                for src_block in order:
                    off = base + src_block * group * row_bytes
                    yield from _file_chunks(path, off, group * row_bytes, fh=fh)
            return
        raw = _read_bytes(path, base, size)
        if spec.op == "f32_to_bf16":
            yield _bf16_bytes(np.frombuffer(raw, dtype="<f4"))
        elif spec.op == "hyper_read":
            if t.type_name == BF16:
                values = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                values = np.frombuffer(raw, dtype="<f4")
            yield _bf16_bytes(_hyper_read(values))
        elif spec.op == "hyper_write":
            yield _bf16_bytes(_hyper_write(np.frombuffer(raw, dtype="<f4")))
        elif spec.op == "hyper_retention":
            vals = np.frombuffer(raw, dtype="<f2" if t.type_name == "F16" else "<f4").reshape(3, 3)
            yield _bf16_bytes(_hyper_retention(np.diag(vals)))
        elif spec.op == "ssm_a_to_log":
            yield _bf16_bytes(_ssm_a_to_log(np.frombuffer(raw, dtype="<f4")))
        elif spec.op in ("conv_q", "conv_k_perm", "conv_v_perm"):
            yield _conv_bf16(np.frombuffer(raw, dtype="<f4"), spec.op)
        else:
            raise ConvertError(f"unknown conversion op {spec.op!r}")

    def experts_chunks(self):
        uniform = self.uniform_mxfp4
        for layer in self.experts:
            up_path, up_off, _ = self.source.abs_range(layer.up_name)
            dn_path, dn_off, _ = self.source.abs_range(layer.down_name)
            if uniform:
                yield from _mxfp4_layer_chunks((up_path, up_off), (dn_path, dn_off))
                continue
            with open(up_path, "rb") as up_fh, open(dn_path, "rb") as dn_fh:
                for e in range(EXPECTED_N_EXPERT):
                    yield from _file_chunks(up_path, up_off + e * layer.up_bytes, layer.up_bytes, fh=up_fh)
                    yield from _file_chunks(dn_path, dn_off + e * layer.down_bytes, layer.down_bytes, fh=dn_fh)
        mtp = getattr(self, "mtp_expert", None)
        if mtp is None:
            return
        if getattr(self, "mtp", None) is None or getattr(self, "mtp_path", None) is None:
            raise ConvertError("MTP expert bytes require the MTP GGUF")
        up_off, dn_off = (self.mtp.data_start + self.mtp_src[name].offset for name in (mtp.up_name, mtp.down_name))
        yield from _mxfp4_layer_chunks((self.mtp_path, up_off), (self.mtp_path, dn_off))


def _expert_format(plan: Plan) -> str:
    if plan.uniform_mxfp4:
        return MXFP4_FORMAT
    return "mixed_native_iq_mxfp4" if getattr(plan, "mtp_expert", None) is not None else "native_gguf_iq"


def _tensor_records(plan: Plan, offsets: list[int]) -> dict:
    out = {}
    for spec, off in zip(plan.tensors, offsets):
        record = {
            "type": spec.type_name, "type_id": spec.type_id, "shape": spec.shape,
            "bytes": spec.nbytes, "offset": off, "source": spec.source_names[0],
            "op": spec.op,
        }
        if spec.source_file != "main":
            record["source_file"] = spec.source_file
        out[spec.name] = record
    return out


def _experts_layout(plan: Plan) -> bytes:
    mtp = getattr(plan, "mtp_expert", None)
    uniform = plan.uniform_mxfp4
    layers = [
        {
            "ordinal": e.ordinal, "kind": "target", "format": MXFP4_FORMAT if uniform else "native_gguf_iq",
            "source_block": e.block, "pack_layer": e.pack_layer,
            "w1": {"tensor": e.up_name, "type": e.up_type, "type_id": e.up_type_id, "bytes": e.up_bytes},
            "w2": {"tensor": e.down_name, "type": e.down_type, "type_id": e.down_type_id,
                   "bytes": e.down_bytes},
            **({"byte_order": MXFP4_BYTE_ORDER} if uniform else {}),
            "blob_bytes": e.blob_bytes, "offset": e.offset,
            "expert_offset_stride": e.blob_bytes,
        }
        for e in plan.experts
    ]
    if mtp is not None:
        layers.append({
            "ordinal": mtp.ordinal, "kind": "mtp", "layer": 0, "format": MXFP4_FORMAT,
            "source_block": MTP_LAYER,
            "w1": {"tensor": mtp.up_name, "type": "MXFP4", "type_id": 39, "bytes": mtp.up_bytes},
            "w2": {"tensor": mtp.down_name, "type": "MXFP4", "type_id": 39, "bytes": mtp.down_bytes},
            "byte_order": MXFP4_BYTE_ORDER,
            "blob_bytes": mtp.blob_bytes, "offset": mtp.offset,
            "expert_offset_stride": mtp.blob_bytes,
        })
    layout = {
        "version": 2,
        "format": _expert_format(plan),
        "n_layers": len(plan.experts) + (1 if mtp is not None else 0),
        "n_expert": EXPECTED_N_EXPERT,
        "total_bytes": plan.expert_total,
        "max_blob_bytes": plan.max_expert_bytes,
        "target_layers": [e.pack_layer for e in plan.experts],
        "mtp_layers": [0] if mtp is not None else [],
        "blob_order": ["w1", "w2"],
        "layers": layers,
    }
    return (json.dumps(layout, indent=1) + "\n").encode("utf-8")


def _new_meta(plan: Plan, gguf_offsets: list[int], gguf_bytes: int, name: str,
              tok_sections: dict[str, bytes], token_info: dict, chat_template: str | None) -> dict:
    md = plan.meta
    kv = build_gguf_kv(md, plan.blocks, plan.pattern, token_info, chat_template)
    kv["general.name"] = name
    mtp = getattr(plan, "mtp_expert", None)
    kv["mistral5.moe.expert_format"] = _expert_format(plan)
    if plan.uniform_mxfp4:
        kv["mistral5.moe.expert_blob_bytes"] = MXFP4_BLOB_BYTES
    if mtp is not None:
        kv["mistral5.moe.expert_layer_count"] = len(plan.experts) + 1
        kv["mistral5.mtp.n_layers"] = 1
        kv["mistral5.mtp.is_moe"] = True
        kv["mistral5.mtp.shortcut_moe"] = True
        kv["mistral5.mtp.layer_prefix"] = "mtp_layers.0"
        kv["mistral5.mtp.linear_tensor"] = "mtp_linear.weight"
        kv["mistral5.mtp.experts_prefix"] = "mtp_layers.0.experts"
        kv["mistral5.mtp.experts_ordinal"] = MTP_ORDINAL
    vision = getattr(plan, "vision", None)
    if vision is not None:
        kv["mistral5.vision.present"] = True
        kv["mistral5.vision.packed"] = True
    tok_meta = {}
    for sec, data in tok_sections.items():
        tok_meta[sec] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    lic = md.get("general.license", "other")
    lic_name = md.get("general.license.name", lic)
    sources = [{"path": p.name, "size": p.stat().st_size,
                "fingerprint_sha256_first_last_64mib_and_size": _fingerprint(p)} for p in plan.source.paths]
    if mtp is not None and getattr(plan, "mtp_path", None) is not None:
        sources.append({"path": plan.mtp_path.name, "role": "mtp",
                        "size": plan.mtp_path.stat().st_size,
                        "fingerprint_sha256_first_last_64mib_and_size": _fingerprint(plan.mtp_path)})
    if vision is not None:
        sources.append({"path": plan.mmproj_path.name, "role": "mmproj",
                        "size": plan.mmproj_path.stat().st_size,
                        "fingerprint_sha256_first_last_64mib_and_size": _fingerprint(plan.mmproj_path)})
    layer_blob_bytes = [e.blob_bytes for e in plan.experts]
    if mtp is not None:
        layer_blob_bytes.append(mtp.blob_bytes)
    meta = {
        "format": "halo", "version": 2, "name": name, "arch": "mistral5",
        "converter": {"tool": "tools/convert/mistral5_gguf.py", "source_architecture": "nemochonk",
                      "layout_version": 2},
        "sources": sources,
        "license": {"name": lic_name, "spdx": lic, "license_name": lic_name, "source": "GGUF metadata"},
        "experts_layout_version": 2,
        "experts": {
            "section": "experts", "layout_section": "experts.layout", "layout_version": 2,
            "format": _expert_format(plan),
            "n_layers": len(plan.experts) + (1 if mtp is not None else 0),
            "target_layers": [e.pack_layer for e in plan.experts],
            "mtp_layers": [0] if mtp is not None else [],
            "n_expert": EXPECTED_N_EXPERT, "bytes": plan.expert_total,
            "max_blob_bytes": plan.max_expert_bytes,
            "layer_blob_bytes": layer_blob_bytes,
        },
        "gguf": {
            "section": "gguf", "tensor_count": len(plan.tensors), "bytes": gguf_bytes,
            "shape_order": "GGUF order: dimension 0 varies fastest (reversed from safetensors shape)",
            "bytes_as_stored": False,
            "metadata": "meta.gguf_kv",
        },
        "gguf_kv": kv,
        "tensors": _tensor_records(plan, gguf_offsets),
        "trunk": {"format": "native_gguf_iq", "note": "quantized matrices stay in their GGUF bytes"},
        "layers": _weight_layer_map(plan.pattern),
        "vision": {"present": False, "packed": False} if vision is None else {
            "present": True, "packed": True, "section": "vision/mmproj",
            "format": "gguf_v3_clip_bf16", "architecture": "clip", "projector": M5.VISION_PROJECTOR,
            "bytes": vision.bytes, "tensor_count": len(vision.tensors),
            "data_offset": vision.data_offset, "hparams": vision.hparams,
            "metadata": vision.metadata,
            "tensors": {e["name"]: {k: v for k, v in e.items() if k not in ("name", "offset")}
                        for e in vision.tensors},
        },
        "tokenizer": {
            "mode": "tekken", "version": token_info["version"], "vocab_size": token_info["total"],
            "n_special_tokens": token_info["n_special"], "sections": tok_meta,
            "chat_template_source": "GGUF tokenizer.chat_template" if chat_template is not None else None,
            "note": "tokenizer/tekken.json is reconstructed from the source GGUF BPE metadata; vocab.json and "
                    "token_type.json are derived byte-level compatibility files.",
        },
        "native_experts": [
            {
                "ordinal": e.ordinal, "pack_layer": e.pack_layer, "format": "native_gguf_iq",
                "w1_type": e.up_type, "w1_type_id": e.up_type_id, "w1_bytes": e.up_bytes,
                "w2_type": e.down_type, "w2_type_id": e.down_type_id, "w2_bytes": e.down_bytes,
            }
            for e in plan.experts
        ] + ([{"ordinal": mtp.ordinal, "format": MXFP4_FORMAT,
               "blob_bytes": mtp.blob_bytes}] if mtp is not None else []),
    }
    if plan.uniform_mxfp4:
        # The uniform path stores separate code and scale planes for every layer, including MTP.
        del meta["native_experts"]
        meta["experts"]["blob_bytes"] = MXFP4_BLOB_BYTES
        if not any(t.type_name in TRUNK_QUANT_TYPES for t in plan.tensors if t.source_file == "main"):
            meta["trunk"] = {"format": "bf16"}
    if mtp is not None:
        meta["mtp"] = {
            "n_layers": 1, "is_moe": True, "shortcut_moe": True,
            "layer_prefix": "mtp_layers.0", "linear_tensor": "mtp_linear.weight",
            "experts_prefix": "mtp_layers.0.experts", "experts_layout_ordinal": MTP_ORDINAL,
            "source_architecture": "nemochonk",
        }
    return meta


def convert(gguf: Path, out: Path, name: str | None = None, force: bool = False,
            dry_run: bool = False, verify: bool = False, mtp_source: Path | None = None,
            mmproj_source: Path | None = None) -> Plan:
    gguf = Path(gguf)
    out = Path(out)
    plan = Plan(gguf, mtp_source, mmproj_source)
    vision = getattr(plan, "vision", None)
    name = name or f"{plan.meta.get('general.name', 'NemoChonk')} (GGUF native)"
    if out.exists() and not force and not dry_run:
        raise ConvertError(f"{out} exists (use --force to overwrite)")
    chat_template = plan.meta.get("tokenizer.chat_template")
    if chat_template is not None and not isinstance(chat_template, str):
        chat_template = str(chat_template)
    tok_sections = tokenizer_sections(plan.token_info, chat_template)
    gguf_len = sum(((-spec.nbytes) % TENSOR_ALIGN) + spec.nbytes for spec in plan.tensors)
    paths = plan.source.paths
    print(f"source: {gguf} ({sum(p.stat().st_size for p in paths):,} bytes, {len(plan.src)} tensors"
          + (f", {len(paths)} shards)" if len(paths) > 1 else ")"))
    if plan.mtp_path is not None:
        print(f"source MTP: {plan.mtp_path} ({plan.mtp_path.stat().st_size:,} bytes, {len(plan.mtp_src)} tensors)")
    if vision is not None:
        print(f"source mmproj: {vision.path} ({vision.path.stat().st_size:,} bytes, "
              f"{len(vision.gg.tensors)} tensors -> {len(vision.tensors)} packed)")
    n_expert_layers = len(plan.experts) + (1 if plan.mtp_expert is not None else 0)
    print(f"plan: {len(plan.tensors)} gguf tensors, {n_expert_layers} expert layers "
          f"({plan.expert_total:,} bytes), max expert blob {plan.max_expert_bytes:,}")
    if dry_run:
        if vision is None:
            print(f"dry run: gguf section {gguf_len:,} bytes, experts {plan.expert_total:,} bytes, "
                  f"estimated pack {gguf_len + plan.expert_total:,} bytes")
        else:
            print(f"dry run: gguf section {gguf_len:,} bytes, experts {plan.expert_total:,} bytes, "
                  f"vision section {vision.bytes:,} bytes, "
                  f"estimated pack {gguf_len + plan.expert_total + vision.bytes:,} bytes")
        return plan
    if out.parent and not out.parent.exists():
        raise ConvertError(f"output directory does not exist: {out.parent}")
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        partial = Path(tmp) / out.name
        writer = ModelWriter(str(partial))
        try:
            for sec_name in sorted(tok_sections):
                writer.add_bytes(sec_name, tok_sections[sec_name])
            parts = [Stream(spec.nbytes, plan.tensor_chunks(spec)) for spec in plan.tensors]
            offsets = writer.add_parts("gguf", parts, TENSOR_ALIGN)
            gguf_bytes = writer.entries[-1][2]
            print(f"  gguf section      {gguf_bytes:>14,} bytes  {gguf_bytes / (1 << 30):6.2f} GiB")
            print(f"  experts section   {plan.expert_total:>14,} bytes  "
                  f"{plan.expert_total / (1 << 30):6.2f} GiB", flush=True)
            writer.add_chunks("experts", plan.experts_chunks())
            writer.add_bytes("experts.layout", _experts_layout(plan))
            if vision is not None:
                print(f"  vision section    {vision.bytes:>14,} bytes  "
                      f"{vision.bytes / (1 << 30):6.2f} GiB", flush=True)
                if writer.add_chunks("vision/mmproj", vision.chunks()) != vision.bytes:
                    raise ConvertError("vision/mmproj section size differs from the plan")
            meta = _new_meta(plan, offsets, gguf_bytes, name, tok_sections, plan.token_info, chat_template)
            writer.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        finally:
            writer.close()
        if verify and check_pack(str(partial)) != 0:
            raise ConvertError(f"pack verification failed: {out}")
        if force:
            os.replace(partial, out)
        else:
            try:
                os.link(partial, out)
            except FileExistsError as e:
                raise ConvertError(f"{out} exists (use --force to overwrite)") from e
    print(f"wrote {out} ({out.stat().st_size:,} bytes, {out.stat().st_size / (1 << 30):.2f} GiB) "
          f"in {time.time() - t0:.1f} s")
    return plan


def build(a, Job, fingerprint, die, export_tokenizer) -> None:
    """Entry point for `tools/convert/convert.py --gguf MODEL.gguf`."""
    del Job, fingerprint, export_tokenizer
    if len(a.gguf) != 1:
        die("give shard 1 of a split nemochonk GGUF as one --gguf; the other shards are found beside it")
    mtp = getattr(a, "mtp_source", None)
    if mtp and not Path(mtp).is_file():
        die(f"missing MTP GGUF: {mtp}")
    mmproj = getattr(a, "mmproj", None)
    if mmproj and not Path(mmproj).is_file():
        die(f"missing mmproj GGUF: {mmproj}")
    try:
        convert(Path(a.gguf[0]), Path(a.out), name=a.name, force=a.force,
                dry_run=getattr(a, "dry_run", False), mtp_source=Path(mtp) if mtp else None,
                mmproj_source=Path(mmproj) if mmproj else None)
    except ConvertError as e:
        die(str(e))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="NemoChonk GGUF file, or shard 1 of a split one")
    ap.add_argument("--mtp-source", help="companion NemoChonk MTP GGUF file")
    ap.add_argument("--mmproj", help="NemoChonk Pixtral BF16 mmproj GGUF file")
    ap.add_argument("--out", help="output .halo pack")
    ap.add_argument("--name", help="model name recorded in the pack")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    ap.add_argument("--dry-run", action="store_true", help="validate the mapping and print sizes without writing")
    ap.add_argument("--verify", action="store_true", help="hash every written section after writing")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.out:
        ap.error("--out is required unless --dry-run is given")
    if not Path(a.gguf).is_file():
        ap.error(f"missing input: {a.gguf}")
    if a.mtp_source and not Path(a.mtp_source).is_file():
        ap.error(f"missing MTP input: {a.mtp_source}")
    if a.mmproj and not Path(a.mmproj).is_file():
        ap.error(f"missing mmproj input: {a.mmproj}")
    try:
        convert(Path(a.gguf), Path(a.out) if a.out else Path("-"), a.name, a.force, a.dry_run, a.verify,
                mtp_source=Path(a.mtp_source) if a.mtp_source else None,
                mmproj_source=Path(a.mmproj) if a.mmproj else None)
    except ConvertError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
