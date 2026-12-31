"""Convert a Mistral 5 Nano checkpoint (4 consolidated safetensors shards) to a text-only .halo pack.

    python3 tools/convert/mistral5.py --checkpoint DIR --out PACK.halo [--name NAME] [--chat-template FILE]
                                      [--vision] [--trunk bf16|mxfp8] [--force] [--verify]
    python3 tools/convert/mistral5.py --checkpoint DIR --verify PACK.halo [--chat-template FILE]

Only the Python standard library is used, so the converter runs on a machine without numpy (aphotic).

Sections written
  meta            JSON: format/version, name, arch "mistral5", sources (shard paths, sizes, SHA-256; small files),
                  params (copy of params.json), license (name, SPDX id, text), mtp (n_layers 1, depth 3, prefixes),
                  experts_layout_version (1), experts (counts, bytes, source manifest digest), gguf_kv, tensors
                  (type/type_id/shape/bytes/offset plus source shard, source offset and source_sha256 per tensor),
                  gguf (section facts), tokenizer (mode, version, file hashes), layers (actual weight-layer map),
                  vision (packed false; skipped count and bytes)
  tokenizer/tekken.json   the checkpoint's raw tekken.json, byte for byte (authoritative tokenizer)
  tokenizer/vocab.json    derived from token_bytes: GPT-2 byte-level keys for regular tokens (id 1000 + rank) and
                          literal token_str keys for the special tokens (ids 0..999); collisions are refused
  tokenizer/token_type.json   list of 262144 ints: 1 normal, 3 control (is_control true), 4 user-defined
                          (special with is_control false, e.g. [THINK] id 34 and [/THINK] id 35)
  tokenizer/tokenizer.json    mode metadata: model/pre "tekken", version "v15", pre_pattern from tekken.json config,
                          special ids, image/model-settings blocks, note that no merges.txt exists (Tekken ranks are
                          in tekken.json; no merges were invented)
  tokenizer/chat_template.jinja   only when --chat-template FILE is given or mistral_common can generate the v15
                          template from the checkpoint's tekken.json (optional)
  gguf            every non-expert, non-vision tensor in the safetensors names and shape (GGUF order: dimension 0
                  varies fastest, i.e. reversed safetensors shape), raw BF16/F32/F16 bytes as stored, each at a
                  4096-byte boundary; meta.gguf_kv + meta.tensors are the virtual GGUF view the engine opens
  experts         routed-expert blobs for the 28 MoE target layers in pattern order, then the MTP layer 0:
                  layer ordinal 0..28, expert 0..511, each blob 3,342,336 bytes
  experts.layout  JSON (version 1): per-layer offsets, source names, and the exact blob byte order

Expert blob layout (experts.layout, version 1)
  blob_bytes = 3,342,336.  Within a layer, expert e starts at layer_offset + e * blob_bytes.
  Byte order of each blob, copied verbatim from the source safetensors tensors:
    offset        0  w1.weight        1,572,864  U8 [4096, 384]   w1 E2M1 codes, 4096 rows x 768 inputs, 2 values per
                                                   byte (low nibble even input value, high nibble odd)
    offset  1572864  w1.weight_scale     98,304  U8 [4096, 24]    w1 UE8M0 scales, one byte per 32 inputs
    offset  1671168  w2.weight        1,572,864  U8 [768, 2048]   w2 E2M1 codes, 768 rows x 4096 inputs, 2 per byte
    offset  3244032  w2.weight_scale     98,304  U8 [768, 128]    w2 UE8M0 scales, one byte per 32 inputs
  Source names: layers.<weight_layer>.experts.<e>.{w1.weight,w1.weight_scale,w2.weight,w2.weight_scale} for the
  28 target MoE layers, and mtp_layers.0.experts.<e>.{...} for the MTP layer (ordinal 28).  Each blob is the
  concatenation of the four source tensors' row-major bytes in that order; source tensors are contiguous in the
  checkpoint per expert (the converter also handles non-contiguous layouts by reading the four ranges).
  Weight layer numbers of target MoE layers are 5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,
  54,57,59,61,64,66 (the MoE FFN of sublayer q lives in layers.q-1, the same layer as the preceding attention
  sublayer; see the factual note in branches/halo-mistral/PLAN.md).  The MTP layer uses mtp_layers.0.*.
  experts.layout JSON records version, section, format, n_layers 29, n_expert 512, blob_bytes, total_bytes,
  expert_order, field_order, source_name_template, target_layers, mtp_layers, byte_order (four entries with
  offsets, bytes, dtype U8, shapes, meanings), manifest_algorithm and layers (one entry per layer with ordinal,
  kind target|mtp, layer, sublayer, experts_prefix, experts_count, offset, bytes, expert_offset_stride,
  source_manifest_sha256).  source_manifest_sha256 is SHA-256 of "<source_name> <tensor_sha256>\\n" lines in
  expert order 0..511 then field order w1.weight, w1.weight_scale, w2.weight, w2.weight_scale.

GGUF metadata keys (meta.gguf_kv; all values are JSON scalars/arrays, arrays at most 64 items)
  general.architecture "mistral5"
  general.type "model"
  general.name "Mistral-5-Nano-95B-A7B-Preview" (or --name)
  general.license "other" (from README.md front matter when present)
  general.license.name "mistral-5-ecosystem-open-weight-license"
  general.license.link "LICENSE.md"
  general.sampling.temp 1.0, general.sampling.top_p 1.0, general.sampling.min_p 0.005 (model card defaults)
  mistral5.params_json          exact text of params.json
  mistral5.block_count          len(hybrid_layer_pattern), 72 sublayers (not 72 transformer blocks)
  mistral5.embedding_length     params.dim, 3072
  mistral5.feed_forward_length  params.hidden_dim, 12288 (dense FFN)
  mistral5.context_length       params.max_position_embeddings, 1048576
  mistral5.vocab_size           params.vocab_size, 262144
  mistral5.norm_epsilon         params.norm_eps, 1e-5
  mistral5.hybrid_layer_pattern params.hybrid_layer_pattern (M GDP, * sparse MQA, E MoE, - dense FFN)
  mistral5.position_encoding    "none" (no RoPE in GDP, sparse MQA or MTP)
  mistral5.activation           "clamped_relu2"
  mistral5.activation_tanh_clamp params.squared_relu_tanh_clamp_scale, 16.0
  mistral5.unemb_logits_in_fp32 params.unemb_logits_in_fp32, true
  mistral5.gdp_layer_indices        sublayer indices of M (32)
  mistral5.sparse_mqa_layer_indices sublayer indices of * (8)
  mistral5.moe_layer_indices        sublayer indices of E (28)
  mistral5.moe_weight_layer_indices weight layer numbers of MoE FFN/experts, q-1 for E at q (28)
  mistral5.dense_ffn_layer_indices  sublayer/weight layer indices of - (4)
  mistral5.qscale.tensor_suffix ".qscale_weight"
  mistral5.qscale.dtype "F32" (the 112 qscale_weight tensors are F32 [out, in/32] in the gguf section)
  mistral5.quantization.weight_format/act_format "fp8_e4m3", weight_scheme/act_scheme "block",
                            block_size_in 32, block_size_out 1, dynamic_act true, ue8m0_qscales true (from
                            params.quantization; each key present only when params has it)
  mistral5.gdp.qk_head_count, v_head_count, qk_head_dim, v_head_dim, conv_kernel_size, num_householder,
                            decay_activation, decay_lower_bound ("none" when null), output_gate (params.gdp)
  mistral5.attention.head_count params.n_heads (16), head_count_kv params.n_kv_heads (1), head_dim params.head_dim
                            (256, sparse MQA)
  mistral5.dsa.top_k params.dsa.topk (2048), n_heads (4), head_dim (128), rope_head_dim (0), norm_epsilon (1e-6),
                            fp8_indexer true, fp8_kv_cache true (params.dsa)
  mistral5.moe.expert_count params.moe.num_experts (512)
  mistral5.moe.expert_used_count params.moe.num_experts_per_tok (10)
  mistral5.moe.shared_expert_count params.moe.num_shared_experts (1)
  mistral5.moe.expert_feed_forward_length params.moe.expert_hidden_dim (4096)
  mistral5.moe.expert_latent_dim params.moe.expert_latent_dim (768)
  mistral5.moe.routed_scale params.moe.routed_scale (3.16)
  mistral5.moe.router_score "sigmoid"
  mistral5.moe.router_renorm params.moe.renorm_strategy lowercased ("normalized_sigmoid")
  mistral5.moe.router_bias_space params.moe.router_bias_space ("score")
  mistral5.moe.shortcut_pos1 params.moe.shortcut_moe_pos1 (true)
  mistral5.moe.latent_rms_norm params.moe.expert_latent_rms_norm (true)
  mistral5.moe.expert_format "mxfp4_e2m1_ue8m0"
  mistral5.moe.expert_blob_bytes 3342336
  mistral5.moe.expert_layer_count 29
  mistral5.moe.expert_layers_section "experts.layout"
  mistral5.moe.experts_layout_version 1
  mistral5.mtp.n_layers params.mtp.n_layers (1), mistral5.mtp.depth params.mtp.depth (3)
  mistral5.mtp.is_moe, shortcut_moe, norm_strategy, target_activation_layers (params.mtp)
  mistral5.mtp.layer_prefix "mtp_layers.0", mistral5.mtp.linear_tensor "mtp_linear.weight"
  mistral5.mtp.experts_prefix "mtp_layers.0.experts", mistral5.mtp.experts_ordinal 28
  mistral5.mtp.dsa.* same keys as mistral5.dsa.* from params.mtp.dsa when present
  mistral5.wide_residual.num_streams (3), wide_embedding (false), write_init_scale (0.01),
                            retention_init (0.999), max_forget (0.1) (params.residual.wide_residual)
  mistral5.vision.present true, mistral5.vision.packed false when params has vision_encoder
  tokenizer.ggml.model "tekken", tokenizer.ggml.version "v15", tokenizer.ggml.vocab_size 262144,
                            tokenizer.ggml.pretokenizer "tekken", tokenizer.ggml.n_special_tokens 1000,
                            tokenizer.ggml.{unk,bos,eos,padding,image,image_break,image_end}_token_id when the
                            named special token exists, tokenizer.chat_template when a template was written
  Vision tensors (prefixes vision_encoder., patch_merger., pre_mm_projector_norm., vision_language_adapter.) are
  skipped unless --vision is given; then they are packed as the vision/mmproj section, a GGUF v3 "clip" projector
  (projector type "pixtral") with BF16 tensors, the Pixtral hyper-parameters and CLIP image mean/std.
  --trunk mxfp8 quantizes (a) the 112 qscale_weight pairs (BF16 weight + F32 power-of-two scales) to the reference MXFP8
  block-32 form: E4M3 codes as GGUF type 44 and UE8M0 exponent bytes as GGUF type 24 (I8), and (b) the 32 GDP layers'
  attention projections (layers.<i>.attention.{wq,wk,wv,wo_gate,wo}.weight for each M sublayer) plus the untied
  output.weight head (262,144 x 3,072) with derived UE8M0 scales: per 32 contiguous input values, the smallest
  power-of-two scale 2^(e-127) that keeps max <= 448 (E8M0 ceiling exponent of amax/448, clamped 1..254; a zero block
  uses scale 1.0), then one E4M3 round-to-nearest-even from the BF16 weight divided by that exact power of two (single
  rounding; no BF16 intermediate). The derived shapes come from params.json (dim, vocab_size, gdp); a present target
  whose shape differs from the config shape or whose input row length is not a multiple of 32 fails loudly. Each
  derived matrix writes <name>.weight type 44 and <name>.qscale_weight type 24 exactly like a source pair, so the
  engine's MXFP8 reader loads it unchanged; meta.trunk records source_pairs, derived_matrices, derived_gdp_projections,
  derived_head, source bytes and packed bytes. The default --trunk bf16 keeps every tensor as stored.

Shape convention: meta.tensors[name].shape is GGUF order (dimension 0 fastest, reversed from safetensors).
Tensor names are exactly the safetensors names.  tensor[source_sha256] is the SHA-256 of the source tensor bytes.

Verification: --verify PACK re-reads the checkpoint and pack and checks every tensor's bytes against its
safetensors source, every expert blob against its four source tensors, the experts.layout JSON and manifests,
tokenizer files, meta fields and source SHA-256 values.  Run `python3 tools/model_file.py verify PACK` for the
section table hashes.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, ModelWriter, Stream, TENSOR_ALIGN  # noqa: E402

ARCH = "mistral5"
DEFAULT_NAME = "Mistral-5-Nano-95B-A7B-Preview"
LAYOUT_VERSION = 1
EXPERT_FIELDS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
VISION_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
EXPERT_NAME_RE = re.compile(r"^(.+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
COPY_CHUNK = 8 << 20
SAFETENSORS_ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "U8": 1, "I8": 1, "I16": 2, "I32": 4, "I64": 8}
GGUF_TRUNK_TYPES = {"BF16": ("BF16", 30), "F32": ("F32", 0), "F16": ("F16", 1)}
DEFAULT_LICENSE_NAME = "Mistral 5 Ecosystem Open-Weight License"
DEFAULT_LICENSE_KEY = "mistral-5-ecosystem-open-weight-license"


class ConvertError(Exception):
    """An input that cannot be converted; the message says why."""


def die(msg: str):
    raise SystemExit(f"mistral5: {msg}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = COPY_CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class FilePool:
    """Open file descriptors kept for pread; closes them all on exit."""

    def __init__(self):
        self.fds: dict[str, int] = {}

    def fd(self, path: str) -> int:
        fd = self.fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self.fds[path] = fd
        return fd

    def read(self, path: str, off: int, size: int) -> bytes:
        fd = self.fd(str(path))
        parts, left, pos = [], size, off
        while left > 0:
            b = os.pread(fd, min(COPY_CHUNK, left), pos)
            if not b:
                raise ConvertError(f"{path}: short read at {pos} ({left} bytes left)")
            parts.append(b)
            pos += len(b)
            left -= len(b)
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def chunks(self, path: str, off: int, size: int):
        fd = self.fd(str(path))
        left, pos = size, off
        while left > 0:
            b = os.pread(fd, min(COPY_CHUNK, left), pos)
            if not b:
                raise ConvertError(f"{path}: short read at {pos} ({left} bytes left)")
            yield b
            pos += len(b)
            left -= len(b)

    def close(self) -> None:
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()


def read_safetensors_header(path: Path):
    """(header dict, data start offset) with dtype/shape/offset/size checks."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ConvertError(f"{path.name}: too short for a safetensors header")
        (n,) = struct.unpack("<Q", raw)
        if 8 + n > size:
            raise ConvertError(f"{path.name}: truncated, the header alone is {n} bytes")
        try:
            head = json.loads(f.read(n))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ConvertError(f"{path.name}: bad safetensors header: {e}") from None
    if not isinstance(head, dict):
        raise ConvertError(f"{path.name}: safetensors header is not an object")
    base, end = 8 + n, 0
    for k, v in head.items():
        if k == "__metadata__":
            continue
        if not isinstance(v, dict) or "dtype" not in v or "shape" not in v or "data_offsets" not in v:
            raise ConvertError(f"{path.name}: malformed header entry {k}")
        dtype, shape, offs = v["dtype"], list(v["shape"]), v["data_offsets"]
        if dtype not in SAFETENSORS_ITEMSIZE:
            raise ConvertError(f"{path.name}: {k} has unsupported dtype {dtype!r}")
        if len(offs) != 2 or not (0 <= offs[0] <= offs[1]) or any(not isinstance(d, int) or d < 0 for d in shape):
            raise ConvertError(f"{path.name}: {k} has bad offsets/shape")
        count = 1
        for d in shape:
            count *= d
        if offs[1] - offs[0] != count * SAFETENSORS_ITEMSIZE[dtype]:
            raise ConvertError(f"{path.name}: {k} is {offs[1] - offs[0]} bytes, expected "
                               f"{count * SAFETENSORS_ITEMSIZE[dtype]} for {dtype} {shape}")
        end = max(end, offs[1])
    if base + end != size:
        raise ConvertError(f"{path.name}: {size} bytes, the safetensors header covers {base + end} (truncated or "
                           "not a complete file)")
    return head, base


class Tensor:
    __slots__ = ("name", "shard", "shard_idx", "path", "offset", "size", "dtype", "shape")

    def __init__(self, name, shard, shard_idx, path, offset, size, dtype, shape):
        self.name, self.shard, self.shard_idx, self.path = name, shard, shard_idx, path
        self.offset, self.size, self.dtype, self.shape = offset, size, dtype, list(shape)

    def shape_gguf(self):
        return list(reversed(self.shape))


class Checkpoint:
    """A Mistral 5 consolidated safetensors checkpoint directory: all 4 shards, index, params, tekken, license."""

    def __init__(self, directory):
        self.dir = Path(directory)
        if not self.dir.is_dir():
            raise ConvertError(f"{self.dir} is not a directory")
        index_path = self.dir / "consolidated.safetensors.index.json"
        if not index_path.is_file():
            raise ConvertError(f"{index_path} not found")
        self.index = json.loads(index_path.read_text(encoding="utf-8"))
        wm = self.index.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ConvertError(f"{index_path}: no weight_map")
        self.shard_names = sorted(set(wm.values()))
        self.shard_idx = {s: i for i, s in enumerate(self.shard_names)}
        self.shards: dict[str, dict] = {}
        self.tensors: dict[str, Tensor] = {}
        for sh in self.shard_names:
            p = self.dir / sh
            if not p.is_file():
                raise ConvertError(f"missing safetensors shard: {p}")
            head, base = read_safetensors_header(p)
            names = [k for k in head if k != "__metadata__"]
            indexed = {k for k, v in wm.items() if v == sh}
            if set(names) != indexed:
                missing = sorted(indexed - set(names))
                extra = sorted(set(names) - indexed)
                raise ConvertError(f"{sh}: header and index disagree ({len(missing)} indexed but absent, "
                                   f"{len(extra)} present but not indexed)"
                                   + (f": {missing[:3]}" if missing else "") + (f": {extra[:3]}" if extra else ""))
            size = p.stat().st_size
            self.shards[sh] = {"path": p, "size": size, "data_start": base,
                               "tensor_count": len(names)}
            for k in sorted(names, key=lambda n: head[n]["data_offsets"][0]):
                v = head[k]
                a, b = v["data_offsets"]
                if k in self.tensors:
                    raise ConvertError(f"duplicate tensor {k} in {sh} and {self.tensors[k].shard}")
                self.tensors[k] = Tensor(k, sh, self.shard_idx[sh], p, base + a, b - a, v["dtype"], v["shape"])
        if set(wm) != set(self.tensors):
            missing = sorted(set(wm) - set(self.tensors))
            raise ConvertError(f"index lists {len(missing)} tensors missing from the shards: {missing[:3]}")
        total = sum(t.size for t in self.tensors.values())
        declared = (self.index.get("metadata") or {}).get("total_size")
        if declared is not None and int(declared) != total:
            raise ConvertError(f"index metadata.total_size is {declared}, the shard headers hold {total} bytes "
                               "(download incomplete or index mismatch)")
        self.total_bytes = total
        params_path = self.dir / "params.json"
        if not params_path.is_file():
            raise ConvertError(f"{params_path} not found")
        self.params_text = params_path.read_text(encoding="utf-8")
        self.params = json.loads(self.params_text)
        self.tekken_path = self.dir / "tekken.json"
        if not self.tekken_path.is_file():
            raise ConvertError(f"{self.tekken_path} not found")
        self.license_path = self.dir / "LICENSE.md"
        self.readme_path = self.dir / "README.md"
        self.license_name = DEFAULT_LICENSE_NAME
        self.license_key = DEFAULT_LICENSE_KEY
        self.license_spdx = "other"
        if self.license_path.is_file():
            text = self.license_path.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                if line.startswith("# "):
                    self.license_name = line[2:].strip()
                    break
        if self.readme_path.is_file():
            card = front_matter(self.readme_path)
            self.license_spdx = str(card.get("license") or self.license_spdx)
            self.license_key = str(card.get("license_name") or self.license_key)

    def aux_files(self) -> list[tuple[str, Path]]:
        out = [("params", self.dir / "params.json"), ("tekken", self.tekken_path),
               ("index", self.dir / "consolidated.safetensors.index.json")]
        if self.license_path.is_file():
            out.append(("license", self.license_path))
        if self.readme_path.is_file():
            out.append(("readme", self.readme_path))
        return out

    def shard_hashes(self, verbose=True) -> dict[str, str]:
        out = {}
        for sh in self.shard_names:
            t = time.time()
            h = sha256_file(self.shards[sh]["path"])
            out[sh] = h
            if verbose:
                print(f"  {sh}: {self.shards[sh]['size']:,} bytes sha256 {h} ({time.time() - t:.1f} s)", flush=True)
        return out


def front_matter(readme: Path) -> dict:
    out, key = {}, None
    lines = readme.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("- ") and key:
            cur = out.get(key)
            if not isinstance(cur, list):
                cur = [] if cur is None else [cur]
                out[key] = cur
            cur.append(line[2:].strip())
        elif ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            key = k
            if v:
                out[k] = v
    return out


def need(obj, key, where):
    if not isinstance(obj, dict) or key not in obj or obj[key] is None:
        raise ConvertError(f"{where} is missing {key}")
    return obj[key]


class Geometry:
    """Model geometry and the actual weight-layer layout of the checkpoint."""

    def __init__(self, params):
        p = params
        self.pattern = need(p, "hybrid_layer_pattern", "params.json")
        if not isinstance(self.pattern, str) or not self.pattern:
            raise ConvertError("params.json hybrid_layer_pattern is not a non-empty string")
        bad = sorted(set(self.pattern) - set("M*E-"))
        if bad:
            raise ConvertError(f"params.json hybrid_layer_pattern has unknown symbols {bad}")
        if "n_layers" in p and int(p["n_layers"]) != len(self.pattern):
            raise ConvertError(f"params.json n_layers {p['n_layers']} != pattern length {len(self.pattern)}")
        self.kinds = {"M": "gdp", "*": "sparse_mqa", "E": "moe", "-": "dense_ffn"}
        self.gdp = [i for i, c in enumerate(self.pattern) if c == "M"]
        self.sparse = [i for i, c in enumerate(self.pattern) if c == "*"]
        self.moe_sublayers = [i for i, c in enumerate(self.pattern) if c == "E"]
        self.dense = [i for i, c in enumerate(self.pattern) if c == "-"]
        for q in self.moe_sublayers:
            if q == 0 or self.pattern[q - 1] not in "M*":
                raise ConvertError(f"pattern: E sublayer {q} is not preceded by M or *")
        # Weight naming observed in the checkpoint: attention at sublayer p is layers.p; MoE FFN at sublayer q
        # is stored in layers.q-1 (the same layer as the preceding attention); dense FFN at q is layers.q.
        self.moe_weight_layers = [q - 1 for q in self.moe_sublayers]
        self.dense_weight_layers = list(self.dense)
        self.sublayer_weight_layer = []
        for i, c in enumerate(self.pattern):
            if c in "M*":
                self.sublayer_weight_layer.append(i)
            elif c == "E":
                self.sublayer_weight_layer.append(i - 1)
            else:
                self.sublayer_weight_layer.append(i)
        moe = need(p, "moe", "params.json")
        self.n_expert = int(need(moe, "num_experts", "params.moe"))
        self.hidden = int(need(moe, "expert_hidden_dim", "params.moe"))
        self.latent = int(need(moe, "expert_latent_dim", "params.moe"))
        if self.n_expert <= 0 or self.hidden <= 0 or self.latent <= 0:
            raise ConvertError("params.moe expert count/dimensions must be positive")
        if self.latent % 32 or self.hidden % 32:
            raise ConvertError(f"params.moe latent {self.latent} and hidden {self.hidden} must be multiples of 32")
        self.expert_shapes = {
            "w1.weight": [self.hidden, self.latent // 2],
            "w1.weight_scale": [self.hidden, self.latent // 32],
            "w2.weight": [self.latent, self.hidden // 2],
            "w2.weight_scale": [self.latent, self.hidden // 32],
        }
        self.field_bytes = [self.expert_shapes[f][0] * self.expert_shapes[f][1] for f in EXPERT_FIELDS]
        self.blob_bytes = sum(self.field_bytes)
        self.mtp = p.get("mtp") if isinstance(p.get("mtp"), dict) else {}
        self.mtp_n_layers = int(self.mtp.get("n_layers") or 0)
        self.mtp_is_moe = bool(self.mtp.get("is_moe"))
        if self.mtp_n_layers < 0:
            raise ConvertError("params.mtp.n_layers is negative")
        self.expert_layers = []
        for q, wl in zip(self.moe_sublayers, self.moe_weight_layers):
            self.expert_layers.append({
                "ordinal": len(self.expert_layers), "kind": "target", "layer": wl, "sublayer": q,
                "prefix": f"layers.{wl}.experts", "source_name_template": "layers.{layer}.experts.{expert}.{field}",
                "template_layer": wl,
            })
        if self.mtp_n_layers:
            if self.mtp_is_moe:
                for m in range(self.mtp_n_layers):
                    self.expert_layers.append({
                        "ordinal": len(self.expert_layers), "kind": "mtp", "layer": m, "sublayer": None,
                        "prefix": f"mtp_layers.{m}.experts",
                        "source_name_template": "mtp_layers.{layer}.experts.{expert}.{field}",
                        "template_layer": m,
                    })
        self.n_expert_layers = len(self.expert_layers)

    def weight_layer_map(self) -> list[dict]:
        """One entry per non-empty weight layer N (0..len(pattern)-1) and the sublayers stored under it."""
        out = []
        L = len(self.pattern)
        for n in range(L):
            c = self.pattern[n]
            entry = {"layer": n, "attention": None, "ffn": None}
            if c in "M*":
                entry["attention"] = {
                    "sublayer": n, "kind": self.kinds[c], "prefix": f"layers.{n}.attention",
                    "indexer": c == "*",
                }
            if n + 1 < L and self.pattern[n + 1] == "E":
                entry["ffn"] = {"sublayer": n + 1, "kind": "moe", "prefix": f"layers.{n}",
                                "experts_prefix": f"layers.{n}.experts"}
            if c == "-":
                entry["ffn"] = {"sublayer": n, "kind": "dense_ffn", "prefix": f"layers.{n}.ffn.ffn"}
            if entry["attention"] or entry["ffn"]:
                out.append(entry)
        return out



# ------------------------------------------------------------------ vision section (GGUF "clip", projector "pixtral")
VISION_GGUF_ALIGN = 32
VISION_PROJECTOR = "pixtral"
VISION_HYPER = {
    "general.architecture": ("str", "clip"),
    "clip.projector_type": ("str", VISION_PROJECTOR),
    "clip.vision.image_size": ("u32", 1540),
    "clip.vision.patch_size": ("u32", 14),
    "clip.vision.embedding_length": ("u32", 2048),
    "clip.vision.feed_forward_length": ("u32", 6144),
    "clip.vision.block_count": ("u32", 30),
    "clip.vision.attention.head_count": ("u32", 16),
    "clip.vision.spatial_merge_size": ("u32", 2),
    "clip.vision.projection_dim": ("u32", 3072),
    "clip.vision.attention.layer_norm_epsilon": ("f32", 1e-5),
    "clip.vision.image_mean": ("f32x3", (0.48145466, 0.4578275, 0.40821073)),
    "clip.vision.image_std": ("f32x3", (0.26862954, 0.26130258, 0.27577711)),
    "clip.vision.rope_theta": ("f32", 10000.0),
    "clip.vision.image_min_pixels": ("u32", 0),
    "clip.projector.gelu_tanh_approximate": ("bool", True),
}


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _vision_kv_bytes(key: str, kind: str, value) -> bytes:
    out = _gguf_str(key)
    if kind == "str":
        return out + struct.pack("<I", 8) + _gguf_str(value)
    if kind == "u32":
        return out + struct.pack("<II", 4, int(value))
    if kind == "i32":
        return out + struct.pack("<Ii", 5, int(value))
    if kind == "f32":
        return out + struct.pack("<If", 6, float(value))
    if kind == "bool":
        return out + struct.pack("<I?", 7, bool(value))
    if kind == "f32x3":
        return out + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", *[float(x) for x in value])
    raise AssertionError(kind)


def vision_hparams(params: dict) -> dict:
    """The Pixtral hparams from params.json vision_encoder, checked against the known model geometry."""
    v = params.get("vision_encoder")
    if not isinstance(v, dict):
        raise ConvertError("params.json has no vision_encoder object")
    gelu = v.get("projector_gelu_tanh_approximate", True)
    if gelu is not True:
        raise ConvertError("params.json vision_encoder projector_gelu_tanh_approximate must be true")
    out = {
        "image_size": int(v.get("image_size") or v.get("max_image_size") or 1540),
        "patch_size": int(v.get("patch_size") or 14),
        "embedding_length": int(v.get("hidden_size") or 2048),
        "feed_forward_length": int(v.get("intermediate_size") or 6144),
        "block_count": int(v.get("num_hidden_layers") or 30),
        "attention_head_count": int(v.get("num_attention_heads") or 16),
        "spatial_merge_size": int(v.get("spatial_merge_size") or 2),
        "projection_dim": int(v.get("dim") or params.get("dim") or 3072),
        "layer_norm_epsilon": 1e-5,
        "rope_theta": float(v.get("rope_theta") or 10000.0),
        "image_token_id": int(v.get("image_token_id") or 10),
        "image_break_token_id": int(v.get("image_break_token_id") or 12),
        "image_end_token_id": int(v.get("image_end_token_id") or 13),
        "gelu_tanh_approximate": True,
    }
    for key, want in (("patch_size", 14), ("embedding_length", 2048), ("feed_forward_length", 6144),
                      ("block_count", 30), ("attention_head_count", 16), ("spatial_merge_size", 2)):
        if out[key] != want:
            raise ConvertError(f"params.vision_encoder {key} is {out[key]}, the Pixtral encoder expects {want}")
    if out["projection_dim"] <= 0 or out["projection_dim"] % 1:
        raise ConvertError("params.vision_encoder projection dim is invalid")
    return out


def vision_tensor_table(plan) -> list[dict]:
    """The GGUF tensor table of the vision section: checkpoint order by shard/offset, offsets from the section start."""
    hp = plan.vision_hparams
    tensors = sorted(plan.vision_tensors, key=lambda t: (t.shard_idx, t.offset))
    for t in tensors:
        if t.dtype != "BF16":
            raise ConvertError(f"{t.name}: vision tensor dtype {t.dtype}, expected BF16")
        if not (1 <= len(t.shape) <= 4):
            raise ConvertError(f"{t.name}: vision tensor rank {len(t.shape)} is outside GGUF's 1..4")
    kv = dict(VISION_HYPER)
    kv["clip.vision.image_size"] = ("u32", hp["image_size"])
    kv["clip.vision.patch_size"] = ("u32", hp["patch_size"])
    kv["clip.vision.embedding_length"] = ("u32", hp["embedding_length"])
    kv["clip.vision.feed_forward_length"] = ("u32", hp["feed_forward_length"])
    kv["clip.vision.block_count"] = ("u32", hp["block_count"])
    kv["clip.vision.attention.head_count"] = ("u32", hp["attention_head_count"])
    kv["clip.vision.spatial_merge_size"] = ("u32", hp["spatial_merge_size"])
    kv["clip.vision.projection_dim"] = ("u32", hp["projection_dim"])
    kv["clip.vision.attention.layer_norm_epsilon"] = ("f32", hp["layer_norm_epsilon"])
    kv["clip.vision.rope_theta"] = ("f32", hp["rope_theta"])
    kv["clip.projector.gelu_tanh_approximate"] = ("bool", hp["gelu_tanh_approximate"])
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    header += b"".join(_vision_kv_bytes(k, kind, v) for k, (kind, v) in kv.items())
    entries, cur = [], 0
    for t in tensors:
        cur = (cur + VISION_GGUF_ALIGN - 1) // VISION_GGUF_ALIGN * VISION_GGUF_ALIGN
        entries.append({"name": t.name, "type": "BF16", "type_id": 30, "shape": t.shape_gguf(),
                        "bytes": t.size, "offset": cur, "source": t.shard, "source_offset": t.offset,
                        "source_sha256": None, "data_offset": 0})
        cur += t.size
    dir_bytes = bytearray()
    for t, e in zip(tensors, entries):
        dir_bytes += _gguf_str(t.name) + struct.pack("<I", len(t.shape_gguf()))
        dir_bytes += struct.pack("<" + "Q" * len(t.shape_gguf()), *t.shape_gguf())
        dir_bytes += struct.pack("<IQ", 30, e["offset"])
    data_off = (len(header) + len(dir_bytes) + VISION_GGUF_ALIGN - 1) // VISION_GGUF_ALIGN * VISION_GGUF_ALIGN
    for e in entries:
        e["data_offset"] = data_off + e["offset"]      # offset within the section (header + pad + tensor data)
    pad = data_off - (len(header) + len(dir_bytes))
    head = header + bytes(dir_bytes) + b"\0" * pad
    assert len(head) == data_off
    total = data_off + cur
    return {"tensors": tensors, "entries": entries, "head": head, "data_offset": data_off, "bytes": total,
            "hparams": hp, "kv": {k: v[1] for k, v in kv.items()}}


def vision_gguf_chunks(plan, pool: FilePool, table: dict):
    """Yield the vision/mmproj section: GGUF header, tensor directory, aligned BF16 tensor data (hashed in table)."""
    yield table["head"]
    pos = len(table["head"])
    for t, e in zip(table["tensors"], table["entries"]):
        want_pad = (e["data_offset"] - pos)
        if want_pad > 0:
            yield b"\0" * want_pad
            pos += want_pad
        h = hashlib.sha256()
        n = 0
        for b in pool.chunks(str(t.path), t.offset, t.size):
            h.update(b)
            n += len(b)
            yield b
        if n != t.size:
            raise ConvertError(f"{t.name}: short read from the source shard")
        e["source_sha256"] = h.hexdigest()
        pos += n
    assert pos == table["bytes"]


def parse_vision_gguf_head(buf: bytes):
    """Parse the header and tensor directory of a vision/mmproj GGUF v3 (the subset the converter writes)."""
    if len(buf) < 24 or buf[:4] != b"GGUF":
        raise ConvertError("vision/mmproj is not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise ConvertError(f"vision/mmproj GGUF version {version}, expected 3")
    pos = 24

    def take_str():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        s = buf[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def take_value(t):
        nonlocal pos
        if t == 8:
            return take_str()
        if t == 4:
            (v,) = struct.unpack_from("<I", buf, pos); pos += 4; return v
        if t == 5:
            (v,) = struct.unpack_from("<i", buf, pos); pos += 4; return v
        if t == 6:
            (v,) = struct.unpack_from("<f", buf, pos); pos += 4; return v
        if t == 7:
            (v,) = struct.unpack_from("<B", buf, pos); pos += 1; return bool(v)
        if t == 9:
            et, count = struct.unpack_from("<IQ", buf, pos); pos += 12
            return [take_value(et) for _ in range(count)]
        raise ConvertError(f"vision/mmproj has GGUF value type {t} the reader does not handle")
    kv = {}
    for _ in range(n_kv):
        key = take_str()
        (t,) = struct.unpack_from("<I", buf, pos); pos += 4
        kv[key] = take_value(t)
    tensors = []
    for _ in range(n_tensors):
        name = take_str()
        (nd,) = struct.unpack_from("<I", buf, pos); pos += 4
        shape = list(struct.unpack_from("<" + "Q" * nd, buf, pos)); pos += 8 * nd
        (t, off) = struct.unpack_from("<IQ", buf, pos); pos += 12
        tensors.append({"name": name, "type_id": t, "shape": shape, "offset": off})
    data_off = (pos + VISION_GGUF_ALIGN - 1) // VISION_GGUF_ALIGN * VISION_GGUF_ALIGN
    return kv, tensors, data_off


# ------------------------------------------------------------------ MXFP8 block-32 trunk quantization
MXFP8_GROUP = 32
MXFP8_MIN = -448.0
MXFP8_MAX = 448.0
MXFP8_CHUNK_ROWS = 1024  # row chunk for derived-scale quantization (streams the 262,144-row head)
MXFP8_DERIVED_RULE = (
    "per-32 amax; scale = smallest power of two 2^(e-127) with amax <= 448 * scale (E8M0 e = ceiling exponent of "
    "amax / 448, clamped 1..254; a zero block uses scale 1.0); code = float8_e4m3fn RNE of clamp(weight_bf16 / "
    "scale, -448, 448); one rounding from BF16"
)


def _e4m3_codes(scaled):
    """float8_e4m3fn round-to-nearest-even codes for an already clamped float32 array (single rounding)."""
    import numpy as np
    scaled = np.ascontiguousarray(scaled, dtype=np.float32)
    sign = ((scaled.view(np.uint32) >> np.uint32(31)) & np.uint32(1)).astype(np.uint8) << np.uint8(7)
    a = np.abs(scaled)
    codes_pos = np.zeros(a.shape, dtype=np.uint8)
    sub = a < np.float32(1.0 / 64.0)
    if np.any(sub):
        r = np.rint(a[sub] * np.float32(512.0)).astype(np.int32)
        codes_pos[sub] = np.minimum(r, 8).astype(np.uint8)
    norm = ~sub
    if np.any(norm):
        m, e = np.frexp(a[norm])
        t = m.astype(np.float32) * np.float32(16.0)
        r = np.rint(t).astype(np.int32)
        carry = r == 16
        r = np.where(carry, 8, r)
        ef = e.astype(np.int32) + 6 + carry.astype(np.int32)
        # clamping above keeps every normal value at or below 448 (field 15, frac 6)
        ef = np.where(ef > 15, 15, ef)
        frac = np.where(ef >= 15, np.minimum(r - 8, 6), r - 8)
        ef = np.where(r - 8 > 7, 15, ef)
        codes_pos[norm] = ((ef << 3) | frac).astype(np.uint8)
    return (sign | codes_pos).astype(np.uint8)


def derive_mxfp8_scale(amax_f32):
    """UE8M0 exponent bytes for per-32 amax values: the smallest power of two 2^(e-127) with amax <= 448 * scale.

    amax is float32 (BF16 weights widen exactly). The ceiling is the F32 bit trick (bits + 0x7FFFFF) & 0x7F800000
    on amax / 448, followed by an exact guard that bumps e when amax > 448 * scale (division rounding at a power-of-two
    boundary). A zero block gets scale 1.0 (E8M0 127); the result is clamped to E8M0's 1..254 range.
    """
    import numpy as np
    a = np.ascontiguousarray(amax_f32, dtype=np.float32)
    if np.any(a < 0):
        raise ConvertError("derived MXFP8 amax is negative")
    q = a / np.float32(MXFP8_MAX)
    bits = np.ascontiguousarray(q).view(np.uint32)
    ceil_bits = (bits + np.uint32(0x7FFFFF)) & np.uint32(0x7F800000)
    exp = (ceil_bits >> np.uint32(23)).astype(np.int32)
    exp = np.where(a > 0, exp, np.int32(127))
    exp = np.clip(exp, 1, 254)
    # float64 keeps 448 * scale exact without overflowing float32 at large exponents
    scale = (exp.astype(np.uint32) << np.uint32(23)).view(np.float32).astype(np.float64)
    bump = (a.astype(np.float64) > (MXFP8_MAX * scale)) & (exp < 254)
    exp = np.where(bump, exp + 1, exp)
    return exp.astype(np.uint8)


def iter_derived_mxfp8_codes(pool: "FilePool", tensor: Tensor, shape: list[int], scales_out: bytearray,
                             source_sha, chunk_rows: int = MXFP8_CHUNK_ROWS):
    """Yield E4M3 code bytes for a derived-scale BF16 [rows, cols] matrix, row chunk by row chunk, appending
    its UE8M0 scale bytes to scales_out. The source tensor is read once; source_sha hashes its raw BF16 bytes.

    Single rounding: the BF16 weight widens exactly to float32, divides by the exact power-of-two scale, clamps to
    +/-448 and rounds once to E4M3 RNE. Blocks run along the input row (cols), one scale per 32 contiguous values.
    """
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ConvertError("--trunk mxfp8 needs numpy for the quantization step") from e
    if len(shape) != 2:
        raise ConvertError(f"{tensor.name}: derived MXFP8 shape {shape} is not two-dimensional")
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0:
        raise ConvertError(f"{tensor.name}: derived MXFP8 shape {shape} is empty")
    if cols % MXFP8_GROUP:
        raise ConvertError(f"{tensor.name}: derived MXFP8 needs a row length divisible by {MXFP8_GROUP}, got {cols} "
                           f"(shape {shape})")
    blocks = cols // MXFP8_GROUP
    chunk_rows = max(1, min(rows, int(chunk_rows)))
    row_bytes = cols * 2
    for r0 in range(0, rows, chunk_rows):
        nr = min(chunk_rows, rows - r0)
        nbytes = nr * row_bytes
        raw = pool.read(str(tensor.path), tensor.offset + r0 * row_bytes, nbytes)
        if len(raw) != nbytes:
            raise ConvertError(f"{tensor.name}: short read from the source shard")
        source_sha.update(raw)
        u16 = np.frombuffer(raw, dtype="<u2")
        w = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(nr, blocks, MXFP8_GROUP)
        if not np.isfinite(w).all():
            raise ConvertError(f"{tensor.name}: derived MXFP8 weight has non-finite values")
        amax = np.max(np.abs(w), axis=2).astype(np.float32)
        exp = derive_mxfp8_scale(amax)
        scale = ((exp.astype(np.uint32) << np.uint32(23)).view(np.float32)).reshape(nr, blocks, 1)
        scaled = np.clip(w / scale, np.float32(MXFP8_MIN), np.float32(MXFP8_MAX)).astype(np.float32)
        codes = _e4m3_codes(scaled.reshape(nr, cols))
        scales_out.extend(exp.tobytes())
        yield codes.tobytes()


def quantize_mxfp8_block32(weight_bf16: bytes, qscale_f32: bytes, shape: list[int]):
    """Quantize one BF16 [rows, cols] matrix with its F32 [rows, cols/32] power-of-two qscale tensor to the
    reference MXFP8 form: E4M3 codes (1 byte/value) and UE8M0 exponents (1 byte per 32 inputs).

    Formula (Mistral5 reference quantize_weight_to_mxfp8):
      scaled = clamp(weight / scale, -448, 448)
      code   = float8_e4m3fn round-to-nearest-even of scaled
      e8m0   = exponent bits of the F32 scale ((bits >> 23) & 0xff)
    """
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ConvertError("--trunk mxfp8 needs numpy for the quantization step") from e
    if len(shape) != 2:
        raise ConvertError(f"MXFP8 weight shape {shape} is not two-dimensional")
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0 or cols % MXFP8_GROUP:
        raise ConvertError(f"MXFP8 weight shape {shape} has a column count not divisible by {MXFP8_GROUP}")
    blocks = cols // MXFP8_GROUP
    if len(weight_bf16) != rows * cols * 2:
        raise ConvertError(f"MXFP8 weight bytes {len(weight_bf16)} != {rows * cols * 2}")
    if len(qscale_f32) != rows * blocks * 4:
        raise ConvertError(f"MXFP8 qscale bytes {len(qscale_f32)} != {rows * blocks * 4}")
    u16 = np.frombuffer(weight_bf16, dtype="<u2")
    w = (u16.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
    if not np.isfinite(w).all():
        raise ConvertError("MXFP8 weight has non-finite values")
    bits = np.frombuffer(qscale_f32, dtype="<u4").reshape(rows, blocks)
    if np.any((bits & np.uint32(0x807FFFFF)) != 0):
        raise ConvertError("MXFP8 qscale_weight has a value that is not a positive power of two")
    exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
    if np.any((exp < 1) | (exp > 254)):
        raise ConvertError("MXFP8 qscale_weight exponent is outside E8M0's 1..254 range")
    e8m0 = exp.astype(np.uint8)
    scale = bits.view(np.float32)
    scaled = (w.reshape(rows, blocks, MXFP8_GROUP) / scale.reshape(rows, blocks, 1)).reshape(rows, cols)
    scaled = np.clip(scaled, np.float32(MXFP8_MIN), np.float32(MXFP8_MAX)).astype(np.float32)
    codes = _e4m3_codes(scaled)
    return codes.tobytes(), e8m0.tobytes()


def dequantize_mxfp8_block32(codes: bytes, scales: bytes, shape: list[int]):
    """The reference dequantization for verification: E4M3 code * 2^(e8m0 - 127) per 32-value block, as float32."""
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ConvertError("MXFP8 verification needs numpy") from e
    rows, cols = int(shape[0]), int(shape[1])
    blocks = cols // MXFP8_GROUP
    c = np.frombuffer(codes, dtype=np.uint8)
    e4 = []  # table of the 256 E4M3 codes as float32
    for x in range(256):
        s = -1.0 if (x & 0x80) else 1.0
        e = (x >> 3) & 0xF
        m = x & 7
        if e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            v = float("nan")
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        e4.append(s * v)
    table = np.asarray(e4, dtype=np.float32)
    q = table[c].reshape(rows, blocks, MXFP8_GROUP)
    sc = ((np.frombuffer(scales, dtype=np.uint8).astype(np.uint32) << np.uint32(23)).view(np.float32)
          .reshape(rows, blocks, 1))
    return (q * sc).reshape(rows, cols).astype(np.float32)


class Plan:
    """Validated conversion plan: expert layer/tensor map, gguf tensors, vision tensors and layout skeleton."""

    def __init__(self, ck: Checkpoint, trunk: str = "bf16"):
        self.ck = ck
        self.trunk = trunk
        if trunk not in ("bf16", "mxfp8"):
            raise ConvertError(f"unknown trunk format {trunk!r} (use bf16 or mxfp8)")
        self.geom = Geometry(ck.params)
        g = self.geom
        expected = {spec["prefix"]: spec for spec in g.expert_layers}
        seen_expert_names = set()
        expert_tensors: dict[str, list[list[Tensor | None]]] = {
            spec["prefix"]: [[None] * len(EXPERT_FIELDS) for _ in range(g.n_expert)]
            for spec in g.expert_layers
        }
        for name, t in ck.tensors.items():
            if ".experts." not in name:
                continue
            m = EXPERT_NAME_RE.fullmatch(name)
            if not m:
                raise ConvertError(f"unexpected expert tensor name: {name}")
            prefix, _sep, rest = name.partition(".experts.")
            key = prefix + ".experts"
            e_s, _dot, field = rest.partition(".")
            if key not in expected:
                raise ConvertError(f"unexpected expert layer prefix {key} in {name}")
            e = int(e_s)
            if e < 0 or e >= g.n_expert:
                raise ConvertError(f"{name}: expert index {e} out of range 0..{g.n_expert - 1}")
            if field not in EXPERT_FIELDS:
                raise ConvertError(f"{name}: unknown expert field {field!r}")
            if t.dtype != "U8":
                raise ConvertError(f"{name}: dtype {t.dtype}, expected U8")
            want_shape = g.expert_shapes[field]
            if t.shape != want_shape:
                raise ConvertError(f"{name}: shape {t.shape}, expected {want_shape} from params.moe")
            j = EXPERT_FIELDS.index(field)
            if expert_tensors[key][e][j] is not None:
                raise ConvertError(f"duplicate expert tensor {name}")
            expert_tensors[key][e][j] = t
            seen_expert_names.add(name)
        for spec in g.expert_layers:
            p = spec["prefix"]
            spec["experts"] = []
            for e in range(g.n_expert):
                ts = expert_tensors[p][e]
                missing = [f for f, t in zip(EXPERT_FIELDS, ts) if t is None]
                if missing:
                    raise ConvertError(f"missing {len(missing)} expert tensors for {p}.{e}: {missing[:2]}")
                contiguous = all(ts[j].shard == ts[0].shard and
                                 ts[j].offset == ts[0].offset + sum(ts[k].size for k in range(j))
                                 for j in range(len(ts)))
                spec["experts"].append(ts)
                spec.setdefault("contiguous", []).append(contiguous)
        self.expert_tensors = expert_tensors
        self.expert_names = seen_expert_names

        # qscale_weight pairs: the reference MXFP8 matrices. Every qscale tensor must pair with a BF16 weight.
        paired: dict[str, Tensor] = {}
        paired_q: set[str] = set()
        for name, t in ck.tensors.items():
            if not name.endswith(".qscale_weight") or name in seen_expert_names:
                continue
            base = name[:-len(".qscale_weight")]
            wname = base + ".weight"
            w = ck.tensors.get(wname)
            if w is None:
                raise ConvertError(f"{name}: no paired {wname} in the checkpoint")
            if w.dtype != "BF16":
                raise ConvertError(f"{wname}: dtype {w.dtype}, expected BF16 for an MXFP8 qscale pair")
            if t.dtype != "F32":
                raise ConvertError(f"{name}: dtype {t.dtype}, expected F32 qscale_weight")
            if len(w.shape) != 2 or len(t.shape) != 2 or t.shape != [w.shape[0], w.shape[1] // 32] or w.shape[1] % 32:
                raise ConvertError(f"{name}: shape {t.shape} does not match {wname} shape {w.shape} (block-32)")
            paired[wname] = t
            paired_q.add(name)
        self.mxfp8_pairs = paired
        # Derived MXFP8 matrices (no source qscale_weight): the 32 GDP layers' attention projections and the untied
        # output head. Their shapes come from params.json (dim, vocab_size, gdp); a present target whose shape is not
        # the config shape or whose input row is not a multiple of 32 fails loudly.
        derived: dict[str, Tensor] = {}
        derived_kinds: dict[str, str] = {}
        if trunk == "mxfp8":
            p = ck.params
            dim = int(need(p, "dim", "params.json"))
            vocab = int(need(p, "vocab_size", "params.json"))
            gdp_shapes: dict[str, list[int]] = {}
            if self.geom.gdp:
                gdp_cfg = p.get("gdp")
                if not isinstance(gdp_cfg, dict):
                    raise ConvertError("params.json has GDP layers but no gdp object for the derived MXFP8 shapes")
                for key in ("n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "num_householder"):
                    need(gdp_cfg, key, "params.gdp")
                n_qk = int(gdp_cfg["n_qk_heads"])
                n_v = int(gdp_cfg["n_v_heads"])
                qk_d = int(gdp_cfg["qk_head_dim"])
                v_d = int(gdp_cfg["v_head_dim"])
                house = int(gdp_cfg["num_householder"])
                gdp_shapes = {
                    "wq": [dim, dim],
                    "wk": [n_qk * house * qk_d, dim],
                    "wv": [n_v * house * v_d, dim],
                    "wo_gate": [n_v * v_d, dim],
                    "wo": [dim, n_v * v_d],
                }

            def want_derived(name: str, expected: list[int], kind: str) -> None:
                t = ck.tensors.get(name)
                if t is None or name in paired:
                    return
                if t.dtype != "BF16":
                    raise ConvertError(f"{name}: dtype {t.dtype}, expected BF16 for a derived MXFP8 matrix")
                if len(t.shape) != 2 or list(t.shape) != expected:
                    raise ConvertError(
                        f"{name}: shape {list(t.shape)} differs from the config shape {expected} "
                        f"(params.json dim/vocab_size/gdp) for derived MXFP8")
                if expected[1] % MXFP8_GROUP:
                    raise ConvertError(
                        f"{name}: derived MXFP8 needs a row length divisible by {MXFP8_GROUP}, got {expected[1]} "
                        f"(shape {expected})")
                derived[name] = t
                derived_kinds[name] = kind

            for i in self.geom.gdp:
                for suffix in ("wq", "wk", "wv", "wo_gate", "wo"):
                    want_derived(f"layers.{i}.attention.{suffix}.weight", gdp_shapes[suffix], "gdp")
            want_derived("output.weight", [vocab, dim], "head")
        self.mxfp8_derived = derived
        self.mxfp8_derived_kinds = derived_kinds

        self.gguf_items: list[dict] = []
        self.vision_tensors: list[Tensor] = []
        for name, t in ck.tensors.items():
            if name in seen_expert_names or (trunk == "mxfp8" and name in paired_q):
                continue
            if name.startswith(VISION_PREFIXES):
                self.vision_tensors.append(t)
                continue
            if trunk == "mxfp8" and name in paired:
                q = paired[name]
                rows, cols = int(t.shape[0]), int(t.shape[1])
                self.gguf_items.append({
                    "kind": "mxfp8", "scale_source": "qscale", "source": t, "qscale_source": q,
                    "shape": [rows, cols], "name": name, "qscale_name": q.name,
                    "code_bytes": rows * cols, "scale_bytes": rows * cols // 32,
                })
                continue
            if trunk == "mxfp8" and name in derived:
                rows, cols = int(t.shape[0]), int(t.shape[1])
                qname = name[:-len(".weight")] + ".qscale_weight"
                self.gguf_items.append({
                    "kind": "mxfp8", "scale_source": "derived", "source": t, "qscale_source": None,
                    "shape": [rows, cols], "name": name, "qscale_name": qname,
                    "code_bytes": rows * cols, "scale_bytes": rows * cols // 32,
                    "derived_kind": derived_kinds[name],
                })
                continue
            if t.dtype not in GGUF_TRUNK_TYPES:
                raise ConvertError(f"{name}: dtype {t.dtype} has no plain GGUF type (BF16/F32/F16 only)")
            if not (1 <= len(t.shape) <= 4):
                raise ConvertError(f"{name}: shape {t.shape} has {len(t.shape)} dimensions (GGUF allows 1..4)")
            self.gguf_items.append({"kind": "copy", "source": t, "name": name,
                                    "type": GGUF_TRUNK_TYPES[t.dtype], "shape": t.shape_gguf(),
                                    "bytes": t.size})
        self.gguf_items.sort(key=lambda it: (it["source"].shard_idx, it["source"].offset))
        self.total_gguf_bytes = sum((it.get("code_bytes", 0) + it.get("scale_bytes", 0)) if it["kind"] == "mxfp8"
                                    else it["bytes"] for it in self.gguf_items)
        self.gguf_tensor_count = sum(2 if it["kind"] == "mxfp8" else 1 for it in self.gguf_items)
        self.vision_bytes = sum(t.size for t in self.vision_tensors)
        self.vision_hparams = vision_hparams(ck.params) if isinstance(ck.params.get("vision_encoder"), dict) else None
        self.gguf_records: dict[str, dict] = {}
        mx_items = [it for it in self.gguf_items if it["kind"] == "mxfp8"]
        self.mxfp8_pairs_count = sum(1 for it in mx_items if it["scale_source"] == "qscale")
        self.mxfp8_derived_count = sum(1 for it in mx_items if it["scale_source"] == "derived")
        self.mxfp8_derived_gdp = sum(1 for it in mx_items if it.get("derived_kind") == "gdp")
        self.mxfp8_derived_head = sum(1 for it in mx_items if it.get("derived_kind") == "head")
        self.mxfp8_source_bytes = sum(
            2 * it["shape"][0] * it["shape"][1] +
            (it["shape"][0] * it["shape"][1] // 32 * 4 if it["scale_source"] == "qscale" else 0)
            for it in mx_items)
        self.mxfp8_packed_bytes = sum(it["code_bytes"] + it["scale_bytes"] for it in mx_items)

        g = self.geom
        total = g.n_expert_layers * g.n_expert * g.blob_bytes
        order_meaning = {
            "w1.weight": (f"w1 E2M1 codes: {g.hidden} output rows x {g.latent} inputs, 2 values per byte along the "
                          f"input column (even input value in the low nibble, odd in the high nibble), row-major as "
                          f"stored in the source safetensors tensor"),
            "w1.weight_scale": (f"w1 UE8M0 scales: {g.hidden} rows x {g.latent // 32} blocks of 32 inputs, one byte "
                                f"per block, row-major as stored"),
            "w2.weight": (f"w2 E2M1 codes: {g.latent} output rows x {g.hidden} inputs, 2 values per byte along the "
                          f"input column (low nibble even input value), row-major as stored"),
            "w2.weight_scale": (f"w2 UE8M0 scales: {g.latent} rows x {g.hidden // 32} blocks of 32 inputs, one byte "
                                f"per block, row-major as stored"),
        }
        byte_order, off = [], 0
        for i, (field, size) in enumerate(zip(EXPERT_FIELDS, g.field_bytes)):
            shape = g.expert_shapes[field]
            byte_order.append({
                "index": i, "field": field, "offset": off, "bytes": size, "dtype": "U8",
                "shape": shape, "rows": shape[0], "row_bytes": shape[1], "meaning": order_meaning[field],
            })
            off += size
        self.byte_order = byte_order
        self.layout = {
            "version": LAYOUT_VERSION,
            "section": "experts",
            "format": "mxfp4_e2m1_ue8m0_expert_blob",
            "n_layers": g.n_expert_layers,
            "n_expert": g.n_expert,
            "blob_bytes": g.blob_bytes,
            "total_bytes": total,
            "expert_order": "layer ordinal ascending (28 target MoE layers in pattern order, then MTP layers), "
                            "expert 0..n_expert-1 within each layer",
            "field_order": "each expert blob is the concatenation of the four source tensors' row-major bytes in "
                           "the byte_order list",
            "source_name_template": {
                "target": "layers.{layer}.experts.{expert}.{field}",
                "mtp": "mtp_layers.{layer}.experts.{expert}.{field}",
            },
            "target_layers": [s["layer"] for s in g.expert_layers if s["kind"] == "target"],
            "mtp_layers": [s["layer"] for s in g.expert_layers if s["kind"] == "mtp"],
            "byte_order": byte_order,
            "manifest_algorithm": "sha256 over '<source_name> <tensor_sha256>\\n' lines in expert order "
                                  "0..n_expert-1 then field order " + ", ".join(EXPERT_FIELDS),
            "layers": [],
        }
        for spec in g.expert_layers:
            layer_bytes = g.n_expert * g.blob_bytes
            entry = {
                "ordinal": spec["ordinal"], "kind": spec["kind"], "layer": spec["layer"],
                "sublayer": spec["sublayer"], "experts_prefix": spec["prefix"],
                "experts_count": g.n_expert,
                "offset": spec["ordinal"] * layer_bytes, "bytes": layer_bytes,
                "expert_offset_stride": g.blob_bytes,
                "source_manifest_sha256": None,
            }
            spec["layout_entry"] = entry
            self.layout["layers"].append(entry)
        self.expert_total_bytes = total


def parse_tekken(ck: Checkpoint) -> dict:
    """The checkpoint's tekken.json validated; returns the small summary the metadata and tokenizer files use."""
    try:
        raw = json.loads(ck.tekken_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ConvertError(f"tekken.json: {e}") from None
    if not isinstance(raw, dict):
        raise ConvertError("tekken.json is not a JSON object")
    cfg = raw.get("config")
    if not isinstance(cfg, dict):
        raise ConvertError("tekken.json has no config object")
    version = str(cfg.get("version") or "")
    if version != "v15":
        raise ConvertError(f"tekken.json version {version!r}, this converter expects v15")
    specials = raw.get("special_tokens")
    vocab = raw.get("vocab")
    if not isinstance(specials, list) or not specials or not isinstance(vocab, list) or not vocab:
        raise ConvertError("tekken.json lacks special_tokens or vocab")
    n_special = int(cfg.get("default_num_special_tokens") or len(specials))
    if len(specials) != n_special:
        raise ConvertError(f"tekken.json has {len(specials)} special_tokens, config says {n_special}")
    total = n_special + len(vocab)
    for key in ("num_vocab_tokens", "default_vocab_size"):
        if cfg.get(key) is not None and int(cfg[key]) != total:
            raise ConvertError(f"tekken.json config.{key} is {cfg[key]}, but {n_special} specials + {len(vocab)} "
                               f"vocab = {total}")
    specials_sorted = sorted(specials, key=lambda s: int(s["rank"]))
    if [int(s["rank"]) for s in specials_sorted] != list(range(n_special)):
        raise ConvertError(f"tekken.json special ranks are not 0..{n_special - 1}")
    vocab_sorted = sorted(vocab, key=lambda v: int(v["rank"]))
    if [int(v["rank"]) for v in vocab_sorted] != list(range(len(vocab))):
        raise ConvertError(f"tekken.json vocab ranks are not 0..{len(vocab) - 1}")
    total = n_special + len(vocab)
    if "vocab_size" in ck.params and int(ck.params["vocab_size"]) != total:
        raise ConvertError(f"params.json vocab_size {ck.params['vocab_size']} != tekken.json vocabulary {total}")
    special_ids = {s["token_str"]: int(s["rank"]) for s in specials_sorted}
    if len(special_ids) != len(specials_sorted):
        raise ConvertError("tekken.json has duplicate special token strings")
    return {
        "version": version, "config": cfg, "special_tokens": specials_sorted, "vocab": vocab_sorted,
        "n_special": n_special, "total": total, "special_ids": special_ids, "raw": raw,
    }


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte encoder, the same mapping as tools/tokenizer.py."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tokenizer_assets(ck: Checkpoint, info: dict, chat_template: bytes | None = None) -> dict[str, bytes]:
    """The derived existing-compatible tokenizer files, keyed by file name (not including tekken.json)."""
    b2u = bytes_to_unicode()
    total = info["total"]
    n_special = info["n_special"]
    tokens: dict[str, int] = {}
    types = [1] * total
    for s in info["special_tokens"]:
        rank = int(s["rank"])
        tok = s["token_str"]
        if tok in tokens:
            raise ConvertError(f"vocab.json: duplicate key {tok!r} for ids {tokens[tok]} and {rank}")
        tokens[tok] = rank
        types[rank] = 3 if bool(s.get("is_control")) else 4
    for v in info["vocab"]:
        rank = int(v["rank"])
        tid = n_special + rank
        try:
            raw = base64.b64decode(v["token_bytes"], validate=True)
        except Exception as e:
            raise ConvertError(f"tekken.json vocab rank {rank}: bad token_bytes ({e})") from None
        key = "".join(b2u[b] for b in raw)
        if key in tokens:
            raise ConvertError(f"vocab.json: duplicate byte-level key {key!r} for ids {tokens[key]} and {tid}; "
                               "cannot derive vocab.json")
        tokens[key] = tid
    if len(tokens) != total:
        raise ConvertError(f"vocab.json has {len(tokens)} keys, expected {total}")
    special_ids = info["special_ids"]
    cfg = {
        "model": "tekken",
        "pre": "tekken",
        "version": info["version"],
        "vocab_size": total,
        "n_special_tokens": n_special,
        "pre_pattern": info["config"].get("pattern"),
        "pre_pattern_source": "tekken.json config.pattern (Mistral Tekken v15)",
        "tekken": "tekken.json",
        "note": "Tekken rank-priority BPE; token ids are 0..n_special-1 for special_tokens then "
                "n_special + rank for vocab. No merges.txt is written: Tekken has no merge list, the ranks in "
                "tekken.json define the merges.",
        "image": info["raw"].get("image"),
        "model_settings_builder": info["raw"].get("model_settings_builder"),
    }
    for key, name in (("unk_token_id", "<unk>"), ("bos_token_id", "<s>"), ("eos_token_id", "</s>"),
                      ("padding_token_id", "<pad>"), ("image_token_id", "[IMG]"),
                      ("image_break_token_id", "[IMG_BREAK]"), ("image_end_token_id", "[IMG_END]")):
        if name in special_ids:
            cfg[key] = special_ids[name]
    files = {
        "vocab.json": json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        "token_type.json": json.dumps(types, separators=(",", ":")).encode("utf-8"),
        "tokenizer.json": json.dumps(cfg, ensure_ascii=False, indent=1).encode("utf-8") + b"\n",
    }
    if chat_template is not None:
        files["chat_template.jinja"] = chat_template
    return files


def generate_chat_template_from_tekken(info: dict) -> bytes | None:
    """Mistral-common's v15 template for this tekken.json, or None when mistral_common is not installed."""
    try:
        from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
        from mistral_common.tokens.tokenizers.base import TokenizerVersion
    except ImportError:
        return None
    version = getattr(TokenizerVersion, info["version"])
    builder = info["raw"].get("model_settings_builder") or {}
    fields = frozenset(k for k, v in builder.items() if v is not None)
    effort = builder.get("reasoning_effort") if isinstance(builder, dict) else None
    effort_values, effort_default = None, None
    if isinstance(effort, dict):
        effort_values = tuple(str(v) for v in effort.get("values") or ())
        if effort.get("default") is not None:
            effort_default = str(effort["default"])
    special_names = set(info["special_ids"])
    thinking = "[THINK]" in special_names and "[/THINK]" in special_names
    image = info["raw"].get("image") is not None
    audio = info["raw"].get("audio") is not None
    # convert_tokenizer_to_chat_template's heuristic for plain thinking is version == v11 and not audio
    plain_thinking = info["version"] == "v11" and not audio
    text = generate_chat_template(
        spm=False, tokenizer_version=version, image_support=image, audio_support=audio,
        thinking_support=thinking, default_system_prompt=None, plain_thinking_support=plain_thinking,
        use_special_token_variables=True, model_settings_fields=fields or None,
        reasoning_effort_values=effort_values, reasoning_effort_default=effort_default,
        use_generation_blocks=True,
    )
    return text.encode("utf-8")


def tokenizer_kv(info: dict, template_text: str | None) -> dict:
    kv = {
        "tokenizer.ggml.model": "tekken",
        "tokenizer.ggml.version": info["version"],
        "tokenizer.ggml.vocab_size": info["total"],
        "tokenizer.ggml.n_special_tokens": info["n_special"],
        "tokenizer.ggml.pretokenizer": "tekken",
    }
    ids = info["special_ids"]
    for key, name in (("unk_token_id", "<unk>"), ("bos_token_id", "<s>"), ("eos_token_id", "</s>"),
                      ("padding_token_id", "<pad>"), ("image_token_id", "[IMG]"),
                      ("image_break_token_id", "[IMG_BREAK]"), ("image_end_token_id", "[IMG_END]")):
        if name in ids:
            kv["tokenizer.ggml." + key] = int(ids[name])
    if template_text:
        kv["tokenizer.chat_template"] = template_text
    return kv


def build_kv(ck: Checkpoint, geom: Geometry, name: str, info: dict, template_text: str | None,
             blob_bytes: int, n_expert_layers: int, vision_packed: bool = False, trunk: str = "bf16") -> dict:
    p = ck.params
    kv: dict = {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": ck.license_spdx,
        "general.license.name": ck.license_key,
        "general.license.link": "LICENSE.md",
        "general.sampling.temp": 1.0,
        "general.sampling.top_p": 1.0,
        "general.sampling.min_p": 0.005,
        "mistral5.params_json": ck.params_text,
        "mistral5.block_count": len(geom.pattern),
        "mistral5.embedding_length": int(need(p, "dim", "params.json")),
        "mistral5.context_length": int(need(p, "max_position_embeddings", "params.json")),
        "mistral5.vocab_size": int(need(p, "vocab_size", "params.json")),
        "mistral5.norm_epsilon": float(need(p, "norm_eps", "params.json")),
        "mistral5.hybrid_layer_pattern": geom.pattern,
        "mistral5.position_encoding": "none",
        "mistral5.activation": "clamped_relu2",
        "mistral5.gdp_layer_indices": geom.gdp,
        "mistral5.sparse_mqa_layer_indices": geom.sparse,
        "mistral5.moe_layer_indices": geom.moe_sublayers,
        "mistral5.moe_weight_layer_indices": geom.moe_weight_layers,
        "mistral5.dense_ffn_layer_indices": geom.dense,
        "mistral5.qscale.tensor_suffix": ".qscale_weight",
        "mistral5.qscale.dtype": "F32",
        "mistral5.moe.expert_count": geom.n_expert,
        "mistral5.moe.expert_feed_forward_length": geom.hidden,
        "mistral5.moe.expert_latent_dim": geom.latent,
        "mistral5.moe.expert_format": "mxfp4_e2m1_ue8m0",
        "mistral5.moe.expert_blob_bytes": blob_bytes,
        "mistral5.moe.expert_layer_count": n_expert_layers,
        "mistral5.moe.expert_layers_section": "experts.layout",
        "mistral5.moe.experts_layout_version": LAYOUT_VERSION,
    }
    if "hidden_dim" in p:
        kv["mistral5.feed_forward_length"] = int(p["hidden_dim"])
    if "squared_relu_tanh_clamp_scale" in p:
        kv["mistral5.activation_tanh_clamp"] = float(p["squared_relu_tanh_clamp_scale"])
    if "unemb_logits_in_fp32" in p:
        kv["mistral5.unemb_logits_in_fp32"] = bool(p["unemb_logits_in_fp32"])
    q = p.get("quantization")
    if isinstance(q, dict):
        for key, src in (("weight_format", "qformat_weight"), ("weight_scheme", "qscheme_weight"),
                         ("act_format", "qformat_act"), ("act_scheme", "qscheme_act")):
            if src in q:
                kv["mistral5.quantization." + key] = q[src]
        for key, src in (("block_size_in", "block_size_in"), ("block_size_out", "block_size_out")):
            if src in q:
                kv["mistral5.quantization." + key] = int(q[src])
        for key, src in (("dynamic_act", "qdynamic_act"), ("ue8m0_qscales", "use_ue8m0_for_qscales")):
            if src in q:
                kv["mistral5.quantization." + key] = bool(q[src])
    gdp = p.get("gdp")
    if isinstance(gdp, dict):
        for key, src in (("qk_head_count", "n_qk_heads"), ("v_head_count", "n_v_heads"),
                         ("qk_head_dim", "qk_head_dim"), ("v_head_dim", "v_head_dim"),
                         ("conv_kernel_size", "conv_kernel_size"), ("num_householder", "num_householder")):
            if src in gdp:
                kv["mistral5.gdp." + key] = int(gdp[src])
        if "output_gate" in gdp:
            kv["mistral5.gdp.output_gate"] = gdp["output_gate"]
        decay = gdp.get("decay") if isinstance(gdp.get("decay"), dict) else {}
        if "activation" in decay:
            kv["mistral5.gdp.decay_activation"] = decay["activation"]
        if "lower_bound" in decay:
            kv["mistral5.gdp.decay_lower_bound"] = "none" if decay["lower_bound"] is None else float(decay["lower_bound"])
    for key, src in (("attention.head_count", "n_heads"), ("attention.head_count_kv", "n_kv_heads"),
                     ("attention.head_dim", "head_dim")):
        if src in p:
            kv["mistral5." + key] = int(p[src])
    dsa = p.get("dsa")
    if isinstance(dsa, dict):
        for key, src in (("top_k", "topk"), ("n_heads", "n_heads"), ("head_dim", "head_dim"),
                         ("rope_head_dim", "rope_head_dim")):
            if src in dsa:
                kv["mistral5.dsa." + key] = int(dsa[src])
        if "norm_eps" in dsa:
            kv["mistral5.dsa.norm_epsilon"] = float(dsa["norm_eps"])
        for key, src in (("fp8_indexer", "fp8_indexer"), ("fp8_kv_cache", "fp8_kv_cache")):
            if src in dsa:
                kv["mistral5.dsa." + key] = bool(dsa[src])
    moe = p.get("moe") or {}
    for key, src, conv in (("expert_used_count", "num_experts_per_tok", int),
                           ("shared_expert_count", "num_shared_experts", int),
                           ("routed_scale", "routed_scale", float),
                           ("router_bias_space", "router_bias_space", str),
                           ("shortcut_pos1", "shortcut_moe_pos1", bool),
                           ("latent_rms_norm", "expert_latent_rms_norm", bool)):
        if src in moe:
            kv["mistral5.moe." + key] = conv(moe[src])
    if "renorm_strategy" in moe:
        kv["mistral5.moe.router_renorm"] = str(moe["renorm_strategy"]).lower()
    kv["mistral5.moe.router_score"] = "sigmoid"
    if geom.mtp_n_layers:
        mtp = geom.mtp
        kv["mistral5.mtp.n_layers"] = geom.mtp_n_layers
        if "depth" in mtp:
            kv["mistral5.mtp.depth"] = int(mtp["depth"])
        if "is_moe" in mtp:
            kv["mistral5.mtp.is_moe"] = bool(mtp["is_moe"])
        if "shortcut_moe" in mtp:
            kv["mistral5.mtp.shortcut_moe"] = bool(mtp["shortcut_moe"])
        if "norm_strategy" in mtp:
            kv["mistral5.mtp.norm_strategy"] = str(mtp["norm_strategy"])
        if "target_activation_layers" in mtp:
            kv["mistral5.mtp.target_activation_layers"] = str(mtp["target_activation_layers"])
        kv["mistral5.mtp.layer_prefix"] = "mtp_layers.0"
        kv["mistral5.mtp.linear_tensor"] = "mtp_linear.weight"
        if geom.mtp_is_moe:
            kv["mistral5.mtp.experts_prefix"] = "mtp_layers.0.experts"
            kv["mistral5.mtp.experts_ordinal"] = len(geom.moe_weight_layers)
        md = mtp.get("dsa")
        if isinstance(md, dict):
            for key, src in (("top_k", "topk"), ("n_heads", "n_heads"), ("head_dim", "head_dim"),
                             ("rope_head_dim", "rope_head_dim")):
                if src in md:
                    kv["mistral5.mtp.dsa." + key] = int(md[src])
            if "norm_eps" in md:
                kv["mistral5.mtp.dsa.norm_epsilon"] = float(md["norm_eps"])
            for key, src in (("fp8_indexer", "fp8_indexer"), ("fp8_kv_cache", "fp8_kv_cache")):
                if src in md:
                    kv["mistral5.mtp.dsa." + key] = bool(md[src])
    residual = p.get("residual")
    if isinstance(residual, dict) and isinstance(residual.get("wide_residual"), dict):
        wr = residual["wide_residual"]
        for key, src, conv in (("num_streams", "num_residuals", int), ("wide_embedding", "wide_embedding", bool),
                               ("write_init_scale", "write_init_scale", float)):
            if src in wr:
                kv["mistral5.wide_residual." + key] = conv(wr[src])
        ret = wr.get("retention") if isinstance(wr.get("retention"), dict) else {}
        for key, src in (("retention_init", "init"), ("max_forget", "max_forget")):
            if src in ret:
                kv["mistral5.wide_residual." + key] = float(ret[src])
    if isinstance(p.get("vision_encoder"), dict):
        kv["mistral5.vision.present"] = True
        kv["mistral5.vision.packed"] = bool(vision_packed)
    kv.update(tokenizer_kv(info, template_text))
    return kv


class Job:
    def __init__(self):
        self.t0 = time.time()
        self.rows = []

    def report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))


def expert_blobs(plan: Plan, pool: FilePool, layout: dict, report_layer=None):
    """Yield every expert blob in layer/expert order; fills each layout entry's source_manifest_sha256."""
    g = plan.geom
    for spec in g.expert_layers:
        hs = [hashlib.sha256() for _ in range(g.n_expert * len(EXPERT_FIELDS))]
        layer_bytes = 0
        for e in range(g.n_expert):
            ts = spec["experts"][e]
            if spec["contiguous"][e]:
                first = ts[0]
                data = pool.read(str(first.path), first.offset, g.blob_bytes)
                if len(data) != g.blob_bytes:
                    raise ConvertError(f"{first.name}: short read")
                pos = 0
                for j, ft in enumerate(ts):
                    hs[e * 4 + j].update(memoryview(data)[pos:pos + ft.size])
                    pos += ft.size
            else:
                parts = []
                for j, ft in enumerate(ts):
                    b = pool.read(str(ft.path), ft.offset, ft.size)
                    hs[e * 4 + j].update(b)
                    parts.append(b)
                data = b"".join(parts)
            yield data
            layer_bytes += len(data)
        prefix = spec["prefix"]
        lines = []
        for e in range(g.n_expert):
            for j, field in enumerate(EXPERT_FIELDS):
                lines.append(f"{prefix}.{e}.{field} {hs[e * 4 + j].hexdigest()}\n")
        spec["layout_entry"]["source_manifest_sha256"] = sha256_bytes("".join(lines).encode("utf-8"))
        if report_layer is not None:
            report_layer(spec, layer_bytes)


def meta_sources(ck: Checkpoint, shard_hashes: dict[str, str]) -> list[dict]:
    out = []
    for sh in ck.shard_names:
        out.append({"path": sh, "role": "shard", "size": ck.shards[sh]["size"], "sha256": shard_hashes[sh]})
    for role, p in ck.aux_files():
        out.append({"path": p.name, "role": role, "size": p.stat().st_size, "sha256": sha256_file(p)})
    return out


def overall_manifest(plan: Plan) -> str:
    lines = "".join(f"{spec['ordinal']} {spec['layout_entry']['source_manifest_sha256']}\n"
                    for spec in plan.geom.expert_layers)
    return sha256_bytes(lines.encode("utf-8"))


def build_pack(checkpoint: str, out_path: str, name: str = DEFAULT_NAME, chat_template: str | None = None,
               force: bool = False, vision: bool = False, verify_after: bool = False, trunk: str = "bf16") -> Path:
    if vision and not trunk:
        raise ConvertError("bad trunk")
    out = Path(out_path)
    if out.exists() and not force:
        raise ConvertError(f"{out} exists (use --force to overwrite)")
    partial = Path(str(out) + ".partial")
    out.parent.mkdir(parents=True, exist_ok=True)
    ck = Checkpoint(checkpoint)
    plan = Plan(ck, trunk=trunk)
    geom = plan.geom
    if vision and not plan.vision_tensors:
        raise ConvertError("--vision: the checkpoint has no Pixtral vision tensors to pack")
    if vision and plan.vision_hparams is None:
        raise ConvertError("--vision: params.json has no vision_encoder object")
    info = parse_tekken(ck)
    if chat_template is not None:
        tpl = Path(chat_template)
        if not tpl.is_file():
            raise ConvertError(f"missing input: {tpl}")
        template_bytes = tpl.read_bytes()
        template_source = "external"
        try:
            template_text = template_bytes.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ConvertError(f"{tpl}: not UTF-8 ({e})") from None
    else:
        template_bytes = generate_chat_template_from_tekken(info)
        template_text = template_bytes.decode("utf-8") if template_bytes is not None else None
        template_source = "mistral_common" if template_bytes is not None else None
        if template_bytes is None:
            print("note: mistral_common is not installed; tokenizer/chat_template.jinja is not written "
                  "(pass --chat-template FILE to include it)", flush=True)
    assets = tokenizer_assets(ck, info, template_bytes)
    vis_note = (f"vision packed {len(plan.vision_tensors)} tensors ({plan.vision_bytes / (1 << 30):.3f} GiB)"
                if vision else f"vision skipped {len(plan.vision_tensors)} tensors ({plan.vision_bytes / (1 << 30):.3f} GiB)")
    print(f"{ck.dir.name}: {len(ck.shard_names)} shards, {len(ck.tensors)} tensors; "
          f"gguf {plan.gguf_tensor_count} tensors ({plan.total_gguf_bytes / (1 << 30):.3f} GiB, trunk {trunk}), "
          f"experts {geom.n_expert_layers} layers x {geom.n_expert} x {geom.blob_bytes} bytes "
          f"({plan.expert_total_bytes / (1 << 30):.3f} GiB), {vis_note}", flush=True)
    print("hashing source shards ...", flush=True)
    shard_hashes = ck.shard_hashes(verbose=True)
    if partial.exists():
        partial.unlink()
    pool = FilePool()
    w = ModelWriter(str(partial))
    job = Job()
    ok = False
    try:
        print("writing sections:", flush=True)
        # raw tekken.json first, then the derived files
        t0 = time.time()
        w.add_file("tokenizer/tekken.json", str(ck.tekken_path))
        job.report("tokenizer/tekken.json", w.entries[-1][2], time.time() - t0)
        for fname in ("vocab.json", "token_type.json", "tokenizer.json", "chat_template.jinja"):
            if fname in assets:
                t0 = time.time()
                w.add_bytes("tokenizer/" + fname, assets[fname])
                job.report("tokenizer/" + fname, len(assets[fname]), time.time() - t0)
        # gguf section: aligned tensor bytes streamed once; MXFP8 pairs are quantized on the fly
        t0 = time.time()
        tensors_meta: dict[str, dict] = {}

        def gguf_chunks():
            pos = 0
            for item in plan.gguf_items:
                if item["kind"] == "copy":
                    tensor = item["source"]
                    pad = (-pos) % TENSOR_ALIGN
                    if pad:
                        yield b"\0" * pad
                        pos += pad
                    off = pos
                    h = hashlib.sha256()
                    n = 0
                    for b in pool.chunks(str(tensor.path), tensor.offset, tensor.size):
                        h.update(b)
                        yield b
                        n += len(b)
                    if n != tensor.size:
                        raise ConvertError(f"{tensor.name}: short read from the source shard")
                    pos += n
                    type_name, type_id = item["type"]
                    tensors_meta[tensor.name] = {
                        "type": type_name, "type_id": type_id, "shape": item["shape"],
                        "bytes": item["bytes"], "offset": off,
                        "source": tensor.shard, "source_offset": tensor.offset,
                        "source_sha256": h.hexdigest(),
                    }
                elif item["scale_source"] == "qscale":
                    weight, qscale = item["source"], item["qscale_source"]
                    wbytes = pool.read(str(weight.path), weight.offset, weight.size)
                    if len(wbytes) != weight.size:
                        raise ConvertError(f"{weight.name}: short read from the source shard")
                    qbytes = pool.read(str(qscale.path), qscale.offset, qscale.size)
                    if len(qbytes) != qscale.size:
                        raise ConvertError(f"{qscale.name}: short read from the source shard")
                    wsha = sha256_bytes(wbytes)
                    qsha = sha256_bytes(qbytes)
                    codes, scales = quantize_mxfp8_block32(wbytes, qbytes, item["shape"])
                    del wbytes, qbytes
                    pad = (-pos) % TENSOR_ALIGN
                    if pad:
                        yield b"\0" * pad
                        pos += pad
                    codes_off = pos
                    yield codes
                    pos += len(codes)
                    pad = (-pos) % TENSOR_ALIGN
                    if pad:
                        yield b"\0" * pad
                        pos += pad
                    scales_off = pos
                    yield scales
                    pos += len(scales)
                    tensors_meta[weight.name] = {
                        "type": "F8_E4M3", "type_id": 44, "shape": weight.shape_gguf(),
                        "bytes": len(codes), "offset": codes_off,
                        "source": weight.shard, "source_offset": weight.offset, "source_sha256": wsha,
                        "format": "mxfp8_block32", "group_size": MXFP8_GROUP, "scale_source": "qscale",
                        "scale_tensor": qscale.name, "scale_source_sha256": qsha,
                        "source_type": "BF16", "source_bytes": weight.size,
                    }
                    tensors_meta[qscale.name] = {
                        "type": "I8", "type_id": 24, "shape": qscale.shape_gguf(),
                        "bytes": len(scales), "offset": scales_off,
                        "source": qscale.shard, "source_offset": qscale.offset, "source_sha256": qsha,
                        "format": "mxfp8_block32_scales", "encoding": "ue8m0_u8", "group_size": MXFP8_GROUP,
                        "weight_tensor": weight.name, "source_type": "F32", "source_bytes": qscale.size,
                        "scale_source": "qscale",
                    }
                else:
                    weight = item["source"]
                    rows, cols = item["shape"]
                    qname = item["qscale_name"]
                    pad = (-pos) % TENSOR_ALIGN
                    if pad:
                        yield b"\0" * pad
                        pos += pad
                    codes_off = pos
                    scale_buf = bytearray()
                    wsha_h = hashlib.sha256()
                    n_codes = 0
                    for chunk in iter_derived_mxfp8_codes(pool, weight, item["shape"], scale_buf, wsha_h):
                        n_codes += len(chunk)
                        pos += len(chunk)
                        yield chunk
                    if n_codes != item["code_bytes"]:
                        raise ConvertError(f"{weight.name}: wrote {n_codes} E4M3 bytes, expected {item['code_bytes']}")
                    scales = bytes(scale_buf)
                    if len(scales) != item["scale_bytes"]:
                        raise ConvertError(f"{weight.name}: derived {len(scales)} scale bytes, expected "
                                           f"{item['scale_bytes']}")
                    pad = (-pos) % TENSOR_ALIGN
                    if pad:
                        yield b"\0" * pad
                        pos += pad
                    scales_off = pos
                    yield scales
                    pos += len(scales)
                    wsha = wsha_h.hexdigest()
                    qshape = [cols // MXFP8_GROUP, rows]
                    tensors_meta[weight.name] = {
                        "type": "F8_E4M3", "type_id": 44, "shape": weight.shape_gguf(),
                        "bytes": n_codes, "offset": codes_off,
                        "source": weight.shard, "source_offset": weight.offset, "source_sha256": wsha,
                        "format": "mxfp8_block32", "group_size": MXFP8_GROUP, "scale_source": "derived",
                        "scale_tensor": qname, "scale_rule": MXFP8_DERIVED_RULE,
                        "source_type": "BF16", "source_bytes": weight.size,
                    }
                    tensors_meta[qname] = {
                        "type": "I8", "type_id": 24, "shape": qshape,
                        "bytes": len(scales), "offset": scales_off,
                        "source": weight.shard, "source_offset": weight.offset, "source_sha256": wsha,
                        "format": "mxfp8_block32_scales", "encoding": "ue8m0_u8", "group_size": MXFP8_GROUP,
                        "weight_tensor": weight.name, "source_type": "BF16", "source_bytes": weight.size,
                        "scale_source": "derived", "scale_rule": MXFP8_DERIVED_RULE,
                    }

        gguf_len = w.add_chunks("gguf", gguf_chunks())
        if len(tensors_meta) != plan.gguf_tensor_count:
            raise ConvertError(f"gguf wrote {len(tensors_meta)} tensor records, expected {plan.gguf_tensor_count}")
        job.report("gguf", gguf_len, time.time() - t0)
        gguf_bytes = plan.total_gguf_bytes
        # vision section (optional): a GGUF "clip" projector holding the Pixtral tensors as BF16
        vision_meta: dict = {
            "packed": False,
            "reason": "text-only pack; Pixtral ViT and projector tensors are skipped (pass --vision to pack them)",
            "prefixes": list(VISION_PREFIXES),
            "skipped_tensors": len(plan.vision_tensors), "skipped_bytes": plan.vision_bytes,
        }
        if vision:
            t0 = time.time()
            vtab = vision_tensor_table(plan)
            vlen = w.add_chunks("vision/mmproj", vision_gguf_chunks(plan, pool, vtab))
            if vlen != vtab["bytes"]:
                raise ConvertError(f"vision/mmproj section is {vlen} bytes, expected {vtab['bytes']}")
            job.report("vision/mmproj", vlen, time.time() - t0)
            vision_meta = {
                "packed": True, "section": "vision/mmproj", "format": "gguf_v3_clip_bf16",
                "architecture": "clip", "projector": VISION_PROJECTOR,
                "bytes": vlen, "tensor_count": len(vtab["entries"]),
                "data_offset": vtab["data_offset"], "hparams": vtab["hparams"],
                "metadata": vtab["kv"], "tensors": {e["name"]: e for e in vtab["entries"]},
                "prefixes": list(VISION_PREFIXES),
            }
        # experts section: 28 target MoE layers in pattern order + MTP layers
        t0 = time.time()

        def layer_done(spec, nbytes, t_start=t0):
            done = spec["ordinal"] + 1
            n = geom.n_expert_layers
            elapsed = time.time() - t_start
            print(f"  experts layer {done:2d}/{n} ordinal {spec['ordinal']:2d} kind {spec['kind']:<6} "
                  f"layer {spec['layer']:2d} {nbytes / (1 << 30):.3f} GiB ({elapsed:.1f} s elapsed)", flush=True)

        n_bytes = w.add_chunks("experts", expert_blobs(plan, pool, plan.layout, layer_done))
        if n_bytes != plan.expert_total_bytes:
            raise ConvertError(f"experts section is {n_bytes} bytes, expected {plan.expert_total_bytes}")
        job.report("experts", n_bytes, time.time() - t0)
        layout_bytes = (json.dumps(plan.layout, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        w.add_bytes("experts.layout", layout_bytes)
        job.report("experts.layout", len(layout_bytes), 0.0)
        manifest = overall_manifest(plan)
        kv = build_kv(ck, geom, name, info, template_text, geom.blob_bytes, geom.n_expert_layers,
                      vision_packed=vision, trunk=trunk)
        sources = meta_sources(ck, shard_hashes)
        license_text = ck.license_path.read_text(encoding="utf-8", errors="replace") if ck.license_path.is_file() else None
        tok_sections = {
            "tokenizer/tekken.json": {"bytes": ck.tekken_path.stat().st_size, "sha256": sha256_file(ck.tekken_path)},
        }
        for fname in ("vocab.json", "token_type.json", "tokenizer.json", "chat_template.jinja"):
            if fname in assets:
                tok_sections["tokenizer/" + fname] = {"bytes": len(assets[fname]),
                                                      "sha256": sha256_bytes(assets[fname])}
        meta = {
            "format": "halo", "version": 2, "name": name, "arch": ARCH,
            "converter": {"tool": "tools/convert/mistral5.py", "layout_version": LAYOUT_VERSION},
            "sources": sources,
            "params": ck.params,
            "params_sha256": sha256_file(ck.dir / "params.json"),
            "license": {
                "name": ck.license_name, "spdx": ck.license_spdx, "license_name": ck.license_key,
                "source": "LICENSE.md" if ck.license_path.is_file() else None,
                "sha256": sha256_file(ck.license_path) if ck.license_path.is_file() else None,
                "text": license_text,
            },
            "mtp": {
                "n_layers": geom.mtp_n_layers, "depth": int(geom.mtp.get("depth", 0)) if geom.mtp else 0,
                "is_moe": geom.mtp_is_moe, "shortcut_moe": geom.mtp.get("shortcut_moe"),
                "norm_strategy": geom.mtp.get("norm_strategy"), "layer_prefix": "mtp_layers.0",
                "linear_tensor": "mtp_linear.weight",
                "experts_prefix": "mtp_layers.0.experts" if geom.mtp_is_moe and geom.mtp_n_layers else None,
                "experts_layout_ordinal": len(geom.moe_weight_layers) if geom.mtp_is_moe and geom.mtp_n_layers else None,
                "params": geom.mtp,
            },
            "experts_layout_version": LAYOUT_VERSION,
            "experts": {
                "section": "experts", "layout_section": "experts.layout", "layout_version": LAYOUT_VERSION,
                "n_layers": geom.n_expert_layers, "target_layers": geom.moe_weight_layers,
                "mtp_layers": [s["layer"] for s in geom.expert_layers if s["kind"] == "mtp"],
                "n_expert": geom.n_expert, "blob_bytes": geom.blob_bytes, "bytes": plan.expert_total_bytes,
                "source_manifest_sha256": manifest,
                "source_name_template": {
                    "target": "layers.{layer}.experts.{expert}.{field}",
                    "mtp": "mtp_layers.{layer}.experts.{expert}.{field}",
                },
            },
            "gguf": {
                "section": "gguf", "tensor_count": plan.gguf_tensor_count, "bytes": gguf_bytes,
                "shape_order": "GGUF order: dimension 0 varies fastest (reversed from safetensors shape)",
                "bytes_as_stored": trunk == "bf16", "metadata": "meta.gguf_kv",
            },
            "gguf_kv": kv,
            "tensors": tensors_meta,
            "trunk": trunk_metadata(plan, trunk),
            "layers": geom.weight_layer_map(),
            "vision": vision_meta,
            "tokenizer": {
                "mode": "tekken", "version": info["version"], "vocab_size": info["total"],
                "n_special_tokens": info["n_special"],
                "sections": tok_sections,
                "chat_template_source": template_source,
                "note": "tokenizer/tekken.json is the authoritative raw Tekken v15 file; vocab.json and "
                        "token_type.json are derived byte-level compatibility files; no merges.txt is written "
                        "(Tekken ranks define merges); the engine tokenizer reads tokenizer/tekken.json and "
                        "tokenizer/tokenizer.json (model/pre 'tekken', pre_pattern), and chat_template.jinja when "
                        "present",
            },
        }
        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        w.add_bytes("meta", meta_bytes)
        job.report("meta", len(meta_bytes), 0.0)
        w.close()
        ok = True
    finally:
        pool.close()
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, "
          f"{time.time() - job.t0:.1f} s -> {out}", flush=True)
    if verify_after:
        bad = verify_pack(out, checkpoint, chat_template=chat_template)
        if bad:
            for b in bad[:20]:
                print("MISMATCH", b)
            raise ConvertError(f"verify failed with {len(bad)} mismatches")
        print("verify: OK", flush=True)
    return out


def _compare_ranges(pool: FilePool, path_a: str, off_a: int, path_b: str, off_b: int, size: int):
    """Compare and hash two ranges chunkwise; returns (equal, sha_a, sha_b)."""
    ha, hb = hashlib.sha256(), hashlib.sha256()
    left, pa, pb, equal = size, off_a, off_b, True
    while left > 0:
        n = min(COPY_CHUNK, left)
        a = pool.read(path_a, pa, n)
        b = pool.read(path_b, pb, n)
        ha.update(a)
        hb.update(b)
        if equal and a != b:
            equal = False
        pa += n
        pb += n
        left -= n
    return equal, ha.hexdigest(), hb.hexdigest()


def trunk_metadata(plan: Plan, trunk: str) -> dict:
    """meta.trunk for a bf16 or mxfp8 pack; build_pack and verify_pack share it."""
    if trunk == "bf16":
        return {"format": "bf16"}
    items = [it for it in plan.gguf_items if it["kind"] == "mxfp8"]
    return {
        "format": "mxfp8_block32", "group_size": MXFP8_GROUP, "code_type": "F8_E4M3", "scale_type": "UE8M0",
        "matrices": len(items),
        "source_pairs": plan.mxfp8_pairs_count,
        "derived_matrices": plan.mxfp8_derived_count,
        "derived_gdp_projections": plan.mxfp8_derived_gdp,
        "derived_head": plan.mxfp8_derived_head,
        "source_tensors": sum(2 if it["scale_source"] == "qscale" else 1 for it in items),
        "source_bytes": plan.mxfp8_source_bytes, "packed_bytes": plan.mxfp8_packed_bytes,
        "formula": "scaled = clamp(weight_bf16 / qscale_f32, -448, 448); code = float8_e4m3fn RNE; "
                   "scale = exponent byte of qscale_f32 ((bits >> 23) & 0xff)",
        "derived_rule": MXFP8_DERIVED_RULE,
        "derived_matrices_note": "the 32 GDP layers' wq/wk/wv/wo_gate/wo and the untied output.weight have no "
                                 "source qscale_weight; their UE8M0 scales are derived per 32 values",
        "reference": "Mistral5-NemoChonk-Preview quantize_weight_to_mxfp8 / mxfp8_scale_exponents",
        "activation": "unquantized (the engine dequantizes the weight and keeps fp32 activations)",
    }


def verify_pack(pack_path, checkpoint: str, chat_template: str | None = None, verbose: bool = True,
                trunk: str | None = None) -> list[str]:
    """Re-read a pack and its checkpoint; returns the list of mismatches (empty when the pack is good)."""
    pack = Path(pack_path)
    bad: list[str] = []
    try:
        ck = Checkpoint(checkpoint)
        info = parse_tekken(ck)
    except ConvertError as e:
        return [str(e)]
    if not pack.is_file():
        return [f"missing pack: {pack}"]
    mf = ModelFile(str(pack))
    try:
        meta = json.loads(mf.read("meta"))
    except Exception as e:
        return [f"{pack}: bad meta: {e}"]
    meta_trunk = (meta.get("trunk") or {}).get("format", "bf16")
    if trunk is not None and not (trunk == meta_trunk or (trunk == "mxfp8" and meta_trunk == "mxfp8_block32")):
        return [f"meta.trunk.format is {meta_trunk!r}, the command expects {trunk!r}"]
    try:
        plan = Plan(ck, trunk="mxfp8" if meta_trunk == "mxfp8_block32" else meta_trunk)
    except ConvertError as e:
        return [str(e)]
    # section hashes for the small sections
    for sec in ("meta", "experts.layout", "vision/mmproj", "tokenizer/tekken.json", "tokenizer/vocab.json",
                "tokenizer/token_type.json", "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"):
        if sec in mf.sections and not mf.verify(sec):
            bad.append(f"section {sec}: its bytes do not match the SHA-256 in the pack header")
    if meta.get("arch") != ARCH:
        bad.append(f"meta.arch is {meta.get('arch')!r}, expected {ARCH!r}")
    if meta.get("format") != "halo" or meta.get("version") != 2:
        bad.append(f"meta format/version is {meta.get('format')}/{meta.get('version')}")
    name = meta.get("name") or ""
    if not name:
        bad.append("meta.name is empty")
    if meta.get("params") != ck.params:
        bad.append("meta.params differs from params.json")
    if meta.get("params_sha256") != sha256_file(ck.dir / "params.json"):
        bad.append("meta.params_sha256 differs from params.json")
    if meta.get("experts_layout_version") != LAYOUT_VERSION:
        bad.append(f"meta.experts_layout_version is {meta.get('experts_layout_version')}, expected {LAYOUT_VERSION}")
    # sources: shard paths, sizes, sha256 (re-hash) and aux files
    want_sources = meta_sources(ck, ck.shard_hashes(verbose=False))
    got_sources = meta.get("sources") or []
    gmap = {s.get("path"): s for s in got_sources if isinstance(s, dict)}
    for wsrc in want_sources:
        g = gmap.get(wsrc["path"])
        if g is None:
            bad.append(f"meta.sources missing {wsrc['path']}")
        elif (g.get("size"), g.get("sha256"), g.get("role")) != (wsrc["size"], wsrc["sha256"], wsrc["role"]):
            bad.append(f"meta.sources[{wsrc['path']}]: size/sha256/role mismatch")
    extra_src = set(gmap) - {s["path"] for s in want_sources}
    if extra_src:
        bad.append(f"meta.sources has unexpected files: {sorted(extra_src)}")
    # license / mtp / vision / layers metadata
    lic = meta.get("license") or {}
    if lic.get("name") != ck.license_name:
        bad.append(f"meta.license.name {lic.get('name')!r} != {ck.license_name!r}")
    if ck.license_path.is_file():
        if lic.get("text") != ck.license_path.read_text(encoding="utf-8", errors="replace"):
            bad.append("meta.license.text differs from LICENSE.md")
        if lic.get("sha256") != sha256_file(ck.license_path):
            bad.append("meta.license.sha256 differs from LICENSE.md")
    mtp = meta.get("mtp") or {}
    geom = plan.geom
    if (mtp.get("n_layers"), mtp.get("depth"), mtp.get("is_moe"), mtp.get("shortcut_moe")) != \
            (geom.mtp_n_layers, int(geom.mtp.get("depth", 0)) if geom.mtp else 0, geom.mtp_is_moe,
             geom.mtp.get("shortcut_moe")):
        bad.append("meta.mtp disagrees with params.mtp")
    if meta.get("layers") != geom.weight_layer_map():
        bad.append("meta.layers differs from the computed weight-layer map")
    vis = meta.get("vision") or {}
    vision_packed = bool(vis.get("packed"))
    if not vision_packed and (vis.get("packed"), vis.get("skipped_tensors"), vis.get("skipped_bytes")) != \
            (False, len(plan.vision_tensors), plan.vision_bytes):
        bad.append("meta.vision skipped count/bytes differ from the checkpoint")
    # gguf_kv, using the template bytes the pack carries so verify works without mistral_common
    pack_tpl = mf.read("tokenizer/chat_template.jinja") if "tokenizer/chat_template.jinja" in mf.sections else None
    tpl_text = pack_tpl.decode("utf-8") if pack_tpl is not None else None
    want_kv = build_kv(ck, geom, name, info, tpl_text, geom.blob_bytes, geom.n_expert_layers,
                       vision_packed=vision_packed, trunk=meta_trunk)
    got_kv = meta.get("gguf_kv") or {}
    for k in sorted(set(want_kv) | set(got_kv)):
        if want_kv.get(k) != got_kv.get(k):
            bad.append(f"meta.gguf_kv[{k}] differs from the expected value")
    # tokenizer files
    if "tokenizer/tekken.json" not in mf.sections:
        bad.append("missing tokenizer/tekken.json")
    else:
        if mf.read("tokenizer/tekken.json") != ck.tekken_path.read_bytes():
            bad.append("tokenizer/tekken.json differs from the source tekken.json")
    want_assets = tokenizer_assets(ck, info, pack_tpl)
    for fname in ("vocab.json", "token_type.json", "tokenizer.json"):
        sec = "tokenizer/" + fname
        if sec not in mf.sections:
            bad.append(f"missing {sec}")
        elif mf.read(sec) != want_assets[fname]:
            bad.append(f"{sec} differs from the file derived from tekken.json")
    if pack_tpl is not None:
        tok_meta = meta.get("tokenizer") or {}
        if chat_template is not None:
            tp = Path(chat_template)
            if not tp.is_file():
                bad.append(f"missing --chat-template {tp}")
            elif mf.read("tokenizer/chat_template.jinja") != tp.read_bytes():
                bad.append("tokenizer/chat_template.jinja differs from --chat-template")
        elif tok_meta.get("chat_template_source") == "mistral_common":
            auto = generate_chat_template_from_tekken(info)
            if auto is not None and auto != pack_tpl:
                bad.append("tokenizer/chat_template.jinja differs from mistral_common's generated template")
    tok_meta = meta.get("tokenizer") or {}
    secs_meta = tok_meta.get("sections") or {}
    for sec, desc in secs_meta.items():
        if sec not in mf.sections:
            bad.append(f"meta.tokenizer.sections names missing section {sec}")
        else:
            data = mf.read(sec)
            if desc.get("bytes") != len(data) or desc.get("sha256") != sha256_bytes(data):
                bad.append(f"meta.tokenizer.sections[{sec}] size/sha256 mismatch")
    for sec in mf.names():
        if sec.startswith("tokenizer/") and sec not in secs_meta:
            bad.append(f"unexpected tokenizer section {sec}")
    # gguf tensors against source
    base_off, gguf_size = mf.section("gguf")
    gmeta = meta.get("gguf") or {}
    if (gmeta.get("section"), gmeta.get("tensor_count")) != ("gguf", plan.gguf_tensor_count):
        bad.append("meta.gguf section/tensor_count differs")
    if gmeta.get("bytes") != plan.total_gguf_bytes:
        bad.append(f"meta.gguf.bytes {gmeta.get('bytes')} != {plan.total_gguf_bytes}")
    tm = meta.get("tensors") or {}
    want_names = set()
    for it in plan.gguf_items:
        want_names.add(it["name"])
        if it["kind"] == "mxfp8":
            want_names.add(it["qscale_name"])
    if set(tm) != want_names:
        miss = sorted(want_names - set(tm))
        extra = sorted(set(tm) - want_names)
        if miss:
            bad.append(f"meta.tensors misses {len(miss)} tensors: {miss[:3]}")
        if extra:
            bad.append(f"meta.tensors has {len(extra)} unexpected tensors: {extra[:3]}")
    tr = meta.get("trunk") or {}
    exp_trunk = trunk_metadata(plan, "bf16" if meta_trunk == "bf16" else "mxfp8")
    if meta_trunk == "bf16":
        if tr.get("format") != "bf16":
            bad.append(f"meta.trunk.format is {tr.get('format')!r}, expected 'bf16'")
    else:
        for k, v in exp_trunk.items():
            if tr.get(k) != v:
                bad.append(f"meta.trunk[{k}] differs from the expected value")
    pool = FilePool()
    try:
        if verbose:
            print(f"verify: {plan.gguf_tensor_count} gguf tensors ...", flush=True)
        for it in plan.gguf_items:
            if it["kind"] == "copy":
                t = it["source"]
                e = tm.get(t.name)
                if e is None:
                    continue
                type_name, type_id = it["type"]
                want_const = (type_name, type_id, it["shape"], it["bytes"], t.shard, t.offset)
                got_const = (e.get("type"), e.get("type_id"), e.get("shape"), e.get("bytes"),
                             e.get("source"), e.get("source_offset"))
                if want_const != got_const:
                    bad.append(f"{t.name}: meta record {got_const} != expected {want_const}")
                    continue
                off = int(e["offset"])
                if off % TENSOR_ALIGN or off + t.size > gguf_size:
                    bad.append(f"{t.name}: offset {off} misaligned or past the gguf section")
                    continue
                equal, src_h, pack_h = _compare_ranges(pool, str(t.path), t.offset, str(pack), base_off + off, t.size)
                if not equal:
                    bad.append(f"{t.name}: pack bytes differ from the source safetensors tensor")
                elif src_h != e.get("source_sha256"):
                    bad.append(f"{t.name}: source_sha256 {e.get('source_sha256')} != {src_h}")
                elif pack_h != src_h:
                    bad.append(f"{t.name}: pack SHA-256 differs from the source")
            elif it["scale_source"] == "qscale":
                w, q = it["source"], it["qscale_source"]
                wb = pool.read(str(w.path), w.offset, w.size)
                qb = pool.read(str(q.path), q.offset, q.size)
                if len(wb) != w.size or len(qb) != q.size:
                    bad.append(f"{w.name}: short read from the source shard")
                    continue
                try:
                    codes, scales = quantize_mxfp8_block32(wb, qb, it["shape"])
                except ConvertError as e:
                    bad.append(f"{w.name}: MXFP8 quantization failed: {e}")
                    continue
                wha, qha = sha256_bytes(wb), sha256_bytes(qb)
                for name, data, want_type, want_id, shape, src, src_h in (
                        (w.name, codes, "F8_E4M3", 44, w.shape_gguf(), w, wha),
                        (q.name, scales, "I8", 24, q.shape_gguf(), q, qha)):
                    e = tm.get(name)
                    if e is None:
                        continue
                    got = (e.get("type"), e.get("type_id"), e.get("shape"), e.get("bytes"),
                           e.get("source"), e.get("source_offset"), e.get("source_sha256"))
                    want = (want_type, want_id, shape, len(data), src.shard, src.offset, src_h)
                    if got != want:
                        bad.append(f"{name}: meta record {got[:4]} differs from expected {want[:4]}")
                        continue
                    off = int(e["offset"])
                    if off % TENSOR_ALIGN or off + len(data) > gguf_size:
                        bad.append(f"{name}: offset {off} misaligned or past the gguf section")
                        continue
                    got_bytes = pool.read(str(pack), base_off + off, len(data))
                    if got_bytes != data:
                        bad.append(f"{name}: pack bytes differ from the reference MXFP8 conversion")
                    if name == w.name:
                        if e.get("format") != "mxfp8_block32" or e.get("scale_tensor") != q.name \
                                or e.get("scale_source") != "qscale":
                            bad.append(f"{name}: mxfp8 metadata fields differ")
                        if e.get("scale_source_sha256") != qha or e.get("source_type") != "BF16" \
                                or e.get("source_bytes") != w.size or e.get("group_size") != MXFP8_GROUP:
                            bad.append(f"{name}: mxfp8 source metadata differs")
                    else:
                        if e.get("format") != "mxfp8_block32_scales" or e.get("encoding") != "ue8m0_u8" \
                                or e.get("weight_tensor") != w.name or e.get("source_type") != "F32" \
                                or e.get("source_bytes") != q.size or e.get("group_size") != MXFP8_GROUP \
                                or e.get("scale_source") != "qscale":
                            bad.append(f"{name}: mxfp8 scale metadata differs")
            else:
                w = it["source"]
                rows, cols = it["shape"]
                qname = it["qscale_name"]
                qshape = [cols // MXFP8_GROUP, rows]
                ew, eq = tm.get(w.name), tm.get(qname)
                if ew is None or eq is None:
                    continue
                codes_off, scales_off = int(ew.get("offset", -1)), int(eq.get("offset", -1))
                geom_bad = False
                if codes_off < 0 or codes_off % TENSOR_ALIGN or codes_off + it["code_bytes"] > gguf_size:
                    bad.append(f"{w.name}: offset {codes_off} misaligned or past the gguf section")
                    geom_bad = True
                if scales_off < 0 or scales_off % TENSOR_ALIGN or scales_off + it["scale_bytes"] > gguf_size:
                    bad.append(f"{qname}: offset {scales_off} misaligned or past the gguf section")
                    geom_bad = True
                if geom_bad:
                    continue
                scale_buf = bytearray()
                wsha_h = hashlib.sha256()
                n_codes, equal = 0, True
                try:
                    for chunk in iter_derived_mxfp8_codes(pool, w, it["shape"], scale_buf, wsha_h):
                        got = pool.read(str(pack), base_off + codes_off + n_codes, len(chunk))
                        if got != chunk:
                            equal = False
                        n_codes += len(chunk)
                except ConvertError as e:
                    bad.append(f"{w.name}: derived MXFP8 quantization failed: {e}")
                    continue
                if n_codes != it["code_bytes"]:
                    bad.append(f"{w.name}: derived codes {n_codes} bytes, expected {it['code_bytes']}")
                elif not equal:
                    bad.append(f"{w.name}: pack bytes differ from the reference derived MXFP8 conversion")
                scales = bytes(scale_buf)
                wsha = wsha_h.hexdigest()
                if len(scales) != it["scale_bytes"]:
                    bad.append(f"{qname}: derived scales {len(scales)} bytes, expected {it['scale_bytes']}")
                elif pool.read(str(pack), base_off + scales_off, len(scales)) != scales:
                    bad.append(f"{qname}: pack bytes differ from the reference derived UE8M0 scales")
                want_w = ("F8_E4M3", 44, w.shape_gguf(), it["code_bytes"], w.shard, w.offset, wsha)
                got_w = (ew.get("type"), ew.get("type_id"), ew.get("shape"), ew.get("bytes"),
                         ew.get("source"), ew.get("source_offset"), ew.get("source_sha256"))
                if got_w != want_w:
                    bad.append(f"{w.name}: meta record {got_w[:4]} differs from expected {want_w[:4]}")
                want_s = ("I8", 24, qshape, it["scale_bytes"], w.shard, w.offset, wsha)
                got_s = (eq.get("type"), eq.get("type_id"), eq.get("shape"), eq.get("bytes"),
                         eq.get("source"), eq.get("source_offset"), eq.get("source_sha256"))
                if got_s != want_s:
                    bad.append(f"{qname}: meta record {got_s[:4]} differs from expected {want_s[:4]}")
                if (ew.get("format") != "mxfp8_block32" or ew.get("scale_tensor") != qname or
                        ew.get("scale_source") != "derived" or ew.get("scale_rule") != MXFP8_DERIVED_RULE or
                        ew.get("source_type") != "BF16" or ew.get("source_bytes") != w.size or
                        ew.get("group_size") != MXFP8_GROUP):
                    bad.append(f"{w.name}: derived mxfp8 metadata fields differ")
                if (eq.get("format") != "mxfp8_block32_scales" or eq.get("encoding") != "ue8m0_u8" or
                        eq.get("weight_tensor") != w.name or eq.get("source_type") != "BF16" or
                        eq.get("source_bytes") != w.size or eq.get("group_size") != MXFP8_GROUP or
                        eq.get("scale_source") != "derived" or eq.get("scale_rule") != MXFP8_DERIVED_RULE):
                    bad.append(f"{qname}: derived mxfp8 scale metadata differs")
        # vision/mmproj section
        if vision_packed:
            if "vision/mmproj" not in mf.sections:
                bad.append("meta.vision.packed is true but vision/mmproj is missing")
            elif plan.vision_hparams is None:
                bad.append("meta.vision.packed is true but params.json has no vision_encoder")
            else:
                voff, vsize = mf.section("vision/mmproj")
                if vis.get("bytes") != vsize or vis.get("tensor_count") != len(plan.vision_tensors):
                    bad.append("meta.vision bytes/tensor_count differ from the section")
                try:
                    head = pool.read(str(pack), voff, min(vsize, 4 << 20))
                    vkv, vtens, data_off = parse_vision_gguf_head(head)
                except (ConvertError, struct.error, IndexError) as e:
                    bad.append(f"vision/mmproj header: {e}")
                    vkv, vtens, data_off = None, None, 0
                if vkv is not None:
                    hp = plan.vision_hparams
                    want_kv_v = {"general.architecture": "clip", "clip.projector_type": VISION_PROJECTOR,
                                 "clip.vision.image_size": hp["image_size"], "clip.vision.patch_size": hp["patch_size"],
                                 "clip.vision.embedding_length": hp["embedding_length"],
                                 "clip.vision.feed_forward_length": hp["feed_forward_length"],
                                 "clip.vision.block_count": hp["block_count"],
                                 "clip.vision.attention.head_count": hp["attention_head_count"],
                                 "clip.vision.spatial_merge_size": hp["spatial_merge_size"],
                                 "clip.vision.projection_dim": hp["projection_dim"],
                                 "clip.vision.rope_theta": hp["rope_theta"],
                                 "clip.projector.gelu_tanh_approximate": hp["gelu_tanh_approximate"]}
                    for k, v in want_kv_v.items():
                        if vkv.get(k) != v:
                            bad.append(f"vision/mmproj metadata {k} is {vkv.get(k)!r}, expected {v!r}")
                    if abs(vkv.get("clip.vision.attention.layer_norm_epsilon", -1) - hp["layer_norm_epsilon"]) > 1e-9:
                        bad.append("vision/mmproj layer_norm_epsilon differs")
                    for key, want in (("clip.vision.image_mean", (0.48145466, 0.4578275, 0.40821073)),
                                      ("clip.vision.image_std", (0.26862954, 0.26130258, 0.27577711))):
                        got = vkv.get(key)
                        if not isinstance(got, list) or len(got) != 3 or any(abs(got[i] - want[i]) > 1e-6 for i in range(3)):
                            bad.append(f"vision/mmproj metadata {key} differs")
                    vmeta = vis.get("tensors") or {}
                    vt_map = {x["name"]: x for x in vtens}
                    if len(vt_map) != len(vtens) or set(vt_map) != set(vmeta):
                        bad.append("vision/mmproj tensor table names differ from meta.vision.tensors")
                    for t in plan.vision_tensors:
                        e = vmeta.get(t.name)
                        vt = vt_map.get(t.name)
                        if e is None or vt is None:
                            continue
                        shape = t.shape_gguf()
                        if (vt.get("type_id"), vt.get("shape")) != (30, shape):
                            bad.append(f"vision tensor {t.name}: header type/shape differs")
                            continue
                        off = vt.get("offset")
                        abs_off = data_off + off
                        if off % VISION_GGUF_ALIGN or abs_off + t.size > vsize:
                            bad.append(f"vision tensor {t.name}: offset {off} misaligned or past the section")
                            continue
                        got_rec = (e.get("type"), e.get("type_id"), e.get("shape"), e.get("bytes"),
                                   e.get("offset"), e.get("source"), e.get("source_offset"))
                        want_rec = ("BF16", 30, shape, t.size, off, t.shard, t.offset)
                        if got_rec != want_rec:
                            bad.append(f"vision tensor {t.name}: meta record differs")
                        equal, src_h, pack_h = _compare_ranges(pool, str(t.path), t.offset, str(pack), voff + abs_off,
                                                               t.size)
                        if not equal:
                            bad.append(f"vision tensor {t.name}: pack bytes differ from the source safetensors tensor")
                        elif src_h != e.get("source_sha256"):
                            bad.append(f"vision tensor {t.name}: source_sha256 differs")
        elif vis.get("packed"):
            bad.append("meta.vision.packed has an unexpected value")

        # experts layout and blobs
        if "experts.layout" not in mf.sections or "experts" not in mf.sections:
            bad.append("missing experts or experts.layout section")
        else:
            try:
                layout = json.loads(mf.read("experts.layout"))
            except Exception as e:
                bad.append(f"experts.layout is not JSON: {e}")
                layout = None
            if layout is not None:
                exp_layout = plan.layout
                for key in ("version", "section", "format", "n_layers", "n_expert", "blob_bytes", "total_bytes",
                            "expert_order", "field_order", "source_name_template", "target_layers", "mtp_layers",
                            "byte_order", "manifest_algorithm"):
                    if layout.get(key) != exp_layout.get(key):
                        bad.append(f"experts.layout[{key}] differs from the expected layout")
                got_layers = layout.get("layers") or []
                if len(got_layers) != len(exp_layout["layers"]):
                    bad.append(f"experts.layout has {len(got_layers)} layers, expected {len(exp_layout['layers'])}")
                exp_off, exp_size = mf.section("experts")
                if exp_size != plan.expert_total_bytes:
                    bad.append(f"experts section is {exp_size} bytes, expected {plan.expert_total_bytes}")
                if verbose:
                    print(f"verify: experts {geom.n_expert_layers} layers x {geom.n_expert} ...", flush=True)
                for spec in geom.expert_layers:
                    le = spec["layout_entry"]
                    gl = got_layers[spec["ordinal"]] if spec["ordinal"] < len(got_layers) else None
                    if gl is None:
                        continue
                    for key in ("ordinal", "kind", "layer", "sublayer", "experts_prefix", "experts_count",
                                "offset", "bytes", "expert_offset_stride"):
                        if gl.get(key) != le.get(key):
                            bad.append(f"experts.layout layer {spec['ordinal']} [{key}] differs")
                    hs = [hashlib.sha256() for _ in range(geom.n_expert * 4)]
                    layer_base = exp_off + le["offset"]
                    for e in range(geom.n_expert):
                        ts = spec["experts"][e]
                        pack_blob = pool.read(str(pack), layer_base + e * geom.blob_bytes, geom.blob_bytes)
                        if spec["contiguous"][e]:
                            src_blob = pool.read(str(ts[0].path), ts[0].offset, geom.blob_bytes)
                            pos = 0
                            for j, ft in enumerate(ts):
                                hs[e * 4 + j].update(memoryview(src_blob)[pos:pos + ft.size])
                                pos += ft.size
                        else:
                            parts = []
                            for j, ft in enumerate(ts):
                                b = pool.read(str(ft.path), ft.offset, ft.size)
                                hs[e * 4 + j].update(b)
                                parts.append(b)
                            src_blob = b"".join(parts)
                        if pack_blob != src_blob:
                            bad.append(f"experts layer {spec['ordinal']} expert {e}: blob bytes differ from the "
                                       "source tensors")
                        if len(bad) > 200:
                            break
                    lines = []
                    for e in range(geom.n_expert):
                        for j, field in enumerate(EXPERT_FIELDS):
                            lines.append(f"{spec['prefix']}.{e}.{field} {hs[e * 4 + j].hexdigest()}\n")
                    got_manifest = gl.get("source_manifest_sha256")
                    want_manifest = sha256_bytes("".join(lines).encode("utf-8"))
                    le["source_manifest_sha256"] = want_manifest
                    if got_manifest != want_manifest:
                        bad.append(f"experts.layout layer {spec['ordinal']} source_manifest_sha256 mismatch")
                em = meta.get("experts") or {}
                want_manifest = overall_manifest(plan)
                if em.get("source_manifest_sha256") != want_manifest:
                    bad.append("meta.experts.source_manifest_sha256 mismatch")
                for key in ("n_layers", "n_expert", "blob_bytes", "bytes", "target_layers", "mtp_layers"):
                    want_v = {"n_layers": geom.n_expert_layers, "n_expert": geom.n_expert,
                              "blob_bytes": geom.blob_bytes, "bytes": plan.expert_total_bytes,
                              "target_layers": geom.moe_weight_layers,
                              "mtp_layers": [s["layer"] for s in geom.expert_layers if s["kind"] == "mtp"]}[key]
                    if em.get(key) != want_v:
                        bad.append(f"meta.experts[{key}] differs")
                # update expected layout manifests so the full JSON comparison is meaningful
                for spec in geom.expert_layers:
                    exp_layout["layers"][spec["ordinal"]]["source_manifest_sha256"] = \
                        spec["layout_entry"]["source_manifest_sha256"]
                if not bad and layout != exp_layout:
                    # per-layer manifests were filled above, compare again in full
                    for i, (gl, el) in enumerate(zip(got_layers, exp_layout["layers"])):
                        if gl != el:
                            bad.append(f"experts.layout layer {i} differs from the expected entry")
                            break
    finally:
        pool.close()
    if verbose:
        print(f"verify: {len(bad)} mismatches", flush=True)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, metavar="DIR", help="directory of the consolidated safetensors "
                    "shards, index, params.json and tekken.json")
    ap.add_argument("--out", metavar="PACK.halo", help="write the .halo pack here")
    ap.add_argument("--verify", nargs="?", const="", metavar="PACK", help="verify PACK against the checkpoint and "
                    "exit; with --out and no value, verify the pack just written")
    ap.add_argument("--name", default=DEFAULT_NAME, help=f"model name (default: {DEFAULT_NAME})")
    ap.add_argument("--chat-template", metavar="FILE", help="write this chat template as tokenizer/chat_template.jinja")
    ap.add_argument("--vision", action="store_true", help="pack the Pixtral vision encoder as the vision/mmproj "
                    "section (a GGUF clip projector); off: text-only pack")
    ap.add_argument("--trunk", choices=("bf16", "mxfp8"), default=None,
                    help="trunk weight format: bf16 (default, bytes as stored) or mxfp8 (quantize the 112 "
                         "qscale_weight pairs plus the 32 GDP layers' wq/wk/wv/wo_gate/wo and the untied output "
                         "head to E4M3 block-32 with UE8M0 scales; derived scales are the smallest power of two "
                         "keeping max <= 448 per 32 values)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args(argv)
    if a.verify and a.out:
        die("--verify PACK and --out PACK together are ambiguous; run convert and verify separately")
    try:
        if a.verify:
            bad = verify_pack(a.verify, a.checkpoint, chat_template=a.chat_template, trunk=a.trunk)
            for b in bad[:30]:
                print("MISMATCH", b)
            if len(bad) > 30:
                print(f"... and {len(bad) - 30} more mismatches")
            print(f"verify: {'OK' if not bad else 'FAIL'} ({len(bad)} mismatches)")
            return 0 if not bad else 1
        if not a.out:
            die("--out is required (or use --verify PACK)")
        build_pack(a.checkpoint, a.out, name=a.name, chat_template=a.chat_template, force=a.force,
                   vision=a.vision, verify_after=(a.verify == ""), trunk=a.trunk or "bf16")
        return 0
    except ConvertError as e:
        die(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
