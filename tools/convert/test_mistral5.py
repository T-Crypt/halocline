"""Tests for tools/convert/mistral5.py on small synthetic safetensors checkpoints.

    python3 -m unittest discover -s tools/convert -p 'test_mistral5.py'
    python3 tools/convert/test_mistral5.py

Covered: expert blob packing and byte order (contiguous and non-contiguous source tensors), experts.layout JSON,
meta and gguf_kv, GGUF tensor table/bytes/round-trip reading, tokenizer derivation from tekken.json, chat template
copy, converter verify mode, corruption detection, truncation/model errors, determinism, the real 3,342,336-byte
blob geometry, and the real hybrid pattern weight-layer map.
"""
import base64
import copy
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mistral5 as M  # noqa: E402
from model_file import ModelFile, TENSOR_ALIGN, check_pack  # noqa: E402

PATTERN = "M-M*EME"
TARGET_WEIGHT_LAYERS = [3, 5]
EXPERT_FIELDS = M.EXPERT_FIELDS
HIDDEN, LATENT = 64, 32
EXPERT_SHAPES = {
    "w1.weight": (HIDDEN, LATENT // 2),
    "w1.weight_scale": (HIDDEN, LATENT // 32),
    "w2.weight": (LATENT, HIDDEN // 2),
    "w2.weight_scale": (LATENT, HIDDEN // 32),
}
BLOB = sum(EXPERT_SHAPES[f][0] * EXPERT_SHAPES[f][1] for f in EXPERT_FIELDS)


def params_dict(pattern=PATTERN):
    return {
        "dim": 64, "n_layers": len(pattern), "head_dim": 16, "hidden_dim": 128, "n_heads": 4,
        "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": 8,
        "tied_embeddings": False, "max_position_embeddings": 1024,
        "dsa": {"topk": 8, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "match_nope": True,
                "ssmax_scaling": False, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "num_experts": 2, "num_experts_per_tok": 1,
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16,
                "expert_hidden_dim": HIDDEN, "num_shared_experts": 1,
                "expert_latent_dim": LATENT, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score"},
        "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "nope": "nope", "shortcut_moe": True,
                "norm_strategy": "megatron", "target_activation_layers": "-1",
                "dsa": {"topk": 8, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6,
                        "fp8_indexer": True, "fp8_kv_cache": False}},
        "hybrid_layer_pattern": pattern,
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 4,
                "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False,
                                        "write_init_scale": 0.01,
                                        "retention": {"init": 0.999, "max_forget": 0.1}}},
        "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True,
                         "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": True, "block_size_out": 1,
                         "block_size_in": 32, "quantize_kv_a": False, "qformat_act": "fp8_e4m3",
                         "quantize_attn_projections": True, "quantize_indexer_q_projection": True},
        "vision_encoder": {"image_token_id": 10, "spatial_merge_size": 2},
    }


def tekken_dict(n_special=4):
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[THINK]", "is_control": False},
    ][:n_special]
    vocab_raw = [b"a", b"b", b"ab", b"\xc3\xa9"]
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(b).decode("ascii"), "token_str": b.decode("utf-8", "replace")}
        for i, b in enumerate(vocab_raw[:4])
    ]
    return {
        "config": {
            "pattern": r"\s+|\p{L}+",
            "num_vocab_tokens": n_special + len(vocab),
            "default_vocab_size": n_special + len(vocab),
            "default_num_special_tokens": n_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high",
                                 "values": ["low", "high", "max"]},
            "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
        },
    }


def bf16_tensor(shape, seed=0):
    """BF16 bytes (and exact float32 values) for a shape."""
    n = 1
    for d in shape:
        n *= d
    base = np.array([0.0, 0.5, 1.0, -2.0, 3.25, -0.125], dtype=np.float32)
    vals = np.resize(base, n)
    if seed:
        vals = np.resize(np.roll(base, seed), n)
    u = (vals.view(np.uint32) >> 16).astype("<u2")
    return u.tobytes(), vals


def f32_tensor(shape, seed=0):
    n = 1
    for d in shape:
        n *= d
    base = np.array([0.0, 0.25, 1.5, -3.0, 7.75], dtype=np.float32)
    vals = np.resize(np.roll(base, seed), n)
    return vals.astype("<f4").tobytes(), vals


def qscale_tensor(shape, seed=0):
    """F32 power-of-two block scales, as the real checkpoint stores in qscale_weight."""
    n = 1
    for d in shape:
        n *= d
    base = np.array([0.25, 0.5, 1.0, 0.125, 2.0], dtype=np.float32)
    vals = np.resize(np.roll(base, seed), n).astype("<f4")
    return vals.tobytes(), vals


def expert_raw(prefix, expert, field_idx, shape):
    n = shape[0] * shape[1]
    ptag = {"layers.3": 5, "layers.5": 11, "mtp_layers.0": 17}[prefix]
    tag = (ptag + field_idx * 53 + expert * 19) & 0xFF
    return bytes([tag]) * n


def write_safetensors(path: Path, tensors: list[tuple[str, str, list, bytes]]):
    head, blobs, off = {}, [], 0
    for name, dtype, shape, raw in tensors:
        head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(head, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(hb).to_bytes(8, "little") + hb + b"".join(blobs))


class Fixture:
    """A tiny synthetic Mistral 5 checkpoint with 2 shards, 2 MoE target layers, MTP, dense and vision tensors."""

    def __init__(self, d: Path):
        self.dir = d
        self.dir.mkdir(parents=True, exist_ok=True)
        self.params = params_dict()
        self.params_text = json.dumps(self.params, indent=2) + "\n"
        (self.dir / "params.json").write_text(self.params_text, encoding="utf-8")
        self.tekken = tekken_dict()
        (self.dir / "tekken.json").write_text(json.dumps(self.tekken), encoding="utf-8")
        (self.dir / "LICENSE.md").write_text("# Mistral 5 Ecosystem Open-Weight License\n\nTest license text.\n",
                                             encoding="utf-8")
        (self.dir / "README.md").write_text("---\nlicense: other\nlicense_name: "
                                            "mistral-5-ecosystem-open-weight-license\nlicense_link: LICENSE.md\n"
                                            "language:\n- en\n- fr\n"
                                            "---\n# card\n", encoding="utf-8")
        shard1: list[tuple[str, str, list, bytes]] = []
        shard2: list[tuple[str, str, list, bytes]] = []
        self.shard_names = ["consolidated-00001-of-00002.safetensors",
                            "consolidated-00002-of-00002.safetensors"]
        self.tensors: dict[str, tuple[str, str, list, bytes]] = {}

        def add(shard, name, dtype, shape, raw):
            shard.append((name, dtype, shape, raw))
            shard_name = self.shard_names[1] if shard is shard2 else self.shard_names[0]
            self.tensors[name] = (shard_name, dtype, list(shape), raw)

        def add_bf16(shard, name, shape, seed=0):
            raw, _ = bf16_tensor(shape, seed)
            add(shard, name, "BF16", shape, raw)

        def add_f32(shard, name, shape, seed=0):
            raw, _ = (qscale_tensor(shape, seed) if name.endswith(".qscale_weight") else f32_tensor(shape, seed))
            add(shard, name, "F32", shape, raw)

        # Global tensors (shard 2, like the real checkpoint).
        add_bf16(shard2, "tok_embeddings.weight", (8, 64), 1)
        add_bf16(shard2, "output.weight", (8, 64), 2)
        add_bf16(shard2, "norm.weight", (64,), 3)
        add_bf16(shard2, "wide_residual_readout.read_logit", (3,), 4)
        add_bf16(shard2, "mtp_linear.weight", (64, 128), 5)
        add_f32(shard2, "mtp_linear.qscale_weight", (64, 4), 6)
        add_bf16(shard2, "mtp_norm.weight", (64,), 7)
        add_bf16(shard2, "mtp_norm_e.weight", (64,), 8)
        add_bf16(shard2, "mtp_norm_h.weight", (64,), 9)
        # Layer 0 GDP attention.
        add_bf16(shard1, "layers.0.attention.wq.weight", (64, 64))
        add_bf16(shard1, "layers.0.attention.decay.A_log", (2,))
        add_bf16(shard1, "layers.0.attention_connection.reader.read_logit", (3,))
        # Layer 1 dense FFN.
        add_bf16(shard1, "layers.1.ffn.ffn.w1.weight", (128, 64))
        add_f32(shard1, "layers.1.ffn.ffn.w1.qscale_weight", (128, 2))
        add_bf16(shard1, "layers.1.ffn_norm.weight", (64,))
        # Layer 2 GDP attention.
        add_bf16(shard1, "layers.2.attention.wq.weight", (64, 64), 2)
        # Layer 3 sparse MQA + MoE FFN.
        add_bf16(shard1, "layers.3.attention.wq.weight", (64, 64), 3)
        add_f32(shard1, "layers.3.attention.wq.qscale_weight", (64, 2), 3)
        add_bf16(shard1, "layers.3.attention.indexer.wq_b.weight", (16, 64), 4)
        add_f32(shard1, "layers.3.attention.indexer.wq_b.qscale_weight", (16, 2), 4)
        add_bf16(shard1, "layers.3.gate.weight", (2, 64), 5)
        add_f32(shard1, "layers.3.router_biases", (2,), 5)
        add_bf16(shard1, "layers.3.shared_experts.w1.weight", (64, 64), 6)
        add_f32(shard1, "layers.3.shared_experts.w1.qscale_weight", (64, 2), 6)
        add_bf16(shard1, "layers.3.routed_expert_down_proj.weight", (32, 64), 7)
        add_bf16(shard1, "layers.3.routed_expert_up_proj.weight", (64, 32), 8)
        add_bf16(shard1, "layers.3.routed_expert_norm.weight", (32,), 9)
        add_bf16(shard1, "layers.3.shortcut_moe_pre_norm.weight", (64,), 10)
        add_bf16(shard1, "layers.3.shortcut_moe_reader.read_logit", (3,), 11)
        add_bf16(shard1, "layers.3.ffn_norm.weight", (64,), 12)
        # Layer 5 GDP attention + MoE FFN.
        add_bf16(shard1, "layers.5.attention.wq.weight", (64, 64), 4)
        add_bf16(shard1, "layers.5.gate.weight", (2, 64), 13)
        add_f32(shard1, "layers.5.router_biases", (2,), 13)
        add_bf16(shard1, "layers.5.shared_experts.w2.weight", (64, 64), 14)
        add_f32(shard1, "layers.5.shared_experts.w2.qscale_weight", (64, 2), 14)
        add_bf16(shard1, "layers.5.routed_expert_down_proj.weight", (32, 64), 15)
        add_bf16(shard1, "layers.5.routed_expert_up_proj.weight", (64, 32), 16)
        add_bf16(shard1, "layers.5.routed_expert_norm.weight", (32,), 17)
        add_bf16(shard1, "layers.5.shortcut_moe_pre_norm.weight", (64,), 18)
        add_bf16(shard1, "layers.5.ffn_norm.weight", (64,), 19)
        # MTP layer 0 non-expert tensors.
        add_bf16(shard2, "mtp_layers.0.attention.wq.weight", (64, 64), 21)
        add_f32(shard2, "mtp_layers.0.attention.wq.qscale_weight", (64, 2), 21)
        add_bf16(shard2, "mtp_layers.0.gate.weight", (2, 64), 22)
        add_f32(shard2, "mtp_layers.0.router_biases", (2,), 22)
        add_bf16(shard2, "mtp_layers.0.shared_experts.w1.weight", (64, 64), 23)
        add_f32(shard2, "mtp_layers.0.shared_experts.w1.qscale_weight", (64, 2), 23)
        add_bf16(shard2, "mtp_layers.0.routed_expert_down_proj.weight", (32, 64), 24)
        add_bf16(shard2, "mtp_layers.0.routed_expert_up_proj.weight", (64, 32), 25)
        add_bf16(shard2, "mtp_layers.0.routed_expert_norm.weight", (32,), 26)
        add_bf16(shard2, "mtp_layers.0.shortcut_moe_pre_norm.weight", (64,), 27)
        add_bf16(shard2, "mtp_layers.0.ffn_norm.weight", (64,), 28)
        add_bf16(shard2, "mtp_layers.0.attention_norm.weight", (64,), 29)
        # Vision tensors (skipped).
        add_bf16(shard2, "vision_encoder.ln_pre.weight", (64,), 30)
        add_bf16(shard2, "vision_encoder.patch_conv.weight", (64, 3, 2, 2), 31)
        add_bf16(shard2, "patch_merger.merging_layer.weight", (64, 64), 32)
        add_bf16(shard2, "pre_mm_projector_norm.weight", (64,), 33)
        add_bf16(shard2, "vision_language_adapter.w_in.weight", (64, 64), 34)
        # Experts: layers.3 contiguous per expert; layers.5 fields grouped (non-contiguous); mtp contiguous.
        for e in range(2):
            for j, field in enumerate(EXPERT_FIELDS):
                raw = expert_raw("layers.3", e, j, EXPERT_SHAPES[field])
                add(shard1, f"layers.3.experts.{e}.{field}", "U8", EXPERT_SHAPES[field], raw)
        for j, field in enumerate(EXPERT_FIELDS):
            for e in range(2):
                raw = expert_raw("layers.5", e, j, EXPERT_SHAPES[field])
                add(shard1, f"layers.5.experts.{e}.{field}", "U8", EXPERT_SHAPES[field], raw)
        for e in range(2):
            for j, field in enumerate(EXPERT_FIELDS):
                raw = expert_raw("mtp_layers.0", e, j, EXPERT_SHAPES[field])
                add(shard2, f"mtp_layers.0.experts.{e}.{field}", "U8", EXPERT_SHAPES[field], raw)

        # The shard names are 00001/00002-of-00002 (the real checkpoint has 00001..00004-of-00004).
        write_safetensors(self.dir / self.shard_names[0], shard1)
        write_safetensors(self.dir / self.shard_names[1], shard2)
        weight_map = {name: shard for name, (shard, _, _, _) in self.tensors.items()}
        (self.dir / "consolidated.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": sum(len(v[3]) for v in self.tensors.values())},
                        "weight_map": weight_map}), encoding="utf-8")
        self.chat_template = b"{% for m in messages %}{{ m.role }} {{ m.content }}\n{% endfor %}\n"

    def source_raw(self, name):
        return self.tensors[name][3]


class Mistral5ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.t = Path(cls.tmp.name)
        cls.ck_dir = cls.t / "ck"
        cls.fx = Fixture(cls.ck_dir)
        cls.tpl = cls.t / "chat_template.jinja"
        cls.tpl.write_bytes(cls.fx.chat_template)
        cls.out = cls.t / "tiny.halo"
        r = subprocess.run([sys.executable, str(HERE / "mistral5.py"), "--checkpoint", str(cls.ck_dir),
                            "--out", str(cls.out), "--chat-template", str(cls.tpl)],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.mf = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.mf.read("meta"))
        cls.gguf = cls.mf.read("gguf")
        cls.experts = cls.mf.read("experts")
        cls.layout = json.loads(cls.mf.read("experts.layout"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sections_and_model_file_verify(self):
        expected = {"meta", "gguf", "experts", "experts.layout", "tokenizer/tekken.json", "tokenizer/vocab.json",
                    "tokenizer/token_type.json", "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"}
        self.assertEqual(set(self.mf.names()), expected)
        out, err = io.StringIO(), io.StringIO()
        code = check_pack(str(self.out), out=out)
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("-> OK", out.getvalue())
        for name in self.mf.names():
            self.assertTrue(self.mf.verify(name), name)

    def test_meta(self):
        m = self.meta
        self.assertEqual((m["format"], m["version"], m["arch"], m["name"]),
                         ("halo", 2, "mistral5", M.DEFAULT_NAME))
        self.assertEqual(m["params"], self.fx.params)
        self.assertEqual(m["params_sha256"], hashlib.sha256(self.fx.params_text.encode()).hexdigest())
        self.assertEqual(m["license"]["name"], "Mistral 5 Ecosystem Open-Weight License")
        self.assertEqual(m["license"]["license_name"], "mistral-5-ecosystem-open-weight-license")
        self.assertEqual(m["license"]["spdx"], "other")
        self.assertEqual(m["license"]["text"], (self.ck_dir / "LICENSE.md").read_text())
        self.assertEqual(m["mtp"]["n_layers"], 1)
        self.assertEqual(m["mtp"]["depth"], 3)
        self.assertTrue(m["mtp"]["is_moe"])
        self.assertEqual(m["mtp"]["experts_layout_ordinal"], 2)
        self.assertEqual(m["experts_layout_version"], 1)
        self.assertEqual(m["experts"]["target_layers"], TARGET_WEIGHT_LAYERS)
        self.assertEqual(m["experts"]["mtp_layers"], [0])
        self.assertEqual(m["experts"]["n_layers"], 3)
        self.assertEqual(m["experts"]["n_expert"], 2)
        self.assertEqual(m["experts"]["blob_bytes"], BLOB)
        self.assertEqual(m["experts"]["bytes"], 3 * 2 * BLOB)
        self.assertEqual(m["gguf"]["tensor_count"], len(self.meta["tensors"]))
        self.assertEqual(m["gguf"]["bytes"], sum(v["bytes"] for v in m["tensors"].values()))
        self.assertEqual(m["vision"]["packed"], False)
        self.assertEqual(m["vision"]["skipped_tensors"], 5)
        self.assertEqual(m["layers"], [
            {"layer": 0, "attention": {"sublayer": 0, "kind": "gdp", "prefix": "layers.0.attention",
                                       "indexer": False}, "ffn": None},
            {"layer": 1, "attention": None,
             "ffn": {"sublayer": 1, "kind": "dense_ffn", "prefix": "layers.1.ffn.ffn"}},
            {"layer": 2, "attention": {"sublayer": 2, "kind": "gdp", "prefix": "layers.2.attention",
                                       "indexer": False}, "ffn": None},
            {"layer": 3, "attention": {"sublayer": 3, "kind": "sparse_mqa", "prefix": "layers.3.attention",
                                       "indexer": True},
             "ffn": {"sublayer": 4, "kind": "moe", "prefix": "layers.3",
                     "experts_prefix": "layers.3.experts"}},
            {"layer": 5, "attention": {"sublayer": 5, "kind": "gdp", "prefix": "layers.5.attention",
                                       "indexer": False},
             "ffn": {"sublayer": 6, "kind": "moe", "prefix": "layers.5",
                     "experts_prefix": "layers.5.experts"}},
        ])
        # sources: shards + aux files with sizes and SHA-256
        src = {s["path"]: s for s in m["sources"]}
        for sh in self.fx.shard_names:
            want = hashlib.sha256((self.ck_dir / sh).read_bytes()).hexdigest()
            self.assertEqual(src[sh]["role"], "shard")
            self.assertEqual(src[sh]["size"], (self.ck_dir / sh).stat().st_size)
            self.assertEqual(src[sh]["sha256"], want)
        for p in ("params.json", "tekken.json", "consolidated.safetensors.index.json", "LICENSE.md", "README.md"):
            self.assertEqual(src[p]["sha256"], hashlib.sha256((self.ck_dir / p).read_bytes()).hexdigest())
            self.assertEqual(src[p]["size"], (self.ck_dir / p).stat().st_size)

    def test_gguf_kv(self):
        kv = self.meta["gguf_kv"]
        g = self.fx.params
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["general.name"], M.DEFAULT_NAME)
        self.assertEqual(kv["general.license"], "other")
        self.assertEqual(kv["general.license.name"], "mistral-5-ecosystem-open-weight-license")
        self.assertEqual(kv["mistral5.params_json"], self.fx.params_text)
        self.assertEqual(kv["mistral5.block_count"], len(PATTERN))
        self.assertEqual(kv["mistral5.embedding_length"], 64)
        self.assertEqual(kv["mistral5.context_length"], 1024)
        self.assertEqual(kv["mistral5.vocab_size"], 8)
        self.assertAlmostEqual(kv["mistral5.norm_epsilon"], 1e-5, 12)
        self.assertEqual(kv["mistral5.hybrid_layer_pattern"], PATTERN)
        self.assertEqual(kv["mistral5.gdp_layer_indices"], [0, 2, 5])
        self.assertEqual(kv["mistral5.sparse_mqa_layer_indices"], [3])
        self.assertEqual(kv["mistral5.moe_layer_indices"], [4, 6])
        self.assertEqual(kv["mistral5.moe_weight_layer_indices"], TARGET_WEIGHT_LAYERS)
        self.assertEqual(kv["mistral5.dense_ffn_layer_indices"], [1])
        self.assertEqual(kv["mistral5.moe.expert_count"], 2)
        self.assertEqual(kv["mistral5.moe.expert_feed_forward_length"], 64)
        self.assertEqual(kv["mistral5.moe.expert_latent_dim"], 32)
        self.assertEqual(kv["mistral5.moe.expert_blob_bytes"], BLOB)
        self.assertEqual(kv["mistral5.moe.expert_layer_count"], 3)
        self.assertEqual(kv["mistral5.moe.experts_layout_version"], 1)
        self.assertEqual(kv["mistral5.mtp.n_layers"], 1)
        self.assertEqual(kv["mistral5.mtp.depth"], 3)
        self.assertEqual(kv["mistral5.mtp.experts_ordinal"], 2)
        self.assertEqual(kv["mistral5.mtp.experts_prefix"], "mtp_layers.0.experts")
        self.assertEqual(kv["mistral5.dsa.top_k"], 8)
        self.assertTrue(kv["mistral5.dsa.fp8_kv_cache"])
        self.assertFalse(kv["mistral5.mtp.dsa.fp8_kv_cache"])
        self.assertEqual(kv["mistral5.gdp.qk_head_count"], 2)
        self.assertEqual(kv["mistral5.gdp.decay_lower_bound"], "none")
        self.assertEqual(kv["mistral5.wide_residual.num_streams"], 3)
        self.assertTrue(kv["mistral5.vision.present"])
        self.assertFalse(kv["mistral5.vision.packed"])
        self.assertEqual(kv["tokenizer.ggml.model"], "tekken")
        self.assertEqual(kv["tokenizer.ggml.version"], "v15")
        self.assertEqual(kv["tokenizer.ggml.vocab_size"], 8)
        self.assertEqual(kv["tokenizer.ggml.unk_token_id"], 0)
        self.assertEqual(kv["tokenizer.ggml.bos_token_id"], 1)
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 2)
        self.assertEqual(kv["tokenizer.chat_template"], self.fx.chat_template.decode())
        # keep arrays within the C++ Json parser's 64-item limit
        for key, value in kv.items():
            if isinstance(value, list):
                self.assertLessEqual(len(value), 64, key)

    def test_gguf_tensors_names_shapes_bytes_and_roundtrip(self):
        tm = self.meta["tensors"]
        want = {n for n in self.fx.tensors
                if ".experts." not in n and not n.startswith(M.VISION_PREFIXES)}
        self.assertEqual(set(tm), want)
        for n in want:
            shard, dtype, shape, raw = self.fx.tensors[n]
            e = tm[n]
            type_name, type_id = M.GGUF_TRUNK_TYPES[dtype]
            self.assertEqual(e["type"], type_name)
            self.assertEqual(e["type_id"], type_id)
            self.assertEqual(e["shape"], list(reversed(shape)))
            self.assertEqual(e["bytes"], len(raw))
            self.assertEqual(e["offset"] % TENSOR_ALIGN, 0)
            self.assertEqual(e["source"], shard)
            self.assertEqual(e["source_sha256"], hashlib.sha256(raw).hexdigest())
            got = self.gguf[e["offset"]:e["offset"] + e["bytes"]]
            self.assertEqual(got, raw, n)
            if dtype == "BF16":
                u = np.frombuffer(got, "<u2").astype(np.uint32) << 16
                vals = u.view(np.float32).reshape(shape)
                src_u = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
                np.testing.assert_array_equal(vals, src_u.view(np.float32).reshape(shape))
            else:
                np.testing.assert_array_equal(np.frombuffer(got, "<f4").reshape(shape),
                                              np.frombuffer(raw, "<f4").reshape(shape))
            # GGUF order round-trip: dim 0 fastest
            if len(shape) == 2:
                self.assertEqual(e["shape"], [shape[1], shape[0]])

    def test_expert_layout_and_blobs(self):
        lay = self.layout
        self.assertEqual(lay["version"], 1)
        self.assertEqual(lay["section"], "experts")
        self.assertEqual(lay["format"], "mxfp4_e2m1_ue8m0_expert_blob")
        self.assertEqual((lay["n_layers"], lay["n_expert"], lay["blob_bytes"], lay["total_bytes"]),
                         (3, 2, BLOB, 3 * 2 * BLOB))
        self.assertEqual(lay["target_layers"], TARGET_WEIGHT_LAYERS)
        self.assertEqual(lay["mtp_layers"], [0])
        self.assertEqual(lay["source_name_template"], {
            "target": "layers.{layer}.experts.{expert}.{field}",
            "mtp": "mtp_layers.{layer}.experts.{expert}.{field}",
        })
        bo = lay["byte_order"]
        self.assertEqual([x["field"] for x in bo], list(EXPERT_FIELDS))
        self.assertEqual([x["offset"] for x in bo], [0, 1024, 1088, 2112])
        self.assertEqual([x["bytes"] for x in bo], [1024, 64, 1024, 64])
        self.assertEqual([x["shape"] for x in bo], [list(EXPERT_SHAPES[f]) for f in EXPERT_FIELDS])
        self.assertTrue(all(x["dtype"] == "U8" for x in bo))
        self.assertEqual(len(lay["layers"]), 3)
        for i, (kind, layer, sub, prefix) in enumerate([
                ("target", 3, 4, "layers.3.experts"), ("target", 5, 6, "layers.5.experts"),
                ("mtp", 0, None, "mtp_layers.0.experts")]):
            le = lay["layers"][i]
            self.assertEqual((le["ordinal"], le["kind"], le["layer"], le["sublayer"], le["experts_prefix"],
                              le["experts_count"], le["offset"], le["bytes"], le["expert_offset_stride"]),
                             (i, kind, layer, sub, prefix, 2, i * 2 * BLOB, 2 * BLOB, BLOB))
        # the section is exactly the concatenated source tensors in layout order
        want = bytearray()
        for i, prefix in enumerate(["layers.3.experts", "layers.5.experts", "mtp_layers.0.experts"]):
            lines = []
            for e in range(2):
                blob = b""
                for field in EXPERT_FIELDS:
                    raw = self.fx.source_raw(f"{prefix}.{e}.{field}")
                    blob += raw
                    lines.append(f"{prefix}.{e}.{field} {hashlib.sha256(raw).hexdigest()}\n")
                self.assertEqual(self.experts[i * 2 * BLOB + e * BLOB:i * 2 * BLOB + (e + 1) * BLOB], blob)
                want += blob
            self.assertEqual(lay["layers"][i]["source_manifest_sha256"],
                             hashlib.sha256("".join(lines).encode()).hexdigest())
        self.assertEqual(self.experts, bytes(want))
        # overall manifest in meta
        lines = "".join(f"{i} {lay['layers'][i]['source_manifest_sha256']}\n" for i in range(3))
        self.assertEqual(self.meta["experts"]["source_manifest_sha256"],
                         hashlib.sha256(lines.encode()).hexdigest())

    def test_tokenizer_files(self):
        self.assertEqual(self.mf.read("tokenizer/tekken.json"), (self.ck_dir / "tekken.json").read_bytes())
        vocab = json.loads(self.mf.read("tokenizer/vocab.json"))
        self.assertEqual(len(vocab), 8)
        b2u = M.bytes_to_unicode()
        self.assertEqual(vocab["<unk>"], 0)
        self.assertEqual(vocab["<s>"], 1)
        self.assertEqual(vocab["</s>"], 2)
        self.assertEqual(vocab["[THINK]"], 3)
        self.assertEqual(vocab["a"], 4)
        self.assertEqual(vocab["b"], 5)
        self.assertEqual(vocab["ab"], 6)
        self.assertEqual(vocab["".join(b2u[b] for b in b"\xc3\xa9")], 7)
        types = json.loads(self.mf.read("tokenizer/token_type.json"))
        self.assertEqual(types, [3, 3, 3, 4, 1, 1, 1, 1])
        cfg = json.loads(self.mf.read("tokenizer/tokenizer.json"))
        self.assertEqual((cfg["model"], cfg["pre"], cfg["version"], cfg["vocab_size"], cfg["n_special_tokens"]),
                         ("tekken", "tekken", "v15", 8, 4))
        self.assertEqual(cfg["pre_pattern"], r"\s+|\p{L}+")
        self.assertEqual(cfg["tekken"], "tekken.json")
        self.assertEqual(cfg["bos_token_id"], 1)
        self.assertNotIn("merges", cfg)
        self.assertEqual(self.mf.read("tokenizer/chat_template.jinja"), self.fx.chat_template)
        self.assertNotIn("tokenizer/merges.txt", self.mf.names())
        tok = self.meta["tokenizer"]
        self.assertEqual(tok["mode"], "tekken")
        self.assertEqual(tok["version"], "v15")
        self.assertEqual(tok["vocab_size"], 8)
        self.assertEqual(set(tok["sections"]),
                         {"tokenizer/tekken.json", "tokenizer/vocab.json", "tokenizer/token_type.json",
                          "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"})

    def test_verify_mode_cli(self):
        r = subprocess.run([sys.executable, str(HERE / "mistral5.py"), "--checkpoint", str(self.ck_dir),
                            "--verify", str(self.out), "--chat-template", str(self.tpl)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("verify: OK", r.stdout)
        # direct function also passes
        self.assertEqual(M.verify_pack(self.out, self.ck_dir, chat_template=str(self.tpl), verbose=False), [])

    def test_verify_catches_corruption(self):
        self.assertEqual(M.verify_pack(self.out, self.ck_dir, verbose=False), [])
        cases = []
        # gguf tensor byte
        tm = self.meta["tensors"]["tok_embeddings.weight"]
        gguf_off, _ = self.mf.section("gguf")
        cases.append(("gguf", gguf_off + tm["offset"] + 3))
        # expert blob byte
        exp_off, _ = self.mf.section("experts")
        cases.append(("experts", exp_off + 5))
        # tokenizer/vocab.json byte
        tok_off, _ = self.mf.section("tokenizer/vocab.json")
        cases.append(("tokenizer/vocab.json", tok_off + 2))
        for label, pos in cases:
            with self.subTest(section=label):
                copy = self.t / f"bad-{label.replace('/', '_')}.halo"
                shutil.copyfile(self.out, copy)
                data = bytearray(copy.read_bytes())
                data[pos] ^= 0x01
                copy.write_bytes(bytes(data))
                bad = M.verify_pack(copy, self.ck_dir, verbose=False)
                self.assertNotEqual(bad, [], label)

    def test_deterministic_conversion(self):
        out2 = self.t / "tiny2.halo"
        r = subprocess.run([sys.executable, str(HERE / "mistral5.py"), "--checkpoint", str(self.ck_dir),
                            "--out", str(out2), "--chat-template", str(self.tpl)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.out.read_bytes(), out2.read_bytes())
        out2.unlink()

    def test_truncated_shard_is_refused(self):
        bad_dir = self.t / "trunc"
        shutil.copytree(self.ck_dir, bad_dir)
        sh = bad_dir / self.fx.shard_names[1]
        raw = sh.read_bytes()
        sh.write_bytes(raw[:-10])
        with self.assertRaisesRegex(M.ConvertError, "truncated|header covers"):
            M.Checkpoint(bad_dir)

    def test_vision_pack_section_and_verify(self):
        out = self.t / "vis.halo"
        M.build_pack(str(self.ck_dir), str(out), chat_template=str(self.tpl), vision=True)
        mf = ModelFile(str(out))
        meta = json.loads(mf.read("meta"))
        self.assertIn("vision/mmproj", mf.names())
        self.assertTrue(mf.verify("vision/mmproj"))
        vis = meta["vision"]
        self.assertTrue(vis["packed"])
        self.assertEqual(vis["section"], "vision/mmproj")
        self.assertEqual(vis["projector"], "pixtral")
        self.assertEqual(vis["tensor_count"], 5)
        self.assertEqual(meta["gguf_kv"]["mistral5.vision.packed"], True)
        # parse the GGUF header and check the tensor directory and data
        off, size = mf.section("vision/mmproj")
        head = mf.read("vision/mmproj")[:4096]
        kv, tensors, data_off = M.parse_vision_gguf_head(head)
        self.assertEqual(kv["general.architecture"], "clip")
        self.assertEqual(kv["clip.projector_type"], "pixtral")
        self.assertEqual(kv["clip.vision.patch_size"], 14)
        self.assertEqual(kv["clip.vision.spatial_merge_size"], 2)
        self.assertEqual(kv["clip.vision.block_count"], 30)
        self.assertIs(kv["clip.projector.gelu_tanh_approximate"], True)
        self.assertEqual(len(tensors), 5)
        names = {t["name"] for t in tensors}
        self.assertEqual(names, {n for n in self.fx.tensors if n.startswith(M.VISION_PREFIXES)})
        for t in tensors:
            src = self.fx.tensors[t["name"]]
            shard, dtype, shape, raw = src
            self.assertEqual((dtype, t["type_id"], t["shape"]), ("BF16", 30, list(reversed(shape))))
            # meta offset is relative to the data area; data_off is where that area begins inside the section
            ent = vis["tensors"][t["name"]]
            self.assertEqual(ent["offset"], t["offset"])
            self.assertEqual(ent["source_sha256"], hashlib.sha256(raw).hexdigest())
            data = mf.read("vision/mmproj")
            self.assertEqual(data[data_off + t["offset"]:data_off + t["offset"] + len(raw)], raw)
        self.assertEqual(M.verify_pack(out, self.ck_dir, chat_template=str(self.tpl), verbose=False), [])
        # corruption in the vision section is caught
        bad = self.t / "vis-bad.halo"
        shutil.copyfile(out, bad)
        data = bytearray(bad.read_bytes())
        data[off + size - 5] ^= 0x01
        bad.write_bytes(bytes(data))
        self.assertNotEqual(M.verify_pack(bad, self.ck_dir, verbose=False), [])

    def test_vision_gelu_flag_is_validated(self):
        params = copy.deepcopy(self.fx.params)
        params["vision_encoder"].pop("projector_gelu_tanh_approximate", None)
        self.assertIs(M.vision_hparams(params)["gelu_tanh_approximate"], True)
        params["vision_encoder"]["projector_gelu_tanh_approximate"] = True
        self.assertIs(M.vision_hparams(params)["gelu_tanh_approximate"], True)
        params["vision_encoder"]["projector_gelu_tanh_approximate"] = False
        with self.assertRaisesRegex(M.ConvertError, "gelu_tanh_approximate"):
            M.vision_hparams(params)

    def test_mxfp8_trunk_quantization_and_verify(self):
        out = self.t / "mx.halo"
        M.build_pack(str(self.ck_dir), str(out), chat_template=str(self.tpl), trunk="mxfp8")
        mf = ModelFile(str(out))
        meta = json.loads(mf.read("meta"))
        tr = meta["trunk"]
        self.assertEqual((tr["format"], tr["group_size"], tr["code_type"], tr["scale_type"]),
                         ("mxfp8_block32", 32, "F8_E4M3", "UE8M0"))
        plan = M.Plan(M.Checkpoint(self.ck_dir), trunk="mxfp8")
        pairs, derived = plan.mxfp8_pairs, plan.mxfp8_derived
        self.assertGreater(len(pairs), 0)
        self.assertEqual(set(derived), {"layers.0.attention.wq.weight", "layers.2.attention.wq.weight",
                                         "layers.5.attention.wq.weight", "output.weight"})
        self.assertEqual((tr["matrices"], tr["source_pairs"], tr["derived_matrices"],
                          tr["derived_gdp_projections"], tr["derived_head"], tr["source_tensors"]),
                         (len(pairs) + len(derived), len(pairs), len(derived), 3, 1,
                          2 * len(pairs) + len(derived)))
        self.assertEqual(tr["derived_rule"], M.MXFP8_DERIVED_RULE)
        want_packed = sum(self.fx.tensors[w][2][0] * self.fx.tensors[w][2][1] * 33 // 32 for w in pairs)
        want_packed += sum(t.shape[0] * t.shape[1] * 33 // 32 for t in derived.values())
        self.assertEqual(tr["packed_bytes"], want_packed)
        want_source = sum(2 * self.fx.tensors[w][2][0] * self.fx.tensors[w][2][1] +
                          self.fx.tensors[w][2][0] * self.fx.tensors[w][2][1] // 32 * 4 for w in pairs)
        want_source += sum(2 * t.shape[0] * t.shape[1] for t in derived.values())
        self.assertEqual(tr["source_bytes"], want_source)
        gguf = mf.read("gguf")
        for wname, qt in pairs.items():
            qname = qt.name
            w = self.fx.tensors[wname]
            q = self.fx.tensors[qname]
            rows, cols = w[2]
            ec = meta["tensors"][wname]
            es = meta["tensors"][qname]
            self.assertEqual((ec["type"], ec["type_id"], ec["bytes"], ec["format"], ec["scale_source"]),
                             ("F8_E4M3", 44, rows * cols, "mxfp8_block32", "qscale"))
            self.assertEqual((es["type"], es["type_id"], es["bytes"], es["format"], es["scale_source"]),
                             ("I8", 24, rows * cols // 32, "mxfp8_block32_scales", "qscale"))
            codes, scales = M.quantize_mxfp8_block32(w[3], q[3], [rows, cols])
            self.assertEqual(len(codes), rows * cols)
            self.assertEqual(len(scales), rows * cols // 32)
            self.assertEqual(gguf[ec["offset"]:ec["offset"] + len(codes)], codes)
            self.assertEqual(gguf[es["offset"]:es["offset"] + len(scales)], scales)
            # scales are the exponent bytes of the F32 qscale tensor
            qbits = np.frombuffer(q[3], "<u4")
            np.testing.assert_array_equal(np.frombuffer(scales, np.uint8), ((qbits >> 23) & 0xFF).astype(np.uint8))
            # dequantized values stay close to the BF16 source (one E4M3 rounding of scale=1 blocks)
            deq = M.dequantize_mxfp8_block32(codes, scales, [rows, cols])
            src = (np.frombuffer(w[3], "<u2").astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
            rel = np.abs(deq - src) / np.maximum(np.abs(src), 1e-6)
            self.assertLess(float(np.mean(rel)), 0.15)
        pool = M.FilePool()
        try:
            for wname, t in derived.items():
                rows, cols = t.shape
                qname = wname[:-len(".weight")] + ".qscale_weight"
                ec, es = meta["tensors"][wname], meta["tensors"][qname]
                self.assertEqual((ec["type"], ec["type_id"], ec["bytes"], ec["format"], ec["scale_source"],
                                  ec["scale_tensor"]),
                                 ("F8_E4M3", 44, rows * cols, "mxfp8_block32", "derived", qname))
                self.assertEqual((es["type"], es["type_id"], es["shape"], es["bytes"], es["format"],
                                  es["scale_source"], es["weight_tensor"]),
                                 ("I8", 24, [cols // 32, rows], rows * cols // 32, "mxfp8_block32_scales",
                                  "derived", wname))
                scales = bytearray()
                codes = b"".join(M.iter_derived_mxfp8_codes(pool, t, [rows, cols], scales, hashlib.sha256()))
                self.assertEqual(len(codes), rows * cols)
                self.assertEqual(len(scales), rows * cols // 32)
                self.assertEqual(gguf[ec["offset"]:ec["offset"] + len(codes)], codes)
                self.assertEqual(gguf[es["offset"]:es["offset"] + len(scales)], bytes(scales))
                deq = M.dequantize_mxfp8_block32(codes, bytes(scales), [rows, cols])
                self.assertLessEqual(float(np.max(np.abs(deq))), 448.0)
                src = (np.frombuffer(self.fx.tensors[wname][3], "<u2").astype(np.uint32) << 16)
                src = src.view(np.float32).reshape(rows, cols)
                rel = np.abs(deq - src) / np.maximum(np.abs(src), 1e-6)
                self.assertLess(float(np.mean(rel)), 0.15)
        finally:
            pool.close()
        # the BF16 pack stays selectable and unchanged
        self.assertEqual(M.verify_pack(out, self.ck_dir, chat_template=str(self.tpl), verbose=False), [])
        bad_trunk = M.verify_pack(out, self.ck_dir, trunk="bf16", verbose=False)
        self.assertTrue(any("expects" in b for b in bad_trunk), bad_trunk)
        # corruption of codes and scales is caught, for source-scale and derived pairs alike
        derived_name = next(iter(derived))
        for label, name in (("codes", next(iter(pairs))), ("scales", next(iter(pairs.values())).name),
                            ("derived-codes", derived_name),
                            ("derived-scales", derived_name[:-len(".weight")] + ".qscale_weight")):
            bad = self.t / f"mx-bad-{label}.halo"
            shutil.copyfile(out, bad)
            data = bytearray(bad.read_bytes())
            gguf_off, _ = mf.section("gguf")
            ent = meta["tensors"][name]
            data[gguf_off + ent["offset"] + 1] ^= 0x01
            bad.write_bytes(bytes(data))
            self.assertNotEqual(M.verify_pack(bad, self.ck_dir, verbose=False), [])

    def test_mxfp8_and_vision_together(self):
        out = self.t / "mxvis.halo"
        M.build_pack(str(self.ck_dir), str(out), chat_template=str(self.tpl), vision=True, trunk="mxfp8")
        self.assertEqual(M.verify_pack(out, self.ck_dir, chat_template=str(self.tpl), verbose=False), [])
        mf = ModelFile(str(out))
        meta = json.loads(mf.read("meta"))
        self.assertTrue(meta["vision"]["packed"])
        self.assertEqual(meta["trunk"]["format"], "mxfp8_block32")
        self.assertIn("vision/mmproj", mf.names())

    def test_mxfp8_formula_known_bytes(self):
        # one block of 32 values, scale 1.0: E4M3 RNE values
        vals = np.zeros(32, dtype=np.float32)
        known = [(1.0, 0x38), (1.0625, 0x38), (1.1875, 0x3A), (-1.0, 0xB8), (448.0, 0x7E), (512.0, 0x7E),
                 (-512.0, 0xFE), (0.015625, 0x08), (0.017578125, 0x09), (0.0, 0x00)]
        for i, (v, _) in enumerate(known):
            vals[i] = v
        raw_w = (vals.view(np.uint32) >> 16).astype("<u2").tobytes()
        q = np.array([1.0], dtype="<f4").tobytes()
        codes, scales = M.quantize_mxfp8_block32(raw_w, q, [1, 32])
        self.assertEqual(scales, bytes([127]))
        for i, (v, want) in enumerate(known):
            self.assertEqual(codes[i], want, v)
        # a scale of 2^-13 gives E8M0 byte 114, and dividing by it multiplies the code value by 8192
        vals2 = np.zeros(32, dtype=np.float32); vals2[0] = 0.0001220703125
        raw_w2 = (vals2.view(np.uint32) >> 16).astype("<u2").tobytes()
        q2 = np.array([0.0001220703125], dtype="<f4").tobytes()
        codes2, scales2 = M.quantize_mxfp8_block32(raw_w2, q2, [1, 32])
        self.assertEqual(scales2, bytes([114]))
        self.assertEqual(codes2[0], 0x38)
        deq = M.dequantize_mxfp8_block32(codes2, scales2, [1, 32])
        self.assertEqual(float(deq[0, 0]), 0.0001220703125)
        # non-power-of-two scales are refused
        bad_q = np.array([1.5], dtype="<f4").tobytes()
        with self.assertRaisesRegex(M.ConvertError, "power of two"):
            M.quantize_mxfp8_block32(raw_w, bad_q, [1, 32])

    def test_out_exists_without_force(self):
        with self.assertRaisesRegex(M.ConvertError, "exists"):
            M.build_pack(str(self.ck_dir), str(self.out))


class Mxfp8DerivedTest(unittest.TestCase):
    def test_derive_scale_boundaries(self):
        vals = np.array([0.0, 448.0, 224.0, 112.0, np.nextafter(np.float32(448.0), np.float32(np.inf)),
                         np.nextafter(np.float32(224.0), np.float32(np.inf)), 450.0, 896.0,
                         448.0 * 2.0 ** -126, 1e-40, 3.38953139e38], dtype=np.float32)
        got = M.derive_mxfp8_scale(vals)
        self.assertEqual([int(x) for x in got[:10]], [127, 127, 126, 125, 128, 127, 128, 128, 1, 1])
        # huge values: the scale is a power of two, max <= 448, and half the scale would overflow 448
        exp = int(got[10])
        scale = 2.0 ** (exp - 127)
        self.assertLessEqual(float(vals[10]), 448.0 * scale)
        self.assertGreater(float(vals[10]), 448.0 * (scale / 2.0))

    def test_derive_scale_property_random_bf16(self):
        rng = np.random.default_rng(1)
        rows = 512
        sign = rng.integers(0, 2, size=(rows, 32), dtype=np.uint16)
        expf = rng.integers(1, 255, size=(rows, 32), dtype=np.uint16)
        mant = rng.integers(0, 128, size=(rows, 32), dtype=np.uint16)
        bits = (sign << 15) | (expf << 7) | mant
        w = (bits.astype(np.uint32) << 16).view(np.float32)
        amax = np.max(np.abs(w), axis=1).astype(np.float32)
        got = M.derive_mxfp8_scale(amax)
        scale = ((got.astype(np.uint32) << 23).view(np.float32)).astype(np.float64)
        a64 = amax.astype(np.float64)
        self.assertTrue(bool(np.all(a64 <= 448.0 * scale)))
        self.assertTrue(bool(np.all(got >= 1)))
        self.assertTrue(bool(np.all(got <= 254)))
        # minimal: for e > 1, half the scale gives amax > 448 * scale/2
        ok = got == 1
        self.assertTrue(bool(np.all(ok | (a64 > 448.0 * (scale / 2.0)))))

    def _quantize_blocks(self, vals):
        vals = np.asarray(vals, dtype=np.float32)
        self.assertEqual(vals.size % 32, 0)
        raw = (vals.view(np.uint32) >> 16).astype("<u2").tobytes()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "src.bin"
            p.write_bytes(raw)
            t = M.Tensor("t.weight", "f", 0, p, 0, len(raw), "BF16", [vals.size // 32, 32])
            pool = M.FilePool()
            try:
                scales = bytearray()
                codes = b"".join(M.iter_derived_mxfp8_codes(pool, t, [vals.size // 32, 32], scales,
                                                           hashlib.sha256()))
            finally:
                pool.close()
        return codes, bytes(scales)

    def test_quantize_boundaries_and_max_448(self):
        rows = [[448.0] + [0.0] * 31,
                [450.0] + [0.0] * 31,
                [224.0, 1.0] + [0.0] * 30,
                [0.0] * 32]
        flat = np.array([v for r in rows for v in r], dtype=np.float32)
        codes, scales = self._quantize_blocks(flat)
        self.assertEqual(scales, bytes([127, 128, 126, 127]))
        # 448 -> 0x7E; 450/2 = 225 rounds to 224 (0x76); 224/0.5 = 448 (0x7E); 1.0/0.5 = 2.0 (0x40)
        self.assertEqual(codes[0], 0x7E)
        self.assertEqual(codes[32], 0x76)
        self.assertEqual(codes[64], 0x7E)
        self.assertEqual(codes[65], 0x40)
        self.assertEqual(codes[96], 0x00)
        self.assertEqual(codes[32 + 1], 0x00)
        deq = M.dequantize_mxfp8_block32(codes, scales, [4, 32])
        self.assertLessEqual(float(np.max(np.abs(deq))), 448.0)
        self.assertTrue(bool(np.all(np.isfinite(deq))))

    def test_quantize_single_rounding_e4m3_ties(self):
        # scale 4 (amax 1792): 4.25/4 = 1.0625 exactly halfway -> ties to even 1.0 (0x38);
        # 4.28125/4 = 1.0703125 is just above the midpoint -> rounds up to 1.125 (0x39). One rounding from BF16.
        row = [1792.0, 4.25, 4.28125, -4.25, -4.28125] + [0.0] * 27
        codes, scales = self._quantize_blocks(np.array(row, dtype=np.float32))
        self.assertEqual(scales, bytes([129]))
        self.assertEqual(codes[0], 0x7E)
        self.assertEqual(codes[1], 0x38)
        self.assertEqual(codes[2], 0x39)
        self.assertEqual(codes[3], 0xB8)
        self.assertEqual(codes[4], 0xB9)

    def test_shape_not_multiple_of_32_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.bin"
            p.write_bytes(b"\0" * (2 * 48 * 2))
            t = M.Tensor("bad.weight", "f", 0, p, 0, 2 * 48 * 2, "BF16", [2, 48])
            pool = M.FilePool()
            try:
                with self.assertRaisesRegex(M.ConvertError, "divisible by 32"):
                    list(M.iter_derived_mxfp8_codes(pool, t, [2, 48], bytearray(), hashlib.sha256()))
            finally:
                pool.close()
        with self.assertRaisesRegex(M.ConvertError, "divisible by 32"):
            M.quantize_mxfp8_block32(b"\0" * 60 * 2, b"\0" * 8, [1, 30])

    def test_plan_derived_shape_guards(self):
        def fake_ck(tensors):
            p = params_dict(pattern="M")
            p["mtp"] = {"n_layers": 0}
            p["dim"] = 64
            p["vocab_size"] = 8
            p["gdp"] = dict(p["gdp"], n_qk_heads=1, n_v_heads=1, qk_head_dim=8, v_head_dim=4,
                             num_householder=3)
            ts = {n: M.Tensor(n, "s", 0, Path("/dev/null"), 0, sh[0] * sh[1] * 2, "BF16", sh)
                  for n, sh in tensors.items()}
            return type("Ck", (), {"params": p, "tensors": ts})()

        # wo expected shape from params.gdp: [dim, n_v_heads * v_head_dim] = [64, 4]; 4 is not a multiple of 32
        with self.assertRaisesRegex(M.ConvertError, "divisible by 32"):
            M.Plan(fake_ck({"layers.0.attention.wo.weight": [64, 4]}), trunk="mxfp8")
        # output.weight must match params vocab_size x dim
        with self.assertRaisesRegex(M.ConvertError, "differs from the config shape"):
            M.Plan(fake_ck({"output.weight": [8, 32]}), trunk="mxfp8")
        # bf16 trunk does not derive or guard
        M.Plan(fake_ck({"output.weight": [8, 32]}), trunk="bf16")


class RealBlobSizeTest(unittest.TestCase):
    """The real expert tensor shapes produce a 3,342,336-byte blob with the documented byte order."""

    def test_real_expert_blob_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            params = params_dict(pattern="M*E")
            params["n_layers"] = 3
            params["vocab_size"] = 8
            params["moe"]["num_experts"] = 1
            params["moe"]["expert_hidden_dim"] = 4096
            params["moe"]["expert_latent_dim"] = 768
            (d / "params.json").write_text(json.dumps(params, indent=2) + "\n")
            (d / "tekken.json").write_text(json.dumps(tekken_dict()))
            (d / "LICENSE.md").write_text("# Mistral 5 Ecosystem Open-Weight License\n")
            shapes = {"w1.weight": (4096, 384), "w1.weight_scale": (4096, 24),
                      "w2.weight": (768, 2048), "w2.weight_scale": (768, 128)}
            sizes = {k: v[0] * v[1] for k, v in shapes.items()}
            self.assertEqual(sum(sizes.values()), 3_342_336)
            tensors = [("norm.weight", "BF16", [64], bf16_tensor((64,))[0])]
            for prefix in ("layers.1.experts.0", "mtp_layers.0.experts.0"):
                for j, field in enumerate(EXPERT_FIELDS):
                    shape = shapes[field]
                    raw = bytes([10 + j + (20 if prefix.startswith("mtp") else 0)]) * sizes[field]
                    tensors.append((f"{prefix}.{field}", "U8", list(shape), raw))
            write_safetensors(d / "consolidated-00001-of-00001.safetensors", tensors)
            wm = {n: "consolidated-00001-of-00001.safetensors" for n, _, _, _ in tensors}
            (d / "consolidated.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": sum(len(t[3]) for t in tensors)}, "weight_map": wm}))
            out = Path(tmp) / "realblob.halo"
            M.build_pack(str(d), str(out))
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            layout = json.loads(mf.read("experts.layout"))
            self.assertEqual(meta["experts"]["blob_bytes"], 3_342_336)
            self.assertEqual(layout["blob_bytes"], 3_342_336)
            self.assertEqual([x["offset"] for x in layout["byte_order"]], [0, 1572864, 1671168, 3244032])
            self.assertEqual([x["bytes"] for x in layout["byte_order"]], [1572864, 98304, 1572864, 98304])
            self.assertEqual([x["shape"] for x in layout["byte_order"]],
                             [[4096, 384], [4096, 24], [768, 2048], [768, 128]])
            self.assertEqual(meta["experts"]["target_layers"], [1])
            self.assertEqual(meta["experts"]["mtp_layers"], [0])
            experts = mf.read("experts")
            self.assertEqual(len(experts), 2 * 3_342_336)
            expected = b"".join(
                [bytes([10 + j]) * sizes[field] for j, field in enumerate(EXPERT_FIELDS)] +
                [bytes([30 + j]) * sizes[field] for j, field in enumerate(EXPERT_FIELDS)])
            self.assertEqual(experts, expected)
            self.assertEqual(meta["tensors"]["norm.weight"]["shape"], [64])

    def test_real_pattern_layer_map(self):
        params = json.loads(json.dumps(params_dict()))
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        params["hybrid_layer_pattern"] = pattern
        params["n_layers"] = len(pattern)
        g = M.Geometry(params)
        self.assertEqual(len(pattern), 72)
        self.assertEqual(g.gdp, [0, 2, 4, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34, 36, 38, 41, 43,
                                 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70])
        self.assertEqual(g.sparse, [5, 12, 21, 30, 39, 48, 57, 64])
        self.assertEqual(g.moe_sublayers, [6, 8, 10, 13, 15, 17, 19, 22, 24, 26, 28, 31, 33, 35, 37, 40, 42,
                                           44, 46, 49, 51, 53, 55, 58, 60, 62, 65, 67])
        self.assertEqual(g.moe_weight_layers, [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41,
                                               43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66])
        self.assertEqual(g.dense, [1, 3, 69, 71])
        self.assertEqual(g.sublayer_weight_layer[6], 5)
        self.assertEqual(g.sublayer_weight_layer[67], 66)
        self.assertEqual(g.sublayer_weight_layer[1], 1)
        self.assertEqual(g.sublayer_weight_layer[0], 0)
        wmap = g.weight_layer_map()
        self.assertEqual(len(wmap), 44)
        self.assertEqual(wmap[0]["attention"]["kind"], "gdp")
        self.assertIsNone(wmap[0]["ffn"])
        self.assertEqual(wmap[1]["ffn"]["kind"], "dense_ffn")
        l5 = next(x for x in wmap if x["layer"] == 5)
        self.assertEqual((l5["attention"]["kind"], l5["attention"]["indexer"]), ("sparse_mqa", True))
        self.assertEqual((l5["ffn"]["kind"], l5["ffn"]["sublayer"], l5["ffn"]["prefix"]), ("moe", 6, "layers.5"))
        self.assertTrue(all(len(g.expert_layers) for _ in [0]))
        self.assertEqual([s["ordinal"] for s in g.expert_layers], list(range(29)))
        self.assertEqual(g.expert_layers[0]["prefix"], "layers.5.experts")
        self.assertEqual(g.expert_layers[27]["prefix"], "layers.66.experts")
        self.assertEqual(g.expert_layers[-1]["prefix"], "mtp_layers.0.experts")


if __name__ == "__main__":
    unittest.main()
