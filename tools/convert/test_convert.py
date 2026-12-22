"""Tests for convert.py and model_sections.py on a tiny synthetic model, drafter and side files.

    python3 -m unittest discover -s tools/convert -p 'test_convert.py'"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
import ggufq  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack as V  # noqa: E402
import synth_qwen4exp as synth  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

N_EXPERT, N_LAYERS = 4, 2
TOKENS = ["a", "b", "c", "d", "e", "f"]


def small_ints(rng, shape):
    """Float32 values that are exactly BF16."""
    return rng.integers(-8, 9, size=shape).astype(np.float32)


def dense27b_kv():
    n_layers = 64
    vocab = [101 + 2 * i for i in range(16)]
    offsets = [sum(vocab[:i]) for i in range(16)]
    return {
        "qwen4exp.block_count": n_layers,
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
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 8,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.layer_multipliers": [3, 5, 7],
        "qwen4exp.ple.head_vocab_sizes": vocab,
        "qwen4exp.ple.head_offsets": offsets,
        "qwen4exp.attention.compress_ratios": [4 if layer % 4 == 3 else 0 for layer in range(n_layers)],
        "qwen4exp.attention.recurrent_layers": [layer % 4 != 3 for layer in range(n_layers)],
    }


def put_meta(g, meta):
    for key, value in meta.items():
        if isinstance(value, bool):
            g.add(key, value, "bool")
        elif isinstance(value, int):
            g.add(key, value, "i64" if value < 0 else "u32")
        elif isinstance(value, float):
            g.add(key, value, "f32")
        elif isinstance(value, list):
            g.add(key, value, "array:bool" if value and isinstance(value[0], bool) else "array:i32")
        else:
            g.add(key, value, "string")


class ConvertTest(unittest.TestCase):
    def _full_model(self, rng, ple_type="BF16", ple_shape=None, ple_bytes=None):
        """The complete synthetic model. The PLE table defaults to BF16; ple_type/ple_shape/
        ple_bytes override it (e.g. Q5_1, #58) without touching the rng sequence."""
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("general.quantized_by", "Someone")
        g.add("qwen.block_count", N_LAYERS, "u32")
        g.add("qwen.rope.freqs", [0.5, 1.5], "array:f32")
        g.add("qwen.nan", float("inf"), "f32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        router = small_ints(rng, (8, N_EXPERT))
        attn = rng.standard_normal((3, 8)).astype(np.float32)
        embd = rng.standard_normal((5, 8)).astype(np.float32)
        conv = rng.standard_normal((2, 4)).astype(np.float32)
        ple = rng.standard_normal((2, 6)).astype(np.float32)
        ple_bf16 = (ple.view(np.uint32) >> 16).astype("<u2").tobytes()
        q2 = rng.standard_normal((2, 64)).astype(np.float32)
        hc_down = small_ints(rng, (64, 2)) / 4         # GGUF order: ne0 (columns) first
        hc_up = small_ints(rng, (32, 64)) / 8
        experts = {}
        g.add_f32("token_embd.weight", embd)
        if ple_bytes is None:
            ple_bytes, ple_shape = ple_bf16, list(ple.shape)
        g.add_raw("per_layer_token_embd.weight", ple_shape, ple_type, ple_bytes)
        for l in range(N_LAYERS):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", router)
            g.add_f32(f"blk.{l}.attn_q.weight", attn)
            for role, shape in (("gate", (3, 2, N_EXPERT)), ("up", (3, 2, N_EXPERT)), ("down", (2, 3, N_EXPERT))):
                a = rng.standard_normal(shape).astype(np.float32)
                experts[(l, role)] = a
                g.add_f32(f"blk.{l}.ffn_{role}_exps.weight", a)
        g.add_f32("blk.0.ple_conv1d.weight", conv)
        g.add_f32("blk.1.hc_attn_down.weight", hc_down)
        g.add_f32("output_hc_up.weight", hc_up)
        g.add_q2_0("blk.0.attn_gate.weight", q2, [64, 2])
        return g, dict(router=router, attn=attn, embd=embd, conv=conv, ple=ple,
                       ple_bf16=ple_bf16, q2=q2, hc_down=hc_down, hc_up=hc_up, experts=experts)

    def _dense_model(self, kv=None, with_experts=False, f32_ffn=False, ple_width=320):
        """A tiny qwen4exp dense GGUF, with optional expert tensors or metadata overrides."""
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        meta = dense27b_kv()
        meta.update(kv or {})
        put_meta(g, meta)
        g.add("tokenizer.ggml.tokens", TOKENS)
        rng = np.random.default_rng(11)
        embd = rng.standard_normal((5, 8)).astype(np.float32)
        ple = rng.standard_normal((ple_width, 2)).astype(np.float32)
        g.add_f32("token_embd.weight", embd)
        g.add_raw("per_layer_token_embd.weight", list(ple.shape), "BF16",
                  (ple.view(np.uint32) >> 16).astype("<u2").tobytes())
        g.add_f32("blk.0.attn_q.weight", rng.standard_normal((3, 8)).astype(np.float32))
        for role, shape in (("gate", (8, 5)), ("up", (8, 5)), ("down", (5, 8))):
            x = rng.standard_normal(shape).astype(np.float32)
            if f32_ffn:
                g.add_f32(f"blk.0.ffn_{role}.weight", x)
            else:
                g.add_raw(f"blk.0.ffn_{role}.weight", list(shape), "BF16",
                          (x.view(np.uint32) >> 16).astype("<u2").tobytes())
        if with_experts:
            g.add_f32("blk.0.ffn_gate_inp.weight", small_ints(rng, (8, N_EXPERT)))
            for role, shape in (("gate", (3, 2, N_EXPERT)), ("up", (3, 2, N_EXPERT)), ("down", (2, 3, N_EXPERT))):
                g.add_f32(f"blk.0.ffn_{role}_exps.weight", rng.standard_normal(shape).astype(np.float32))
        return g.write(self.t / "dense-00001-of-00001.gguf")

    def _verify_tokenizer(self):
        self.tok = {
            "vocab.json": json.dumps({t: i for i, t in enumerate(TOKENS)}).encode(),
            "merges.txt": b"a b\n",
            "token_type.json": json.dumps([1] * len(TOKENS)).encode(),
            "tokenizer.json": json.dumps({"model": "gpt2", "vocab_size": len(TOKENS)}).encode(),
        }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.t = t
        rng = np.random.default_rng(0)
        g, parts = self._full_model(rng)
        self.router = parts["router"]
        self.attn = parts["attn"]
        self.embd = parts["embd"]
        self.conv = parts["conv"]
        self.ple = parts["ple"]
        self.ple_bf16 = parts["ple_bf16"]
        self.q2 = parts["q2"]
        self.hc_down = parts["hc_down"]
        self.hc_up = parts["hc_up"]
        self.experts = parts["experts"]
        self.gguf = g.write(t / "m-00001-of-00001.gguf")
        self.tok = {"tokenizer.json": b"{}", "vocab.json": b'{"a":0}', "merges.txt": b"a b\n",
                    "token_type.json": b"[1]", "chat_template.jinja": b"{{ x }}"}
        self.mmproj = rng.bytes(4321)
        (t / "mmproj.gguf").write_bytes(self.mmproj)
        self.vision = None
        self._orig = (convert.load_vision_helper, convert.export_tokenizer)
        convert.load_vision_helper = lambda: self.vision

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            for k, v in self.tok.items():
                (d / k).write_bytes(v)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.load_vision_helper, convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def args(self, **kw):
        t = self.t
        d = dict(gguf=[str(self.gguf)], mmproj=str(t / "mmproj.gguf"), out=str(t / "out.halo"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name="Tiny",
                 compat_bf16=False, no_vision=False, force=False, sections_from=None)
        d.update(kw)
        return type("A", (), d)()

    def model(self):
        return ModelFile(str(self.t / "out.halo"))

    # ---------------------------------------------------------------- sections
    def test_sections(self):
        convert.convert(self.args())
        m = self.model()
        self.assertFalse((self.t / "out.halo.partial").exists())
        want = {"hc8", "vision/mmproj", "dense", "dense.index", "experts", "experts.layout", "gguf", "meta"}
        want |= {"tokenizer/" + k for k in self.tok}
        self.assertEqual(set(m.names()), want)
        for k in m.names():
            self.assertTrue(m.verify(k), k)
        with open(m.path, "rb") as f:
            self.assertEqual(f.read(12)[8:], struct.pack("<I", 2))
        self.assertEqual(m.read("vision/mmproj"), self.mmproj)
        for k, v in self.tok.items():
            self.assertEqual(m.read("tokenizer/" + k), v)

    def test_dense_source_skips_experts_and_normalizes_expert_keys(self):
        self._verify_tokenizer()
        for meta in ({}, {"qwen4exp.expert_count": 0},
                     {"qwen4exp.expert_count": 0, "qwen4exp.expert_used_count": 0}):
            with self.subTest(meta=meta):
                path = self._dense_model(meta)
                convert.convert(self.args(gguf=[str(path)], force=True))
                m = self.model()
                self.assertNotIn("experts", m.names())
                self.assertNotIn("experts.layout", m.names())
                kv = json.loads(m.read("meta"))["gguf_kv"]
                self.assertEqual(kv["qwen4exp.expert_count"], 0)
                self.assertEqual(kv["qwen4exp.expert_used_count"], 0)
                self.assertEqual(V.verify(str(m.path)), [])

    def test_dense_source_refuses_nonzero_expert_keys(self):
        self._verify_tokenizer()
        for meta in ({"qwen4exp.expert_count": 4}, {"qwen4exp.expert_used_count": 2},
                     {"qwen4exp.expert_count": 4, "qwen4exp.expert_used_count": 1},
                     {"qwen4exp.expert_count": -1}):
            with self.subTest(meta=meta):
                path = self._dense_model(meta)
                with self.assertRaises(SystemExit) as cm:
                    convert.convert(self.args(gguf=[str(path)], force=True))
                self.assertIn(next(iter(meta)), str(cm.exception))
                self.assertFalse((self.t / "out.halo").exists())

    def test_expert_tensors_with_zero_count_are_refused(self):
        self._verify_tokenizer()
        path = self._dense_model({"qwen4exp.expert_count": 0}, with_experts=True)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn("qwen4exp.expert_count", str(cm.exception))
        self.assertFalse((self.t / "out.halo").exists())

    def test_ple_table_width_matches_the_metadata_key(self):
        self._verify_tokenizer()
        ok = self._dense_model()
        convert.convert(self.args(gguf=[str(ok)], out=str(self.t / "ple-ok.halo")))
        self.assertEqual(V.verify(str(self.t / "ple-ok.halo")), [])
        bad = self._dense_model(ple_width=160)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(bad)], out=str(self.t / "ple-bad.halo")))
        self.assertIn("embedding_length_per_layer_input", str(cm.exception))
        self.assertFalse((self.t / "ple-bad.halo").exists())
        for width in (160, 128):
            t = TensorInfo("per_layer_token_embd.weight", [width, 2], 30, "BF16", 0)
            convert.check_ple_type([("per_layer_token_embd.weight", None, 0, 0, t)],
                                   {"qwen4exp.embedding_length_per_layer_input": width})

    def test_dense_ffn_bf16_goes_to_the_dense_pool(self):
        self._verify_tokenizer()
        path = self._dense_model()
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        rows = {r[0]: r for r in [l.split() for l in m.read("dense.index").decode().splitlines()[2:]]}
        meta = json.loads(m.read("meta"))
        for role in ("gate", "up", "down"):
            name = f"blk.0.ffn_{role}.weight"
            self.assertEqual(rows[name][2], "4")          # BF16 in the dense pool
            self.assertEqual(meta["tensors"][name]["type"], "BF16")
        self.assertEqual(V.verify(str(m.path)), [])

    def test_dense_ffn_f32_needs_compat_bf16(self):
        self._verify_tokenizer()
        path = self._dense_model(f32_ffn=True)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn("blk.0.ffn_gate.weight", str(cm.exception))
        self.assertIn("--compat-bf16", str(cm.exception))
        convert.convert(self.args(gguf=[str(path)], compat_bf16=True))
        m = self.model()
        rows = {r[0]: r for r in [l.split() for l in m.read("dense.index").decode().splitlines()[2:]]}
        meta = json.loads(m.read("meta"))
        for role in ("gate", "up", "down"):
            name = f"blk.0.ffn_{role}.weight"
            self.assertEqual(rows[name][2], "4")
            self.assertIn(name, {r["name"] for r in meta["conversions"]["tensors"]})
        self.assertEqual(V.verify(str(m.path)), [])

    def test_dense_ffn_q6k_q8_0_native_rows(self):
        self._verify_tokenizer()
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        # no n-gram table: neither the tensor nor its keys
        put_meta(g, {k: v for k, v in dense27b_kv().items()
                     if not k.startswith("qwen4exp.ple.") and k != convert.PLE_WIDTH_KEY})
        g.add("tokenizer.ggml.tokens", TOKENS)
        rng = np.random.default_rng(12)
        raw = {}
        for layer, type_name in ((0, "Q6_K"), (1, "Q8_0")):
            for role, width in (("gate", 5120), ("up", 5120), ("down", 17408)):
                rows = 2 if layer == 0 else 1
                shape = [width, rows]
                block_elems, block_bytes = BLOCK_GEOMETRY[type_name]
                data = rng.bytes(width // block_elems * block_bytes * rows)
                name = f"blk.{layer}.ffn_{role}.weight"
                g.add_raw(name, shape, type_name, data)
                raw[name] = (shape, type_name, data)
        path = g.write(self.t / "dense-ffn-00001-of-00001.gguf")
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        meta = json.loads(m.read("meta"))
        self.assertNotIn("experts", m.names())
        self.assertNotIn("experts.layout", m.names())
        gg = m.read("gguf")
        rows = {r[0]: r for r in [l.split() for l in m.read("dense.index").decode().splitlines()[2:]]}
        for name, (shape, type_name, data) in raw.items():
            entry = meta["tensors"][name]
            self.assertEqual((entry["type"], entry["shape"], entry["bytes"]), (type_name, shape, len(data)))
            self.assertEqual(gg[entry["offset"]:entry["offset"] + len(data)], data)
            row = rows[name]
            self.assertEqual((row[2], row[6], row[7], row[8]), ("0", "0", str(shape[0]), str(shape[1])))
            bits, group = ("6", "256") if type_name == "Q6_K" else ("8", "32")
            self.assertEqual(row[9:12], [bits, "0", group])
            self.assertEqual(S.QWEN.form_of(name), "BF16")
            self.assertTrue(S.QWEN.native(name, type_name))
            self.assertFalse(S.QWEN.native(name, "BF16"))
            self.assertFalse(S.is_expert(name))
        self.assertEqual((meta["gguf_kv"]["qwen4exp.expert_count"],
                          meta["gguf_kv"]["qwen4exp.expert_used_count"]), (0, 0))
        self.assertEqual(V.verify(str(m.path)), [])

    def test_dense27b_name_aware_shapes(self):
        s = synth.dense27b_shape
        self.assertEqual(s("blk.3.attn_k.weight", [2560, 512], 100), [5120, 1024])
        self.assertEqual(s("blk.3.attn_v.weight", [2560, 512], 100), [5120, 1024])
        self.assertEqual(s("blk.3.indexer.q_proj.weight", [2560, 512], 100), [5120, 512])
        self.assertEqual(s("blk.3.indexer.k_proj.weight", [2560, 128], 100), [5120, 128])
        self.assertEqual(s("blk.3.attn_q.weight", [2560, 12288], 100), [5120, 12288])
        self.assertEqual(s("blk.0.attn_qkv.weight", [2560, 10240], 100), [5120, 10240])
        self.assertEqual(s("blk.0.ssm_conv1d.weight", [4, 10240], 100), [4, 10240])
        self.assertEqual(s("blk.0.hc_attn_down.weight", [10240, 320], 100), [20480, 640])
        self.assertEqual(s("blk.1.ple_key.weight", [2560, 10240], 100), [5120, 20480])
        self.assertEqual(s("blk.1.ple_value.weight", [2560, 2560], 100), [5120, 5120])
        self.assertEqual(s("per_layer_token_embd.weight", [160, 10], 100), [320, 100])

    def test_synth_dense27b_tiny_build_converts(self):
        gguf_py = Path(os.environ.get("GGUF_PY", "/home/tcrypt/wt/llama.cpp-b13001-cpu/gguf-py"))
        if not (gguf_py / "gguf").is_dir():
            self.skipTest("llama.cpp gguf-py not found; set GGUF_PY")
        self._verify_tokenizer()
        names = {}
        def put(name, shape):
            names[name] = {"shape": list(shape)}
        put("token_embd.weight", [8, 4])
        put("output.weight", [8, 4])
        put("output_hc_down.weight", [64, 32])
        put("output_hc_up.weight", [32, 64])
        put("output_hc_norm.weight", [64])
        put("per_layer_token_embd.weight", [160, 2])
        for l, kind in ((0, "gdn"), (3, "qsa")):
            if kind == "gdn":
                for rest, shape in {
                    "attn_qkv.weight": [8, 4], "attn_gate.weight": [8, 4], "ssm_out.weight": [4, 8],
                    "ssm_conv1d.weight": [4, 8], "ssm_alpha.weight": [8, 2], "ssm_beta.weight": [8, 2],
                    "ssm_a": [2], "ssm_dt.bias": [2], "ssm_norm.weight": [2],
                    "hc_attn_down.weight": [64, 32], "hc_attn_norm.weight": [64],
                    "ffn_gate.weight": [8, 5], "ffn_up.weight": [8, 5], "ffn_down.weight": [5, 8],
                }.items():
                    put(f"blk.{l}.{rest}", shape)
            else:
                for rest, shape in {
                    "attn_q.weight": [8, 4], "attn_k.weight": [8, 2], "attn_v.weight": [8, 2],
                    "attn_output.weight": [4, 8], "indexer.q_proj.weight": [8, 4], "indexer.k_proj.weight": [8, 2],
                    "attn_q_norm.weight": [4], "attn_k_norm.weight": [4],
                    "indexer.q_norm.weight": [2], "indexer.k_norm.weight": [2],
                    "hc_attn_down.weight": [64, 32], "hc_attn_norm.weight": [64],
                    "ffn_gate.weight": [8, 5], "ffn_up.weight": [8, 5], "ffn_down.weight": [5, 8],
                }.items():
                    put(f"blk.{l}.{rest}", shape)
        for rest, shape in (("ple_key.weight", [8, 4]), ("ple_value.weight", [8, 8]),
                            ("ple_conv1d.weight", [4, 8]), ("ple_norm_conv.weight", [8]),
                            ("ple_norm_key.weight", [8]), ("ple_norm_query.weight", [8])):
            put(f"blk.1.{rest}", shape)
        meta = {
            "gguf_kv": {"general.architecture": "qwen4exp", **dense27b_kv(),
                       "qwen4exp.expert_count": 0, "qwen4exp.expert_used_count": 0,
                       "qwen4exp.ple.layers": [1], "tokenizer.ggml.tokens": TOKENS},
            "tensors": names,
        }
        template = self.t / "dense27b-template.halo"
        w = ModelWriter(str(template))
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()
        out = self.t / "dense27b-tiny.gguf"
        r = subprocess.run([sys.executable, str(Path(synth.__file__)), "--pack", str(template),
                            "--gguf-py", str(gguf_py), "--out", str(out), "--shape", "dense27b",
                            "--layers", "4", "--ple-vocab", "4", "--seed", "3"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        src = S.SourceModel([out])
        g = src.files[0]
        md = g.metadata
        self.assertEqual(md["qwen4exp.block_count"], 4)
        self.assertEqual(md["qwen4exp.embedding_length"], 5120)
        self.assertEqual(md["qwen4exp.embedding_length_per_layer_input"], 320)
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 0, 0, 4])
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [1, 1, 1, 0])
        for layer in range(4):
            for role in ("gate", "up", "down"):
                self.assertIn(f"blk.{layer}.ffn_{role}.weight", src.where)
        self.assertFalse(any(n.endswith("_exps.weight") or n.endswith("ffn_gate_inp.weight")
                             for n in src.where))
        ple_rows = sum(4 + 2 * h for h in range(16))
        ple = src.where["per_layer_token_embd.weight"][1]
        self.assertEqual((ple.type_name, list(ple.shape)), ("BF16", [320, ple_rows]))
        convert.convert(self.args(gguf=[str(out)], out=str(self.t / "synth.halo"),
                                  compat_bf16=True, no_vision=True))
        self.assertEqual(V.verify(str(self.t / "synth.halo")), [])

        r = subprocess.run([sys.executable, str(Path(synth.__file__)), "--pack", str(template),
                            "--gguf-py", str(gguf_py), "--out", str(out), "--shape", "dense27b-ff14336"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("already 5120 wide", r.stderr)

    def test_synth_dense_shape_takes_the_indexer_from_the_keys(self):
        for shape_name, heads, width in (("dense27b", 4, 128), ("dense27b-ff14336", 16, 256)):
            kv = synth.SHAPES[shape_name]["kv"]
            shape = lambda name, src: synth.dense_shape(name, src, kv, 7)
            with self.subTest(shape=shape_name):
                self.assertEqual(shape("blk.3.indexer.q_proj.weight", [2048, 512]), [5120, heads * width])
                self.assertEqual(shape("blk.3.indexer.k_proj.weight", [2048, 128]), [5120, width])
                self.assertEqual(shape("blk.3.indexer.q_norm.weight", [128]), [width])
                self.assertEqual(shape("blk.3.attn_q.weight", [2048, 4096]), [5120, 12288])
        self.assertEqual(synth.SHAPES["dense27b-ff14336"]["kv"]["qwen4exp.feed_forward_length"], 14336)

    def _flash_template(self, path):
        names = {}

        def put(name, shape):
            names[name] = {"shape": list(shape)}

        for name, shape in {
            "token_embd.weight": [8, 4], "output.weight": [8, 4],
            "output_hc_down.weight": [64, 32], "output_hc_up.weight": [32, 64], "output_hc_norm.weight": [64],
            "per_layer_token_embd.weight": [160, 2],
        }.items():
            put(name, shape)
        shared = {
            "ffn_gate_inp.weight": [8, 4], "ffn_gate_inp_shexp.weight": [8],
            "ffn_gate_shexp.weight": [8, 4], "ffn_up_shexp.weight": [8, 4], "ffn_down_shexp.weight": [4, 8],
            "hc_attn_down.weight": [64, 32], "hc_attn_up.weight": [32, 64], "hc_attn_inject.weight": [64, 4],
            "hc_attn_norm.weight": [64], "hc_ffn_down.weight": [64, 32], "hc_ffn_up.weight": [32, 64],
            "hc_ffn_inject.weight": [64, 4], "hc_ffn_norm.weight": [64],
        }
        gdn = {**shared,
               "attn_qkv.weight": [8, 4], "attn_gate.weight": [8, 4], "ssm_out.weight": [4, 8],
               "ssm_conv1d.weight": [4, 8], "ssm_alpha.weight": [8, 2], "ssm_beta.weight": [8, 2],
               "ssm_a": [2], "ssm_dt.bias": [2], "ssm_norm.weight": [2]}
        qsa = {**shared,
               "attn_q.weight": [8, 4], "attn_k.weight": [8, 2], "attn_v.weight": [8, 2],
               "attn_output.weight": [4, 8], "attn_q_norm.weight": [4], "attn_k_norm.weight": [4],
               "indexer.q_proj.weight": [8, 4], "indexer.k_proj.weight": [8, 2],
               "indexer.q_norm.weight": [2], "indexer.k_norm.weight": [2]}
        for rest, shape in gdn.items():
            put(f"blk.0.{rest}", shape)
        for rest, shape in qsa.items():
            put(f"blk.3.{rest}", shape)
        for rest, shape in {"ple_key.weight": [8, 4], "ple_value.weight": [8, 8],
                            "ple_conv1d.weight": [4, 8], "ple_norm_conv.weight": [8],
                            "ple_norm_key.weight": [8], "ple_norm_query.weight": [8]}.items():
            put(f"blk.0.{rest}", shape)
        sizes = [4 + 2 * h for h in range(16)]
        kv = {"general.architecture": "qwen4exp", **synth.FLASH_BASE,
              "qwen4exp.ple.ngram_size": 3, "qwen4exp.ple.heads_per_ngram": 8,
              "qwen4exp.ple.conv_kernel": 4, "qwen4exp.ple.layer_multipliers": [3, 5, 7],
              "qwen4exp.ple.head_vocab_sizes": sizes,
              "qwen4exp.ple.head_offsets": [sum(sizes[:i]) for i in range(16)],
              "qwen4exp.ple.layers": [0], "qwen4exp.attention.recurrent_layers": [1, 1, 1, 0],
              "tokenizer.ggml.tokens": TOKENS}
        w = ModelWriter(str(path))
        w.add_bytes("meta", json.dumps({"gguf_kv": kv, "tensors": names}).encode())
        w.close()

    def test_synth_flash_candidates_tiny_builds_convert(self):
        gguf_py = Path(os.environ.get("GGUF_PY", "/home/tcrypt/wt/llama.cpp-b13001-cpu/gguf-py"))
        if not (gguf_py / "gguf").is_dir():
            self.skipTest("llama.cpp gguf-py not found; set GGUF_PY")
        self._verify_tokenizer()
        cases = {"flash-indexer16x256": (4, 10, 10), "flash-hc640": (1, 10, 10), "flash-256x8": (1, 8, 8)}
        for shape, (layers, experts, used) in cases.items():
            with self.subTest(shape=shape), tempfile.TemporaryDirectory(dir=self.t) as tmp:
                d = Path(tmp)
                template = d / "flash-template.halo"
                self._flash_template(template)
                out = d / f"{shape}.gguf"
                r = subprocess.run([sys.executable, str(Path(synth.__file__)), "--pack", str(template),
                                    "--gguf-py", str(gguf_py), "--out", str(out), "--shape", shape,
                                    "--layers", str(layers), "--experts", str(experts), "--ple-vocab", "4",
                                    "--seed", "3"], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                src = S.SourceModel([out])
                md = src.files[0].metadata
                self.assertEqual(md["qwen4exp.block_count"], layers)
                self.assertEqual(md["qwen4exp.embedding_length"], 2560)
                self.assertEqual(md["qwen4exp.expert_count"], experts)
                self.assertEqual(md["qwen4exp.expert_used_count"], used)
                if shape == "flash-indexer16x256":
                    self.assertEqual((md["qwen4exp.attention.indexer.head_count"],
                                      md["qwen4exp.attention.indexer.key_length"]), (16, 256))
                    self.assertEqual(list(src.where["blk.3.indexer.q_proj.weight"][1].shape), [2560, 4096])
                    self.assertEqual(list(src.where["blk.3.indexer.k_proj.weight"][1].shape), [2560, 256])
                    self.assertEqual(list(src.where["blk.3.indexer.q_norm.weight"][1].shape), [256])
                elif shape == "flash-hc640":
                    self.assertEqual(md["qwen4exp.hyper_connection.low_rank"], 640)
                    self.assertEqual(list(src.where["blk.0.hc_attn_down.weight"][1].shape), [10240, 640])
                    self.assertEqual(list(src.where["blk.0.hc_attn_up.weight"][1].shape), [640, 10240])
                    self.assertEqual(list(src.where["output_hc_down.weight"][1].shape), [10240, 640])
                else:
                    self.assertEqual(synth.SHAPES[shape]["kv"]["qwen4exp.expert_count"], 256)
                convert.convert(self.args(gguf=[str(out)], out=str(d / "pack.halo"),
                                          compat_bf16=True, no_vision=True))
                self.assertEqual(V.verify(str(d / "pack.halo")), [])

    def test_synth_a3b_no_ple_drops_table_tensors_and_keys(self):
        gguf_py = Path(os.environ.get("GGUF_PY", "/home/tcrypt/wt/llama.cpp-b13001-cpu/gguf-py"))
        if not (gguf_py / "gguf").is_dir():
            self.skipTest("llama.cpp gguf-py not found; set GGUF_PY")
        names = {}
        def put(name, shape):
            names[name] = {"shape": list(shape)}
        for name, shape in {
            "token_embd.weight": [8, 6], "output.weight": [8, 6],
            "output_hc_down.weight": [64, 32], "output_hc_up.weight": [32, 64], "output_hc_norm.weight": [64],
            "per_layer_token_embd.weight": [32, 4],
            "blk.0.attn_qkv.weight": [8, 4], "blk.0.attn_gate.weight": [8, 4], "blk.0.ssm_out.weight": [4, 8],
            "blk.0.ssm_conv1d.weight": [4, 8], "blk.0.ssm_alpha.weight": [8, 2], "blk.0.ssm_beta.weight": [8, 2],
            "blk.0.ssm_a": [2], "blk.0.ssm_dt.bias": [2], "blk.0.ssm_norm.weight": [2],
            "blk.0.hc_attn_down.weight": [64, 32], "blk.0.hc_attn_up.weight": [32, 64],
            "blk.0.hc_attn_inject.weight": [64, 4], "blk.0.hc_attn_norm.weight": [64],
            "blk.0.hc_ffn_down.weight": [64, 32], "blk.0.hc_ffn_up.weight": [32, 64],
            "blk.0.hc_ffn_inject.weight": [64, 4], "blk.0.hc_ffn_norm.weight": [64],
            "blk.0.ffn_gate_inp.weight": [8, 4], "blk.0.ffn_gate_inp_shexp.weight": [8],
            "blk.0.ffn_gate_shexp.weight": [8, 5], "blk.0.ffn_up_shexp.weight": [8, 5],
            "blk.0.ffn_down_shexp.weight": [5, 8],
            "blk.0.ple_key.weight": [8, 4], "blk.0.ple_value.weight": [8, 8],
            "blk.0.ple_conv1d.weight": [4, 8], "blk.0.ple_norm_conv.weight": [8],
            "blk.0.ple_norm_key.weight": [8], "blk.0.ple_norm_query.weight": [8],
        }.items():
            put(name, shape)
        kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 40,
              "qwen4exp.embedding_length": 2048, "qwen4exp.expert_count": 256,
              "qwen4exp.expert_used_count": 8, "qwen4exp.expert_feed_forward_length": 512,
              "qwen4exp.attention.head_count": 16, "qwen4exp.attention.head_count_kv": 2,
              "qwen4exp.attention.key_length": 256, "qwen4exp.attention.indexer.head_count": 4,
              "qwen4exp.attention.indexer.key_length": 128, "qwen4exp.full_attention_interval": 4,
              "qwen4exp.ssm.state_size": 128, "qwen4exp.ssm.group_count": 16,
              "qwen4exp.ssm.time_step_rank": 32, "qwen4exp.ssm.conv_kernel": 4,
              "qwen4exp.ssm.inner_size": 4096, "qwen4exp.hyper_connection.count": 4,
              "qwen4exp.hyper_connection.low_rank": 256, "qwen4exp.embedding_length_per_layer_input": 128,
              "qwen4exp.ple.layers": [0], "qwen4exp.ple.ngram_size": 3,
              "qwen4exp.ple.heads_per_ngram": 8, "qwen4exp.ple.conv_kernel": 4,
              "qwen4exp.ple.head_vocab_sizes": [2] * 16, "qwen4exp.ple.head_offsets": [2 * i for i in range(16)],
              "qwen4exp.ple.layer_multipliers": [3, 5, 7], "tokenizer.ggml.tokens": TOKENS}
        template = self.t / "a3b-template.halo"
        w = ModelWriter(str(template))
        w.add_bytes("meta", json.dumps({"gguf_kv": kv, "tensors": names}).encode())
        w.close()
        out = self.t / "a3b-nople.gguf"
        r = subprocess.run([sys.executable, str(Path(synth.__file__)), "--pack", str(template),
                            "--gguf-py", str(gguf_py), "--out", str(out), "--shape", "a3b",
                            "--layers", "1", "--experts", "8", "--ple-vocab", "4", "--no-ple"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        src = S.SourceModel([out])
        g = src.files[0]
        self.assertNotIn("per_layer_token_embd.weight", src.where)
        self.assertFalse(any(".ple_" in n for n in src.where))
        self.assertFalse(any(k.startswith("qwen4exp.ple.") or k == "qwen4exp.embedding_length_per_layer_input"
                             for k in g.metadata))
        self.assertEqual(g.metadata["qwen4exp.expert_count"], 8)

    def test_dense_27b_shape_is_checked_before_the_writer(self):
        self._verify_tokenizer()
        path = self._dense_model({"qwen4exp.block_count": 63})
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn("qwen4exp.block_count", str(cm.exception))
        self.assertFalse((self.t / "out.halo").exists())
        self.assertFalse((self.t / "out.halo.partial").exists())

    def test_sparse_expert_metadata_and_sections_are_preserved(self):
        self._verify_tokenizer()
        path = self._dense_model({"qwen4exp.expert_count": N_EXPERT, "qwen4exp.expert_used_count": 1},
                                 with_experts=True)
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        self.assertIn("experts", m.names())
        self.assertIn("experts.layout", m.names())
        kv = json.loads(m.read("meta"))["gguf_kv"]
        self.assertEqual((kv["qwen4exp.expert_count"], kv["qwen4exp.expert_used_count"]), (N_EXPERT, 1))
        self.assertEqual(V.verify(str(m.path)), [])

    def test_experts_and_layout(self):
        convert.convert(self.args())
        m = self.model()
        blobs = b""
        for l in range(N_LAYERS):
            parts = [self.experts[(l, r)].reshape(N_EXPERT, -1) for r in ("gate", "up", "down")]
            blobs += np.concatenate(parts, axis=1).tobytes()
        self.assertEqual(m.read("experts"), blobs)
        blob = (24 * 3) // N_EXPERT * 4              # bytes per expert: gate + up + down, F32
        lines = m.read("experts.layout").decode().splitlines()
        self.assertEqual(lines[0], f"# experts v5: layer gu_type d_type offset blob_bytes "
                                   f"(n_expert {N_EXPERT}, total {2 * blob * N_EXPERT})")
        self.assertEqual(lines[1:], [f"0 0 0 0 {blob}", f"1 0 0 {blob * N_EXPERT} {blob}"])

    def test_dense(self):
        convert.convert(self.args())
        m = self.model()
        rows = [l.split() for l in m.read("dense.index").decode().splitlines()]
        self.assertEqual(rows[0], ["#", "dense", "index", "v3"])
        by = {r[0]: r for r in rows[2:]}
        pool = m.read("dense")
        # the router is BF16 in the pool (exact narrowing); a plain float tensor is stored as it is
        r = by["blk.0.ffn_gate_inp.weight"]
        self.assertEqual(r[2], "4")
        off, n = int(r[3]), int(r[4])
        self.assertEqual(pool[off:off + n], (self.router.view(np.uint32) >> 16).astype("<u2").tobytes())
        r = by["blk.0.attn_q.weight"]
        self.assertEqual(r[2], "2")
        self.assertEqual(pool[int(r[3]):int(r[3]) + int(r[4])], self.attn.astype("<f4").tobytes())
        # F32 PLE conv: kind 3 (narrowed by the loader), 2 bytes an element in the arena
        r = by["blk.0.ple_conv1d.weight"]
        self.assertEqual((r[2], int(r[4]), int(r[6])), ("3", self.conv.nbytes, self.conv.nbytes // 2))
        # a quantized tensor is only listed; the PLE table and the experts are not listed at all
        self.assertEqual(by["blk.0.attn_gate.weight"][4], "0")
        self.assertNotIn("per_layer_token_embd.weight", by)
        self.assertFalse(any("_exps" in k for k in by))
        self.assertEqual(rows[1][:2], ["#", "align"])
        arena = [int(r[5]) for r in rows[2:]]
        self.assertEqual(arena, sorted(arena))
        self.assertTrue(all(a % 64 == 0 for a in arena))
        self.assertEqual(int(rows[1][4]), (arena[-1] + (int(rows[-1][6]) + 63) // 64 * 64))

    def test_gguf_section_and_meta(self):
        convert.convert(self.args())
        m = self.model()
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["format"], "halo")
        self.assertEqual(meta["name"], "Tiny")
        self.assertEqual(meta["gguf_kv"]["qwen.block_count"], N_LAYERS)
        self.assertEqual(meta["gguf_kv"]["qwen.rope.freqs"], [0.5, 1.5])
        self.assertEqual(meta["gguf_kv"]["qwen.nan"], "inf")
        self.assertNotIn("qwen4exp.expert_count", meta["gguf_kv"])
        self.assertNotIn("qwen4exp.expert_used_count", meta["gguf_kv"])
        tens = meta["tensors"]
        self.assertFalse(any("_exps" in k for k in tens))
        self.assertIn("per_layer_token_embd.weight", tens)
        self.assertEqual(tens["token_embd.weight"]["offset"], 0)
        gg = m.read("gguf")
        o = tens["token_embd.weight"]["offset"]
        self.assertEqual(gg[o:o + self.embd.nbytes], self.embd.astype("<f4").tobytes())
        self.assertEqual(o % 4096, 0)
        # the PLE table is stored as BF16 (a type the reader takes), byte for byte
        o = tens["per_layer_token_embd.weight"]["offset"]
        self.assertEqual(gg[o:o + len(self.ple_bf16)], self.ple_bf16)
        self.assertEqual(o % 4096, 0)
        self.assertEqual(tens["per_layer_token_embd.weight"]["type"], "BF16")
        self.assertEqual(tens["blk.0.attn_gate.weight"]["type"], "Q2_0")
        self.assertEqual(meta["vision"]["mmproj"], "vision/mmproj")
        self.assertEqual(meta["sources"][0]["size"], self.gguf.stat().st_size)
        self.assertEqual(meta["version"], 2)
        for k in ("profile", "hc8", "sampling", "engine_args"):
            self.assertNotIn(k, meta)
        self.assertEqual(meta["converter"], {"tool": "tools/convert/convert.py"})
        self.assertEqual(meta["gguf_kv"]["general.sampling.top_k"], 20)
        self.assertIsNone(meta["mtp"])
        lic = meta["license"]
        self.assertEqual(lic["name"], "Qwen Community License 1.0")
        self.assertEqual(lic["text"], (Path(convert.__file__).parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8"))
        self.assertEqual(lic["quantized_by"], "Someone")
        self.assertEqual(set(lic), {"name", "text", "quantized_by"})

    def test_alternate_license_keys_are_recorded(self):
        self._verify_tokenizer()
        extra = {"general.license": "Apache-2.0",
                 "general.license.name": "Apache License 2.0",
                 "general.license.link": "https://www.apache.org/licenses/LICENSE-2.0"}
        path = self._dense_model(kv=extra)
        convert.convert(self.args(gguf=[str(path)], out=str(self.t / "license.halo")))
        m = ModelFile(str(self.t / "license.halo"))
        meta = json.loads(m.read("meta"))
        lic = meta["license"]
        self.assertEqual(lic["name"], "Qwen Community License 1.0")
        self.assertIn("text", lic)
        for key, value in extra.items():
            self.assertEqual(meta["gguf_kv"][key], value)
            self.assertEqual(lic[key], value)
        self.assertEqual(V.verify(str(m.path)), [])

    def test_without_drafter(self):
        convert.convert(self.args())
        m = self.model()
        self.assertFalse([n for n in m.names() if n.startswith("mtp/")])

    def test_the_magic_and_a_file_written_before_the_rename(self):
        convert.convert(self.args())
        pack = self.t / "out.halo"
        with open(pack, "rb") as f:
            self.assertEqual(f.read(8), b"HALOCLMF")
        # the same bytes with the legacy magic: every pack on disk carries it, and it reads the same sections
        data = bytearray(pack.read_bytes())
        data[:8] = b"BASALTMF"
        legacy = self.t / "legacy.halo"
        legacy.write_bytes(data)
        new, old = ModelFile(str(pack)), ModelFile(str(legacy))
        self.assertEqual(old.names(), new.names())
        self.assertEqual(old.read("meta"), new.read("meta"))
        self.assertTrue(old.verify("meta"))
        # neither magic: the reader says what it is looking for
        data[:8] = b"NOTAPACK"
        (self.t / "bad.halo").write_bytes(data)
        with self.assertRaises(ValueError) as c:
            ModelFile(str(self.t / "bad.halo"))
        self.assertIn("not a Halocline model file", str(c.exception))

    def test_hc8_from_the_pack_matrices(self):
        convert.convert(self.args())
        t = H.read_table(self.model().read("hc8"))
        self.assertEqual(list(t), ["blk.1.hc_attn_down.weight", "output_hc_up.weight"])
        for name, a in (("blk.1.hc_attn_down.weight", self.hc_down), ("output_hc_up.weight", self.hc_up)):
            rows, cols = a.shape[1], a.shape[0]
            u16 = (a.view(np.uint32) >> 16).astype(np.uint16).reshape(rows, cols)
            self.assertEqual(t[name][:2], (rows, cols))
            self.assertEqual(t[name][3], H.quantize(u16), name)

    # ---------------------------------------------------------------- refusals and options
    def test_no_vision_and_overwrite(self):
        convert.convert(self.args(no_vision=True))
        self.assertNotIn("vision/mmproj", self.model().names())
        with self.assertRaises(SystemExit):
            convert.convert(self.args())
        convert.convert(self.args(force=True))
        self.assertIn("vision/mmproj", self.model().names())

    def test_vision_sections(self):
        src = self.t / "extra.bin"
        src.write_bytes(b"0123456789")
        self.vision = lambda mm, nat: [("vision/a", b"inline", None, 0, 6), ("vision/b", None, str(src), 2, 5)]
        convert.convert(self.args())
        m = self.model()
        self.assertEqual(m.read("vision/a"), b"inline")
        self.assertEqual(m.read("vision/b"), b"23456")
        self.assertEqual(json.loads(m.read("meta"))["vision"]["extra"], ["vision/a", "vision/b"])

    def test_router_not_bf16_is_refused(self):
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add_f32("blk.0.ffn_gate_inp.weight", np.full((8, N_EXPERT), 0.10001, dtype=np.float32))
        for role, shape in (("gate", (3, 2, N_EXPERT)), ("up", (3, 2, N_EXPERT)), ("down", (2, 3, N_EXPERT))):
            g.add_f32(f"blk.0.ffn_{role}_exps.weight", np.zeros(shape, dtype=np.float32))
        path = g.write(self.t / "bad.gguf")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn("requires BF16", str(cm.exception))
        self.assertFalse((self.t / "out.halo").exists())
        self.assertFalse((self.t / "out.halo.partial").exists())

    def test_ple_table_type_refused(self):
        # issue #57 option 3: a PLE table type the reader does not take dies at convert time, naming
        # the type, before a whole pack is written for nothing
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add_f32("per_layer_token_embd.weight", self.ple)   # F32: the reader takes IQ4_NL, Q5_0, Q8_0, Q5_1 or BF16
        path = g.write(self.t / "bad-ple.gguf")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn("per_layer_token_embd.weight is F32", str(cm.exception))
        self.assertFalse((self.t / "out.halo").exists())
        self.assertFalse((self.t / "out.halo.partial").exists())

    def test_ple_table_q5_1_converts_byte_for_byte(self):
        # #58: the reader takes Q5_1 (ngram.cpp), so the gate must let it through and the
        # table must be copied as stored -- byte for byte, like the BF16 table above.
        # Q5_1 blocks are 32 elements / 24 bytes, so the table is [32, 2] = 64 elements = 48 B.
        q51 = bytes(range(48))
        rng = np.random.default_rng(0)
        g, _ = self._full_model(rng, ple_type="Q5_1", ple_shape=[32, 2], ple_bytes=q51)
        path = g.write(self.t / "q51-00001-of-00001.gguf")
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        meta = json.loads(m.read("meta"))
        tens = meta["tensors"]
        self.assertEqual(tens["per_layer_token_embd.weight"]["type"], "Q5_1")
        gg = m.read("gguf")
        o = tens["per_layer_token_embd.weight"]["offset"]
        self.assertEqual(gg[o:o + len(q51)], q51)

    def test_ple_reader_types_mirror_ngram_cpp(self):
        # Anti-drift: convert.PLE_READER_TYPES must equal the strcmp(t->type_name(), "...")
        # branches in ngram.cpp's PleFormat reader. When the reader takes a new type
        # (e.g. Q5_1, #58) this fails until PLE_READER_TYPES is updated, so a converted
        # pack never carries a PLE table the reader would reject at serve time.
        import re
        ngram = (Path(__file__).resolve().parents[2]
                 / "src" / "models" / "qwen4exp" / "kernels" / "ngram.cpp")
        src = ngram.read_text(encoding="utf-8")
        found = re.findall(r'strcmp\(\s*t->type_name\(\)\s*,\s*"([A-Za-z0-9_]+)"\s*\)', src)
        self.assertTrue(found, "no strcmp(t->type_name(), ...) branches found in ngram.cpp")
        self.assertEqual(
            set(found), set(convert.PLE_READER_TYPES),
            f"ngram.cpp reader takes {sorted(set(found))} but convert.PLE_READER_TYPES = "
            f"{sorted(convert.PLE_READER_TYPES)}")

    def test_draft_vocab_needs_the_drafter(self):
        (self.t / "dv.bin").write_bytes(np.array([0, 1], dtype="<i4").tobytes())
        with self.assertRaises(SystemExit):
            convert.convert(self.args(draft_vocab=str(self.t / "dv.bin")))

    # ---------------------------------------------------------------- per-layer expert formats
    def mixed_gguf(self, gu_types):
        """A GGUF whose layer l has gate/up of gu_types[l] (K-quant blocks, random bytes) and Q8_0 down."""
        rng = np.random.default_rng(7)
        blk = {"Q5_K": 176, "Q6_K": 210}
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("qwen.block_count", len(gu_types), "u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add_f32("token_embd.weight", self.embd)
        g.add_raw("per_layer_token_embd.weight", list(self.ple.shape), "BF16", self.ple_bf16)
        raw = {}
        for l, gt in enumerate(gu_types):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", self.router)
            for role, t, cols, nb in (("gate", gt, 256, blk[gt]), ("up", gt, 256, blk[gt]), ("down", "Q8_0", 32, 34)):
                data = rng.bytes(nb * 2 * N_EXPERT)
                raw[(l, role)] = data
                g.add_raw(f"blk.{l}.ffn_{role}_exps.weight", [cols, 2, N_EXPERT], t, data)
        return g.write(self.t / "mixed-00001-of-00001.gguf"), raw

    def test_mixed_k_quant_layers_are_copied_byte_for_byte(self):
        types = ["Q5_K", "Q6_K", "Q5_K"]
        path, raw = self.mixed_gguf(types)
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        out, off = m.read("experts"), 0
        lines = m.read("experts.layout").decode().splitlines()[1:]
        sizes = {"Q5_K": 176, "Q6_K": 210}
        for l, gt in enumerate(types):
            blob = 2 * (2 * sizes[gt]) + 2 * 34
            self.assertEqual(lines[l], f"{l} {13 if gt == 'Q5_K' else 14} 8 {off} {blob}")
            for e in range(N_EXPERT):
                want = b"".join(raw[(l, r)][e * (len(raw[(l, r)]) // N_EXPERT):(e + 1) * (len(raw[(l, r)]) // N_EXPERT)]
                                for r in ("gate", "up", "down"))
                self.assertEqual(out[off + e * blob:off + (e + 1) * blob], want, (l, e))
            off += blob * N_EXPERT
        self.assertEqual(off, len(out))

    def test_gate_up_of_two_types_write_a_v7_layout(self):
        g = GGUFWriter()
        rng = np.random.default_rng(1)
        g.add("general.architecture", "qwen4exp")
        g.add("qwen.block_count", 2, "u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add_f32("token_embd.weight", self.embd)
        g.add_raw("per_layer_token_embd.weight", list(self.ple.shape), "BF16", self.ple_bf16)
        raw = {}
        for l, (gt, ut) in enumerate((("Q5_K", "Q5_K"), ("Q5_K", "Q6_K"))):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", self.router)
            for role, t, cols, nb in (("gate", gt, 256, 176), ("up", ut, 256, 176 if ut == "Q5_K" else 210),
                                      ("down", "Q8_0", 32, 34)):
                raw[(l, role)] = rng.bytes(nb * 2 * N_EXPERT)
                g.add_raw(f"blk.{l}.ffn_{role}_exps.weight", [cols, 2, N_EXPERT], t, raw[(l, role)])
        path = g.write(self.t / "mix-00001-of-00001.gguf")
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        b0, b1 = 2 * (176 + 176 + 34), 2 * (176 + 210 + 34)
        lines = m.read("experts.layout").decode().splitlines()
        self.assertEqual(lines[0], f"# experts v7: layer gu_type d_type offset blob_bytes up_type "
                                   f"(n_expert {N_EXPERT}, total {(b0 + b1) * N_EXPERT})")
        self.assertEqual(lines[1:], [f"0 13 8 0 {b0} 13", f"1 13 8 {b0 * N_EXPERT} {b1} 14"])
        out = m.read("experts")
        e = 1
        want = b"".join(raw[(1, r)][e * (len(raw[(1, r)]) // N_EXPERT):(e + 1) * (len(raw[(1, r)]) // N_EXPERT)]
                        for r in ("gate", "up", "down"))
        self.assertEqual(out[b0 * N_EXPERT + e * b1:b0 * N_EXPERT + (e + 1) * b1], want)

    def test_sections_from_with_gguf(self):
        import pack_vision
        self.vision = pack_vision.vision_sections
        convert.convert(self.args(out=str(self.t / "base.halo")))
        base = ModelFile(str(self.t / "base.halo"))
        path, _ = self.mixed_gguf(["Q6_K", "Q5_K"])
        convert.convert(self.args(gguf=[str(path)], out=str(self.t / "new.halo"), sections_from=str(self.t / "base.halo"),
                                  mmproj=None, name="Mixed"))
        m = ModelFile(str(self.t / "new.halo"))
        for n in m.names():
            self.assertTrue(m.verify(n), n)
        self.assertEqual(m.read("vision/mmproj"), base.read("vision/mmproj"))
        self.assertNotIn("profile", m.names())
        self.assertEqual(H.read_table(m.read("hc8")), {})        # the mixed GGUF has no hyper-connection matrices
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["sections_from"]["copied"], [n for n in base.names() if n != "vision/text_vocab"
                                                           and n.startswith(("mtp/", "vision/"))])
        self.assertEqual(m.read("vision/text_vocab"), pack_vision.vocab_only_gguf(str(path)))
        self.assertEqual(meta["vision"], json.loads(base.read("meta"))["vision"])
        self.assertEqual(m.read("experts.layout").decode().splitlines()[1].split()[:3], ["0", "14", "8"])

    def test_help(self):
        r = subprocess.run([sys.executable, str(Path(convert.__file__)), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        for flag in ("--gguf", "--mtp-source", "--mtp-dense", "--mmproj", "--draft-vocab"):
            self.assertIn(flag, r.stdout)
        for flag in ("--profile", "--hc8"):
            self.assertNotIn(flag, r.stdout)

    def test_checkpoint_path_takes_mtp_dense_only(self):
        run = lambda *x: subprocess.run([sys.executable, str(Path(convert.__file__)), "--sections-from", str(self.t / "b"),
                                         "--checkpoint", str(self.t), "--out", str(self.t / "o"), *x],
                                        capture_output=True, text=True)
        r = run("--mtp-dense", str(self.t / "missing.bin"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("missing input", r.stderr)
        r = run("--mtp-source", str(self.t))
        self.assertEqual(r.returncode, 2)
        self.assertIn("--mtp-dense", r.stderr)


class DrafterTest(unittest.TestCase):
    """The draft layer's sections at tiny dimensions."""

    H, FF, NE = 64, 64, 2

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        rng = np.random.default_rng(1)
        manifest, self.vals = [], {}

        def put(name, shape):
            u16 = (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
            f = name.replace(".", "_") + ".bin"
            u16.tofile(self.src / f)
            self.vals[name] = (u16.astype(np.uint32) << 16).view(np.float32)
            manifest.append({"name": name, "shape": list(shape), "file": f, "sha256": "0" * 64})

        put("mtp.fc_embedding.weight", (4, 64))                       # Q8_0
        put("mtp.hyper_connection_mixer.hc_norm.weight", (8,))        # norm: F32, +1
        put("mtp.layers.0.mlp.gate.weight", (4, 64))                  # BF16 as it is
        put("mtp.layers.0.mlp.experts.gate_up_proj", (self.NE, 2 * self.FF, self.H))
        put("mtp.layers.0.mlp.experts.down_proj", (self.NE, self.H, self.FF))
        (self.src / "mtp-manifest.json").write_text(json.dumps(manifest))

    def tearDown(self):
        self.tmp.cleanup()

    def test_dense(self):
        m = S.Mtp(self.src)
        blob = b"".join(m.dense_chunks())
        lines = [l.split() for l in m.dense_index().decode().splitlines()]
        self.assertEqual([l[0] for l in lines],
                         ["fc_embedding.weight", "hyper_connection_mixer.hc_norm.weight", "mlp.gate.weight"])
        by = {l[0]: l for l in lines}
        kind, rows, cols, off, n = by["fc_embedding.weight"][1:]
        self.assertEqual((kind, rows, cols, off), ("q8_0", "4", "64", "0"))
        self.assertEqual(blob[:int(n)], S.q8_0(self.vals["mtp.fc_embedding.weight"]))
        kind, rows, cols, off, n = by["hyper_connection_mixer.hc_norm.weight"][1:]
        self.assertEqual((kind, rows, cols), ("f32", "1", "8"))
        self.assertEqual(int(off) % 256, 0)
        got = np.frombuffer(blob[int(off):int(off) + int(n)], dtype="<f4")
        np.testing.assert_array_equal(got, self.vals["mtp.hyper_connection_mixer.hc_norm.weight"] + 1.0)
        kind, rows, cols, off, n = by["mlp.gate.weight"][1:]
        self.assertEqual(kind, "bf16")
        got = np.frombuffer(blob[int(off):int(off) + int(n)], dtype="<u2")
        np.testing.assert_array_equal((got.astype(np.uint32) << 16).view(np.float32).reshape(4, 64),
                                      self.vals["mtp.layers.0.mlp.gate.weight"])

    def test_experts(self):
        m = S.Mtp(self.src)
        blobs = list(m.expert_chunks())
        self.assertEqual(len(blobs), self.NE)
        size = 3 * (self.H * self.FF * 18 // 64)
        self.assertTrue(all(len(b) == size for b in blobs))
        # layout: the gate/up code plane first (rows interleaved: gate r, up r), then the down codes, then the scales
        gu = self.vals["mtp.layers.0.mlp.experts.gate_up_proj"][1]
        q_gate0 = S.q2_0(gu[0]).reshape(1, 18)
        q_up0 = S.q2_0(gu[self.FF]).reshape(1, 18)
        codes = np.frombuffer(blobs[1], dtype=np.uint8)
        self.assertEqual(codes[0:16].tobytes(), q_gate0[0, 2:].tobytes())
        self.assertEqual(codes[16:32].tobytes(), q_up0[0, 2:].tobytes())
        scales_at = 2 * self.FF * 16 + self.H * (self.FF // 64) * 16
        self.assertEqual(blobs[1][scales_at:scales_at + 2], q_gate0[0, :2].tobytes())
        self.assertEqual(blobs[1][scales_at + 2:scales_at + 4], q_up0[0, :2].tobytes())

    def test_q2_0_is_a_valid_quantization(self):
        x = np.random.default_rng(2).standard_normal(256).astype(np.float32)
        b = S.q2_0(x).reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
        back = ((codes - 1.0) * d).reshape(-1)
        self.assertLess(float(np.abs(back - x).mean()), 0.5 * float(np.abs(x).mean()))

    def test_in_a_model(self):
        t = ConvertTest("test_sections")
        t.setUp()
        try:
            (t.t / "dv.bin").write_bytes(np.array([0, 1, 5], dtype="<i4").tobytes())
            convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin")))
            m = t.model()
            self.assertEqual({n for n in m.names() if n.startswith("mtp/")},
                             {"mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab"})
            self.assertEqual(len(m.read("mtp/experts")), self.NE * 3 * (self.H * self.FF * 18 // 64))
            self.assertEqual(m.read("mtp/draft_vocab"), (t.t / "dv.bin").read_bytes())
            (t.t / "dv.bin").write_bytes(np.array([0, 6], dtype="<i4").tobytes())      # 6 is outside the 6 tokens
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin"), force=True))
        finally:
            t.tearDown()

    def test_tuned_dense(self):
        t = ConvertTest("test_sections")
        t.setUp()
        try:
            mtp = S.Mtp(self.src)
            plain = b"".join(mtp.dense_chunks())
            tuned = bytes(b ^ 0x5A for b in plain)
            f = t.t / "tuned.bin"
            f.write_bytes(tuned)
            convert.convert(t.args(mtp_source=str(self.src), mtp_dense=str(f)))
            m = t.model()
            self.assertEqual(m.read("mtp/dense"), tuned)
            self.assertEqual(m.read("mtp/dense.index"), mtp.dense_index())
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["mtp"]["dense"], {"tuning": "self_distilled", "sha256": hashlib.sha256(tuned).hexdigest()})
            f.write_bytes(tuned[:-1])
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_source=str(self.src), mtp_dense=str(f), force=True))
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_dense=str(f), force=True))
        finally:
            t.tearDown()


class A3BDrafterTest(unittest.TestCase):
    """The A3B release's drafter is 2048 hidden, 512 FF and 256 experts; the manifest's shapes say so, so the
    section sizes at those widths must come out exact without a 1 GiB pair of expert files."""

    H, FF, NE = 2048, 512, 256

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        self.manifest = [
            {"name": S.MTP_EXPERTS[0], "shape": [self.NE, 2 * self.FF, self.H], "file": "gu.bin", "sha256": "0" * 64},
            {"name": S.MTP_EXPERTS[1], "shape": [self.NE, self.H, self.FF], "file": "dn.bin", "sha256": "0" * 64},
            {"name": "mtp.pre_fc_norm_hidden.weight", "shape": [self.H], "file": "norm.bin", "sha256": "0" * 64},
        ]
        (self.src / "norm.bin").write_bytes(b"\0" * (self.H * 2))
        self.write_manifest()

    def write_manifest(self):
        (self.src / "mtp-manifest.json").write_text(json.dumps(self.manifest))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_widths_come_from_the_expert_shapes(self):
        m = S.Mtp(self.src)
        self.assertEqual((m.n_expert, m.hidden, m.ff), (self.NE, self.H, self.FF))
        self.assertEqual(S.mtp_blob_size(self.H, self.FF), 884736)
        self.assertEqual(m.n_expert * S.mtp_blob_size(self.H, self.FF), 226492416)

    def test_the_dense_index_line_takes_the_manifest_shape(self):
        m = S.Mtp(self.src)
        blob = b"".join(m.dense_chunks())
        self.assertEqual(m.dense_index().decode().splitlines(),
                         ["pre_fc_norm_hidden.weight f32 1 2048 0 8192"])
        got = np.frombuffer(blob, dtype="<f4")
        self.assertEqual(got.size, self.H)
        np.testing.assert_array_equal(got, np.ones(self.H, dtype=np.float32))   # the Gemma RMSNorm +1

    def test_the_blob_math_at_a3b_widths(self):
        rng = np.random.default_rng(4)
        gu = rng.integers(0, 256, size=(2 * self.FF, self.H // 64, 18), dtype=np.uint8)
        dn = rng.integers(0, 256, size=(self.H, self.FF // 64, 18), dtype=np.uint8)
        blob = S.mtp_blob(gu, dn, self.H, self.FF)
        self.assertEqual(len(blob), 884736)
        blocks = self.H // 64
        gu_codes, dn_codes = 2 * self.FF * blocks * 16, self.H * (self.FF // 64) * 16
        self.assertEqual((gu_codes, dn_codes), (524288, 262144))
        self.assertEqual(blob[:16], gu[0, 0, 2:].tobytes())                    # gate row 0, first block
        self.assertEqual(blob[16:32], gu[0, 1, 2:].tobytes())                  # gate row 0, second block
        up = blocks * 16
        self.assertEqual(blob[up:up + 16], gu[self.FF, 0, 2:].tobytes())       # up row 0, first block
        scales = gu_codes + dn_codes
        self.assertEqual(blob[scales:scales + 2], gu[0, 0, :2].tobytes())
        self.assertEqual(blob[scales + blocks * 2:scales + blocks * 2 + 2], gu[self.FF, 0, :2].tobytes())
        dn_scales = scales + 2 * self.FF * (self.H // 64) * 2
        self.assertEqual(blob[dn_scales:dn_scales + 2], dn[0, 0, :2].tobytes())
        self.assertEqual(dn_scales + self.H * (self.FF // 64) * 2, len(blob))

    def test_expert_shapes_that_do_not_fit_each_other_are_refused(self):
        self.manifest[1]["shape"] = [self.NE, self.H, self.FF // 2]
        self.write_manifest()
        with self.assertRaises(S.ConvertError):
            S.Mtp(self.src)


class PleFp8Test(unittest.TestCase):
    """The FP8 n-gram table as Q8_0 rows: every code decodes as the plain formula says, and the Q8_0 values stay
    within about half a step (plus the fp16 scale rounding) of the exact products."""

    @staticmethod
    def decode(code: int) -> float:
        sign, e, m = -1.0 if code >> 7 else 1.0, (code >> 3) & 15, code & 7
        if e == 15 and m == 7:
            return float("nan")
        return sign * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))

    def test_table_matches_formula(self):
        want = np.array([self.decode(c) for c in range(256)], dtype=np.float32)
        np.testing.assert_array_equal(S.fp8_e4m3_table(), want)

    def test_q8_0_rows(self):
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 256, size=(7, S.PLE_DIM), dtype=np.uint8)
        codes[(codes & 0x7F) == 0x7F] = 0x38
        scale = 0.0125
        got = S.fp8_rows_to_q8_0(codes, scale)
        self.assertEqual(len(got), 7 * S.PLE_DIM // 32 * 34)
        deq = ggufq.dequantize(np.frombuffer(got, dtype=np.uint8), ggufq.GGMLQuantizationType.Q8_0).reshape(-1, 32)
        ref = (S.fp8_e4m3_table()[codes] * np.float32(scale)).reshape(-1, 32)
        step = np.abs(ref).max(axis=1, keepdims=True) / 127.0
        self.assertTrue((np.abs(deq - ref) <= step * 0.6 + 1e-9).all())

    def test_reads_safetensors_shards(self):
        rng = np.random.default_rng(2)
        shards = [rng.integers(0, 0x70, size=(r, S.PLE_DIM), dtype=np.uint8) for r in (3, 5)]
        stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
        scale_bf16 = np.array([0x3C23], dtype="<u2")            # 0.0098...
        head, data, at = {}, b"", 0
        for k, arr, dt in [(stem + "weight_scale", scale_bf16, "BF16"), (stem + "shard_0.weight", shards[0], "F8_E4M3"),
                           (stem + "shard_1.weight", shards[1], "F8_E4M3")]:
            raw = arr.tobytes()
            head[k] = {"dtype": dt, "shape": list(arr.shape) if arr.ndim > 1 else [1], "data_offsets": [at, at + len(raw)]}
            data += raw
            at += len(raw)
        hb = json.dumps(head).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.safetensors"
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + data)
            ple = S.PleFp8(str(path), chunk_rows=4)
            self.assertEqual(ple.rows, 8)
            self.assertAlmostEqual(ple.scale, float((np.uint32(0x3C23) << 16).view(np.float32)), places=9)
            got = b"".join(S._ple_job(j) for j in ple.jobs())
            self.assertEqual(len(got), ple.nbytes)
            want = b"".join(S.fp8_rows_to_q8_0(a, ple.scale) for a in shards)
            self.assertEqual(got, want)
            import multiprocessing
            with multiprocessing.Pool(2) as pool:
                self.assertEqual(b"".join(ple.chunks(pool, depth=2)), want)


class BoundedImapTest(unittest.TestCase):
    def test_order_and_depth(self):
        class Pool:
            live = peak = 0

            def apply_async(self, fn, args):
                Pool.live += 1
                Pool.peak = max(Pool.peak, Pool.live)
                return self

            def get(self):
                Pool.live -= 1
                return 1

        self.assertEqual(sum(S.bounded_imap(Pool(), None, range(20), 3)), 20)
        self.assertEqual(Pool.peak, 3)


class Q6KRequantTest(unittest.TestCase):
    """Q6_K blocks decode (through the reference dequantizer) to within the 6-bit error of their source, and a pack
    rewrite changes only the Q8_0 projections it can."""

    def dequant(self, blob: bytes) -> np.ndarray:
        return ggufq.dequantize(np.frombuffer(blob, dtype=np.uint8), ggufq.GGMLQuantizationType.Q6_K).reshape(-1)

    def test_error_bound(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((64, 512)) * 0.02).astype(np.float32)
        x[3, :256] = 0.0
        x[4, 7] = 0.5
        got = S.q6_k(x)
        self.assertEqual(len(got), 64 * 2 * S.Q6K_BYTES)
        deq = self.dequant(got).reshape(x.shape)
        err = deq - x
        self.assertLess(np.sqrt((err ** 2).mean()), 0.025 * x.std())
        blk = np.abs(x).reshape(-1, 256).max(axis=1)
        self.assertTrue((np.abs(err).reshape(-1, 256).max(axis=1) <= blk * 0.035 + 1e-7).all())
        np.testing.assert_array_equal(deq[3, :256], 0.0)

    def test_from_q8_0_is_within_both_steps(self):
        rng = np.random.default_rng(4)
        x = (rng.standard_normal((8, 256)) * 0.05).astype(np.float32)
        q8 = S.q8_0(x)
        vals = S.q8_0_values(np.frombuffer(q8, dtype=np.uint8)).reshape(x.shape)
        self.assertLessEqual(np.abs(vals - x).max(), np.abs(x).max() / 127 * 0.51)
        deq = self.dequant(S.q6_k(vals)).reshape(x.shape)
        self.assertLess(np.sqrt(((deq - x) ** 2).mean()), 0.025 * x.std())

    def test_gdn_head_order(self):
        src = S.gdn_block_source()
        self.assertEqual(sorted(src), list(range(48)))
        self.assertEqual(list(src[:4]), [0, 3, 6, 9])           # GGUF head r * 16 + k comes from checkpoint head k * 3 + r
        self.assertEqual(src[16], 1)
        idx = S.gdn_index(4096 + 6144, 4096)
        np.testing.assert_array_equal(idx[:4096], np.arange(4096))
        self.assertEqual(sorted(idx), list(range(4096 + 6144)))
        self.assertEqual(idx[4096 + 128], 4096 + 3 * 128)

    def test_pack_rewrite(self):
        rng = np.random.default_rng(5)
        a = (rng.standard_normal((6, 512)) * 0.03).astype(np.float32)       # blk.0.attn_qkv: ne0 512, 6 rows
        b = (rng.standard_normal((4, 160)) * 0.03).astype(np.float32)       # blk.0.attn_k: rows not whole blocks
        qa, qb = S.q8_0(a), S.q8_0(b)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            w = ModelWriter(str(t / "base.halo"))
            w.add_bytes("dense", b"d" * 100)
            offs = w.add_parts("gguf", [qa, qb], 32)
            w.add_bytes("experts", b"e" * 300)
            tens = {"blk.0.attn_qkv.weight": {"type": "Q8_0", "type_id": 8, "shape": [512, 6], "bytes": len(qa), "offset": offs[0]},
                    "blk.0.attn_k.weight": {"type": "Q8_0", "type_id": 8, "shape": [160, 4], "bytes": len(qb), "offset": offs[1]}}
            w.add_bytes("meta", json.dumps({"tensors": tens}).encode())
            w.close()
            out = t / "out.halo"
            args = type("A", (), {"out": str(out), "requant_dense_q6k": str(t / "base.halo"), "checkpoint": None,
                                  "workers": 2, "force": False})
            convert.requant_dense(args)
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            self.assertEqual(m.read("dense"), b"d" * 100)
            self.assertEqual(m.read("experts"), b"e" * 300)
            ta, tb = meta["tensors"]["blk.0.attn_qkv.weight"], meta["tensors"]["blk.0.attn_k.weight"]
            self.assertEqual((ta["type"], ta["type_id"], ta["bytes"]), ("Q6_K", 14, 6 * 2 * S.Q6K_BYTES))
            self.assertEqual(tb["type"], "Q8_0")
            g = m.read("gguf")
            self.assertEqual(g[tb["offset"]:tb["offset"] + tb["bytes"]], qb)
            deq = self.dequant(g[ta["offset"]:ta["offset"] + ta["bytes"]]).reshape(a.shape)
            self.assertLess(np.sqrt(((deq - a) ** 2).mean()), 0.03 * a.std())


class Qwen4ExpCheckTest(unittest.TestCase):
    def kv(self):
        return {"general.architecture": "qwen4exp", **dense27b_kv(),
                "qwen4exp.expert_count": 0, "qwen4exp.expert_used_count": 0}

    def test_architecture_name_is_checked(self):
        for arch in (None, "qwen", "qwen35", "llama"):
            kv = {} if arch is None else {"general.architecture": arch}
            with self.assertRaises(S.ConvertError) as cm:
                S.QWEN.check(kv, {})
            self.assertIn("architecture", str(cm.exception))

    def test_sparse_ple_constants_are_validated_when_present(self):
        kv = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256}
        kv.update({k: v for k, v in dense27b_kv().items() if k.startswith("qwen4exp.ple.")})
        S.QWEN.check(kv, {})
        kv["qwen4exp.ple.head_offsets"] = [0] * 16
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("qwen4exp.ple.head_offsets", str(cm.exception))

    def test_sparse_flash_next_and_a3b_shapes_are_unchanged(self):
        for count, used, layers, embd in ((512, 10, 48, 2560), (256, 8, 40, 2048)):
            S.QWEN.check({
                "general.architecture": "qwen4exp",
                "qwen4exp.block_count": layers,
                "qwen4exp.embedding_length": embd,
                "qwen4exp.expert_count": count,
                "qwen4exp.expert_used_count": used,
            }, {})

    def test_dense_27b_shape_passes(self):
        S.QWEN.check(self.kv(), {})

    def without_ple(self, kv):
        return {k: v for k, v in kv.items()
                if not k.startswith("qwen4exp.ple.") and k != "qwen4exp.embedding_length_per_layer_input"}

    def test_dense_27b_candidate_shapes_pass(self):
        for ffn in (14336, 17408):
            for rank in (320, 640):
                for heads, width in ((4, 128), (16, 256)):
                    for ple in (True, False):
                        with self.subTest(ffn=ffn, rank=rank, indexer=(heads, width), ple=ple):
                            kv = self.kv() if ple else self.without_ple(self.kv())
                            kv.update({"qwen4exp.feed_forward_length": ffn,
                                       "qwen4exp.hyper_connection.low_rank": rank,
                                       "qwen4exp.attention.indexer.head_count": heads,
                                       "qwen4exp.attention.indexer.key_length": width})
                            S.QWEN.check(kv, {})

    def test_dense_27b_refuses_values_outside_the_candidates(self):
        for key, value in (("feed_forward_length", 16384), ("hyper_connection.low_rank", 512),
                           ("attention.indexer.head_count", 16), ("attention.indexer.key_length", 256),
                           ("attention.indexer.top_k", 1024), ("rope.dimension_count", 128),
                           ("nextn_predict_layers", 2)):
            with self.subTest(key=key):
                kv = self.kv()
                kv["qwen4exp." + key] = value
                with self.assertRaises(S.ConvertError) as cm:
                    S.QWEN.check(kv, {})
                self.assertIn("qwen4exp." + key, str(cm.exception))

    def test_dense_27b_with_part_of_the_ple_keys_is_refused(self):
        kv = self.without_ple(self.kv())
        kv["qwen4exp.ple.ngram_size"] = 3
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("embedding_length_per_layer_input", str(cm.exception))

    def test_dense_27b_takes_the_drafter_entry_of_the_layer_arrays(self):
        # what unfuse() leaves of a source with its drafter as layer 64: block_count 64 and arrays of 65
        kv = self.kv()
        kv["qwen4exp.attention.compress_ratios"].append(4)
        kv["qwen4exp.attention.recurrent_layers"].append(False)
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(dict(kv), {})
        self.assertIn("compress_ratios", str(cm.exception))
        kv["qwen4exp.nextn_predict_layers"] = 1
        S.QWEN.check(dict(kv), {})
        kv["qwen4exp.attention.compress_ratios"][-1] = 0
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("compress_ratios[64]", str(cm.exception))

    def test_dense_ple_table_and_width_key_come_together(self):
        table, key = [("per_layer_token_embd.weight", None, 0, 0, None)], convert.PLE_WIDTH_KEY
        convert.check_dense_ple_pair(table, {key: 320})
        convert.check_dense_ple_pair([], {})
        for tensors, kv in ((table, {}), ([], {key: 320})):
            with self.subTest(kv=kv), self.assertRaises(S.ConvertError) as cm:
                convert.check_dense_ple_pair(tensors, kv)
            self.assertIn(key, str(cm.exception))

    def test_output_gate_type_is_carried_and_unknown_values_refused(self):
        kv = self.kv()
        S.QWEN.check(kv, {})
        self.assertEqual(kv["qwen4exp.output_gate_type"], "sigmoid")
        for key, value in (("qwen4exp.output_gate_type", "silu"),
                           ("qwen4exp.hidden_activation", "silu"),
                           ("qwen4exp.output_gate_type", "gelu")):
            with self.subTest(key=key, value=value):
                kv = self.kv()
                kv[key] = value
                if value == "gelu":
                    with self.assertRaises(S.ConvertError) as cm:
                        S.QWEN.check(kv, {})
                    self.assertIn("gelu", str(cm.exception))
                else:
                    S.QWEN.check(kv, {})
                    self.assertEqual(kv["qwen4exp.output_gate_type"], value)
        kv = self.kv()
        kv["qwen4exp.output_gate_type"] = "sigmoid"
        kv["qwen4exp.hidden_activation"] = "silu"
        S.QWEN.check(kv, {})
        self.assertEqual(kv["qwen4exp.output_gate_type"], "sigmoid")

    def test_dense_small_layer_count_requires_matching_arrays_and_widths(self):
        kv = self.kv()
        kv["qwen4exp.block_count"] = 4
        kv["qwen4exp.attention.compress_ratios"] = [0, 0, 0, 4]
        kv["qwen4exp.attention.recurrent_layers"] = [True, True, True, False]
        S.QWEN.check(kv, {})
        kv["qwen4exp.embedding_length"] = 2560
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("qwen4exp.embedding_length", str(cm.exception))
        kv = self.kv()
        kv["qwen4exp.block_count"] = 4
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("qwen4exp.block_count", str(cm.exception))
        kv["qwen4exp.attention.compress_ratios"] = [0, 0, 0, 4]
        kv["qwen4exp.attention.recurrent_layers"] = [True, True, True, False]
        kv["qwen4exp.block_count"] = 65
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("qwen4exp.block_count", str(cm.exception))

    def test_dense_27b_requires_and_checks_geometry(self):
        keys = ("block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                "attention.head_count_kv", "attention.key_length", "embedding_length_per_layer_input",
                "hyper_connection.low_rank", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size",
                "full_attention_interval")
        for name in keys:
            key = "qwen4exp." + name
            kv = self.kv()
            del kv[key]
            with self.assertRaises(S.ConvertError) as cm:
                S.QWEN.check(kv, {})
            self.assertIn(key, str(cm.exception))
            kv = self.kv()
            kv[key] = kv[key] + 1
            with self.assertRaises(S.ConvertError) as cm:
                S.QWEN.check(kv, {})
            self.assertIn(key, str(cm.exception))

    def test_dense_27b_refuses_bad_ple_constants_and_qsa_lists(self):
        bad = [
            ("qwen4exp.ple.ngram_size", 2),
            ("qwen4exp.ple.heads_per_ngram", 4),
            ("qwen4exp.ple.layer_multipliers", [1, 2]),
            ("qwen4exp.ple.layer_multipliers", [1, -1, 3]),
            ("qwen4exp.ple.head_vocab_sizes", [1] * 3),
            ("qwen4exp.ple.head_vocab_sizes", [1] * 15 + [0]),
            ("qwen4exp.ple.head_offsets", [0] * 16),
            ("qwen4exp.attention.compress_ratios", [4] * 64),
            ("qwen4exp.attention.recurrent_layers", [1] * 64),
            ("qwen4exp.attention.compress_ratios", [4] * 63),
        ]
        for key, value in bad:
            with self.subTest(key=key, value=value):
                kv = self.kv()
                kv[key] = value
                with self.assertRaises(S.ConvertError) as cm:
                    S.QWEN.check(kv, {})
                self.assertIn(key, str(cm.exception))

    def test_dense_27b_optional_shape_keys_are_checked_when_present(self):
        kv = self.kv()
        kv["qwen4exp.attention.indexer.top_k"] = 1024
        with self.assertRaises(S.ConvertError) as cm:
            S.QWEN.check(kv, {})
        self.assertIn("qwen4exp.attention.indexer.top_k", str(cm.exception))


class RowGeometryTest(unittest.TestCase):
    def test_quantized_2d_rows_must_be_whole_blocks(self):
        for type_name in ("Q6_K", "Q8_0"):
            for row in (5120, 17408):
                t = TensorInfo("blk.0.ffn_gate.weight", [row, 1], 0, type_name, 0)
                self.assertIsNotNone(t.expected_bytes(), (type_name, row))
                self.assertIsNone(t.row_geometry_error(), (type_name, row))
        bad = TensorInfo("blk.0.ffn_gate.weight", [320, 4], 14, "Q6_K", 0)
        self.assertIsNone(bad.expected_bytes())
        self.assertIn("row length", bad.row_geometry_error())
        with tempfile.TemporaryDirectory() as tmp:
            g = GGUFWriter()
            g.add_raw("blk.0.ffn_gate.weight", [320, 4], "Q6_K", b"\0" * 1050)
            path = g.write(Path(tmp) / "bad-row.gguf")
            with self.assertRaises(S.ConvertError) as cm:
                S.SourceModel([path])
            self.assertIn("row length", str(cm.exception))


class DefaultNameTest(unittest.TestCase):
    """A converted pack's name, and so a benchmark row's quant label, comes from the source file's name."""

    def name(self, f):
        return convert.A.for_architecture("qwen4exp").default_name(f, {"general.name": "Qwen3.8-Flash-Next"})

    def test_sharded_gguf(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"), "Qwen3.8-Flash-Next UD-IQ4_XS")
        self.assertEqual(self.name("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf"), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_single_file(self):
        self.assertEqual(self.name("/tmp/x/Qwen3.8-Flash-Next-UD-IQ4_XS.gguf"), "Qwen3.8-Flash-Next UD-IQ4_XS")

    def test_a_name_without_the_quant_keeps_the_metadata_name(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next.gguf"), "Qwen3.8-Flash-Next")
        self.assertEqual(self.name("noquant.gguf"), "Qwen3.8-Flash-Next")


if __name__ == "__main__":
    unittest.main()
