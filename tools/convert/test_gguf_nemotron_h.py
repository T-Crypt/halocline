"""Tests for gguf_nemotron_h.py (a nemotron_h_moe pack from a llama.cpp GGUF, every tensor copied as stored) on a tiny
synthetic model: one Mamba layer, one MoE layer and one attention layer.

    python3 -m unittest discover -s tools/convert -p 'test_gguf_nemotron_h.py'"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
import gguf_nemotron_h as G  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

H = 64


class TinyModel:
    """A synthetic nemotron_h_moe model: layer 0 Mamba, layer 1 MoE, layer 2 attention."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.rng = np.random.default_rng(7)
        self.src = {}
        self.gguf = self.write_gguf()

    def tearDown(self):
        self.tmp.cleanup()

    def q8(self, g, name, cols, rows, dims=None, extra=1):
        blocks = cols * rows // 32 * extra
        data = self.rng.bytes(blocks * 34)
        g.add_raw(name, dims if dims is not None else [cols, rows], "Q8_0", data)
        self.src[name] = data

    def f32(self, g, name, n):
        a = self.rng.standard_normal(n).astype(np.float32)
        g.add_f32(name, a)
        self.src[name] = a.tobytes()

    def write_gguf(self, drop=(), ne_moe=2):
        g = GGUFWriter()
        g.add("general.architecture", "nemotron_h_moe")
        g.add("general.name", "Tiny Nemotron Cascade")
        g.add("general.license", "apache-2.0")
        g.add("nemotron_h_moe.block_count", 3, "u32")
        g.add("nemotron_h_moe.attention.head_count", 32, "u32")
        g.add("nemotron_h_moe.attention.head_count_kv", [0, 0, 2], "array:u32")
        g.add("nemotron_h_moe.attention.key_length", 128, "u32")
        g.add("nemotron_h_moe.feed_forward_length", [0, 1856, 0], "array:u32")
        g.add("nemotron_h_moe.embedding_length", H, "u32")
        g.add("tokenizer.ggml.model", "gpt2")
        g.add("tokenizer.ggml.pre", "tekken")
        g.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])
        g.add("tokenizer.ggml.merges", ["a b"])
        g.add("tokenizer.ggml.token_type", [1, 1, 1, 1])
        g.add("tokenizer.chat_template", "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}")
        tensors = [("token_embd.weight", 64, 4, "F"), ("output.weight", 64, 4, "Q"), ("output_norm.weight", H, 1, "F")]
        for il in range(3):
            p = f"blk.{il}."
            tensors.append((p + "attn_norm.weight", H, 1, "F"))
            if il == 0:
                tensors += [(p + "ssm_in.weight", 64, 8, "Q"), (p + "ssm_conv1d.weight", 4, 8, "F"),
                            (p + "ssm_conv1d.bias", 8, 1, "F"), (p + "ssm_dt.bias", 4, 1, "F"),
                            (p + "ssm_a", 4, 1, "F"), (p + "ssm_d", 4, 1, "F"),
                            (p + "ssm_norm.weight", 8, 1, "F"), (p + "ssm_out.weight", 64, 8, "Q")]
            elif il == 1:
                tensors += [(p + "ffn_gate_inp.weight", H, 4, "F"), (p + "exp_probs_b.bias", 4, 1, "F"),
                            (p + "ffn_up_exps.weight", 64, 8, "QEX"), (p + "ffn_down_exps.weight", 64, 8, "QEX"),
                            (p + "ffn_up_shexp.weight", 64, 8, "Q"), (p + "ffn_down_shexp.weight", 64, 8, "Q")]
            else:
                tensors += [(p + "attn_q.weight", 64, 8, "Q"), (p + "attn_k.weight", 64, 4, "Q"),
                            (p + "attn_v.weight", 64, 4, "Q"), (p + "attn_output.weight", 64, 8, "Q")]
        for name, cols, rows, ty in tensors:
            if name in drop:
                continue
            if ty == "F":
                self.f32(g, name, cols * rows)
            elif ty == "Q":
                self.q8(g, name, cols, rows)
            else:
                data = self.rng.bytes(cols * rows // 32 * ne_moe * 34)
                g.add_raw(name, [cols, rows, ne_moe], "Q8_0", data)
                self.src[name] = data
        return g.write(self.t / "tiny-IQ4_XS.gguf")

    def args(self, **kw):
        d = dict(gguf=[str(self.gguf)], out=str(self.t / "out.halo"), mmproj=None, no_vision=True, name=None,
                 force=False, dry_run=False)
        d.update(kw)
        return type("A", (), d)()

    @staticmethod
    def stub_tokenizer(src, out_dir):
        d = Path(out_dir) / "tokenizer"
        d.mkdir(parents=True, exist_ok=True)
        (d / "tokenizer.json").write_bytes(b'{"pre": "tekken"}')
        return sorted(d.iterdir())

    def build(self, export=None, **kw):
        def die(msg):
            raise S.ConvertError(msg)
        a = self.args(**kw)
        G.build(a, convert.Job, convert.fingerprint, die, export or self.stub_tokenizer)
        mf = ModelFile(str(a.out))
        return mf, json.loads(mf.read("meta"))


class GgufNemotronHTest(TinyModel, unittest.TestCase):
    def test_pack_roundtrip_and_lossless_verify(self):
        mf, meta = self.build()
        self.assertEqual(meta["arch"], "nemotron_h_moe")
        self.assertEqual(meta["converter"]["path"], "gguf_nemotron_h")
        self.assertEqual(len(meta["tensors"]), len(self.src))
        self.assertEqual(G.verify(Path(self.t / "out.halo"), self.gguf, tokenizer_files=self.stub_tokenizer), [])
        # every copied tensor is its source bytes
        base, _ = mf.section("gguf")
        for name, e in meta["tensors"].items():
            self.assertEqual(mf.read("gguf")[e["offset"]:e["offset"] + e["bytes"]], self.src[name])

    def test_missing_tensor_is_named(self):
        self.gguf = self.write_gguf(drop=("blk.2.attn_q.weight",))
        with self.assertRaises(S.ConvertError) as cm:
            self.build()
        self.assertIn("blk.2.attn_q.weight: missing", str(cm.exception))

    def test_verify_reports_a_changed_byte(self):
        self.build()
        pack = Path(self.t / "out.halo")
        mf = ModelFile(str(pack))
        off, size = mf.section("gguf")
        with open(pack, "r+b") as f:
            f.seek(off)
            b = f.read(1)
            f.seek(off)
            f.write(bytes([b[0] ^ 1]))
        bad = G.verify(pack, self.gguf, tokenizer_files=self.stub_tokenizer)
        self.assertTrue(bad)
        self.assertTrue(any("SHA-256" in b for b in bad))

    def test_missing_chat_template_is_refused(self):
        g = GGUFWriter()
        g.add("general.architecture", "nemotron_h_moe")
        g.add("nemotron_h_moe.block_count", 1, "u32")
        g.add("nemotron_h_moe.attention.head_count_kv", [0], "array:u32")
        g.add("nemotron_h_moe.feed_forward_length", [0], "array:u32")
        g.add("tokenizer.ggml.model", "gpt2")
        g.add("tokenizer.ggml.tokens", ["a"])
        g.add("tokenizer.ggml.merges", [], "array:string")
        self.gguf = g.write(self.t / "no-template.gguf")
        with self.assertRaises(S.ConvertError) as cm:
            self.build()
        self.assertIn("chat_template", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
