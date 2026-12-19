"""Tests for arch/qwen4exp.py's unfuse(): the release's fused tensors split byte for byte and its nextn layer leaves
the table. The tensors are tiny and their contents are not valid Q5_K or Q8_0 values; only the column geometry and the
byte ranges matter, so the tests build the files by hand.

    python3 -m unittest discover -s tools/convert -p 'test_unfuse.py'"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_sections as S  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

ARCH = S.QWEN
# the packed widths: 2 * group_count * state_size + inner_size columns of qkv, then inner_size of gate
N_QKV = 2 * 2 * 8 + 4
N_GATE = 4
N_LR, N_HC, N_AB = 3, 2, 3
META = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 2,
    "qwen4exp.nextn_predict_layers": 0,
    "qwen4exp.ssm.group_count": 2,
    "qwen4exp.ssm.state_size": 8,
    "qwen4exp.ssm.inner_size": 4,
    "qwen4exp.hyper_connection.low_rank": N_LR,
    "qwen4exp.hyper_connection.count": N_HC,
    "qwen4exp.ssm.time_step_rank": N_AB,
}


def column_bytes(ne0, type_name, seed):
    """(bytes per column, the column's bytes): a block-aligned column is ne0 values of its type."""
    block, packed = BLOCK_GEOMETRY[type_name]
    assert ne0 % block == 0, (ne0, type_name)
    n = ne0 // block * packed
    return n, bytes([(seed * 37 + 11) % 256]) * n


def build(path, spec, meta=META):
    """A GGUF of (ne0, type, columns) tensors with distinct column bytes; returns (SourceModel, {name: (data, cb)})."""
    g = GGUFWriter()
    for k, v in meta.items():
        g.add(k, v, "u32" if isinstance(v, int) else "string")
    raw = {}
    for name, (ne0, type_name, cols) in spec.items():
        cb, col = column_bytes(ne0, type_name, len(raw))
        data = b"".join(bytes([(col[0] + i) % 256]) * cb for i in range(cols))
        g.add_raw(name, [ne0, cols], type_name, data)
        raw[name] = (data, cb)
    g.write(path)
    return S.SourceModel([path]), raw


def tensor_bytes(model, name):
    path, off, size = model.abs_range(name)
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(size)


class UnfuseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def model(self, spec, meta=META, name="m.gguf"):
        return build(self.dir / name, spec, meta)

    # ---------------------------------------------------------------- qkv and gate
    def test_attn_qkv_gate_splits_at_its_column_boundary(self):
        spec = {
            "blk.0.attn_qkv_gate.weight": (256, "Q5_K", N_QKV + N_GATE),
            "blk.1.attn_qkv_gate.weight": (64, "Q8_0", N_QKV + N_GATE),
            "blk.0.attn_q.weight": (64, "Q8_0", 3),
        }
        model, raw = self.model(spec)
        offsets = {n: model.where[n][1].offset for n in spec}
        self.assertEqual(ARCH.unfuse(model, False), {})
        for layer, ne0, type_name in ((0, 256, "Q5_K"), (1, 64, "Q8_0")):
            src = f"blk.{layer}.attn_qkv_gate.weight"
            cb = raw[src][1]
            self.assertNotIn(src, model.where)
            qkv, gate = model.where[f"blk.{layer}.attn_qkv.weight"], model.where[f"blk.{layer}.attn_gate.weight"]
            self.assertEqual((qkv[1].type_name, qkv[1].shape), (type_name, [ne0, N_QKV]))
            self.assertEqual((gate[1].type_name, gate[1].shape), (type_name, [ne0, N_GATE]))
            self.assertEqual(qkv[1].offset, offsets[src])
            self.assertEqual(gate[1].offset, offsets[src] + N_QKV * cb)
            self.assertEqual(tensor_bytes(model, qkv[1].name), raw[src][0][:N_QKV * cb])
            self.assertEqual(tensor_bytes(model, gate[1].name), raw[src][0][N_QKV * cb:])
            self.assertEqual(qkv[1].expected_bytes() + gate[1].expected_bytes(), len(raw[src][0]))
        self.assertEqual(model.where["blk.0.attn_q.weight"][1].offset, offsets["blk.0.attn_q.weight"])

    # ---------------------------------------------------------------- hyper-connections and beta/alpha
    def test_down_inject_and_beta_alpha_split_at_their_widths(self):
        spec = {
            "blk.0.hc_attn_down_inject.weight": (64, "Q8_0", N_LR + N_HC),
            "blk.0.hc_ffn_down_inject.weight": (256, "Q5_K", N_LR + N_HC),
            "blk.0.ssm_beta_alpha.weight": (64, "Q8_0", 2 * N_AB),
        }
        model, raw = self.model(spec)
        offsets = {n: model.where[n][1].offset for n in spec}
        self.assertEqual(ARCH.unfuse(model, False), {})
        for stem in ("hc_attn", "hc_ffn"):
            src = f"blk.0.{stem}_down_inject.weight"
            cb = raw[src][1]
            self.assertNotIn(src, model.where)
            down, inject = model.where[f"blk.0.{stem}_down.weight"], model.where[f"blk.0.{stem}_inject.weight"]
            self.assertEqual((down[1].shape, inject[1].shape), ([int(spec[src][0]), N_LR], [int(spec[src][0]), N_HC]))
            self.assertEqual(down[1].offset, offsets[src])
            self.assertEqual(inject[1].offset, offsets[src] + N_LR * cb)
            self.assertEqual(tensor_bytes(model, down[1].name), raw[src][0][:N_LR * cb])
            self.assertEqual(tensor_bytes(model, inject[1].name), raw[src][0][N_LR * cb:])
        src = "blk.0.ssm_beta_alpha.weight"
        cb = raw[src][1]
        self.assertNotIn(src, model.where)
        beta, alpha = model.where["blk.0.ssm_beta.weight"], model.where["blk.0.ssm_alpha.weight"]
        self.assertEqual((beta[1].shape, alpha[1].shape), ([64, N_AB], [64, N_AB]))
        self.assertEqual(beta[1].offset, offsets[src])
        self.assertEqual(alpha[1].offset, offsets[src] + N_AB * cb)
        self.assertEqual(tensor_bytes(model, beta[1].name), raw[src][0][:N_AB * cb], "beta comes first")
        self.assertEqual(tensor_bytes(model, alpha[1].name), raw[src][0][N_AB * cb:])

    # ---------------------------------------------------------------- the nextn layer
    def test_the_nextn_layer_leaves_the_table(self):
        meta = dict(META, **{"qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1})
        spec = {f"blk.{l}.attn_q.weight": (64, "Q8_0", 2) for l in range(3)}
        model, _ = self.model(spec, meta)
        self.assertEqual(ARCH.unfuse(model, True), {"qwen4exp.block_count": 2})
        self.assertNotIn("blk.2.attn_q.weight", model.where)
        for name in model.where:
            m = re.match(r"blk\.(\d+)\.", name)
            self.assertTrue(m, name)
            self.assertLess(int(m.group(1)), 2, name)

    def test_a_nextn_layer_without_a_drafter_source_is_an_error(self):
        meta = dict(META, **{"qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1})
        model, _ = self.model({f"blk.{l}.attn_q.weight": (64, "Q8_0", 2) for l in range(3)}, meta)
        with self.assertRaises(S.ConvertError) as cm:
            ARCH.unfuse(model, False)
        self.assertIn("--mtp-source", str(cm.exception))

    # ---------------------------------------------------------------- refusals
    def test_a_fused_tensor_whose_ne0_is_not_block_aligned_is_refused(self):
        g = GGUFWriter()
        for k, v in META.items():
            g.add(k, v, "u32" if isinstance(v, int) else "string")
        shape = [128, N_QKV + N_GATE]                 # Q5_K blocks are 256 wide
        g.add_raw("blk.0.attn_qkv_gate.weight", shape, "Q5_K", b"\0" * (128 * 40 // 256 * 176))
        with self.assertRaises(S.ConvertError) as cm:
            S.SourceModel([g.write(self.dir / "bad.gguf")])
        self.assertIn("row length", str(cm.exception))

    def test_a_column_sum_that_does_not_match_is_refused(self):
        spec = {"blk.0.attn_qkv_gate.weight": (256, "Q5_K", N_QKV + N_GATE - 1)}
        model, _ = self.model(spec)
        with self.assertRaises(S.ConvertError) as cm:
            ARCH.unfuse(model, False)
        self.assertIn("does not split", str(cm.exception))

    # ---------------------------------------------------------------- identity
    def test_a_source_without_fused_names_or_nextn_is_unchanged(self):
        spec = {"blk.0.attn_qkv.weight": (64, "Q8_0", 2), "blk.1.ssm_beta.weight": (64, "Q8_0", N_AB)}
        model, raw = self.model(spec)
        before = {n: (t.type_name, list(t.shape), t.offset) for n, (_, t, _) in model.where.items()}
        self.assertEqual(ARCH.unfuse(model, False), {})
        self.assertEqual({n: (t.type_name, list(t.shape), t.offset) for n, (_, t, _) in model.where.items()}, before)
        for name in spec:
            self.assertEqual(tensor_bytes(model, name), raw[name][0])

    # A full conversion at A3B widths needs every required tensor in the GGUF, its tokenizer, and the auxiliary
    # tensors Dense and Experts check (routers, shexp, norms, PLE), which is far more than this test's scope. The
    # section-level tests above and test_convert.py's tiny qwen4exp model cover the pipeline, so this stays skipped.
    def test_a_small_a3b_conversion_end_to_end(self):
        self.skipTest("a full A3B-shaped conversion needs every required tensor; the section tests cover the path")


if __name__ == "__main__":
    unittest.main()
