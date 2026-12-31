"""day0_formats: the support tables parse from this checkout's sources, and tensor names map to their roles."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day0_formats as d  # noqa: E402
from day0_config import ORDER, SHAPES  # noqa: E402


class Day0Formats(unittest.TestCase):
    def test_tables_parse(self):
        tb = d.tables()
        self.assertIn(14, tb["gu"])            # Q6_K gate/up (UD-Q6_K_XL experts)
        self.assertIn(8, tb["down"])           # Q8_0 down
        self.assertIn((14, 14), tb["pairs"])   # Q6_K / Q6_K
        self.assertIn((23, 12), tb["pairs"])   # IQ4_XS / Q4_K (UD-IQ4_XS)
        self.assertIn(8, tb["dense"])
        self.assertEqual(tb["glue_n_ff"], 640)

    def test_roles(self):
        self.assertEqual(d.role("blk.3.ffn_gate_exps.weight"), "experts.gate")
        self.assertEqual(d.role("blk.3.ffn_down_shexp.weight"), "shared_expert")
        self.assertEqual(d.role("blk.3.attn_gate.weight"), "dense")
        self.assertEqual(d.role("blk.3.hc_attn_down_inject.weight"), "hc.down")
        self.assertEqual(d.role("blk.3.hc_ffn_up.weight"), "hc.up")
        self.assertIsNone(d.role("blk.3.ssm_conv1d.weight"))
        self.assertIsNone(d.role("blk.3.attn_norm.weight"))
        self.assertEqual(d.role("blk.40.ffn_gate_exps.weight", mtp_from=40), "mtp")
        self.assertEqual(d.role("output.weight"), "head")

    @staticmethod
    def shape_kv(name: str) -> dict:
        kv = {"general.architecture": "qwen4exp"}
        for key, want in SHAPES[name].items():
            if key == "feed_forward_length":
                kv["qwen4exp.feed_forward_length"] = want
            elif key == "attention.indexer.top_k":
                kv["qwen4exp." + key] = want
            else:
                kv["qwen4exp." + key] = want
        return {k: v for k, v in kv.items() if v is not None}

    def test_shape_report_matches_the_synthetic_shapes(self):
        for name in ("A3B", "27B (predicted)"):
            rep = d.shape_report(self.shape_kv(name))
            self.assertEqual(rep["matched"], name)
            self.assertIsNone(rep["first"])
        # a changed top_k names its key against the closest shape
        kv = self.shape_kv("A3B")
        kv["qwen4exp.attention.indexer.top_k"] = 1024
        rep = d.shape_report(kv)
        self.assertIsNone(rep["matched"])
        self.assertEqual(rep["first"]["shape"], "A3B")
        self.assertEqual(rep["first"]["key"], "attention.indexer.top_k")
        self.assertEqual(rep["first"]["have"], 1024)
        self.assertEqual(rep["first"]["want"], 2048)


if __name__ == "__main__":
    unittest.main()
