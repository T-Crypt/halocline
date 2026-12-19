"""day0_config: the known and candidate shapes, the differing keys, config extras and GGUF header merging."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day0_config as d  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

ROPE = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}


def text_config(**over):
    cfg = {
        "model_type": "qwen4_exp_text",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "full_attention_interval": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "ple_embed_dim": 2048,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "vocab_size": 248320,
        "max_position_embeddings": 1048576,
        "rope_parameters": ROPE,
    }
    cfg.update(over)
    return cfg


def flash_config(**over):
    cfg = text_config(
        num_hidden_layers=48, hidden_size=2560, num_experts=512, num_experts_per_tok=10,
        moe_intermediate_size=640, shared_expert_intermediate_size=640,
        num_attention_heads=24, linear_num_value_heads=48,
        hc_lowrank=320, ple_embed_dim=2560, max_position_embeddings=262144,
    )
    cfg.update(over)
    return cfg


def dense_27b_config():
    cfg = {
        "model_type": "qwen4_text",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "full_attention_interval": 4,
        "intermediate_size": 17408,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 640,
        "ple_embed_dim": 5120,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "vocab_size": 248320,
        "max_position_embeddings": 1048576,
        "rope_parameters": ROPE,
    }
    return cfg


class Day0Config(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, cfg, name="config.json"):
        path = self.dir / name
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return str(path)

    def test_a3b_nested_text_config_matches(self):
        path = self.write_config({"architectures": ["Qwen4ExpForConditionalGeneration"],
                                  "text_config": text_config()})
        result = d.check(path)
        self.assertEqual(result["matched"], "A3B")
        self.assertNotIn("A3B", result["differs"])

    def test_flash_next_matches(self):
        path = self.write_config({"architectures": ["Qwen4ExpForConditionalGeneration"],
                                  "text_config": flash_config()})
        self.assertEqual(d.check(path)["matched"], "Flash-Next")

    def test_flash_candidates_match_and_are_marked_not_released(self):
        cases = {
            "Flash candidate (indexer 16x256)": flash_config(indexer_n_heads=16, indexer_head_dim=256),
            "Flash candidate (hc rank 640)": flash_config(hc_lowrank=640),
            "Flash candidate (256 experts, top 8)": flash_config(num_experts=256, num_experts_per_tok=8),
        }
        for name, cfg in cases.items():
            with self.subTest(name=name):
                path = self.write_config(cfg)
                result = d.check(path)
                self.assertEqual(result["matched"], name)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = d.main([path])
                self.assertEqual(code, 0)
                self.assertIn(f"shape: {name} (all keys match; candidate shape, not released)", out.getvalue())

    def test_flash_candidates_do_not_name_a_5120_embedding(self):
        names = [name for name in d.SHAPES if name.startswith("Flash candidate")]
        self.assertEqual(len(names), 3)
        self.assertTrue(all(d.SHAPES[name]["embedding_length"] == 2560 for name in names))

    def test_predicted_27b_matches(self):
        path = self.write_config({"architectures": ["Qwen4ForCausalLM"], "text_config": dense_27b_config()})
        self.assertEqual(d.check(path)["matched"], "27B (predicted)")

    def test_mismatch_reports_each_differing_key(self):
        cfg = text_config(hc_lowrank=640, num_hidden_layers=48)
        path = self.write_config(cfg)
        result = d.check(path)
        self.assertIsNone(result["matched"])
        self.assertEqual(result["differs"]["A3B"],
                         {"block_count": (48, 40), "hyper_connection.low_rank": (640, 256)})
        self.assertIn("hyper_connection.low_rank", result["differs"]["Flash-Next"])

    def test_report_prints_extras_and_shape(self):
        path = self.write_config({"architectures": ["Qwen4ExpForConditionalGeneration"],
                                  "text_config": text_config()})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = d.main([path])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("architectures: [\"Qwen4ExpForConditionalGeneration\"]", text)
        self.assertIn("vocab_size: 248320", text)
        self.assertIn("max_position_embeddings: 1048576", text)
        self.assertIn("rope_theta: 10000000.0", text)
        self.assertIn("partial_rotary_factor: 0.25", text)
        self.assertIn("shape: A3B (all keys match)", text)

    def test_no_match_exit_is_one(self):
        path = self.write_config(text_config(hc_lowrank=640))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = d.main([path])
        self.assertEqual(code, 1)
        self.assertIn("shape: none of the known shapes", out.getvalue())
        self.assertIn("differs from A3B: hyper_connection.low_rank 640 (expected 256)", out.getvalue())

    def test_gguf_header_fills_missing_config_keys(self):
        cfg = text_config()
        for key in ("indexer_n_heads", "indexer_head_dim", "indexer_budget"):
            del cfg[key]
        path = self.write_config(cfg)
        w = GGUFWriter()
        w.add("general.architecture", "qwen4exp")
        w.add("qwen4exp.attention.indexer.head_count", 4, "u32")
        w.add("qwen4exp.attention.indexer.key_length", 128, "u32")
        w.add("qwen4exp.attention.indexer.top_k", 2048, "u32")
        gguf = w.write(self.dir / "tier.gguf")
        result = d.check(path, [str(gguf)])
        self.assertEqual(result["matched"], "A3B")
        self.assertEqual(result["gguf"]["architecture"], "qwen4exp")

    def test_gguf_conflict_is_reported(self):
        path = self.write_config(text_config())
        w = GGUFWriter()
        w.add("general.architecture", "qwen4exp")
        w.add("qwen4exp.block_count", 48, "u32")
        gguf = w.write(self.dir / "tier.gguf")
        result = d.check(path, [str(gguf)])
        self.assertEqual(result["conflicts"], ["block_count: config 40, GGUF 48"])
        self.assertEqual(result["matched"], "A3B")


if __name__ == "__main__":
    unittest.main()
