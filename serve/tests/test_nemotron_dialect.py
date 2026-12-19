"""The Nemotron-Cascade dialect: registered for nemotron_h_moe, ChatML thinking close, Qwen-shaped tool calls and the
template's own history switch."""
from __future__ import annotations

import unittest
from pathlib import Path

from serve import frontend
from serve.models import dialect_for
from serve.models.nemotron import Nemotron
from serve.models.qwen import Qwen, QwenParser

ROOT = Path(__file__).resolve().parents[2]


class NemotronDialectTest(unittest.TestCase):
    def test_registered_and_parser(self):
        d = dialect_for("nemotron_h_moe")
        self.assertIsInstance(d, Nemotron)
        self.assertIsInstance(d, Qwen)
        self.assertEqual(d.name, "nemotron")
        self.assertEqual(d.stop_texts, ("<|im_end|>", "</s>"))
        self.assertIsInstance(d.parser(True, None), QwenParser)
        self.assertEqual(d.forced_opening("f"), "<tool_call>\n<function=f>\n")

    def test_history_thinking_switch(self):
        d = dialect_for("nemotron_h_moe")
        self.assertEqual(d.template_kwargs({"preserve_reasoning": True}), {"truncate_history_thinking": False})
        self.assertEqual(d.template_kwargs({"preserve_reasoning": False}), {"truncate_history_thinking": True})
        self.assertEqual(d.template_kwargs({"enable_thinking": False}), {"enable_thinking": False})

    def test_hf_chat_template_renders(self):
        src = (ROOT / "branches/halo-nvidia/chat_template.jinja").read_text(encoding="utf-8")
        t = dialect_for("nemotron_h_moe").template(src)
        out = t.render([{"role": "user", "content": "hi"}])
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>"))
        out = t.render([{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>"))
        out = t.render([{"role": "user", "content": "hi"}], truncate_history_thinking=True)
        self.assertIn("<|im_start|>user\nhi<|im_end|>", out)


if __name__ == "__main__":
    unittest.main()
