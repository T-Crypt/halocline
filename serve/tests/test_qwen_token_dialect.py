"""Qwen's think and tool-call tags are control token ids, not text: a tag the model writes as ordinary text stays text,
a control token ends or opens the structure, and a call token inside the thinking ends it."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, LITERAL_TAGS
from serve.models import dialect_for
from serve.models.qwen import MARK, MARKED, Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
CALL_BODY = "\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n"
CALL_PIECES = [("<tool_call>", True), (CALL_BODY, False), ("</tool_call>", True)]
CALL_TEXT = "<tool_call>" + CALL_BODY + "</tool_call>"


class QwenTokenDialect(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x", max_context=8192)
        self.svc = Service(self.engine, self.tok, TEMPLATE)

    def read(self, pieces, thinking=True, tools=TOOLS):
        """(reasoning, content, calls) for reply pieces ((text, as control tokens))."""
        ids = [t for text, control in pieces for t in self.tok.encode(text, parse_special=control)]
        self.engine.scripts = [ids + self.tok.encode("<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        evs = [ev for kind, ev in self.svc.run(self.tok.encode("x"), thinking, tools, 4096, {},
                                              threading.Event()) if kind == "event"]
        return ("".join(e.text for e in evs if e.kind == "reasoning"),
                "".join(e.text for e in evs if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])

    def test_both_architectures_use_the_marked_dialect(self):
        lt = chr(60)
        self.assertEqual(MARKED, (lt + "think>", lt + "/think>", lt + "tool_call>", lt + "/tool_call>"))
        self.assertEqual(MARK, {tag: LITERAL_TAGS[tag] for tag in MARKED})
        for arch in ("qwen4exp", "qwen35"):
            with self.subTest(arch=arch):
                dialect = dialect_for(arch)
                self.assertIsInstance(dialect, Qwen)
                self.assertEqual(dialect.marked_controls, MARKED)

    def test_tags_written_as_text_are_text(self):
        prose = "To call a tool, write " + CALL_TEXT + "."
        thought = "Explaining. </think> is the end."
        got = self.read([(thought, False), ("</think>", True), (prose, False)])
        self.assertEqual(got, (thought, prose, []))
        got = self.read([("Thinking. </think> is the tag.", False), ("</think>", True), ("Answer.", False)])
        self.assertEqual(got, ("Thinking. </think> is the tag.", "Answer.", []))

    def test_control_tokens_are_the_tags(self):
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                pieces = [("hm", False), ("</think>", True), ("Calling.", False)] if thinking \
                    else [("Calling.", False)]
                self.assertEqual(self.read(pieces + CALL_PIECES, thinking=thinking),
                                 ("hm" if thinking else "", "Calling.", [("f", {"a": "x"})]))

    def test_a_call_token_inside_thinking_ends_thinking(self):
        pieces = [("hm\n", False), ("<tool_call>", True),
                  ("\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n", False), ("</tool_call>", True)]
        self.assertEqual(self.read(pieces), ("hm\n", "", [("f", {"a": "x"})]))

    def test_a_call_token_not_opening_a_call_stays_reasoning_text(self):
        pieces = [("hm ", False)] + CALL_PIECES + [("</think>", True), ("done", False)]
        self.assertEqual(self.read(pieces), ("hm " + CALL_TEXT, "done", []))

    def test_quoted_tags_and_code_fences_stay_text(self):
        block = "Format:\n```xml\n" + CALL_TEXT + "\n```\nDone."
        self.assertEqual(self.read([("</think>", True), (block, False)]), ("", block, []))
        thought = "Use `</think>` here, and \"</think>\" too."
        self.assertEqual(self.read([(thought, False), ("</think>", True), ("answer", False)]),
                         (thought, "answer", []))

    def test_a_malformed_call_is_text(self):
        pieces = [("</think>", True), ("Before.", False), ("<tool_call>", True),
                  (" not a call ", False), ("</tool_call>", True), ("After.", False)]
        got = self.read(pieces)
        self.assertEqual(got[2], [])
        self.assertEqual(got[1], "Before.<tool_call> not a call </tool_call>After.")

    def test_a_control_token_inside_a_call_value_comes_back_as_text(self):
        pieces = [("</think>", True), ("<tool_call>", True), ("\n<function=f>\n<parameter=a>\n", False),
                  ("</think>", True), ("\n</parameter>\n</function>\n", False), ("</tool_call>", True)]
        self.assertEqual(self.read(pieces), ("", "", [("f", {"a": "</think>"})]))


if __name__ == "__main__":
    unittest.main()
