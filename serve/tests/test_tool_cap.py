"""A tool call cut by the token cap is dropped, not sent as answer text."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
HEAD = "answer text.\n\n"
CALL = "<tool_call>\n<function=bash>\n<parameter=cmd>\nls -la /tmp"
HEADER_CUT = "<tool_call>\n<function=ba"


class ParserCap(unittest.TestCase):
    def test_a_capped_unterminated_call_is_dropped(self):
        for stream in (False, True):
            for tail in (CALL, HEADER_CUT):
                with self.subTest(stream=stream, tail=tail):
                    parser = OutputParser(thinking=False, tools=TOOLS, stream_tools=stream)
                    events = parser.feed(HEAD + tail) + parser.finish(capped=True)
                    text = "".join(e.text for e in events if e.kind == "content")
                    calls = [e.call for e in events if e.kind == "tool_call"]
                    self.assertEqual(text.strip(), "answer text.")
                    self.assertEqual(calls, [])
                    self.assertNotIn("<function=", text)
                    self.assertNotIn("<tool_call>", text)


    def test_a_complete_call_before_the_cut_is_kept(self):
        first = ("<tool_call>\n<function=bash>\n<parameter=cmd>\necho hi\n</parameter>\n"
                 "</function>\n</tool_call>")
        for stream in (False, True):
            with self.subTest(stream=stream):
                parser = OutputParser(thinking=False, tools=TOOLS, stream_tools=stream)
                events = parser.feed(first + "\n" + HEAD + CALL) + parser.finish(capped=True)
                calls = [e.call for e in events if e.kind == "tool_call"]
                self.assertEqual([c.name for c in calls], ["bash"])
                self.assertNotIn("<function=", "".join(e.text for e in events if e.kind == "content"))


class ServiceCap(unittest.TestCase):
    def run_reply(self, reply, max_new, tools=TOOLS):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, reply, max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        events, done = [], None
        for kind, x in svc.run(tok.encode("hi"), False, tools, max_new, {}, threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text for e in events if e.kind == "content")
        calls = [e.call for e in events if e.kind == "tool_call"]
        return text, calls, done

    def test_a_call_cut_by_the_token_cap_is_not_answer_text(self):
        tok = ByteTokenizer()
        for tail, want_calls in ((CALL, []), (HEADER_CUT, []),
                                 ("\n" + CALL, [])):
            with self.subTest(tail=tail):
                reply = HEAD + tail
                cap = len(tok.encode(reply, parse_special=True)) - 3   # the mock engine reads tags as tokens
                text, calls, done = self.run_reply(reply, cap)
                self.assertEqual(done["finish"], "length")
                self.assertNotIn("<function=", text)
                self.assertNotIn("<tool_call>", text)
                self.assertEqual(text.strip(), "answer text.")
                self.assertEqual(calls, want_calls)


if __name__ == "__main__":
    unittest.main()
