"""Mistral 5 output parser: thinking, [TOOL_CALLS]name[ARGS]json calls, multiple calls, malformed input, chunking."""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.models import dialect_for  # noqa: E402
from serve.models.mistral5 import Mistral5, Mistral5Parser  # noqa: E402

SCHEMA = [{"name": "add", "parameters": {"type": "object", "properties": {
    "a": {"type": "integer"}, "b": {"type": "integer"}}}}]
THINK_CALL = ('[THINK]I should add the two numbers.[/THINK]'
              '[TOOL_CALLS]add[ARGS]{"a": 1, "b": 2}')


def parse(text, thinking=True, tools=SCHEMA, stream_tools=True, width=None):
    parser = Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    events, i, rnd = [], 0, random.Random(7)
    while i < len(text):
        k = width if width else rnd.randint(1, 9)
        events += parser.feed(text[i:i + k])
        i += k
    events += parser.finish()
    return parser, events


def split_parse(text, thinking=True, tools=SCHEMA, stream_tools=True, cut=0):
    parser = Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    events = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.finish()
    return parser, events


def summarize(events):
    return {
        "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
        "content": "".join(e.text for e in events if e.kind == "content"),
        "args": "".join(e.text for e in events if e.kind == "tool_args"),
        "starts": [e.call.name for e in events if e.kind == "tool_start"],
        "calls": [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
    }


def details(events):
    summary = summarize(events)
    return summary, summary["reasoning"], summary["args"]


class ThinkingAndCall(unittest.TestCase):
    def test_full_events(self):
        parser, events = parse(THINK_CALL, width=len(THINK_CALL))
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        content = "".join(e.text for e in events if e.kind == "content")
        starts = [e for e in events if e.kind == "tool_start"]
        args = "".join(e.text for e in events if e.kind == "tool_args")
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(reasoning, "I should add the two numbers.")
        self.assertEqual(content, "")
        self.assertEqual(len(starts), 1)
        self.assertEqual((starts[0].call.name, starts[0].call.arguments), ("add", {}))
        self.assertEqual(json.loads(args), {"a": 1, "b": 2})
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0].call.name, calls[0].call.arguments), ("add", {"a": 1, "b": 2}))
        self.assertEqual(starts[0].call.id, calls[0].call.id)
        self.assertEqual(parser.state, "content")
        self.assertEqual(parser.buf, "")

    def test_split_at_every_boundary_and_width(self):
        want = None
        for cut in range(len(THINK_CALL) + 1):
            parser, events = split_parse(THINK_CALL, cut=cut)
            got = details(events) + (parser.state, parser.buf)
            if want is None:
                want = got
            self.assertEqual(got, want, cut)
        for width in range(1, len(THINK_CALL) + 1):
            parser, events = parse(THINK_CALL, width=width)
            self.assertEqual(details(events), want[:3], width)
            self.assertEqual((parser.state, parser.buf), want[3:], width)

    def test_no_stream_tools_emits_only_the_final_call(self):
        for width in (1, 2, 7, len(THINK_CALL)):
            parser, events = parse(THINK_CALL, stream_tools=False, width=width)
            kinds = {e.kind for e in events}
            self.assertEqual(kinds, {"reasoning", "tool_call"}, width)
            calls = [e for e in events if e.kind == "tool_call"]
            self.assertEqual([(e.call.name, e.call.arguments) for e in calls], [("add", {"a": 1, "b": 2})])
            self.assertEqual(parser.state, "content")

    def test_no_thinking_output_is_content(self):
        parser, events = parse("Hello, I can help.", thinking=True, width=1)
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Hello, I can help.")
        self.assertFalse(any(e.kind == "reasoning" for e in events))
        self.assertEqual(parser.state, "content")

    def test_think_end_split_and_answer_after(self):
        text = "[THINK]reason[/THINK]answer"
        for width in range(1, len(text) + 1):
            parser, events = parse(text, width=width)
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "reason", width)
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "answer", width)
            self.assertEqual(parser.state, "content", width)


class Calls(unittest.TestCase):
    def test_multiple_calls_with_content_before_and_after(self):
        text = ('Checking. [TOOL_CALLS]add[ARGS]{"a": 1, "b": 2} '
                '[TOOL_CALLS]add[ARGS]{"a": {"nested": true}, "b": "]}"} done')
        for width in (1, 3, 7, len(text)):
            parser, events = parse(text, thinking=False, width=width)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("add", {"a": 1, "b": 2}), ("add", {"a": {"nested": True}, "b": "]}"})], width)
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Checking. done", width)
            self.assertEqual(parser.state, "content")

    def test_no_thinking_mode_with_tool_call(self):
        text = 'call [TOOL_CALLS]add[ARGS]{"a": 4, "b": 5}'
        parser, events = parse(text, thinking=False, width=1)
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "call")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("add", {"a": 4, "b": 5})])
        self.assertFalse(any(e.kind == "reasoning" for e in events))

    def test_forced_opening(self):
        d = dialect_for("mistral5")
        p = d.parser(True, SCHEMA, stream_tools=True)
        events = p.feed(d.forced_opening("add"))
        self.assertEqual([(e.kind, e.call.name) for e in events], [("tool_start", "add")])
        events += p.feed('{"a": 1, "b": 2}') + p.finish()
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("add", {"a": 1, "b": 2})])
        p = d.parser(False, SCHEMA, stream_tools=True)
        events = p.feed(d.forced_opening(None)) + p.feed("add[ARGS]{}") + p.finish()
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("add", {})])


class OpenAIStreamContract(unittest.TestCase):
    def chunks(self, text):
        from serve.api.openai import openai_chunks
        parser = Mistral5Parser(thinking=True, tools=SCHEMA, stream_tools=False)
        events = parser.feed(text) + parser.finish()

        class FakeService:
            model = "m"

            def run(self_, *args, **options):
                self.assertEqual(options.get("stream_tools"), False)
                for event in events:
                    yield "event", event
                yield "done", {"finish": "stop", "completion_tokens": 7}

        return list(openai_chunks(FakeService(), {}, [1], True, SCHEMA, 64, None))

    def test_unterminated_call_streams_as_content(self):
        text = '[THINK]plan[/THINK][TOOL_CALLS]add[ARGS]{"a": 1, "b": '
        chunks = self.chunks(text)
        deltas = [c["choices"][0]["delta"] for c in chunks if c]
        self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas), "plan")
        self.assertEqual("".join(d.get("content") or "" for d in deltas),
                         '[TOOL_CALLS]add[ARGS]{"a": 1, "b": ')
        self.assertFalse([d["tool_calls"] for d in deltas if d.get("tool_calls")])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertTrue(all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1]))

    def test_whole_call_streams_as_tool_calls(self):
        chunks = self.chunks(THINK_CALL)
        deltas = [c["choices"][0]["delta"] for c in chunks if c]
        calls = [tc for d in deltas for tc in d.get("tool_calls") or []]
        self.assertEqual([(c["index"], c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in calls], [(0, "add", {"a": 1, "b": 2})])
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["id"])
        self.assertEqual(calls[0]["type"], "function")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")


class Malformed(unittest.TestCase):
    def test_unterminated_call_does_not_emit_a_whole_call(self):
        text = '[THINK]plan[/THINK][TOOL_CALLS]add[ARGS]{"a": 1, "b": '
        for stream in (True, False):
            for width in (1, 5, len(text)):
                parser, events = parse(text, stream_tools=stream, width=width)
                self.assertFalse(any(e.kind == "tool_call" for e in events), (stream, width))
                self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
                if stream:
                    self.assertEqual("".join(e.text for e in events if e.kind == "tool_args"), '{"a": 1, "b": ')
                else:
                    self.assertIn("[TOOL_CALLS]add[ARGS]", "".join(e.text for e in events if e.kind == "content"))
                self.assertEqual(parser.state, "content")

    def test_invalid_json_does_not_crash_or_emit_a_call(self):
        text = '[TOOL_CALLS]add[ARGS]{"a":}after'
        for stream in (True, False):
            parser, events = parse(text, stream_tools=stream, width=1)
            self.assertFalse(any(e.kind == "tool_call" for e in events), stream)
            if not stream:
                self.assertIn("[TOOL_CALLS]add[ARGS]", "".join(e.text for e in events if e.kind == "content"))

    def test_missing_args_marker_falls_back_to_brace(self):
        text = '[TOOL_CALLS]add{"a": 1, "b": 2}'
        for width in (1, 4, len(text)):
            parser, events = parse(text, thinking=False, width=width)
            self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                             [("add", {"a": 1, "b": 2})], width)
            self.assertFalse(any(e.kind == "content" for e in events), width)

    def test_dangling_marker_and_empty_args(self):
        for text, thinking in (("[TOOL_CALLS]", False), ("[TOOL_CALLS]add[ARGS]", True)):
            parser, events = parse(text, thinking=thinking, width=1)
            self.assertFalse(any(e.kind == "tool_call" for e in events), text)
        parser, events = parse('[THINK]partial', width=1)
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "partial")
        self.assertEqual(parser.state, "reasoning")

    def test_stray_think_end_is_dropped(self):
        parser, events = parse("[/THINK]answer", width=1)
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "answer")
        self.assertFalse(any(e.kind == "reasoning" for e in events))
        self.assertEqual(parser.state, "content")

    def test_marker_in_content_is_plain_text_without_thinking_mode(self):
        text = "the docs say [THINK] marks thinking"
        parser, events = parse(text, thinking=False, width=1)
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), text)
        self.assertFalse(any(e.kind == "reasoning" for e in events))


if __name__ == "__main__":
    unittest.main()
