"""Streaming SSE stays byte-for-byte compatible on the cached-encoder path; parser chunking matches whole feeds."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import CALL_START, ChatTemplate, OutputParser, THINK_END, param_end, parse_tool_call
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
ANSWER = "Hello, 世界!"
SCHEMA = [{"name": "write", "parameters": {"properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "count": {"type": "integer"}}}}]


class StreamedSSE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, ANSWER + "<|im_end|>", max_context=4096), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        with contextlib.redirect_stdout(io.StringIO()):
            cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def stream(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                r = c.getresponse()
                raw = r.read()
            self.assertEqual((r.status, r.getheader("Content-Type")), (200, "text/event-stream"))
            return raw
        finally:
            c.close()

    def frames(self, raw):
        blocks = raw.split(b"\n\n")
        self.assertEqual(blocks[-1], b"")
        return blocks[:-1]

    def test_openai_frames_bytes_and_unicode(self):
        raw = self.stream("/v1/chat/completions", {
            "model": "halo", "messages": [{"role": "user", "content": "hi"}], "stream": True,
            "max_tokens": 64, "reasoning_effort": "none"})
        text = []
        for block in self.frames(raw):
            if block == b"data: [DONE]":
                continue
            self.assertTrue(block.startswith(b"data: "))
            payload = block[len(b"data: "):]
            obj = json.loads(payload)
            self.assertEqual(payload, json.dumps(obj, ensure_ascii=False).encode())
            text.append(obj["choices"][0]["delta"].get("content") or "")
        self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
        self.assertEqual("".join(text), ANSWER)

    def test_anthropic_frames_bytes_and_unicode(self):
        raw = self.stream("/v1/messages", {
            "model": "halo", "messages": [{"role": "user", "content": "hi"}], "stream": True,
            "max_tokens": 64, "thinking": {"type": "disabled"}})
        name, text = None, []
        for block in self.frames(raw):
            lines = block.split(b"\n")
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith(b"event: "))
            self.assertTrue(lines[1].startswith(b"data: "))
            name = lines[0][len(b"event: "):].decode()
            payload = lines[1][len(b"data: "):]
            obj = json.loads(payload)
            self.assertEqual(name, obj["type"])
            self.assertEqual(payload, json.dumps(obj, ensure_ascii=False).encode())
            if obj["type"] == "content_block_delta" and obj["delta"]["type"] == "text_delta":
                text.append(obj["delta"]["text"])
        self.assertEqual(name, "message_stop")
        self.assertEqual("".join(text), ANSWER)

    def test_responses_frames_bytes_and_unicode(self):
        raw = self.stream("/v1/responses", {
            "model": "halo", "input": "hi", "stream": True, "max_output_tokens": 64,
            "reasoning": {"effort": "none"}})
        text = []
        for block in self.frames(raw):
            lines = block.split(b"\n")
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith(b"event: "))
            self.assertTrue(lines[1].startswith(b"data: "))
            name = lines[0][len(b"event: "):].decode()
            payload = lines[1][len(b"data: "):]
            obj = json.loads(payload)
            self.assertEqual(name, obj["type"])
            self.assertEqual(payload, json.dumps(obj, ensure_ascii=False).encode())
            if obj["type"] == "response.output_text.delta":
                text.append(obj["delta"])
        self.assertEqual("".join(text), ANSWER)


class ParserPaths(unittest.TestCase):
    def parse(self, text, stream_tools, width, tools=SCHEMA):
        p = OutputParser(thinking=False, tools=tools, stream_tools=stream_tools)
        evs = []
        step = width or len(text) or 1
        for i in range(0, len(text), step):
            evs.extend(p.feed(text[i:i + step]))
        return evs + p.finish()

    def test_long_streamed_call_keeps_unicode_and_markers(self):
        value = "第一行 </parameter> prose\n" + ("line of text in a long value\n" * 40) + "last"
        body = ("<tool_call>\n<function=write>\n<parameter=path>\nnotes/文档.txt\n</parameter>\n"
                "<parameter=count>\n123456\n</parameter>\n"
                f"<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>")
        expected = {"path": "notes/文档.txt", "count": 123456, "content": value}
        self.assertEqual(parse_tool_call(body[len("<tool_call>"):-len("</tool_call>")], SCHEMA[0]).arguments, expected)
        for stream_tools in (False, True):
            for width in (1, 7, None):
                with self.subTest(stream_tools=stream_tools, width=width):
                    evs = self.parse(body, stream_tools, width)
                    calls = [e.call for e in evs if e.kind == "tool_call"]
                    self.assertEqual([c.arguments for c in calls], [expected])
                    if stream_tools:
                        pieces = "".join(e.text for e in evs if e.kind == "tool_args")
                        self.assertEqual(json.loads(pieces), expected)

    def test_partial_tag_holds_and_param_scans(self):
        p = OutputParser(thinking=False)
        self.assertEqual(p._hold("abc<tool", (CALL_START,)), len("<tool"))
        self.assertEqual(p._hold("x</", (THINK_END,)), len("</"))
        self.assertEqual(param_end("v</parameter> tail"), -1)
        self.assertEqual(param_end("v</parameter> tail</parameter>", final=True), len("v</parameter> tail"))
        self.assertEqual(param_end("<function=a>\n</function>\n</parameter>", final=True),
                         len("<function=a>\n</function>\n"))


if __name__ == "__main__":
    unittest.main()
