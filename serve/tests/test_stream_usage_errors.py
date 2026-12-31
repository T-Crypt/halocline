"""OpenAI streaming usage shape (stream_options.include_usage) and typed Chat error bodies, on the mock engine."""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class StreamUsageAndErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello world", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.getheader("Content-Type"), r.read().decode()
        finally:
            c.close()

    def stream(self, **extra):
        body = {"model": "halo", "messages": [{"role": "user", "content": "hi"}], "stream": True,
                "max_tokens": 16, **extra}
        status, content_type, raw = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        self.assertIn("text/event-stream", content_type)
        lines = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        return json.loads("[" + ",".join(lines[:-1]) + "]")

    def test_include_usage_emits_a_final_usage_only_chunk(self):
        chunks = self.stream(stream_options={"include_usage": True})
        self.assertGreaterEqual(len(chunks), 3)
        final = chunks[-1]
        self.assertEqual(final["choices"], [])
        self.assertIsInstance(final["usage"], dict)
        self.assertGreater(final["usage"]["prompt_tokens"], 0)
        self.assertEqual(final["usage"]["total_tokens"],
                         final["usage"]["prompt_tokens"] + final["usage"]["completion_tokens"])
        for c in chunks[:-1]:
            self.assertIn("usage", c)
            self.assertIsNone(c["usage"])
            self.assertEqual(len(c["choices"]), 1)
        finish = chunks[-2]
        self.assertIsNotNone(finish["choices"][0]["finish_reason"])
        self.assertIsNone(finish["usage"])

    def test_without_the_flag_usage_stays_on_the_finish_chunk(self):
        for extra in ({}, {"stream_options": {"include_usage": False}}):
            with self.subTest(extra=extra):
                chunks = self.stream(**extra)
                self.assertTrue(all(len(c["choices"]) == 1 for c in chunks))
                for c in chunks[:-1]:
                    self.assertNotIn("usage", c)
                last = chunks[-1]
                self.assertIsNotNone(last["choices"][0]["finish_reason"])
                self.assertIsInstance(last["usage"], dict)
                self.assertEqual(list(last), ["id", "object", "created", "model", "choices", "usage"])

    def test_chat_context_overflow_carries_code_and_param(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, raw = self.post("/v1/chat/completions", {
                    "model": "halo", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": CTX, "stream": stream})
                self.assertEqual(status, 400, raw)
                err = json.loads(raw)["error"]
                self.assertTrue({"message", "type", "param", "code"} <= set(err))
                self.assertEqual(err["type"], "invalid_request_error")
                self.assertEqual(err["code"], "context_length_exceeded")
                self.assertIsNone(err["param"])
                self.assertIn("exceeds the context window", err["message"])
                self.assertEqual(err["n_ctx"], CTX)

    def test_chat_request_error_has_param_and_code_fields(self):
        status, _, raw = self.post("/v1/chat/completions", {
            "model": "halo", "messages": "not a list", "max_tokens": 8})
        self.assertEqual(status, 400, raw)
        err = json.loads(raw)["error"]
        self.assertEqual(set(err), {"message", "type", "param", "code"})
        self.assertEqual(err["type"], "invalid_request_error")
        self.assertIsNone(err["param"])
        self.assertIsNone(err["code"])


if __name__ == "__main__":
    unittest.main()
