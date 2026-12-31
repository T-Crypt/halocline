"""Tests for POST /v1/completions with the scripted engine (no GPU): raw text, echo, prompt logprobs and refusals."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class CompletionsApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "ok", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve" / "chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.engine.requests.clear()

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def ok(self, body):
        status, raw = self.post(body)
        self.assertEqual(status, 200, raw)
        return json.loads(raw)

    def test_plain_completion_shape(self):
        out = self.ok({"model": self.svc.model, "prompt": "hi", "max_tokens": 4})
        self.assertEqual(out["object"], "text_completion")
        self.assertTrue(out["id"].startswith("cmpl-"))
        self.assertIsInstance(out["created"], int)
        self.assertEqual(out["model"], self.svc.model)
        self.assertEqual(len(out["choices"]), 1)
        ch = out["choices"][0]
        self.assertEqual(ch["index"], 0)
        self.assertEqual(ch["text"], "ok")
        self.assertEqual(ch["finish_reason"], "stop")
        self.assertNotIn("logprobs", ch)
        self.assertEqual(out["usage"], {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5})

    def test_prompt_array_gives_one_choice_per_prompt(self):
        out = self.ok({"model": self.svc.model, "prompt": ["hi", "yo"], "max_tokens": 2})
        self.assertEqual([c["index"] for c in out["choices"]], [0, 1])
        self.assertEqual([c["text"] for c in out["choices"]], ["ok", "ok"])
        self.assertEqual(out["usage"], {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8})
        self.assertEqual(len(self.engine.requests), 2)

    def test_echo_with_logprobs_shape(self):
        out = self.ok({"model": self.svc.model, "prompt": "hi", "max_tokens": 0, "echo": True, "logprobs": 3})
        ch = out["choices"][0]
        self.assertEqual(ch["text"], "hi")
        self.assertEqual(ch["finish_reason"], "length")
        self.assertEqual(self.engine.requests, [])              # max_tokens 0 generates nothing
        lp = ch["logprobs"]
        self.assertEqual(lp["tokens"], ["h", "i"])
        self.assertEqual(lp["token_logprobs"], [None, -0.5])
        self.assertEqual(lp["text_offset"], [0, 1])
        self.assertIsNone(lp["top_logprobs"][0])
        self.assertEqual(len(lp["top_logprobs"][1]), 3)
        self.assertEqual(lp["top_logprobs"][1]["i"], -0.5)
        self.assertEqual(out["usage"], {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2})

    def test_echo_logprobs_40_accepted_with_max_tokens_zero(self):
        out = self.ok({"model": self.svc.model, "prompt": "hello", "max_tokens": 0, "echo": True, "logprobs": 40})
        lp = out["choices"][0]["logprobs"]
        self.assertEqual(lp["tokens"], list("hello"))
        self.assertEqual(lp["token_logprobs"], [None, -0.5, -1.0, -1.5, -2.0])
        self.assertTrue(all(len(t) == 40 for t in lp["top_logprobs"][1:]))

    def test_echo_with_generation_offsets(self):
        out = self.ok({"model": self.svc.model, "prompt": "hi", "max_tokens": 4, "echo": True, "logprobs": 2})
        ch = out["choices"][0]
        self.assertEqual(ch["text"], "hiok")
        self.assertEqual(ch["finish_reason"], "stop")
        lp = ch["logprobs"]
        self.assertEqual(lp["tokens"][:2], ["h", "i"])
        self.assertEqual(lp["token_logprobs"][:2], [None, -0.5])
        self.assertEqual(lp["text_offset"][:2], [0, 1])
        self.assertEqual(ch["logprobs"]["tokens"][2:], [])      # the mock engine sends no P lines for picks
        self.assertEqual(out["usage"], {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5})

    def test_token_id_prompt(self):
        out = self.ok({"model": self.svc.model, "prompt": [104, 105], "max_tokens": 0, "echo": True, "logprobs": 2})
        ch = out["choices"][0]
        self.assertEqual(ch["text"], "hi")
        self.assertEqual(ch["logprobs"]["tokens"], ["h", "i"])
        self.assertEqual(ch["logprobs"]["token_logprobs"], [None, -0.5])
        out = self.ok({"model": self.svc.model, "prompt": [104, 105], "max_tokens": 2})
        self.assertEqual(out["choices"][0]["text"], "ok")

    def test_token_id_prompt_array(self):
        out = self.ok({"model": self.svc.model, "prompt": [[104], [105]], "max_tokens": 1})
        self.assertEqual([c["text"] for c in out["choices"]], ["o", "o"])
        self.assertEqual(out["usage"]["prompt_tokens"], 2)

    def test_rejected_fields_are_400_and_named(self):
        base = {"model": self.svc.model, "prompt": "hi", "max_tokens": 2}
        cases = [
            ("suffix", {**base, "suffix": "x"}),
            ("tools", {**base, "tools": []}),
            ("tool_choice", {**base, "tool_choice": "auto"}),
            ("best_of", {**base, "best_of": 2}),
            ("n", {**base, "n": 2}),
            ("stream", {**base, "stream": True}),
            ("stream_options", {**base, "stream_options": {"include_usage": True}}),
            ("logit_bias", {**base, "logit_bias": {"1": 1.0}}),
            ("unknown_field", {**base, "unknown_field": 1}),
            ("logprobs", {**base, "logprobs": 40}),
            ("logprobs", {**base, "logprobs": 257, "max_tokens": 0}),
            ("max_tokens", {**base, "max_tokens": -1}),
            ("echo", {**base, "echo": "yes"}),
            ("prompt", {"model": self.svc.model, "prompt": []}),
            ("prompt", {"model": self.svc.model, "prompt": [1, "a"]}),
            ("stop", {**base, "stop": [str(i) for i in range(5)]}),
            ("temperature", {**base, "temperature": -1}),
        ]
        for field, body in cases:
            with self.subTest(field=field, body=body):
                status, raw = self.post(body)
                self.assertEqual(status, 400, raw)
                err = json.loads(raw)["error"]
                self.assertEqual(err["type"], "invalid_request_error")
                self.assertIn(field, err["message"])

    def test_stream_false_is_accepted(self):
        out = self.ok({"model": self.svc.model, "prompt": "hi", "max_tokens": 1, "stream": False})
        self.assertEqual(out["choices"][0]["text"], "o")

    def test_token_id_prompt_invalid(self):
        status, raw = self.post({"model": self.svc.model, "prompt": [9999]})
        self.assertEqual(status, 400, raw)
        self.assertIn("prompt", json.loads(raw)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
