"""Tests for POST /v1/score with the scripted engine (no GPU)."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.api import score as score_api  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class ScoreApi(unittest.TestCase):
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

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/score", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def body(self, **kw):
        return {"apply_chat_template": False, "prompt": "hi", "continuation": " there", **kw}

    def test_raw_score_shape_and_values(self):
        status, raw = self.post(self.body(top_k=3))
        self.assertEqual(status, 200, raw)
        out = json.loads(raw)
        self.assertEqual(out["object"], "score")
        self.assertEqual(out["chat_template_applied"], False)
        self.assertIsNone(out["enable_thinking"])
        self.assertEqual(out["top_k"], 3)
        self.assertEqual(out["max_top_k"], 256)
        cont = list(self.svc.tok.encode(" there", parse_special=True))
        self.assertEqual(out["usage"], {"prompt_tokens": 2, "continuation_tokens": len(cont)})
        self.assertEqual([p["token_id"] for p in out["positions"]], cont)
        self.assertEqual([p["logprob"] for p in out["positions"]],
                         [-0.5 * (i + 1) for i in range(len(cont))])
        self.assertEqual(out["positions"][0]["token"], self.svc.tok.decode([cont[0]]))
        self.assertEqual(len(out["positions"][0]["top_logprobs"]), 3)
        self.assertEqual(self.engine.requests, [])       # scoring never calls generate

    def test_top_k_zero_has_no_alternatives_and_repeats_byte_for_byte(self):
        b = self.body()
        s1, r1 = self.post(b)
        s2, r2 = self.post(b)
        self.assertEqual((s1, s2), (200, 200), (r1, r2))
        self.assertEqual(r1, r2)
        out = json.loads(r1)
        self.assertEqual(out["top_logprobs"] if "top_logprobs" in out else out["positions"][0]["top_logprobs"], [])

    def test_chat_template_prompt_and_messages(self):
        for body in ({"apply_chat_template": True, "prompt": "hello", "continuation": " world",
                      "enable_thinking": False},
                     {"apply_chat_template": True, "messages": [{"role": "user", "content": "hello"}],
                      "continuation": " world", "enable_thinking": False}):
            status, raw = self.post(body)
            self.assertEqual(status, 200, raw)
            out = json.loads(raw)
            self.assertEqual(out["chat_template_applied"], True)
            self.assertEqual(out["enable_thinking"], False)
            self.assertGreater(out["usage"]["prompt_tokens"], len("hello"))

    def test_bad_requests_are_400(self):
        cases = [
            {"prompt": "a", "continuation": "b"},
            {"apply_chat_template": False, "prompt": "a", "messages": [{"role": "user", "content": "a"}],
             "continuation": "b"},
            {"apply_chat_template": False, "prompt": "a", "continuation": ""},
            {"apply_chat_template": False, "prompt": "a", "continuation": "b", "top_k": 257},
            {"apply_chat_template": False, "prompt": "a", "continuation": "b", "tools": []},
            {"apply_chat_template": False, "prompt": "a", "continuation": "b", "unknown": 1},
            {"apply_chat_template": True, "messages": [{"role": "user", "content": "a"}], "continuation": "b",
             "enable_thinking": "no"},
        ]
        for body in cases:
            with self.subTest(body=body):
                status, raw = self.post(body)
                self.assertEqual(status, 400, raw)
                self.assertIn("error", json.loads(raw))

    def test_unknown_model_is_404(self):
        status, raw = self.post(self.body(model="nope"))
        self.assertEqual(status, 404, raw)

    def test_prepare_refuses_over_context(self):
        class Svc:
            tok = ByteTokenizer()
            engine = type("E", (), {"max_context": 12})()
        with self.assertRaises(score_api.ExceedsContext) as cm:
            score_api.prepare(Svc(), {"apply_chat_template": False, "prompt": "hello", "continuation": "world!"})
        self.assertIn("n_ctx", cm.exception.fields())


if __name__ == "__main__":
    unittest.main()
