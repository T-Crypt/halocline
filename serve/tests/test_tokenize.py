"""llama.cpp's /tokenize and /detokenize, over HTTP against the mock engine. No engine, no pack."""
from __future__ import annotations

import http.client
import json
import unittest

from serve.handler import serve
from serve.tests.test_reasoning_effort import qwen_service


class Tokenize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = qwen_service()
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.svc.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_round_trip(self):
        text = "héllo <|im_end|> wörld"
        status, out = self.post("/tokenize", {"content": text})
        self.assertEqual(status, 200)
        self.assertEqual(out["tokens"], self.svc.tok.encode(text, parse_special=True))
        self.assertEqual(out["count"], len(out["tokens"]))
        self.assertEqual(out["max_model_len"], self.svc.engine.max_context)
        self.assertEqual(self.post("/detokenize", {"tokens": out["tokens"]}), (200, {"content": text}))

    def test_prompt_raw_text(self):
        text = "hello <|im_end|> world"
        status, out = self.post("/tokenize", {"prompt": text, "return_token_strs": True})
        self.assertEqual(status, 200)
        self.assertEqual(out["tokens"], self.svc.tok.encode(text, parse_special=True))
        self.assertEqual(out["count"], len(out["tokens"]))
        self.assertEqual(out["max_model_len"], self.svc.engine.max_context)
        self.assertEqual("".join(out["token_strs"]), text)
        # return_token_strs is absent unless asked, and parse_special false keeps special text as bytes
        self.assertNotIn("token_strs", self.post("/tokenize", {"prompt": text})[1])
        off = self.post("/tokenize", {"prompt": "<|im_end|>", "parse_special": False})[1]
        self.assertEqual(off["tokens"], list(b"<|im_end|>"))

    def test_messages_matches_the_chat_count_route(self):
        history = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there"}]
        tools = [{"type": "function", "function": {"name": "lookup", "description": "find a fact",
                   "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        options = {"model": self.svc.model, "messages": history, "tools": tools, "tool_choice": "auto",
                   "reasoning_effort": "low"}
        status, out = self.post("/tokenize", dict(options, return_token_strs=True))
        self.assertEqual(status, 200)
        self.assertEqual(out["count"], len(out["tokens"]))
        self.assertEqual(out["max_model_len"], self.svc.engine.max_context)
        self.assertEqual(len(out["token_strs"]), len(out["tokens"]))
        status, counted = self.post("/v1/chat/completions/count_tokens", options)
        self.assertEqual(status, 200)
        self.assertEqual(out["count"], counted["input_tokens"])
        # the ids a chat request submits to the engine
        status, reply = self.post("/v1/chat/completions", dict(options, max_completion_tokens=1))
        self.assertEqual(status, 200)
        self.assertEqual(self.svc.engine.requests[-1][0], out["tokens"])

    def test_messages_bad_options_are_400(self):
        for body in ({"messages": "hi"}, {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "huge"},
                     {"messages": [{"role": "user", "content": "hi"}], "stop": ["x"] * 5},
                     {"messages": [{"role": "user", "content": "hi"}], "prompt": "x"},
                     {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json"}}):
            with self.subTest(body=body):
                self.assertEqual(self.post("/tokenize", body)[0], 400)

    def test_parse_special(self):
        on = self.post("/tokenize", {"content": "<|im_end|>"})[1]["tokens"]
        off = self.post("/tokenize", {"content": "<|im_end|>", "parse_special": False})[1]["tokens"]
        self.assertEqual(len(on), 1)
        self.assertEqual(off, list(b"<|im_end|>"))

    def test_bad_bodies_are_400(self):
        for path, body in (("/tokenize", {}), ("/tokenize", {"content": 5}), ("/tokenize", {"content": "a", "parse_special": 1}),
                           ("/tokenize", {"prompt": 5}), ("/tokenize", {"prompt": "a", "messages": []}),
                           ("/tokenize", {"prompt": "a", "return_token_strs": 1}),
                           ("/tokenize", {"prompt": "a", "parse_special": "yes"}),
                           ("/detokenize", {}), ("/detokenize", {"tokens": [1, "2"]}), ("/detokenize", {"tokens": [-1]}),
                           ("/detokenize", {"tokens": [True]}), ("/detokenize", {"tokens": [10 ** 9]})):
            with self.subTest(path=path, body=body):
                self.assertEqual(self.post(path, body)[0], 400)


if __name__ == "__main__":
    unittest.main()
