"""A refusal reads the request body before it answers so the client receives the answer instead of a reset."""
from __future__ import annotations

import http.client
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class RefusalDrain(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "ok", max_context=4096), self.tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body, headers):
        req = urllib.request.Request(self.base + path, data=body, method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def test_refusals_with_a_body_keep_their_answer(self):
        self.svc.api_key = "k3y"
        body = json.dumps({"model": "halo", "messages": [{"role": "user", "content": "hi"}]}).encode()
        for _ in range(10):
            code, got = self.post("/v1/chat/completions", body,
                                  {"Content-Type": "application/json", "Authorization": "Bearer wrong"})
            self.assertEqual(code, 401)
            self.assertIn(b"authentication_error", got)

    def test_foreign_origin_and_type_refusals_drain_the_body(self):
        self.svc.api_key = None
        body = b"{}"
        for _ in range(10):
            code, got = self.post("/v1/chat/completions", body,
                                  {"Content-Type": "application/json", "Origin": "http://evil.example.com"})
            self.assertEqual(code, 403)
            self.assertIn(b"forbidden", got)
        for _ in range(10):
            code, got = self.post("/v1/chat/completions", body,
                                  {"Content-Type": "text/plain", "Origin": self.base})
            self.assertEqual(code, 415)
            self.assertIn(b"application/json", got)

    def test_a_chunked_refusal_is_read(self):
        self.svc.api_key = "k3y"
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1])
        try:
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            conn.send(b"2\r\n{}\r\n0\r\n\r\n")
            r = conn.getresponse()
            self.assertEqual(r.status, 401)
            self.assertIn(b"authentication_error", r.read())
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
