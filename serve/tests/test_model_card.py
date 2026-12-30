"""/v1/models/{id}: the OpenAI retrieve-model route, and the vLLM card fields max_model_len and root. Mock engine only."""
from __future__ import annotations

import http.client
import json
import unittest

from serve.handler import serve
from serve.tests.test_reasoning_effort import qwen_service


class ModelCard(unittest.TestCase):
    def setUp(self):
        self.svc = qwen_service()
        self.httpd = serve(self.svc, port=0)

    def tearDown(self):
        self.svc.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("GET", path, headers=headers or {})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_retrieve_lists_the_same_card(self):
        _status, listed = self.get("/v1/models")
        status, card = self.get("/v1/models/" + self.svc.model)
        self.assertEqual(status, 200)
        self.assertEqual(card, listed["data"][0])
        self.assertEqual(card["id"], self.svc.model)
        self.assertEqual(card["object"], "model")

    def test_retrieve_unknown_model_is_404_model_not_found(self):
        for name in ("missing", "qwen/missing"):
            with self.subTest(name=name):
                status, body = self.get("/v1/models/" + name)
                self.assertEqual(status, 404)
                error = body["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertEqual(error["code"], "model_not_found")
                self.assertEqual(error["param"], "model")
                self.assertIn(name, error["message"])

    def test_card_fields_follow_the_running_profile(self):
        engine = self.svc.engine
        previous = engine.max_context, getattr(engine, "model_path", None)
        try:
            status, card = self.get("/v1/models/" + self.svc.model)
            self.assertEqual(status, 200)
            self.assertEqual(card["max_model_len"], engine.max_context)
            self.assertEqual(card["max_model_len"], card["meta"]["n_ctx"])
            _status, props = self.get("/props?model=" + self.svc.model)
            self.assertEqual(card["max_model_len"], props["default_generation_settings"]["n_ctx"])
            self.assertEqual(card["root"], self.svc.model)
            engine.model_path = "models/example.gguf"
            _status, card = self.get("/v1/models/" + self.svc.model)
            self.assertEqual(card["root"], "models/example.gguf")
            # the model file's own name also resolves, and returns the same served card
            status, by_file = self.get("/v1/models/example.gguf")
            self.assertEqual(status, 200)
            self.assertEqual(by_file, card)
            engine.max_context = 0                      # before a load the context is unknown: no false limit
            _status, card = self.get("/v1/models/" + self.svc.model)
            self.assertNotIn("max_model_len", card)
        finally:
            engine.max_context = previous[0]
            if previous[1] is None:
                del engine.model_path
            else:
                engine.model_path = previous[1]

    def test_slashed_model_id(self):
        previous = self.svc.model
        try:
            self.svc.model = "org/model"
            for path in ("/v1/models/org/model", "/v1/models/org%2Fmodel"):
                with self.subTest(path=path):
                    status, card = self.get(path)
                    self.assertEqual(status, 200)
                    self.assertEqual(card["id"], "org/model")
        finally:
            self.svc.model = previous

    def test_retrieve_needs_the_api_key(self):
        self.svc.api_key = "secret"
        try:
            path = "/v1/models/" + self.svc.model
            self.assertEqual(self.get(path)[0], 401)
            self.assertEqual(self.get(path, {"Authorization": "Bearer secret"})[0], 200)
        finally:
            self.svc.api_key = ""


if __name__ == "__main__":
    unittest.main()
