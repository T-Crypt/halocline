"""The engine's ERR reaches the client by cause: 400 when the request caused it, 500 when the engine failed."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.errors import EngineError  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import request_err  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096
FAILED = "verify: a device wait timed out (mid chain: kind 2, line 69, block 3); the window is discarded; restart the engine"
REFUSED = "prompt (5000 tokens) + max_new (20) exceeds the context (4096)"
SLOT = "context_overflow prompt=5000 max_new=20 context=4096 slot=1: prompt (5000 tokens) + max_new (20) exceeds slot 1's context (4096)"
BODIES = [("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
          ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
          ("/v1/responses", {"input": "hi", "max_output_tokens": 20})]


class ErrEngine(MockEngine):
    """The engine refusing a request mid-run. `counted` mirrors the two `ProcessEngine` sites that hold a prompt and
    pass `explain`'s answer to `request_err`; it takes text like they do, so the prompt it counts is a `PromptText`."""
    takes_text = True
    err = None
    counted = False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield None
        raise request_err(self.err, ids.explain(self.err) if self.counted else None)


class EngineErrStatus(unittest.TestCase):
    def test_request_err_classifies_the_text(self):
        self.assertIsInstance(request_err(FAILED), EngineError)
        self.assertIsInstance(request_err("verify: launch: an illegal instruction was encountered"), EngineError)
        for text in (REFUSED, "grammar: bad rule", "logit_bias: id out of range", "bad request: max_new"):
            e = request_err(text)
            self.assertIs(type(e), ValueError, text)

    def test_a_schema_past_the_grammar_limits_is_a_400(self):
        err = ("grammar: tools: f.p: the schema is too large: it expands to more than 8 MiB of grammar; "
               "use fewer nested anyOf, oneOf or allOf levels")
        for path, code, text in self.statuses(err):
            self.assertEqual(code, 400, (path, text))
            self.assertIn("the schema is too large", text, path)

    def statuses(self, err, counted=False):
        tok = ByteTokenizer()
        eng = ErrEngine(tok, "xy", max_context=CTX)
        eng.err = err
        eng.counted = counted
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        out = []
        try:
            for path, body in BODIES:
                req = urllib.request.Request(base + path, data=json.dumps({"model": "halo", **body}).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        out.append((path, r.status, r.read().decode()))
                except urllib.error.HTTPError as e:
                    out.append((path, e.code, e.read().decode()))
        finally:
            httpd.shutdown()
            httpd.server_close()
        return out

    def test_an_engine_failure_is_a_500(self):
        for path, code, text in self.statuses(FAILED):
            self.assertEqual(code, 500, (path, text))
            self.assertIn("device wait timed out", text, path)
            self.assertIn("server_error", text, path)

    def test_a_request_error_is_a_400(self):
        for path, code, text in self.statuses(REFUSED):
            self.assertEqual(code, 400, (path, text))
            self.assertIn("exceeds the context", text, path)

    def test_the_engine_words_carry_no_counts_of_ours(self):
        """The counts ride only on an overflow the server computed. The engine's own refusal keeps its wording and
        claims none of our fields, so a client cannot read a retry figure out of a refusal it did not count."""
        for path, code, text in self.statuses(REFUSED):
            body = json.loads(text)["error"]
            self.assertEqual(body["message"], REFUSED, path)
            for field in ("n_prompt_tokens", "n_ctx", "output_max"):
                self.assertIsNone(body.get(field), (path, field))
            if path == "/v1/responses":       # the code is ours too, so an engine refusal leaves it unset
                self.assertIsNone(body.get("code"), text)

    def test_a_slot_overflow_keeps_the_code_and_sends_no_retry_figure(self):
        """A slot's context is not this request's window, so the engine's numbers are not a figure to retry at. The
        refusal is still a context overflow, so the Responses code stands and the message stays the engine's own
        words, as `serve/prompt.py`'s explain decides. The line is the one `test_protocol_facts` names SLOT."""
        for path, code, text in self.statuses(SLOT, counted=True):
            self.assertEqual(code, 400, path)
            body = json.loads(text)["error"]
            self.assertEqual(body["message"], "prompt (5000 tokens) + max_new (20) exceeds slot 1's context (4096)", path)
            for field in ("n_prompt_tokens", "n_ctx", "output_max"):
                self.assertIsNone(body.get(field), (path, field))
            if path == "/v1/responses":
                self.assertEqual(body.get("code"), "context_length_exceeded", text)


if __name__ == "__main__":
    unittest.main()
