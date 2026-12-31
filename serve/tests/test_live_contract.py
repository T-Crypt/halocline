"""Protocol contract checks against a running Halocline server.

The module skips unless HALO_LIVE_URL is set. Variables:

- HALO_LIVE_URL: base URL of the server, for example http://127.0.0.1:8080. Set this to run the suite.
- HALO_LIVE_KEY: optional bearer token, sent as Authorization: Bearer.
- HALO_LIVE_MODEL: optional model id. Default: the first id in GET /v1/models.

Run it with:
    HALO_LIVE_URL=http://127.0.0.1:8080 python -m unittest serve.tests.test_live_contract -v
"""
from __future__ import annotations

import http.client
import json
import os
import unittest
from urllib.parse import urlsplit

URL = os.environ.get("HALO_LIVE_URL", "").strip()


def setUpModule():
    if not URL:
        raise unittest.SkipTest("set HALO_LIVE_URL to run the live server contract suite")


KEY = os.environ.get("HALO_LIVE_KEY", "").strip()
MODEL = os.environ.get("HALO_LIVE_MODEL", "").strip()

TIMEOUT_S = 300
BASE = urlsplit(URL)
BASE_PATH = BASE.path.rstrip("/")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Gets the weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def call(method: str, path: str, body=None):
    """One request. Returns (status, lower-case headers, raw body bytes)."""
    cls = http.client.HTTPSConnection if BASE.scheme == "https" else http.client.HTTPConnection
    conn = cls(BASE.hostname, BASE.port, timeout=TIMEOUT_S)
    headers = {"Accept": "application/json"}
    if KEY:
        headers["Authorization"] = "Bearer " + KEY
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, BASE_PATH + path, data, headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
    finally:
        conn.close()


def post_json(path: str, body):
    """POST a JSON body. Returns (status, headers, parsed body or None)."""
    status, headers, raw = call("POST", path, body)
    return status, headers, json.loads(raw.decode()) if raw else None


def get_json(path: str):
    status, headers, raw = call("GET", path)
    return status, headers, json.loads(raw.decode()) if raw else None


def parse_sse(raw: bytes):
    """The data payloads of an SSE stream, in order, as decoded strings."""
    return [line[len("data: "):].strip()
            for line in raw.decode().splitlines()
            if line.startswith("data: ")]


class LiveContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status, _, body = get_json("/v1/models")
        if status != 200:
            raise AssertionError(f"GET /v1/models returned {status}: {body}")
        if not isinstance(body, dict) or not isinstance(body.get("data"), list) or not body["data"]:
            raise AssertionError(f"GET /v1/models listed no models: {body}")
        cls.models = body
        cls.model = MODEL or body["data"][0]["id"]

    def chat(self, **extra):
        body = {"model": self.model, "messages": [{"role": "user", "content": "Say hi."}], **extra}
        return post_json("/v1/chat/completions", body)

    def test_health(self):
        status, headers, body = get_json("/health")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["service"], "halo")
        self.assertIsInstance(body["model"], str)
        self.assertIsInstance(body["max_context"], int)
        self.assertGreater(body["max_context"], 0)
        self.assertIsInstance(body["loaded"], bool)

    def test_models_and_card_fields(self):
        self.assertEqual(self.models["object"], "list")
        card = next((m for m in self.models["data"] if m.get("id") == self.model), None)
        self.assertIsNotNone(card, f"{self.model} missing from /v1/models")
        self.assertEqual(card["object"], "model")
        self.assertIsInstance(card["created"], int)
        self.assertIsInstance(card["owned_by"], str)
        self.assertIn(card["status"]["value"], ("loading", "loaded", "unloaded"))
        self.assertIsInstance(card["meta"]["n_ctx"], int)
        self.assertGreater(card["meta"]["n_ctx"], 0)
        arch = card["architecture"]
        self.assertIn("text", arch["input_modalities"])
        self.assertIn("text", arch["output_modalities"])

    def test_chat_non_stream(self):
        status, _, body = self.chat(max_tokens=32, reasoning_effort="none")
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "chat.completion")
        self.assertIsInstance(body["id"], str)
        self.assertTrue(body["choices"])
        choice = body["choices"][0]
        self.assertEqual(choice["index"], 0)
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertIn("content", choice["message"])
        self.assertIn(choice["finish_reason"], ("stop", "length", "tool_calls", "content_filter", "function_call"))
        usage = body["usage"]
        self.assertIsInstance(usage["prompt_tokens"], int)
        self.assertIsInstance(usage["completion_tokens"], int)
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])

    def test_chat_stream(self):
        status, headers, raw = call("POST", "/v1/chat/completions", {
            "model": self.model, "stream": True, "max_tokens": 32, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Say hi."}],
        })
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("content-type", ""))
        payloads = parse_sse(raw)
        self.assertGreaterEqual(len(payloads), 2)
        self.assertEqual(payloads[-1], "[DONE]")
        chunks = [json.loads(p) for p in payloads[:-1]]
        for chunk in chunks:
            self.assertEqual(chunk["object"], "chat.completion.chunk")
            self.assertIn("choices", chunk)
            choice = chunk["choices"][0]
            self.assertIn("delta", choice)
            self.assertIn("finish_reason", choice)
        self.assertEqual(chunks[0]["choices"][0]["delta"].get("role"), "assistant")
        last = chunks[-1]["choices"][0]
        self.assertIsNotNone(last["finish_reason"])
        usage = chunks[-1]["usage"]
        self.assertIsInstance(usage["prompt_tokens"], int)
        self.assertIsInstance(usage["completion_tokens"], int)
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])

    def test_tool_choice_auto(self):
        status, _, body = self.chat(
            max_tokens=64, reasoning_effort="none", tool_choice="auto", tools=TOOLS,
            messages=[{"role": "user", "content": "Use the get_weather tool for Paris."}],
        )
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls")
        if calls:
            self.assertIn(choice["finish_reason"], ("tool_calls", "length"))
            for tc in calls:
                self.assertEqual(tc["type"], "function")
                self.assertIsInstance(tc["id"], str)
                self.assertTrue(tc["function"]["name"])
                self.assertIsInstance(tc["function"]["arguments"], str)
                self.assertIsInstance(json.loads(tc["function"]["arguments"]), dict)
        else:
            self.assertIsInstance(message.get("content"), (str, type(None)))

    def test_json_schema_output_is_valid_json(self):
        fmt = {"type": "json_schema",
               "json_schema": {"name": "answer", "strict": True, "schema": ANSWER_SCHEMA}}
        status, _, body = self.chat(
            max_tokens=32, reasoning_effort="none", response_format=fmt,
            messages=[{"role": "user", "content": "What is 2 plus 2? Reply as JSON."}],
        )
        self.assertEqual(status, 200)
        content = body["choices"][0]["message"]["content"]
        self.assertIsInstance(content, str)
        parsed = json.loads(content)
        self.assertIsInstance(parsed, dict)
        self.assertIn("answer", parsed)
        self.assertIsInstance(parsed["answer"], int)
        self.assertNotIsInstance(parsed["answer"], bool)

    def test_logprobs_with_top_logprobs(self):
        status, _, body = self.chat(max_tokens=8, reasoning_effort="none", logprobs=True, top_logprobs=3)
        self.assertEqual(status, 200)
        lp = body["choices"][0]["logprobs"]
        self.assertIsInstance(lp, dict)
        entries = lp.get("content") or lp.get("reasoning_content") or []
        self.assertTrue(entries, "logprobs returned no token entries")
        for entry in entries:
            self.assertIsInstance(entry["token"], str)
            self.assertIsInstance(entry["logprob"], (int, float))
            self.assertIsInstance(entry["bytes"], list)
            self.assertTrue(all(isinstance(b, int) for b in entry["bytes"]))
            top = entry["top_logprobs"]
            self.assertIsInstance(top, list)
            self.assertTrue(1 <= len(top) <= 3)
            for alt in top:
                self.assertIsInstance(alt["token"], str)
                self.assertIsInstance(alt["logprob"], (int, float))
                self.assertIsInstance(alt["bytes"], list)
            values = [alt["logprob"] for alt in top]
            self.assertEqual(values, sorted(values, reverse=True))

    def test_anthropic_messages_non_stream(self):
        status, _, body = post_json("/v1/messages", {
            "model": self.model, "max_tokens": 32, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Say hi."}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["type"], "message")
        self.assertEqual(body["role"], "assistant")
        self.assertIsInstance(body["id"], str)
        self.assertIsInstance(body["model"], str)
        self.assertIn(body["stop_reason"], ("end_turn", "max_tokens", "tool_use", "stop_sequence"))
        self.assertIn("stop_sequence", body)
        self.assertIsInstance(body["content"], list)
        for block in body["content"]:
            self.assertIn(block["type"], ("text", "thinking", "tool_use"))
        usage = body["usage"]
        self.assertIsInstance(usage["input_tokens"], int)
        self.assertIsInstance(usage["output_tokens"], int)

    def test_responses_non_stream(self):
        status, _, body = post_json("/v1/responses", {
            "model": self.model, "input": "Say hi.", "max_output_tokens": 32,
            "reasoning": {"effort": "none"},
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "response")
        self.assertIn(body["status"], ("completed", "incomplete"))
        self.assertIsInstance(body["id"], str)
        self.assertIsInstance(body["model"], str)
        self.assertIsInstance(body["output"], list)
        self.assertTrue(body["output"])
        for item in body["output"]:
            self.assertIsInstance(item.get("type"), str)
        usage = body["usage"]
        self.assertIsInstance(usage["input_tokens"], int)
        self.assertIsInstance(usage["output_tokens"], int)
        self.assertEqual(usage["total_tokens"], usage["input_tokens"] + usage["output_tokens"])

    def test_tokenize_detokenize_round_trip(self):
        text = "hello world"
        status, _, tok = post_json("/tokenize", {"content": text})
        self.assertEqual(status, 200)
        tokens = tok["tokens"]
        self.assertIsInstance(tokens, list)
        self.assertTrue(tokens)
        self.assertTrue(all(isinstance(t, int) and not isinstance(t, bool) for t in tokens))
        status, _, detok = post_json("/detokenize", {"tokens": tokens})
        self.assertEqual(status, 200)
        self.assertEqual(detok["content"], text)

    def test_parameter_error_is_4xx_json(self):
        status, headers, body = self.chat(temperature="hot")
        self.assertGreaterEqual(status, 400)
        self.assertLess(status, 500)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertIsInstance(body, dict)
        err = body["error"]
        self.assertIsInstance(err["message"], str)
        self.assertTrue(err["message"])
        self.assertIsInstance(err.get("type"), str)

    def test_unknown_model_is_4xx_json(self):
        status, headers, body = post_json("/v1/chat/completions", {
            "model": "no-such-model-live-contract",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        })
        self.assertGreaterEqual(status, 400)
        self.assertLess(status, 500)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertIsInstance(body["error"], dict)
        self.assertTrue(body["error"].get("message"))


if __name__ == "__main__":
    unittest.main()
