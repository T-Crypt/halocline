"""A thinking budget on every chat dialect, through the real handlers against a scripted engine (no GPU, no pack): the
first engine pass asks for the budget's tokens only, the server closes the thinking with the dialect's own close, and a
tool call the capped pass cuts in two goes on in a further pass with nothing inserted. An answer-room budget closes at the
first line end within its grace, a named budget exactly where it runs out, and either close is reported in the usage."""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
THOUGHT = "Let me think step by step about two plus two. " * 4     # one token per byte
ANSWER = "The answer is 4."
TOOLS = [{"type": "function", "function": {"name": "search", "description": "search the web",
                                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]


class QwenCase:
    dialect = Qwen()
    tok = ByteTokenizer()
    template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
    opener = "<think>\n"            # the prompt's opening of the thinking
    close = "</think>\n\n"          # the model's own end of it
    end = "<|im_end|>"
    call = "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>"


class ScriptEngine(MockEngine):
    """Thinks THOUGHT, ends it and writes `reply`. A pass whose prompt ends with the dialect's close (the server's
    wrap-up) gets the reply at once; any other pass picks up where its prompt leaves the script. Records every pass."""

    def __init__(self, case, reply, thought=THOUGHT):
        super().__init__(case.tok, "x", max_context=32768)
        self.case, self.reply, self.thought = case, reply, thought
        self.prompts, self.caps = [], []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        self.caps.append(max_new)
        c, text = self.case, self.tok.decode(ids)
        if text.endswith(c.dialect.reasoning_close):
            out = self.reply
        else:
            full = self.thought + c.close + self.reply
            said = text[text.rfind(c.opener) + len(c.opener):]
            out = full[len(said):] if full.startswith(said) else full
        for t in (self.tok.encode(out, parse_special=True) + self.tok.encode(c.end, parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class Budget:
    case = None

    def start(self, reply, thought=THOUGHT):
        self.engine = ScriptEngine(self.case, reply, thought)
        self.svc = Service(self.engine, self.case.tok, self.case.template, dialect=self.case.dialect)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, **extra):
        body = {"model": "halo", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 2000, **extra}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_the_budget_caps_the_pass_and_the_dialect_closes_the_thinking(self):
        self.start(ANSWER)
        code, b = self.chat(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 20)
        msg = b["choices"][0]["message"]
        close = self.case.dialect.reasoning_close
        self.assertEqual(msg["reasoning_content"], THOUGHT[:20] + close.split(self.case.close.strip())[0])
        self.assertEqual(msg["content"], ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        first, second = self.engine.prompts
        # the next pass extends the first with what the engine wrote and the dialect's close, nothing else
        self.assertEqual(second, first + self.case.tok.encode(THOUGHT[:20]) +
                         self.case.tok.encode(close, parse_special=True))

    def test_a_named_budget_is_reported_and_gets_no_grace(self):
        self.start(ANSWER)
        code, b = self.chat(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 20)
        self.assertEqual(b["usage"]["thinking_closed"], {"by": "budget", "after_tokens": 20})
        self.assertGreaterEqual(b["usage"]["completion_tokens_details"]["reasoning_tokens"], 20)

    def test_the_answer_room_closes_at_a_line_end_within_its_grace(self):
        # max_tokens 200: the answer room keeps 100 (half the cap), so the budget is 100 and the grace 25
        thought = "x" * 105 + "\n" + "y" * 100
        self.start(ANSWER, thought)
        code, b = self.chat(max_tokens=200)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 125)
        msg = b["choices"][0]["message"]
        self.assertTrue(msg["reasoning_content"].startswith("x" * 105 + "\n"), msg)
        self.assertNotIn("y", msg["reasoning_content"])
        self.assertEqual(msg["content"], ANSWER)
        self.assertEqual(b["usage"]["thinking_closed"], {"by": "budget", "after_tokens": 106})

    def test_the_answer_room_closes_where_its_grace_ends_without_a_line_end(self):
        self.start(ANSWER, "z" * 300)
        code, b = self.chat(max_tokens=200)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 125)
        self.assertEqual(b["usage"]["thinking_closed"], {"by": "budget", "after_tokens": 125})
        self.assertEqual(b["choices"][0]["message"]["content"], ANSWER)

    def test_a_reply_that_closes_its_own_thinking_reports_no_close(self):
        self.start(ANSWER)
        code, b = self.chat()
        self.assertEqual(code, 200, b)
        self.assertNotIn("thinking_closed", b["usage"])
        self.assertEqual(b["choices"][0]["message"]["content"], ANSWER)

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_the_close_is_reported_on_messages_and_responses(self):
        self.start(ANSWER)
        closed = {"by": "budget", "after_tokens": 20}
        msg = self.post("/v1/messages", {"model": "halo", "max_tokens": 2000, "messages": [{"role": "user", "content": "2+2?"}],
                                         "thinking": {"type": "enabled", "budget_tokens": 20}})
        self.assertEqual(msg["usage"]["thinking_closed"], closed)
        resp = self.post("/v1/responses", {"model": "halo", "max_output_tokens": 2000, "input": "2+2?",
                                           "reasoning_budget_tokens": 20})
        self.assertEqual(resp["usage"]["thinking_closed"], closed)

    def test_a_call_the_capped_pass_cuts_goes_on_with_nothing_inserted(self):
        self.start(self.case.call)
        tok = self.case.tok
        written = tok.encode(THOUGHT + self.case.close + self.case.call, parse_special=True)
        budget = len(tok.encode(THOUGHT + self.case.close, parse_special=True)) + 12     # the thinking ends inside the pass, the call does not
        code, b = self.chat(reasoning_budget_tokens=budget, tools=TOOLS)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], budget)
        first, second = self.engine.prompts
        self.assertEqual(second, first + written[:budget])
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"].strip(), THOUGHT.strip())
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]],
                         [("search", {"q": "2+2"})])
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")


class QwenBudget(Budget, unittest.TestCase):
    case = QwenCase


if __name__ == "__main__":
    unittest.main()
