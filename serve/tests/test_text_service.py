"""The server with a text-prompt engine: usage and message_start carry the engine's token count, and a prompt over the
context is still a 400 before the stream starts."""
import http.client
import json
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.engine.process import request_err
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class TextEngine(MockEngine):
    """Counts the text like an engine would (one token per byte here) and answers with the script."""
    takes_text = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        if isinstance(ids, PromptText):
            self.seen_text = ids.text
            n = len(ByteTokenizer().encode(ids.text, parse_special=True))   # what an engine would count
            room = CTX - CTX_SLACK - n
            def refused(line: str) -> Exception:      # exactly what ProcessEngine raises for an engine ERR line
                return request_err(line, ids.explain(line))
            if ids.clip:
                if room < 1:
                    raise refused(f"context_no_room prompt={n} context={CTX}: prompt ({n} tokens) leaves no room to answer in the context ({CTX})")
                max_new = min(max_new, room)
            elif max_new > room:
                raise refused(f"context_overflow prompt={n} max_new={max_new} context={CTX}: prompt ({n} tokens) + max_new ({max_new}) exceeds the context ({CTX})")
            ids.set_counted(n, max_new)
            yield None
            ids = ids.ids()
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class TextService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = TextEngine(tok, "ok", max_context=CTX)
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
            return r.status, r.read().decode()
        finally:
            c.close()

    def chat(self, content, **kw):
        return {"model": "halo", "messages": [{"role": "user", "content": content}], **kw}

    def test_usage_carries_the_engines_count_and_the_text_is_what_the_template_rendered(self):
        status, body = self.post("/v1/chat/completions", self.chat("hi", max_tokens=8))
        self.assertEqual(status, 200, body)
        usage = json.loads(body)["usage"]
        want = len(ByteTokenizer().encode(self.engine.seen_text, parse_special=True))
        self.assertEqual(usage["prompt_tokens"], want)
        self.assertIn("<|im_start|>user\nhi<|im_end|>", self.engine.seen_text)

    def test_anthropic_message_start_has_the_counted_input_tokens(self):
        status, body = self.post("/v1/messages", {"model": "halo", "max_tokens": 8, "stream": True,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, body)
        start = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")][0]
        self.assertEqual(start["type"], "message_start")
        self.assertEqual(start["message"]["usage"]["input_tokens"],
                         len(ByteTokenizer().encode(self.engine.seen_text, parse_special=True)))

    def test_responses_usage_carries_the_engines_count(self):
        for stream in (False, True):
            status, body = self.post("/v1/responses", {"model": "halo", "input": "hi " * 50, "max_output_tokens": 16,
                                                       "stream": stream})
            self.assertEqual(status, 200, body)
            if stream:
                events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")]
                response = [e for e in events if e.get("type") == "response.completed"][0]["response"]
            else:
                response = json.loads(body)
            usage = response["usage"]
            self.assertEqual(usage["input_tokens"], len(ByteTokenizer().encode(self.engine.seen_text, parse_special=True)))
            self.assertEqual(usage["total_tokens"], usage["input_tokens"] + usage["output_tokens"])

    def test_a_prompt_over_the_context_is_a_400_before_streaming(self):
        for stream in (False, True):
            status, body = self.post("/v1/chat/completions", self.chat("y" * (CTX + 10), max_tokens=8, stream=stream))
            self.assertEqual(status, 400, body)
            err = json.loads(body)["error"]
            self.assertIn("exceeds the context window", err["message"])
            # the engine counted this prompt, so its numbers ride the 400: the prompt alone is past the window, which
            # is why output_max is 0 and why no smaller max_tokens would help
            self.assertEqual((err["n_ctx"], err["output_max"]), (CTX, 0), body)
            self.assertGreater(err["n_prompt_tokens"], CTX, body)

    def test_an_unset_cap_is_clipped_to_the_room(self):
        status, body = self.post("/v1/chat/completions", self.chat("hi"))
        self.assertEqual(status, 200, body)


class _ReasoningPass:
    """Capture the limits at entry, before the engine reports the effective size."""

    def __init__(self, ids, cap):
        self.cap = cap
        self.request_max = ids.request_max
        self.clip = ids.clip
        self.generated = 0                                   # tokens the engine yielded into this pass


class CappedReasoningEngine(MockEngine):
    """The held prefix adds two tokens to a prompt that just fit canonically."""

    takes_text = True
    REASON = "A thinking pass with plain text, and nothing that closes the thinking itself. "   # long enough to hit the cap
    ANSWER = "42"

    def __init__(self, tok, max_context=CTX):
        super().__init__(tok, self.ANSWER, max_context=max_context)
        self.passes = []
        self.canonical = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        seen = _ReasoningPass(ids, max_new)
        self.passes.append(seen)
        if isinstance(ids, PromptText):
            canonical = len(ids.ids())                       # the engine's single count of the prompt: the client's count
            self.canonical = canonical
            seen.physical = canonical + 2
            seen.answer = min(seen.request_max, self.max_context - CTX_SLACK - seen.physical)
            ids.set_counted(canonical, max_new, seen.physical, seen.answer)
            self.last = {"slot": 0, "prompt_tokens": ids.physical, "reused": 3, "prompt_ms": 1, "prompt_read": 1}
            yield None                                       # the PT heartbeat: the count has arrived
            ids = ids.ids()
        if len(self.passes) == 1:                            # the reasoning pass: plain thinking up to the cap
            for code in self.REASON.encode()[:max_new]:      # no "</think>" here, so only the budget can close it
                if cancel.is_set():
                    return
                seen.generated += 1
                yield code
        else:                                                # the continuation: the answer, then the turn's end
            for code in self.tok.encode(self.ANSWER) + [256 + self.tok.SPECIALS.index("<|im_end|>")]:
                if cancel.is_set():
                    return
                seen.generated += 1
                yield code


class CappedReasoningPass(unittest.TestCase):
    """A capped thinking pass followed by an answer on the same request."""

    REASONING_BUDGET = 30       # caps the first pass
    ANSWER_CAP = 300            # the request's answer cap: the full remaining before any thinking
    CTX2 = 310

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = CappedReasoningEngine(self.tok, max_context=self.CTX2)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.answer_room = 0                    # keep the reasoning budget at its face value: no answer-room split
        self.svc.thinking_loop_tokens = 0           # close the thinking on the budget alone, not on a detected loop
        self.svc.thinking_loop_lines = 0
        # an unset/fitted cap: clip to the room the context leaves, so clip is True on the first pass
        self.prompt = PromptText(self.tok, "hi", clip=True)
        # the close the server writes between the passes: these tokens enter the prompt and shrink the remaining
        self.inserted = len(self.tok.encode(self.svc.dialect.reasoning_close, parse_special=True))

    def drive(self):
        cancel = threading.Event()
        for kind, value in self.svc.run(self.prompt, True, None, self.ANSWER_CAP,
                                        {"reasoning_budget_tokens": self.REASONING_BUDGET}, cancel):
            if kind == "done":
                self.done = value
        return self.engine.passes

    def test_request_max_is_the_full_remaining_and_survives_the_continuation(self):
        passes = self.drive()
        self.assertEqual(len(passes), 2, "a reasoning budget must run a capped pass and then an answer continuation")
        first, second = passes
        # the budget caps the first pass below the full remaining: the engine still has to learn the full remaining
        self.assertLess(first.cap, self.REASONING_BUDGET + self.inserted)   # sanity: this pass really is the capped one
        self.assertIsNotNone(first.request_max, "the engine must be told the request's full remaining (ids.request_max), not only its capped pass")
        self.assertGreater(first.request_max, first.cap, "the full remaining must exceed a pass the reasoning budget capped")
        # the continuation must still be the same clipping request (prompt+seg+close must keep clip), and the full
        # remaining must fall by the tokens the first pass generated and the close the server inserted
        self.assertIsNotNone(second.clip, "clip must ride through the continuation pass, not only the first text pass")
        self.assertTrue(second.clip, "the continuation must stay clipped to the room the context leaves")
        self.assertIsNotNone(second.request_max, "the continuation must still be told the request's full remaining")
        self.assertEqual(first.request_max, 300)
        self.assertEqual(second.request_max, first.answer - first.generated - self.inserted,
                         "the full remaining must drop by the tokens generated and the close inserted between passes")

    def test_client_count_is_canonical_while_the_engine_states_occupancy(self):
        passes = self.drive()
        first = passes[0]
        # the engine's one count is the count the client keeps: the grown prompt of the continuation (prompt +
        # thinking + inserted close) must not leak into the reported prompt tokens
        self.assertEqual(self.engine.canonical, len(self.tok.encode("hi", parse_special=True)))
        self.assertEqual(self.prompt.n, self.engine.canonical, "the canonical client count must not be re-counted on continuation")
        self.assertEqual(self.done["prompt_tokens"], self.prompt.n)
        self.assertEqual(self.done["reused"], 2)
        self.assertEqual(self.done["timings"]["prompt_n"], 1)
        self.assertEqual(self.svc.slot_last[0]["ctx"], 4 + self.done["completion_tokens"])
        # the engine states the effective prompt occupancy it holds (physical) and the full settled remaining
        self.assertIsNotNone(first.physical, "the engine's effective prompt occupancy (ids.physical) must be surfaced")
        self.assertEqual(first.physical, 4)
        self.assertIsNotNone(first.answer, "the engine's full settled remaining (ids.answer) must be surfaced")
        self.assertEqual(first.answer, 298)


if __name__ == "__main__":
    unittest.main()
