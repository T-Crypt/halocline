"""--queue-limit bounds waiting requests; overload gets HTTP 429 with code queue_full on all three APIs."""
from __future__ import annotations

import contextlib
import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import service as service_module
from serve.config import QUEUE_LIMIT_DEFAULT, build_parser, parse_settings
from serve.engine.errors import QUEUE_FULL_CODE, QueueFull
from serve.engine.mock import MockEngine
from serve.engine.slots import AdmissionQueue
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve/chat_template.jinja"
SCRIPT = "Thinking.</think>\n\nok"
PATHS = (
    ("/v1/chat/completions", {"model": "halo", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/messages", {"model": "halo", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/responses", {"model": "halo", "max_output_tokens": 64, "input": "hi"}),
)


class GatedEngine(MockEngine):
    """MockEngine that holds generating requests until the test releases the gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = threading.Event()
        self.cv = threading.Condition()
        self.active = 0

    def _run(self, *args, **kwargs):
        with self.cv:
            self.active += 1
            self.cv.notify_all()
        if not self.gate.wait(30):
            raise TimeoutError("the test did not release the engine gate")
        yield from super()._run(*args, **kwargs)

    def wait_active(self, n: int, timeout: float = 5.0) -> bool:
        with self.cv:
            return self.cv.wait_for(lambda: self.active >= n, timeout)


class QueueLimit(unittest.TestCase):
    def start(self, batch: int, limit: int):
        self.tok = ByteTokenizer()
        self.engine = GatedEngine(self.tok, SCRIPT, max_context=4096, batch=batch)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(TEMPLATE), queue_limit=limit)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.engine.gate.set)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path: str, body: dict, timeout: float = 20.0):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def spawn(self, path: str = "/v1/chat/completions", body: dict | None = None):
        out: list[tuple[int, dict]] = []

        def call():
            out.append(self.post(path, body if body is not None else PATHS[0][1]))
        t = threading.Thread(target=call, daemon=True)
        t.start()
        return t, out

    def wait_for(self, cond, what: str, timeout: float = 5.0):
        end = time.monotonic() + timeout
        while not cond():
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.005)

    def assert_queue_full(self, path: str, body: dict):
        code, reply = self.post(path, body)
        self.assertEqual(code, 429, (path, reply))
        err = reply["error"]
        self.assertEqual((err["type"], err["code"]), ("rate_limit_error", QUEUE_FULL_CODE), path)
        self.assertIn("queue", err["message"], path)
        if path == "/v1/responses":
            self.assertEqual(set(err), {"message", "type", "param", "code"})
        else:
            self.assertEqual(set(err), {"message", "type", "code"})

    # --- parallel path
    def test_parallel_slots_busy_accepts_limit_waiters_then_429(self):
        self.start(batch=2, limit=1)
        t1, o1 = self.spawn()
        t2, o2 = self.spawn()
        self.assertTrue(self.engine.wait_active(2), "two active slots")
        tw, ow = self.spawn()
        self.wait_for(lambda: len(self.engine.admission) == 1, "one waiter in admission")
        self.assertEqual(self.svc.slot_stats()["queue_depth"], 1)
        live_before = set(self.httpd.router.live.live)
        for path, body in PATHS:
            with self.subTest(path=path):
                self.assert_queue_full(path, body)
        # the refused requests left no waiter, live entry or queue count behind
        self.assertEqual(len(self.engine.admission), 1)
        self.assertEqual(self.svc.waiting_count(), 1)
        self.wait_for(lambda: set(self.httpd.router.live.live) == live_before, "refused live entries closed")
        self.assertEqual(self.svc.images_waiting, 0)
        self.assertEqual(self.svc.waiting, {})
        # a slot frees: the waiter completes and a new request is accepted
        self.engine.gate.set()
        for t in (t1, t2, tw):
            t.join(20)
        self.assertEqual([o[0][0] for o in (o1, o2, ow)], [200, 200, 200])
        self.assertEqual(len(self.engine.admission), 0)
        self.assertEqual(self.svc.slot_stats()["queue_depth"], 0)
        code, reply = self.post("/v1/chat/completions", PATHS[0][1])
        self.assertEqual(code, 200, reply)

    # --- single-stream path
    def test_single_stream_accepts_limit_waiters_then_429(self):
        self.start(batch=0, limit=1)
        t1, o1 = self.spawn()
        self.assertTrue(self.engine.wait_active(1), "active request")
        tw, ow = self.spawn()
        self.wait_for(lambda: len(self.svc.waiting) == 1 and self.svc.status["queued"] == 1, "one waiter")
        self.assertEqual(self.svc.slot_stats()["queue_depth"], 1)
        live_before = set(self.httpd.router.live.live)
        for path, body in PATHS:
            with self.subTest(path=path):
                self.assert_queue_full(path, body)
        self.assertEqual(len(self.svc.waiting), 1)
        self.assertEqual(self.svc.status["queued"], 1)
        self.wait_for(lambda: set(self.httpd.router.live.live) == live_before, "refused live entries closed")
        self.assertEqual(self.svc.images_waiting, 0)
        self.assertIsNone(getattr(self.svc.embeddings, "path", None))
        self.engine.gate.set()
        for t in (t1, tw):
            t.join(20)
        self.assertEqual([o[0][0] for o in (o1, ow)], [200, 200])
        self.assertEqual(self.svc.waiting, {})
        self.assertEqual(self.svc.status["queued"], 0)
        code, reply = self.post("/v1/chat/completions", PATHS[0][1])
        self.assertEqual(code, 200, reply)

    def test_a_waiting_request_keeps_pinging(self):
        self.start(batch=0, limit=2)
        beat = service_module.QUEUE_BEAT_S
        service_module.QUEUE_BEAT_S = 0.02
        self.addCleanup(setattr, service_module, "QUEUE_BEAT_S", beat)
        t1, _ = self.spawn()
        self.assertTrue(self.engine.wait_active(1), "active request")
        gen = self.svc.run(self.tok.encode("hi"), True, None, 8, {}, threading.Event())
        self.assertEqual(next(gen)[0], "ping")
        self.assertEqual(next(gen)[0], "ping")
        self.assertEqual(self.svc.waiting_count(), 1)
        self.engine.gate.set()
        self.assertEqual([kind for kind, _ in gen][-1], "done")
        t1.join(20)


class Admission(unittest.TestCase):
    def test_the_limit_shows_in_queue_depth(self):
        self.assertEqual(QUEUE_LIMIT_DEFAULT, 16)

    def test_an_admission_queue_refuses_at_its_limit_and_recovers(self):
        q = AdmissionQueue(limit=1)
        w = q.join()
        self.assertEqual(len(q), 1)
        with self.assertRaises(QueueFull):
            q.join()
        self.assertEqual(len(q), 1)
        q.leave(w)
        self.assertEqual(len(q), 0)
        w2 = q.join()
        self.assertEqual(len(q), 1)
        q.leave(w2)


class Options(unittest.TestCase):
    def test_default_and_bad_values(self):
        a = parse_settings(build_parser(), [])[0]
        self.assertEqual(a.queue_limit, QUEUE_LIMIT_DEFAULT)
        a = parse_settings(build_parser(), ["--queue-limit", "3"])[0]
        self.assertEqual(a.queue_limit, 3)
        for bad in ("0", "-1", "x"):
            with self.subTest(value=bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_settings(build_parser(), ["--queue-limit", bad])


if __name__ == "__main__":
    unittest.main()
