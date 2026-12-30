"""Concurrency and cancellation load gate against the in-process mock engine.

docs/testing.md lists this gate as missing: scripted concurrent clients, mid-stream aborts, queued cancels and no
stuck leases. The storm runs with one turn and with two batch slots. Every wait is bounded.
"""
import json
import socket
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
PREFIX = "t</think>\n\n"
DELAY = 0.01
SCRIPTS = {
    "hold0": "hold " * 45,
    "hold1": "hold " * 45,
    "normal0": "Normal reply text here. " * 2,
    "normal1": "Anthropic reply text here. " * 2,
    "normal2": "Second normal reply here. " * 2,
    "abort0": "Aborted stream text. " * 6,
    "abort1": "Aborted anthropic stream. " * 6,
    "cancel0": "Cancelled stream text. " * 10,
    "cancel1": "Cancelled anthropic stream. " * 10,
    "queued0": "Queued stream must never run. " * 4,
    "queued1": "Second queued stream must never run. " * 4,
    "fresh": "Fresh reply after the storm.",
}


class SSEReader:
    """Read one HTTP SSE stream with a bounded socket timeout."""

    def __init__(self, sock):
        self.sock, self.buf = sock, b""
        self.sock.settimeout(20)

    def next(self):
        while b"\n\n" not in self.buf:
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                raise AssertionError("SSE stream did not produce an event within 20 s")
            if not chunk:
                return None
            self.buf += chunk
        raw, self.buf = self.buf.split(b"\n\n", 1)
        event, data = None, None
        for line in raw.split(b"\n"):
            if line.startswith(b"event:"):
                event = line[6:].strip().decode()
            elif line.startswith(b"data:"):
                data = line[5:].strip().decode()
        if data is None:
            return {"event": event, "data": None, "json": None}
        parsed = None
        if data != "[DONE]":
            try:
                parsed = json.loads(data)
            except ValueError:
                parsed = None
        return {"event": event, "data": data, "json": parsed}

    def collect(self):
        events = []
        while True:
            ev = self.next()
            if ev is None:
                return events
            events.append(ev)
            if ev["data"] == "[DONE]" or (ev["json"] or {}).get("type") == "message_stop":
                return events

    def until_content(self):
        events = []
        while True:
            ev = self.next()
            if ev is None or ev["data"] == "[DONE]":
                return events
            events.append(ev)
            j = ev["json"] or {}
            if j.get("type") == "content_block_delta":
                if (j.get("delta") or {}).get("text"):
                    return events
            for c in j.get("choices", []):
                d = c.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    return events


class Client(threading.Thread):
    """Run one scripted client and carry its exception back to the test thread."""

    def __init__(self, fn, name):
        super().__init__(daemon=True, name=name)
        self.fn, self.result, self.error = fn, None, None

    def run(self):
        try:
            self.result = self.fn()
        except BaseException as exc:                    # noqa: BLE001
            self.error = exc

    def finish(self, timeout=25):
        self.join(timeout)
        if self.is_alive():
            raise AssertionError(f"client {self.name} did not finish within {timeout} s")
        if self.error is not None:
            raise AssertionError(f"client {self.name} failed: {self.error}") from self.error
        return self.result


class LoadGate(unittest.TestCase):
    N = 1

    def start(self, n):
        tok = ByteTokenizer()
        words = list(SCRIPTS)
        texts = [PREFIX + SCRIPTS[w] for w in words]
        self.engine = MockEngine(
            tok, texts, batch=n, delay_s=DELAY,
            route=lambda ids: next((i for i, w in enumerate(words) if w.encode() in bytes(x & 255 for x in ids)), 0))
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def open_stream(self, api, word, max_tokens=500):
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=20)
        self.addCleanup(sock.close)
        if api == "openai":
            path = "/v1/chat/completions"
            body = {"model": "halo", "messages": [{"role": "user", "content": word}],
                    "max_tokens": max_tokens, "stream": True}
        else:
            path = "/v1/messages"
            body = {"model": "halo", "max_tokens": max_tokens, "stream": True,
                    "messages": [{"role": "user", "content": word}]}
        data = json.dumps(body).encode()
        sock.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        return sock

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.loads(response.read())

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as response:
            return json.loads(response.read())

    def wait_for(self, cond, what, timeout=10.0):
        deadline = time.time() + timeout
        while not cond():
            self.assertLess(time.time(), deadline, f"timed out waiting for {what}")
            time.sleep(0.01)

    def queue_depth(self):
        return self.get("/metrics")["live"]["slots"]["queue_depth"]

    def assert_openai_complete(self, events, text):
        data = [ev for ev in events if ev["data"] is not None]
        self.assertTrue(data, "no SSE data events")
        self.assertEqual(data[-1]["data"], "[DONE]")
        chunks = [ev["json"] for ev in data if ev["data"] != "[DONE]"]
        finishes = [c["choices"][0].get("finish_reason") for c in chunks if c["choices"][0].get("finish_reason")]
        self.assertEqual(finishes, ["stop"])
        self.assertIn("usage", chunks[-1])
        self.assertGreater(chunks[-1]["usage"]["completion_tokens"], 0)
        content = "".join((c["choices"][0].get("delta") or {}).get("content") or "" for c in chunks)
        self.assertEqual(content.strip(), text.strip())

    def assert_anthropic_complete(self, events, text):
        jsons = [ev["json"] for ev in events if ev["json"] is not None]
        types = [j.get("type") for j in jsons]
        self.assertIn("message_stop", types)
        deltas = [j for j in jsons if j.get("type") == "message_delta"]
        self.assertTrue(deltas, "no message_delta event")
        self.assertEqual(deltas[-1]["delta"]["stop_reason"], "end_turn")
        content = "".join((j.get("delta") or {}).get("text") or "" for j in jsons
                          if j.get("type") == "content_block_delta")
        self.assertEqual(content.strip(), text.strip())

    def run_storm(self, n):
        self.start(n)
        self.assertEqual(self.get("/slots") and len(self.get("/slots")), n)

        # Phase 1: fill every slot, hold two more clients in the queue, then cancel both while queued.
        holders = [self.open_stream("openai", f"hold{i}") for i in range(n)]
        self.wait_for(lambda: self.get("/metrics")["live"]["slots"]["active"] == n, "holders in slots")
        queued = [self.open_stream("openai", "queued0"), self.open_stream("openai", "queued1")]
        self.wait_for(lambda: self.queue_depth() == 2, "two clients queued")
        for sock in queued:
            sock.close()
        self.wait_for(lambda: self.queue_depth() == 0, "queued clients dropped")
        for i, sock in enumerate(holders):
            events = SSEReader(sock).collect()
            self.assert_openai_complete(events, SCRIPTS[f"hold{i}"])

        # Phase 2: three normal streams finish while two abort after their first content delta.
        normal = [("openai", "normal0"), ("anthropic", "normal1"), ("openai", "normal2")]
        aborts = [("openai", "abort0"), ("anthropic", "abort1")]

        def read_normal(api, word):
            events = SSEReader(self.open_stream(api, word)).collect()
            if api == "openai":
                self.assert_openai_complete(events, SCRIPTS[word])
            else:
                self.assert_anthropic_complete(events, SCRIPTS[word])

        def read_abort(api, word):
            sock = self.open_stream(api, word)
            events = SSEReader(sock).until_content()
            self.assertTrue(events, f"{word} produced no content before abort")
            sock.close()

        threads = [Client(lambda a=a, w=w: read_normal(a, w), f"normal-{w}") for a, w in normal]
        threads += [Client(lambda a=a, w=w: read_abort(a, w), f"abort-{w}") for a, w in aborts]
        for t in threads:
            t.start()
        for t in threads:
            t.finish()

        # Phase 3: clients that stay connected and cancel mid-stream receive the documented cancelled shape.
        for api, word in (("openai", "cancel0"), ("anthropic", "cancel1")):
            sock = self.open_stream(api, word)
            reader = SSEReader(sock)
            first = reader.until_content()
            self.assertTrue(first, f"{word} produced no content before cancel")
            sock.shutdown(socket.SHUT_WR)
            events = first + reader.collect()
            if api == "openai":
                data = [ev for ev in events if ev["data"] is not None]
                self.assertEqual(data[-1]["data"], "[DONE]")
                chunks = [ev["json"] for ev in data if ev["data"] != "[DONE]"]
                finishes = [c["choices"][0].get("finish_reason") for c in chunks
                            if c["choices"][0].get("finish_reason")]
                self.assertEqual(finishes, ["stop"])
            else:
                jsons = [ev["json"] for ev in events if ev["json"] is not None]
                deltas = [j for j in jsons if j.get("type") == "message_delta"]
                self.assertTrue(deltas, "no message_delta event")
                self.assertEqual(deltas[-1]["delta"]["stop_reason"], "end_turn")
                self.assertIn("message_stop", [j.get("type") for j in jsons])
            self.assertEqual(self.svc.history[-1]["finish"], "cancel")
            self.assertLess(self.svc.history[-1]["output_tokens"], len(PREFIX + SCRIPTS[word]))
            sock.close()

        # Phase 4: an ordinary request after the storm returns the full reply.
        out = self.post("/v1/chat/completions", {"model": "halo", "messages": [{"role": "user", "content": "fresh"}],
                                                 "max_tokens": 500})
        self.assertEqual(out["choices"][0]["message"]["content"].strip(), SCRIPTS["fresh"])
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")

        # No stuck slot, turn, lease or queue; counters are back to idle.
        live = self.get("/metrics")["live"]
        self.assertEqual(live["state"], "idle")
        self.assertEqual(live["queued"], 0)
        self.assertEqual(live["queue"], [])
        self.assertEqual(live["slots"], {"total": n, "active": 0, "queue_depth": 0})
        rows = self.get("/slots")
        self.assertEqual([r["id"] for r in rows], list(range(n)))
        self.assertTrue(all(not r["is_processing"] and r["state"] == "idle" for r in rows))
        status = self.get("/v1/status")
        self.assertEqual(status["activity"]["in_flight"], 0)
        self.assertEqual(status["activity"]["requests"], self.svc.requests_done)
        self.assertEqual(len(self.svc.history), self.svc.requests_done)
        self.assertFalse(self.svc.status.get("busy"))
        self.assertEqual(self.svc.status.get("queued"), 0)
        self.assertEqual(self.svc.live_reqs, {})
        self.assertEqual(self.svc.waiting, {})
        self.assertEqual(self.svc.slot_stats(), {"total": n, "active": 0, "queue_depth": 0})
        self.assertEqual(self.engine.busy, 0)
        self.assertEqual(len(self.engine.admission), 0)
        self.assertEqual(self.engine.queue_depth(), 0)
        self.assertLessEqual(self.engine.peak, n)
        self.assertTrue(self.svc.fifo.acquire(blocking=False), "the single turn lease is still held")
        self.svc.fifo.release()

        finishes = [r["finish"] for r in self.svc.history]
        self.assertTrue(set(finishes) <= {"stop", "cancel", "disconnect"}, finishes)
        self.assertEqual(finishes.count("stop"), len(normal) + n + 1)
        prompts = [bytes(x & 255 for x in p) for p, _ in self.engine.requests]
        self.assertFalse(any(b"queued0" in p or b"queued1" in p for p in prompts),
                         "a client cancelled in the queue reached the engine")

    def test_one_turn(self):
        self.run_storm(1)

    def test_two_slots(self):
        self.run_storm(2)


if __name__ == "__main__":
    unittest.main()
