"""Count work on the request path, not elapsed time."""
import collections
import json
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer


class StreamWork(unittest.TestCase):
    def service(self, script):
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        return Service(MockEngine(tok, script), tok, template)

    def test_ordered_spans_visit_each_character_once(self):
        class Body(str):
            visited = 0

            def __getitem__(self, key):
                part = super().__getitem__(key)
                self.visited += len(part)
                return part

        text = "α🦊aé\n" * 16
        spans = [(i, i + 2) for i in range(1, len(text) - 1, 3)]
        for plain in (spans, spans[::-1], [(0, 3), (2, 4), (4, 4)]):
            body = Body(text)
            prompt = PromptText(ByteTokenizer(), body, plain)
            expected = [(len(text[:a].encode()), len(text[:b].encode())) for a, b in plain]
            self.assertEqual(prompt.byte_spans(), expected)
            if plain is spans:
                self.assertLessEqual(body.visited, len(body))

    def test_metrics_reads_queue_once_without_rendering_slots(self):
        svc = self.service("ok")
        svc.waiting[1] = {"api": "openai", "model": "halo", "prompt_tokens": 7, "started": 8.5}
        with mock.patch("serve.service.time.time", return_value=10):
            expected = svc.slot_table()[1]
            with mock.patch.object(svc, "slot_stats", wraps=svc.slot_stats) as stats:
                self.assertEqual(svc.metrics()["live"]["queue"], expected)
        self.assertEqual(expected, [{"api": "openai", "model": "halo", "prompt_tokens": 7, "waited_s": 1.5}])
        self.assertEqual(stats.call_count, 1)

    def test_sample_windows_but_settle_the_final_count(self):
        svc = self.service("abcd")
        stats = svc.engine.window_stats = mock.Mock(return_value=(1, 2))
        events = svc.run([1], False, None, 16, {}, threading.Event())
        self.addCleanup(events.close)
        with mock.patch("serve.service.time.time", return_value=100.0) as clock:
            self.assertEqual([next(events)[1].text for _ in range(2)], ["a", "b"])
            self.assertEqual(svc.slot_table()[0][0]["generated"], 2)
            clock.return_value = 100.11
            stats.return_value = (2, 6)
            self.assertEqual([next(events)[1].text for _ in range(2)], ["c", "d"])
            self.assertEqual(svc.slot_table()[0][0]["draft_len"], 3.0)
            stats.return_value = (3, 12)
            self.assertEqual(list(events)[-1][0], "done")
        self.assertEqual(svc.history[-1]["draft_len"], 4.0)
        self.assertEqual(stats.call_count, 3)

    def test_status_reads_the_exact_tail_without_copying_the_rate_window(self):
        class Rate(collections.deque):
            visited = 0

            def __iter__(self):
                for item in super().__iter__():
                    self.visited += 1
                    yield item

        text = "x" * 606 + "é"
        svc = self.service(text)
        svc.rate = Rate(maxlen=1024)
        # The periodic sampler also reads the aggregate and per-slot rates. Count only the HTTP request.
        with mock.patch("serve.router.Router.start_telemetry"):
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        events = svc.run([1], False, None, 800, {}, threading.Event())
        self.addCleanup(events.close)
        with mock.patch("serve.service.time", wraps=time) as clock:
            clock.time.return_value = 100.0
            for _ in range(len(text)):
                self.assertEqual(next(events)[0], "event")
            with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_port}/status", timeout=5) as response:
                status = json.load(response)
        self.assertEqual(status["tail"], text[-600:])
        self.assertGreater(status["tokens_per_s"], 0)
        self.assertEqual(svc.rate.visited, 1)
