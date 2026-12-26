"""Status updates while streaming: live tail and window counts are batched without losing text or final values."""
import contextlib
import io
import threading
import unittest
from pathlib import Path
from unittest import mock

import serve.service as service_module
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")


class Windowed(MockEngine):
    """A mock engine that reports window counters on the request thread, as ProcessEngine does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_calls = 0

    def window_stats(self):
        self.window_calls += 1
        return 2, 10


class StatusUpdates(unittest.TestCase):
    def service(self, engine):
        tok = ByteTokenizer()
        return Service(engine, tok, TEMPLATE), tok

    def test_tail_is_exact_across_batched_note_calls(self):
        svc, _ = self.service(MockEngine(ByteTokenizer(), "ok"))
        st, pending = {"tail": "old"}, []
        svc._note(1, [Event("content", "abc")], st=st, now=1.0, meta=False, tail=pending)
        self.assertEqual(st["tail"], "old")
        svc._note(2, [Event("content", "def")], st=st, now=1.1, meta=True, tail=pending)
        self.assertEqual(st["tail"], "oldabcdef")
        self.assertEqual(pending, [])
        for i in range(200):
            svc._note(i, [Event("content", "x")], st=st, now=2.0, meta=False, tail=pending)
        svc._note(200, [], st=st, now=2.1, meta=True, tail=pending)
        self.assertEqual(st["tail"], ("oldabcdef" + "x" * 200)[-600:])

    def test_window_stats_is_read_at_a_cadence_and_reported_exactly_at_the_end(self):
        tok = ByteTokenizer()
        engine = Windowed(tok, "y" * 300, max_context=4096)
        svc, _ = self.service(engine)
        cancel = threading.Event()
        with contextlib.redirect_stdout(io.StringIO()):
            result = list(svc.run(tok.encode("hi"), False, None, 301, {}, cancel))
        self.assertEqual(result[-1][0], "done")
        row = svc.metrics()["requests"][0]
        self.assertEqual(row["draft_len"], 5.0)
        self.assertLessEqual(engine.window_calls, 4, "window_stats ran per token instead of at a cadence")

    def test_streaming_status_fields_and_metrics_live_shape(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, TEMPLATE)
        gen = svc.run(tok.encode("hi"), False, None, 10, {}, threading.Event())
        with contextlib.redirect_stdout(io.StringIO()):
            first = next(gen)
            status = dict(svc.status)
            live = svc.metrics()["live"]
            rest = list(gen)
        self.assertEqual(first, ("event", Event("content", "o")))
        self.assertEqual((status["busy"], status["generated"], status["phase"], status["tail"]),
                         (True, 1, "answering", "o"))
        self.assertIsNotNone(status["first_token"])
        self.assertEqual(set(live), {"state", "load", "queued", "slots", "queue", "prompt_tokens", "generated",
                                     "max_tokens", "elapsed_s", "tok_s", "tok_s_mean", "phase", "prefill_tok_s_mean"})
        self.assertEqual((live["state"], live["generated"], live["max_tokens"], live["phase"]),
                         ("generating", 1, 10, "answering"))
        self.assertEqual(rest[-1][0], "done")
        done = rest[-1][1]
        self.assertEqual(set(done), {"finish", "completion_tokens", "reused", "timings", "reasoning_tokens",
                                     "prompt_tokens"})
        self.assertEqual((done["finish"], done["prompt_tokens"]), ("stop", 2))
        self.assertEqual([ev.text for _, ev in rest[:-1]], ["k"])
        self.assertEqual((svc.status["busy"], svc.status["queued"]), (False, 0))
        self.assertNotIn("tail", svc.status)
        self.assertNotIn("tool", svc.status)

    def test_debug_only_adds_the_raw_line_and_keeps_events_and_done_shape(self):
        results = []
        old = service_module.DEBUG
        try:
            for debug in (False, True):
                tok = ByteTokenizer()
                svc, _ = self.service(MockEngine(tok, "ok", max_context=4096))
                service_module.DEBUG = debug
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    result = list(svc.run(tok.encode("hi"), False, None, 10, {}, threading.Event()))
                results.append(result)
                self.assertEqual("[server] raw:" in out.getvalue(), debug)
        finally:
            service_module.DEBUG = old
        self.assertEqual(results[0], results[1])
        self.assertEqual([ev for _, ev in results[0][:-1]], [Event("content", "o"), Event("content", "k")])
        self.assertEqual(set(results[0][-1][1]), {"finish", "completion_tokens", "reused", "timings",
                                                  "reasoning_tokens", "prompt_tokens"})

    def test_cancellation_keeps_the_emitted_prefix_and_cleans_status(self):
        tok = ByteTokenizer()
        svc, _ = self.service(MockEngine(tok, "abcd", max_context=4096))
        cancel = threading.Event()
        with contextlib.redirect_stdout(io.StringIO()):
            gen = svc.run(tok.encode("hi"), False, None, 10, {}, cancel)
            first = next(gen)
            cancel.set()
            rest = list(gen)
        self.assertEqual([ev.text for _, ev in [first, *rest[:-1]]], ["a"])
        self.assertEqual(rest[-1][0], "done")
        self.assertEqual(rest[-1][1]["finish"], "cancel")
        self.assertEqual((svc.status["busy"], svc.status["queued"]), (False, 0))
        self.assertNotIn("tail", svc.status)
        self.assertEqual(svc.history[-1]["finish"], "cancel")

    def test_metrics_queue_does_not_build_slot_rows(self):
        tok = ByteTokenizer()
        svc, _ = self.service(MockEngine(tok, "ok", max_context=4096))
        now = 1000.0
        svc.status.update(busy=True, started=now - 2.0)
        svc.waiting[1] = {"api": "openai", "model": "halo", "prompt_tokens": 7, "started": now - 1.5}
        with mock.patch("serve.service.time.time", return_value=now):
            with mock.patch.object(svc, "slot_table", side_effect=AssertionError("metrics built slot_table")):
                metrics = svc.metrics()
            rows, queue = svc.slot_table()
            direct = svc.slot_queue(svc.slot_stats())
        self.assertEqual(metrics["live"]["queue"], queue)
        self.assertEqual(direct, queue)
        self.assertEqual(queue, [{"api": "openai", "model": "halo", "prompt_tokens": 7, "waited_s": 1.5}])
        self.assertEqual(rows[0]["state"], "prefill")

    def test_parallel_status_updates_are_safe_against_readers(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "y" * 120, max_context=4096, delay_s=0.0005, batch=4)
        svc, _ = self.service(engine)
        svc._progress = lambda last_print, *args, **kwargs: last_print
        stop, errors = threading.Event(), []

        def reader():
            while not stop.is_set():
                try:
                    svc.metrics()
                    svc.slot_table()
                    svc._tok_s()
                except Exception as exc:       # noqa: BLE001 - the test reports the exact snapshot failure
                    errors.append(exc)
                    return

        def request():
            try:
                list(svc.run(tok.encode("hi"), False, None, 120, {}, threading.Event()))
            except Exception as exc:           # noqa: BLE001
                errors.append(exc)

        readers = [threading.Thread(target=reader) for _ in range(2)]
        requests = [threading.Thread(target=request) for _ in range(4)]
        with contextlib.redirect_stdout(io.StringIO()):
            for thread in readers + requests:
                thread.start()
            for thread in requests:
                thread.join(timeout=10)
            stop.set()
            for thread in readers:
                thread.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertEqual(svc.live_reqs, {})


if __name__ == "__main__":
    unittest.main()
