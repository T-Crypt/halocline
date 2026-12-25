"""The process engine's protocol loops keep their line routing and token parsing behavior across pump, control,
solo and batch-slot paths."""
from __future__ import annotations

import contextlib
import io
import queue
import threading
import unittest
from types import SimpleNamespace

from serve.api.logprobs import Token
from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue


class FakeProc:
    def __init__(self, lines):
        self.stdout = iter(lines)
        self.terminated = False

    def terminate(self):
        self.terminated = True


class PumpLines(unittest.TestCase):
    def pump(self, lines, slots=2, log=None):
        e = ProcessEngine.__new__(ProcessEngine)
        e.proc = FakeProc(lines)
        e.lines = queue.Queue()
        e.log = log
        e.slot_q = [queue.Queue() for _ in range(slots)]
        e.prompt_q = queue.Queue()
        e.info = {}
        e.conversation = {}
        e.ended = False
        e.silent_note = None
        e.last_err = ""
        with contextlib.redirect_stdout(io.StringIO()):
            e._pump()
        return e

    def test_known_protocol_lines_skip_the_log_and_unknown_lines_keep_it(self):
        log = io.StringIO()
        e = self.pump([
            "INFO engine=fake\n",
            "CONV parked=2 bytes=180 evictions=0\n",
            "auto flags: pool-workers 4\n",
            "T 5\n",
            "PP 10 20 1 100.0\n",
            "PL 15 20 2 50.0\n",
            "PT 10 9 10 10\n",
            "RESUME 3\n",
            "DONE 4 20 1.0 1.0 stop 0 0 0\n",
            "BT 1 7 8 9\n",
            "BP 1 7 -0.25 7:-0.25\n",
            "BDONE 0 4 stop 1.0 0 0\n",
            "\n",
            "  \n",
            "PROMPT 3 12\n",
            "unparsed trap\n",
        ], log=log)
        self.assertEqual(log.getvalue(), "PROMPT 3 12\nunparsed trap\n")
        self.assertEqual(e.info, {"engine": "fake"})
        self.assertEqual(e.prompt_q.get_nowait(), "PROMPT 3 12\n")

    def test_slot_lines_route_with_crlf_and_extra_spacing(self):
        e = self.pump(["BT  1 7 8\r\n", "BP 1 7 -0.25\r\n", "BDONE 1 3 stop 1.0 0 0\r\n"], slots=2)
        self.assertEqual([e.slot_q[1].get_nowait(), e.slot_q[1].get_nowait(), e.slot_q[1].get_nowait()],
                         ["BT  1 7 8\n", "BP 1 7 -0.25\n", "BDONE 1 3 stop 1.0 0 0\n"])
        self.assertIsNone(e.slot_q[1].get_nowait())
        self.assertIsNone(e.slot_q[0].get_nowait())
        self.assertIsNone(e.lines.get_nowait())

    def test_routes_protocol_lines_in_order_and_skips_side_lines(self):
        e = self.pump([
            "INFO engine=fake batch_slots=2\n",
            "CONV parked=2 bytes=180 evictions=0\n",
            "auto flags: pool-workers 4\n",
            "PROMPT 3 12\n",
            "BT 1 7 8 9\n",
            "BP 1 7 -0.25 7:-0.25 8:-2.25\n",
            "BDONE 0 4 stop 1.0 0 0\n",
            "T 5\n",
            "PP 10 20 1 100.0\n",
            "PT 10 9 10 10\n",
            "PL 15 20 2 50.0\n",
            "RESUME 3\n",
            "DONE 4 20 1.0 1.0 stop 0 0 0\n",
            "unparsed trap\n",
        ])
        self.assertTrue(e.ended)
        self.assertEqual(e.info, {"engine": "fake", "batch_slots": 2})
        self.assertEqual(e.conversation, {"parked": 2, "bytes": 180, "evictions": 0})
        self.assertEqual(e.prompt_q.get_nowait(), "PROMPT 3 12\n")
        self.assertIsNone(e.prompt_q.get_nowait())
        self.assertEqual([e.slot_q[1].get_nowait(), e.slot_q[1].get_nowait(), e.slot_q[1].get_nowait()],
                         ["BT 1 7 8 9\n", "BP 1 7 -0.25 7:-0.25 8:-2.25\n", None])
        self.assertEqual([e.slot_q[0].get_nowait(), e.slot_q[0].get_nowait()],
                         ["BDONE 0 4 stop 1.0 0 0\n", None])
        got = []
        while (line := e.lines.get_nowait()) is not None:
            got.append(line)
        self.assertEqual(got, [
            "T 5\n", "PP 10 20 1 100.0\n", "PT 10 9 10 10\n", "PL 15 20 2 50.0\n",
            "RESUME 3\n", "DONE 4 20 1.0 1.0 stop 0 0 0\n", "unparsed trap\n",
        ])
        self.assertTrue(e.lines.empty())

    def test_malformed_slot_lines_fall_back_to_the_reply_queue(self):
        e = self.pump(["BT nope 7\n", "BP 1 7 -0.25\n", "BOGUS\n"], slots=2)
        self.assertEqual(e.slot_q[1].get_nowait(), "BP 1 7 -0.25\n")
        self.assertIsNone(e.slot_q[1].get_nowait())
        self.assertIsNone(e.slot_q[0].get_nowait())
        self.assertEqual([e.lines.get_nowait(), e.lines.get_nowait(), e.lines.get_nowait()],
                         ["BT nope 7\n", "BOGUS\n", None])
        self.assertTrue(e.lines.empty())

    def test_no_slots_keeps_every_line_in_the_reply_queue(self):
        e = self.pump(["BT 0 7\n", "BDONE 0 1 stop 1.0 0 0\n"], slots=0)
        self.assertEqual([e.lines.get_nowait(), e.lines.get_nowait(), e.lines.get_nowait()],
                         ["BT 0 7\n", "BDONE 0 1 stop 1.0 0 0\n", None])
        self.assertTrue(e.lines.empty())

    def test_fatal_line_stops_before_routing_and_keeps_nothing(self):
        e = self.pump(["ERR verify: timed out at layer 3\n", "BDONE 0 1 stop 1.0 0 0\n"], slots=2)
        self.assertTrue(e.proc.terminated)
        self.assertTrue(e.ended)
        self.assertIn("unrecoverable verification failure", e.silent_note)
        self.assertIsNone(e.lines.get_nowait())
        self.assertTrue(e.lines.empty())
        for q in e.slot_q:
            self.assertIsNone(q.get_nowait())
            self.assertTrue(q.empty())
        self.assertIsNone(e.prompt_q.get_nowait())
        self.assertTrue(e.prompt_q.empty())

    def test_the_last_error_line_is_kept_for_death_note(self):
        e = self.pump(["T 5\n", "ERR bad request: oh\n"])
        self.assertEqual(e.last_err, "bad request: oh")
        self.assertEqual([e.lines.get_nowait(), e.lines.get_nowait(), e.lines.get_nowait()],
                         ["T 5\n", "ERR bad request: oh\n", None])


class ControlLines(unittest.TestCase):
    def control(self, lines, mode="solo"):
        e = ProcessEngine.__new__(ProcessEngine)
        e.lines = queue.Queue()
        for line in lines:
            e.lines.put(line)
        e.sent = []
        e._send = e.sent.append
        e._ctl_mode = mode
        e._ctl_result = None
        e._ctl_erred = False
        e._yielded = None
        e._last_done = None
        e.progress = None
        e.prefill_tok_s_mean = None
        e.done_lines = []
        e._parse_done = e.done_lines.append
        return e

    def test_control_parses_logprobs_progress_yields_and_done(self):
        done = "DONE 1 100 1.0 1.0 stop\n"
        e = self.control([
            "P 7 -0.25 7:-0.25 8:-2.25\n",
            "T 7\n",
            "T 8\n",
            "PT 100 90 100 100\n",
            "PP 10 100 5 50.0\n",
            "PL 20 100 6 60.0\n",
            "YIELDED 1 3\n",
            done,
        ])
        tokens = []
        events = list(e._control(threading.Event(), tokens.append))
        self.assertEqual(events, [False, False, "PT 100 90 100 100\n", None, None])
        self.assertIsInstance(tokens[0], Token)
        self.assertEqual((int(tokens[0]), tokens[0].lp), (7, (-0.25, [(7, -0.25), (8, -2.25)])))
        self.assertIs(type(tokens[1]), int)
        self.assertEqual(tokens[1], 8)
        self.assertEqual((e.progress, e.prefill_tok_s_mean), ((20, 100), 60.0))
        self.assertEqual(e._yielded, (1, 3))
        self.assertEqual(e._ctl_result, ("done", None))
        self.assertEqual(e.done_lines, [done])
        self.assertEqual(e._last_done, done)
        self.assertEqual(e.sent, [])
        self.assertFalse(e._ctl_erred)

    def test_batch_control_waits_for_badm_after_done(self):
        for field, result in (("2", ("badm", True, True)), ("1", ("badm", True, False)),
                              ("0", ("badm", False, False))):
            with self.subTest(field=field):
                done = "DONE 1 5 1.0 1.0 stop\n"
                e = self.control(["T 4\n", done, f"BADM 1 {field}\n"], mode="batch")
                tokens = []
                events = list(e._control(threading.Event(), tokens.append))
                self.assertEqual(tokens, [4])
                self.assertEqual(events, [False])
                self.assertEqual(e._ctl_result, result)
                self.assertEqual(e.done_lines, [done])

    def test_control_ignores_malformed_and_unknown_lines(self):
        done = "DONE 0 1 1 1 stop\n"
        e = self.control([
            "PP x 2\n",
            "PP 1 x\n",
            "PL garbage\n",
            "YIELDED - x\n",
            "BAD 1\n",
            "nonsense\n",
            "",
            "T 3\n",
            done,
        ])
        tokens = []
        events = list(e._control(threading.Event(), tokens.append))
        self.assertEqual(events, [None, None, None, False])
        self.assertEqual(tokens, [3])
        self.assertIsNone(e.progress)
        self.assertIsNone(e.prefill_tok_s_mean)
        self.assertIsNone(e._yielded)
        self.assertEqual(e._ctl_result, ("done", None))
        self.assertEqual(e.done_lines, [done])

    def test_control_err_raises_and_marks_erred(self):
        e = self.control(["ERR bad request: nope\n"])
        with self.assertRaisesRegex(ValueError, "bad request: nope"):
            next(e._control(threading.Event(), lambda t: None))
        self.assertTrue(e._ctl_erred)


class SoloGenerate(unittest.TestCase):
    def generate_engine(self, lines, silence=0):
        e = ProcessEngine.__new__(ProcessEngine)
        e.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        e.ended = False
        e.lines = queue.Queue()
        for line in lines:
            e.lines.put(line)
        e.can_stop = False
        e.silence_s = silence
        return e

    def test_generate_parses_logprobs_progress_and_done(self):
        done = "DONE 1 300 1.0 1.5 stop\n"
        e = self.generate_engine([
            "RESUME 8\n",
            "P 5 -0.5 5:-0.5 6:-1.5\n",
            "T 5\n",
            "PP 100 300 2 50.0\n",
            "PL 200 300 3 66.0\n",
            "T 6\n",
            "PT 100 90 100 100\n",
            done,
        ])
        events = list(e.generate([1, 2], 6, {}, threading.Event()))
        self.assertEqual(len(events), 5)
        self.assertIsInstance(events[0], Token)
        self.assertEqual((int(events[0]), events[0].lp), (5, (-0.5, [(5, -0.5), (6, -1.5)])))
        self.assertIsNone(events[1])
        self.assertIsNone(events[2])
        self.assertIs(type(events[3]), int)
        self.assertEqual(events[3], 6)
        self.assertIsNone(events[4])
        self.assertEqual((e.progress, e.prefill_tok_s_mean), ((200, 300), 66.0))
        self.assertEqual(e.last, {"generated": 1, "prompt_tokens": 300, "prompt_ms": 1.0, "decode_ms": 1.5,
                                  "finish": "stop"})

    def test_generate_ignores_malformed_and_unknown_lines(self):
        e = self.generate_engine(["", "nonsense\n", "PP bad line\n", "P x\n", "T 7\n",
                                  "DONE 0 1 1 1 stop\n"])
        self.assertEqual(list(e.generate([1], 1, {}, threading.Event())), [None, 7])
        self.assertIsNone(e.progress)
        self.assertIsNone(e.prefill_tok_s_mean)
        self.assertEqual(e.last["finish"], "stop")

    def test_generate_err_raises_without_sending_stop(self):
        e = self.generate_engine(["ERR bad request: nope\n"])
        with self.assertRaisesRegex(ValueError, "bad request: nope"):
            next(e.generate([1], 1, {}, threading.Event()))
        self.assertEqual(e.proc.stdin.getvalue(), "GEN 1 1\n")


class BatchSlotLines(unittest.TestCase):
    def batch_engine(self, slot_lines, max_new=4):
        e = ProcessEngine.__new__(ProcessEngine)
        e.batch = 2
        e.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        e.ended = False
        e.gen = 1
        e.info = {}
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.lines.put("PMATCH 1 2:0 0:0\n")
        e.lines.put("BADM 1 2\n")
        e.prompt_q.put("PROMPT 1 5\n")
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_order = [0, 1]
        e.slot_busy = [True, False]
        e.slot_held = [0, 0]
        e.slot_used = [0.0, 0.0]
        e.slot_epoch = [0, 0]
        e.slot_owner = {}
        e.session_slot = {}
        e.slot_thread = [None, None]
        e.slot_drafts = {}
        e.waiting, e.wait_lens, e.ctl_epoch = 0, [], 0
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.prompt_lock = threading.Lock()
        e.wlock = threading.Lock()
        e.progress, e.prefill_tok_s_mean, e._last_done = None, None, None
        e._yielded, e._ctl_mode, e._ctl_result, e._ctl_erred = None, None, None, False
        send = e._send

        def arm(text):
            send(text)
            if text.startswith("BGEN "):
                for line in slot_lines:
                    e.slot_q[1].put(line)
        e._send = arm
        return e

    def test_a_bt_window_carries_its_logprobs_and_bdone_figures(self):
        e = self.batch_engine([
            "BP 1 7 -0.25 7:-0.25 8:-2.25\n",
            "BT 1 7 8 9\n",
            "BP 1 10 -0.5 10:-0.5\n",
            "BT 1 10\n",
            "BDONE 1 4 stop 1.0 2 4\n",
        ])
        events = list(e.generate_batched([1, 2, 3, 4, 5], 4, {}, threading.Event()))
        self.assertEqual([int(t) for t in events], [7, 8, 9, 10])
        self.assertIsInstance(events[0], Token)
        self.assertEqual(events[0].lp, (-0.25, [(7, -0.25), (8, -2.25)]))
        self.assertIs(type(events[1]), int)
        self.assertIs(type(events[2]), int)
        self.assertIsInstance(events[3], Token)
        self.assertEqual(events[3].lp, (-0.5, [(10, -0.5)]))
        self.assertEqual(e.window_stats(), (2, 4))
        self.assertEqual(e.slot_held, [0, 8])
        self.assertEqual(e.slot_busy, [True, False])
        self.assertEqual(e.proc.stdin.getvalue().splitlines(),
                         ["PROMPTI 1,2,3,4,5", "PMATCH 1 4", "BGEN 1 4 #1", "PFREE 1"])
        self.assertEqual(e.slot_drafts[1][:2], (2, 4))
        self.assertEqual((e.last["generated"], e.last["finish"], e.last["slot"],
                          e.last["drafts_accepted"], e.last["drafts_offered"]), (4, "stop", 1, 2, 4))

    def test_a_window_without_logprobs_yields_plain_ints_and_ignores_unknown_lines(self):
        e = self.batch_engine([
            "BP 1 bad\n",
            "BT 1 11 12\n",
            "junk\n",
            "BDONE 1 2 length 0.5\n",
        ], max_new=2)
        events = list(e.generate_batched([1, 2, 3, 4, 5], 2, {}, threading.Event()))
        self.assertEqual(events, [11, 12])
        self.assertIs(type(events[0]), int)
        self.assertIs(type(events[1]), int)
        self.assertEqual(e.window_stats(), (1, 2))

    def test_a_window_without_bp_lines_never_calls_logprob_token(self):
        from unittest import mock
        from serve.engine import process as process_module
        e = self.batch_engine(["BT 1 11 12\n", "BDONE 1 2 stop 1.0 0 0\n"], max_new=2)
        with mock.patch.object(process_module, "logprob_token", side_effect=AssertionError("logprob_token called")):
            events = list(e.generate_batched([1, 2, 3, 4, 5], 2, {}, threading.Event()))
        self.assertEqual(events, [11, 12])
        self.assertTrue(all(type(t) is int for t in events))

    def test_cancelling_inside_a_bt_window_stops_once_and_skips_the_rest(self):
        e = self.batch_engine(["BT 1 7 8 9\n", "BDONE 1 3 cancel 1.0 0 0\n"], max_new=3)
        cancel = threading.Event()
        gen = e.generate_batched([1, 2, 3, 4, 5], 3, {}, cancel)
        self.assertEqual(next(gen), 7)
        cancel.set()
        self.assertEqual(list(gen), [])
        self.assertEqual(e.proc.stdin.getvalue().splitlines().count("BSTOP 1"), 1)
        self.assertEqual(e.slot_busy, [True, False])
        self.assertEqual(e.last["finish"], "cancel")


if __name__ == "__main__":
    unittest.main()
