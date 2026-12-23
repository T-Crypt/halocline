"""ProcessEngine.score speaks the engine's `S` protocol lines (fake engine, no GPU)."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineSilent
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]

FAKE = r'''
import sys
print("INFO engine=fake", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN "):
        print("PP 2 4 1.0 100.0", flush=True)
        print("T 12", flush=True)
        print("S 1 12 -0.5 12:-0.5 11:-0.6", flush=True)
        print("S 2 13 -1.0 13:-1.0 10:-1.1", flush=True)
        print("DONE 2 2 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class ScoreProcess(unittest.TestCase):
    def test_score_lines_and_request_shape(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            # capture the command the server sends to the engine
            sent = []

            def popen(cmd, **kw):
                p = real([sys.executable, str(script), *cmd[1:]], **kw)
                orig = p.stdin.write

                def write(x):
                    sent.append(x)
                    return orig(x)
                p.stdin.write = write
                return p

            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(subprocess, "Popen", popen):
                engine = ProcessEngine("halo", [], log=str(log))
                self.addCleanup(engine.close)
                out = [x for x in engine.score([10, 11, 12, 13], 2, 2, threading.Event()) if x is not None]
            self.assertEqual([(x["pos"], x["token_id"], x["logprob"]) for x in out],
                             [(1, 12, -0.5), (2, 13, -1.0)])
            self.assertEqual(out[0]["top"], [(12, -0.5), (11, -0.6)])
            self.assertEqual(sent, ["GEN 2 score=2 score_top=2 10,11,12,13\n"])
            self.assertEqual(engine.last["generated"], 2)
            engine.close()
            self.assertNotIn("S 1", log.read_text(encoding="utf-8"))

    def test_unknown_engine_err_is_a_request_error(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text('import sys\nprint("READY 4096 stop", flush=True)\nfor raw in sys.stdin:\n'
                              '    if raw.startswith("GEN"):\n        print("ERR score: bad", flush=True)\n'
                              '    elif raw.startswith("QUIT"):\n        break\n', encoding="utf-8")
            real = subprocess.Popen
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("halo", [], log=str(log))
                self.addCleanup(engine.close)
                with self.assertRaises(ValueError) as cm:
                    list(engine.score([1, 2], 1, 0, threading.Event()))
                self.assertIn("score: bad", str(cm.exception))
                engine.close()


SILENT_ONCE = r'''import pathlib, sys, time
mark = pathlib.Path(sys.argv[sys.argv.index("--mark") + 1])
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        if not mark.exists():
            mark.touch()
            time.sleep(60)
        print("S 1 12 -0.5 12:-0.5", flush=True)
        print("DONE 1 1 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''

NO_DONE_ON_STOP = r'''import sys, time
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("S 1 12 -0.5 12:-0.5", flush=True)
    elif raw.startswith("STOP"):
        time.sleep(60)
    elif raw.startswith("QUIT"):
        break
'''

CANCEL_DRAIN = r'''import sys
count = 0
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        count += 1
        if count == 1:
            print("S 1 12 -0.5 12:-0.5", flush=True)
            for cmd in sys.stdin:
                if cmd.startswith("STOP"):
                    break
            print("S 3 14 -1.5 14:-1.5", flush=True)
            print("DONE 0 1 1.0 1.0 cancel 0 0 0", flush=True)
        else:
            print("S 4 15 -2.0 15:-2.0", flush=True)
            print("DONE 1 1 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class ScoreSilence(unittest.TestCase):
    def run_fake(self, text, args=()):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        script, log = Path(d.name) / "fake_engine.py", Path(d.name) / "engine.log"
        script.write_text(text, encoding="utf-8")
        real = subprocess.Popen
        patcher = mock.patch.object(subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patcher.start()
        self.addCleanup(patcher.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            engine = ProcessEngine("halo", list(args), log=str(log))
        self.addCleanup(engine.close)
        return engine

    def test_silent_engine_in_score_raises_and_releases_the_fifo(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        mark = Path(d.name) / "mark"
        engine = self.run_fake(SILENT_ONCE, ["--mark", str(mark)])
        engine.silence_s = 0.3
        tok = ByteTokenizer()
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        t0 = time.monotonic()
        with self.assertRaises(EngineSilent):
            svc.score([10, 11, 12], 1, 1, threading.Event())
        self.assertLess(time.monotonic() - t0, 5)
        self.assertIsNotNone(engine.proc.poll(), "the silent engine still runs")
        self.assertFalse(engine.alive())
        out = svc.score([10, 11, 12], 1, 1, threading.Event())
        self.assertEqual([(x["pos"], x["token_id"]) for x in out], [(1, 12)])

    def test_no_done_after_cancel_ends_the_engine(self):
        engine = self.run_fake(NO_DONE_ON_STOP)
        engine.silence_s = 0.3
        cancel = threading.Event()
        gen = engine.score([10, 11, 12], 1, 1, cancel)
        self.assertEqual(next(gen)["pos"], 1)
        cancel.set()
        t0 = time.monotonic()
        with self.assertRaises(EngineSilent):
            next(gen)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertIsNotNone(engine.proc.poll(), "the engine ignoring STOP still runs")
        self.assertFalse(engine.alive())

    def test_normal_cancel_next_request_reads_only_its_own_lines(self):
        engine = self.run_fake(CANCEL_DRAIN)
        engine.silence_s = 0.3
        cancel = threading.Event()
        gen = engine.score([10, 11, 12], 1, 1, cancel)
        self.assertEqual(next(gen)["token_id"], 12)
        cancel.set()
        with self.assertRaises(StopIteration):
            next(gen)
        out = [x for x in engine.score([10, 11, 12, 13], 1, 1, threading.Event()) if x is not None]
        self.assertEqual([(x["pos"], x["token_id"]) for x in out], [(4, 15)])


if __name__ == "__main__":
    unittest.main()
