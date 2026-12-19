"""ProcessEngine.score speaks the engine's `S` protocol lines (fake engine, no GPU)."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine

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


if __name__ == "__main__":
    unittest.main()
