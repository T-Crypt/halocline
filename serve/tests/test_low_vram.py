"""The engine's post-capture VRAM verdict: LOW-VRAM and VRAM ok lines in the engine log and server state."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine, vram_verdict
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"

LOW = ("halo serve: warning: LOW-VRAM: 118 MiB free at READY, below the 256 MiB floor; "
       "requests may stall, close other programs that use the GPU")
OK = "halo serve: VRAM ok: 1800 MiB free at READY, floor 256 MiB"
LOW_FACTS = {"low": True, "free_mib": 118, "floor_mib": 256}
OK_FACTS = {"low": False, "free_mib": 1800, "floor_mib": 256}

FAKE = r'''
import sys
from pathlib import Path
lines = Path(__file__).with_name("vram.txt")
if lines.exists():
    for line in lines.read_text(encoding="utf-8").splitlines():
        print(line, file=sys.stderr, flush=True)
print("INFO engine=fake", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("OK"):
        more = Path(__file__).with_name("next.txt")
        if more.exists():
            print(more.read_text(encoding="utf-8").strip(), file=sys.stderr, flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class RecordedVramLine(unittest.TestCase):
    def start(self, d: str, lines: list[str] | None, *, log: bool = True):
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        vram = Path(d) / "vram.txt"
        if lines is None:
            vram.unlink(missing_ok=True)
        else:
            vram.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log_path = str(Path(d) / "engine.log") if log else None
        real = subprocess.Popen
        patch = mock.patch.object(subprocess, "Popen",
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            engine = ProcessEngine("halo", [], log=log_path)
        self.addCleanup(engine.close)
        return engine, vram

    def test_the_recorded_lines_parse_by_marker_not_level_word(self):
        self.assertEqual(vram_verdict(LOW), LOW_FACTS)
        self.assertEqual(vram_verdict(OK), OK_FACTS)
        self.assertEqual(vram_verdict("halo serve: info: " + LOW[len("halo serve: warning: "):]), LOW_FACTS)
        self.assertEqual(vram_verdict("halo serve: warning: " + OK[len("halo serve: "):]), OK_FACTS)
        self.assertIsNone(vram_verdict("halo serve: warning: something else"))

    def test_a_start_warning_reaches_the_engine_status(self):
        with tempfile.TemporaryDirectory() as d:
            engine, _ = self.start(d, [LOW])
            self.assertEqual(engine.vram_check, LOW_FACTS)
            svc = Service(engine, ByteTokenizer(), ChatTemplate.from_file(TEMPLATE))
            self.assertEqual(svc.metrics()["engine"]["vram_check"], LOW_FACTS)
            self.assertEqual(svc.v1_status()["vram_check"], LOW_FACTS)

    def test_a_vram_ok_line_clears_the_low_state(self):
        with tempfile.TemporaryDirectory() as d:
            engine, _ = self.start(d, [LOW, OK])
            self.assertEqual(engine.vram_check, OK_FACTS)

    def test_a_restart_clears_the_low_state(self):
        with tempfile.TemporaryDirectory() as d:
            engine, vram = self.start(d, [LOW])
            self.assertEqual(engine.vram_check, LOW_FACTS)
            vram.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                engine.restart()
            self.assertIsNone(engine.vram_check)

    def test_an_ok_line_without_a_log_file_clears_a_running_low_state(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "next.txt").write_text(OK + "\n", encoding="utf-8")
            with mock.patch.object(ProcessEngine, "stderr_sink", lambda line: None):
                engine, _ = self.start(d, [LOW], log=False)
            end = time.time() + 5
            while engine.vram_check is None and time.time() < end:
                time.sleep(0.02)
            self.assertEqual(engine.vram_check, LOW_FACTS)
            engine.proc.stdin.write("OK\n")
            engine.proc.stdin.flush()
            while engine.vram_check != OK_FACTS and time.time() < end:
                time.sleep(0.02)
            self.assertEqual(engine.vram_check, OK_FACTS)


if __name__ == "__main__":
    unittest.main()
