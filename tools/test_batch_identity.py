"""Tests for tools/batch_identity.py against a fake engine (no GPU)."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "batch_identity.py"

FAKE = r'''#!{python}
import sys
alt = "--alt-batch" in sys.argv
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    f = line.split()
    if f and f[0] == "GEN":
        max_new, ids = int(f[1]), [int(x) for x in f[-1].split(",") if x]
        base = ids[0] % 100
        for k in range(max_new):
            print(f"T {base + k}", flush=True)
        print("DONE 4 4 0.0 0.0 stop 0 0 0 0 0 0 0 0.0 0 0", flush=True)
    elif f and f[0] == "BGEN":
        slot, max_new, ids = int(f[1]), int(f[2]), [int(x) for x in f[-1].split(",") if x]
        base = ids[0] % 100 + (1 if alt else 0)
        print(f"T {base}", flush=True)
        print(f"BADM {slot} 1", flush=True)
        rest = " ".join(str(base + k) for k in range(1, max_new))
        print(f"BT {slot} {rest}".rstrip(), flush=True)
        print(f"BDONE {slot} {max_new} stop 0.0 0 0", flush=True)
'''


class BatchIdentityTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        (root / "conv.ids").write_text("1,2,3\n")
        (root / "struct.ids").write_text("4,5,6\n")
        (root / "prose.ids").write_text("7,8,9\n")
        self.engine = root / "fake_engine.py"
        self.engine.write_text(FAKE.replace("{python}", sys.executable))
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)

    def tearDown(self):
        self.dir.cleanup()

    def run_tool(self, *extra):
        root = Path(self.dir.name)
        out = root / "out.json"
        cmd = [sys.executable, str(TOOL), str(self.engine), "--model", "dummy", "--slots", "2",
               "--tokens", "4", "--fixtures", str(root), "--log-dir", str(root), "--out", str(out), "--", *extra]
        return subprocess.run(cmd, text=True, capture_output=True, timeout=30), out

    def test_identical_tokens_pass_and_are_saved(self):
        p, out = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("BATCH IDENTICAL", p.stdout)
        report = json.loads(out.read_text())
        self.assertEqual(len(report["slots"]["2"]["together"]), 2)
        self.assertEqual(report["slots"]["2"]["together"][0], report["reference"]["conv"])

    def test_a_different_batched_token_fails(self):
        p, _ = self.run_tool("--alt-batch")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("BATCH DIFFERS", p.stdout)


if __name__ == "__main__":
    unittest.main()
