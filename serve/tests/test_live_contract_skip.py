"""The live contract suite skips cleanly when HALO_LIVE_URL is absent (no server, no GPU)."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class SkipWithoutUrl(unittest.TestCase):
    def test_module_skips_when_the_variable_is_absent(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("HALO_LIVE_")}
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "serve.tests.test_live_contract", "-v"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("skipped", output)
        self.assertIn("HALO_LIVE_URL", output)
        self.assertNotIn("FAILED", output)


if __name__ == "__main__":
    unittest.main()
