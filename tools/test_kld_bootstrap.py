"""Block-bootstrap confidence intervals and chunk-half checks for tools/ppl_gate.py --diff."""
from __future__ import annotations

import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ppl_gate as P  # noqa: E402

BOOT_LINE = re.compile(
    r"block bootstrap \(.*?\): dKLD mean ([+-]\d+\.\d+) 95% \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]  "
    r"p99 ([+-]\d+\.\d+) 95% \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]")


def row(chunk, pos, kld, conv=None):
    fields = [chunk, pos, 1, float(kld), float(kld), float(kld), 1, 1, 1, 0.0]
    if conv is not None:
        fields.append(conv)
    return "\t".join(str(x) for x in fields)


class KldBootstrapTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, name, rows):
        path = self.dir / name
        path.write_text("\n".join(rows) + "\n")
        return str(path)

    def parse_boot(self, out):
        m = BOOT_LINE.search(out)
        self.assertIsNotNone(m, out)
        return [float(x) for x in m.groups()]

    def test_identical_runs_contain_zero_and_are_deterministic(self):
        rows = [row(c, p, 0.1 + 0.003 * (7 * c + p)) for c in range(4) for p in range(8)]
        pa, pb = self.write("a.tsv", rows), self.write("b.tsv", rows)
        out = P.diff(pa, pb)
        self.assertEqual(out, P.diff(pa, pb))
        mean, mean_lo, mean_hi, p99, p99_lo, p99_hi = self.parse_boot(out)
        self.assertAlmostEqual(mean, 0.0)
        self.assertLessEqual(mean_lo, 0.0)
        self.assertGreaterEqual(mean_hi, 0.0)
        self.assertAlmostEqual(p99, 0.0)
        self.assertLessEqual(p99_lo, 0.0)
        self.assertGreaterEqual(p99_hi, 0.0)
        self.assertTrue(out.startswith("rows 32: identical 32 (100.00%)"))

    def test_shifted_build_contains_shift_and_excludes_zero(self):
        shift = 0.05
        base = [(c, p, 0.1 + 0.003 * (7 * c + p)) for c in range(4) for p in range(8)]
        pa = self.write("a.tsv", [row(c, p, k) for c, p, k in base])
        pb = self.write("b.tsv", [row(c, p, k + shift) for c, p, k in base])
        mean, mean_lo, mean_hi, p99, p99_lo, p99_hi = self.parse_boot(P.diff(pa, pb))
        for value, lo, hi in ((mean, mean_lo, mean_hi), (p99, p99_lo, p99_hi)):
            self.assertAlmostEqual(value, shift, places=5)
            self.assertGreaterEqual(lo, shift - 1e-6)
            self.assertLessEqual(hi, shift + 1e-6)
            self.assertGreater(lo, 0.0)

    def test_correlated_rows_inside_chunk_widen_the_block_interval(self):
        keys, a, b, blocks = [], [], [], []
        shifts = [0.0, 0.01, 0.02, 0.03]
        rows_a, rows_b = [], []
        for c, delta in enumerate(shifts):
            for p in range(100):
                keys.append((str(c), str(p)))
                a.append(0.1)
                b.append(0.1 + delta)
                blocks.append(c)
                rows_a.append(row(c, p, 0.1))
                rows_b.append(row(c, p, 0.1 + delta))
        pa, pb = self.write("a.tsv", rows_a), self.write("b.tsv", rows_b)
        out = P.diff(pa, pb)
        m = re.search(r"dKLD mean ([+-]\d+\.\d+) 95% \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]  "
                      r"p99 ([+-]\d+\.\d+)", out)
        self.assertIsNotNone(m, out)
        block_mean_lo, block_mean_hi = float(m.group(2)), float(m.group(3))
        d = [y - x for x, y in zip(a, b)]
        n = len(d)
        dm = sum(d) / n
        se = math.sqrt(sum((x - dm) ** 2 for x in d) / (n - 1) / n)
        iid_width = 2 * 1.96 * se
        self.assertGreater(block_mean_hi - block_mean_lo, iid_width)
        block = P.block_bootstrap(keys, a, b, blocks, iters=500, seed=P.BOOTSTRAP_SEED)
        per_token = P.block_bootstrap(keys, a, b, list(range(n)), iters=500, seed=P.BOOTSTRAP_SEED)
        self.assertGreater(block["mean_hi95"] - block["mean_lo95"],
                           per_token["mean_hi95"] - per_token["mean_lo95"])
        self.assertGreater(block["p99_hi95"] - block["p99_lo95"],
                           per_token["p99_hi95"] - per_token["p99_lo95"])

    def test_truncation_halves_report_first_and_second_half_means(self):
        rows_a, rows_b = [], []
        for c in range(2):
            for p in range(8):
                delta = 0.01 if p < 4 else 0.03
                rows_a.append(row(c, p, 0.1))
                rows_b.append(row(c, p, 0.1 + delta))
        pa, pb = self.write("a.tsv", rows_a), self.write("b.tsv", rows_b)
        out = P.diff(pa, pb)
        self.assertIn("first half A +0.10000 B +0.11000 dKLD +0.01000", out)
        self.assertIn("second half A +0.10000 B +0.13000 dKLD +0.03000", out)

    def test_bootstrap_groups_rows_by_conversation_when_present(self):
        rows_a, rows_b = [], []
        for conv in ("c0", "c1"):
            delta = 0.01 if conv == "c0" else 0.03
            for c in range(2):
                for p in range(4):
                    rows_a.append(row(c, p, 0.1, conv))
                    rows_b.append(row(c, p, 0.1 + delta, conv))
        pa, pb = self.write("a.tsv", rows_a), self.write("b.tsv", rows_b)
        out = P.diff(pa, pb)
        self.assertIn("over 2 conversations", out)
        self.assertIn("first difference conversation c0 chunk 0 pos 0", out)
        mean, lo, hi, p99, p99_lo, p99_hi = self.parse_boot(out)
        self.assertGreater(lo, 0.0)
        self.assertLessEqual(lo, hi)
        self.assertLessEqual(p99_lo, p99_hi)


if __name__ == "__main__":
    unittest.main()
