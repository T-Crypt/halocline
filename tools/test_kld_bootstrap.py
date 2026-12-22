"""Block-bootstrap confidence intervals and chunk-half checks for tools/ppl_gate.py --diff."""
from __future__ import annotations

import lzma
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


CHANGED_LINE = re.compile(
    r"changed top-1 (\d+) of (\d+) \(([-\d.]+)%\)  95% \[([-\d.]+)%, ([-\d.]+)%\]  "
    r"right to wrong (\d+)  wrong to right (\d+)  wrong to another wrong (\d+)  total (\d+)  "
    r"direction sign-flip p=([\d.]+)")
DNLL_LINE = re.compile(r"\|dNLL\| median ([\d.]+)  p99 ([\d.]+)  max ([\d.]+)")


def row(chunk, pos, kld, conv=None, same_top=1, top=1, top_base=1, nll=None, nll_base=None):
    nll = float(kld) if nll is None else float(nll)
    nll_base = float(kld) if nll_base is None else float(nll_base)
    fields = [chunk, pos, 1, nll, nll_base, float(kld), int(same_top), int(top), int(top_base), 0.0]
    if conv is not None:
        fields.append(conv)
    return "\t".join(str(x) for x in fields)


def changed_row(chunk, pos, kld, kind="r2w", nll=1.0, conv=None):
    """kind against the base with base top 5: r2w (old right, new wrong), w2r, w2w or same."""
    base_top = 5
    if kind == "r2w":
        a, b = (1, 5), (0, 6)
    elif kind == "w2r":
        a, b = (0, 6), (1, 5)
    elif kind == "w2w":
        a, b = (0, 6), (0, 7)
    else:
        a, b = (1, 5), (1, 5)
    ra = row(chunk, pos, kld, conv=conv, same_top=a[0], top=a[1], top_base=base_top, nll=nll)
    rb = row(chunk, pos, kld, conv=conv, same_top=b[0], top=b[1], top_base=base_top, nll=nll)
    return ra, rb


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

    def parse_changed(self, out):
        m = CHANGED_LINE.search(out)
        self.assertIsNotNone(m, out)
        return m

    def write_pair(self, pairs):
        pa = self.write("a.tsv", [p[0] for p in pairs])
        pb = self.write("b.tsv", [p[1] for p in pairs])
        return pa, pb

    def test_diff_no_changed_tokens(self):
        rows = [row(c, p, 0.1) for c in range(4) for p in range(8)]
        pa, pb = self.write("a.tsv", rows), self.write("b.tsv", rows)
        out = P.diff(pa, pb)
        m = self.parse_changed(out)
        self.assertEqual([int(x) for x in m.groups()[:1] + m.groups()[1:2] + m.groups()[5:9]],
                         [0, 32, 0, 0, 0, 0])
        self.assertEqual((float(m.group(3)), float(m.group(4)), float(m.group(5))), (0.0, 0.0, 0.0))
        self.assertEqual(m.group(10), "1.000")
        self.assertIn("|dNLL| median 0.000000  p99 0.000000  max 0.000000", out)

    def test_diff_symmetric_changed_tokens(self):
        pairs = []
        for c in range(4):
            for i in range(8):
                kind = "r2w" if i < 2 else "w2r" if i < 4 else "same"
                pairs.append(changed_row(c, 100 + i, 0.1, kind=kind))
        pa, pb = self.write_pair(pairs)
        out = P.diff(pa, pb)
        m = self.parse_changed(out)
        self.assertEqual(int(m.group(1)), 16)
        self.assertEqual(int(m.group(2)), 32)
        self.assertAlmostEqual(float(m.group(3)), 50.0)
        self.assertAlmostEqual(float(m.group(4)), 50.0)
        self.assertAlmostEqual(float(m.group(5)), 50.0)
        self.assertEqual([int(m.group(i)) for i in (6, 7, 8, 9)], [8, 8, 0, 16])
        self.assertEqual(m.group(10), "1.000")   # every window has net 0

    def test_diff_one_sided_changed_tokens(self):
        pairs = [changed_row(c, 100 + i, 0.1, kind="r2w") for c in range(8) for i in range(4)]
        pa, pb = self.write_pair(pairs)
        out = P.diff(pa, pb)
        m = self.parse_changed(out)
        self.assertEqual(int(m.group(1)), 32)
        self.assertAlmostEqual(float(m.group(3)), 100.0)
        self.assertEqual([int(m.group(i)) for i in (6, 7, 8, 9)], [32, 0, 0, 32])
        self.assertEqual(m.group(10), "0.008")   # 8 windows all positive: 2 / 2^8 = 0.0078125

    def test_diff_wrong_to_another_wrong_is_split(self):
        pairs = [changed_row(0, 100 + i, 0.1, kind=k) for i, k in enumerate(("r2w", "w2r", "w2w", "same"))]
        pa, pb = self.write_pair(pairs)
        m = self.parse_changed(P.diff(pa, pb))
        self.assertEqual([int(m.group(i)) for i in (1, 2, 6, 7, 8, 9)], [3, 4, 1, 1, 1, 3])
        self.assertAlmostEqual(float(m.group(3)), 75.0)

    def test_diff_one_window_holding_all_changes_is_wide(self):
        pairs = []
        for c in range(4):
            for i in range(16):
                kind = "r2w" if c == 0 else "same"
                pairs.append(changed_row(c, 100 + i, 0.1, kind=kind))
        pa, pb = self.write_pair(pairs)
        m = self.parse_changed(P.diff(pa, pb))
        self.assertEqual(int(m.group(1)), 16)
        self.assertAlmostEqual(float(m.group(3)), 25.0)
        lo, hi = float(m.group(4)), float(m.group(5))
        self.assertEqual(lo, 0.0)                 # resamples that miss chunk 0
        self.assertGreaterEqual(hi, 50.0)
        self.assertGreater(hi - lo, 50.0)         # wide next to the 25% point share
        self.assertEqual(m.group(10), "1.000")    # one nonzero window of four carries no direction evidence

    def test_diff_dnll_median_p99_max(self):
        pairs = []
        for i in range(10):
            d = (i + 1) / 10.0
            pairs.append((row(0, 100 + i, 0.1, nll=1.0), row(0, 100 + i, 0.1, nll=1.0 + d)))
        pa, pb = self.write_pair(pairs)
        out = P.diff(pa, pb)
        m = DNLL_LINE.search(out)
        self.assertIsNotNone(m, out)
        self.assertEqual([round(float(x), 6) for x in m.groups()], [0.5, 1.0, 1.0])

    def test_diff_reads_xz_rows(self):
        pairs = [changed_row(c, 100 + i, 0.1, kind="r2w" if i < 2 else "w2r")
                 for c in range(2) for i in range(4)]
        pa, pb = self.write_pair(pairs)
        xa, xb = str(Path(pa).with_suffix(".tsv.xz")), str(Path(pb).with_suffix(".tsv.xz"))
        for dst, src in ((xa, pa), (xb, pb)):
            with open(src, "rb") as fi, lzma.open(dst, "wb") as fo:
                fo.write(fi.read())
        plain, packed = P.diff(pa, pb), P.diff(xa, xb)
        self.assertEqual(plain, packed)
        self.assertIn("changed top-1 8 of 8 (100.00%)", packed)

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
