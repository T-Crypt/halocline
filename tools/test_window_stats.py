"""Window statistics: the definitions, their use in longctx compare, and the ppl_gate report and diff split.

    python3 -m unittest tools.test_window_stats"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "longctx"))
import metrics as M  # noqa: E402
import ppl_gate as P  # noqa: E402
import window_stats as W  # noqa: E402


def rows(kld_by_chunk, same=1):
    return {(c, 1000 + i): (1.0, 0.9, k, same, 5, 5, f"{c}:{i}")
            for c, ks in kld_by_chunk.items() for i, k in enumerate(ks)}


class WindowStatsTest(unittest.TestCase):
    def test_interval_and_upper_for_four_windows(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        se = math.sqrt(5 / 12)
        self.assertAlmostEqual(W.mean_se(xs), se)
        lo, hi = W.interval95(xs)
        self.assertAlmostEqual(lo, 2.5 - 3.1824 * se, places=4)
        self.assertAlmostEqual(hi, 2.5 + 3.1824 * se, places=4)
        self.assertAlmostEqual(W.upper95(xs), 2.5 + 2.3534 * se, places=4)

    def test_window_se_is_larger_than_row_iid_when_windows_differ(self):
        keys, vals = [], []
        for c, base in ((0, 0.0), (1, 1.0)):
            for i in range(500):
                keys.append((c, 1000 + i)); vals.append(base + (i % 3) * 0.001)
        xs = [m for _, _, m in W.window_means(keys, vals)]
        self.assertEqual(len(xs), 2)
        iid = math.sqrt(sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / (len(vals) - 1) / len(vals))
        self.assertGreater(W.mean_se(xs), 20 * iid)

    def test_signflip_exact(self):
        self.assertAlmostEqual(W.signflip_p([1.0, 1.0, 1.0, 1.0]), 1 / 16)
        self.assertAlmostEqual(W.signflip_p([1.0, 1.0, 1.0, -1.0]), 5 / 16)
        self.assertAlmostEqual(W.signflip_p([1.0, 1.0, -1.0, -1.0]), 11 / 16)
        self.assertAlmostEqual(W.signflip_p2([1.0, 1.0, 1.0, 1.0]), 2 / 16)
        self.assertAlmostEqual(W.signflip_p2([1.0, 1.0, -1.0, -1.0]), 1.0)
        self.assertEqual(W.signflip_p2([0.0, 0.0]), 1.0)


class CompareTest(unittest.TestCase):
    def test_paired_reports_windows_beside_the_pooled_row_se(self):
        a = rows({0: [0.0] * 500, 1: [0.0] * 500})
        b = rows({0: [0.01] * 500, 1: [0.03] * 500})
        p = M.paired(a, b)
        self.assertEqual(p["d_kld_windows"], 2)
        self.assertAlmostEqual(p["d_kld_window_mean"], 0.02)
        self.assertAlmostEqual(p["d_kld_window_se"], 0.01)
        self.assertAlmostEqual(p["d_kld_window_signflip_p"], 0.25)
        self.assertAlmostEqual(p["d_kld_se"], p["d_kld_window_se"])
        self.assertAlmostEqual(p["z"], 2.0)
        self.assertAlmostEqual(p["d_kld_upper95"], 0.02 + 6.3138 * 0.01, places=6)
        self.assertEqual(p["d_kld_window_rows"], [[0, 500, 0.01], [1, 500, 0.03]])

    def test_paired_no_change_is_zero(self):
        a = rows({0: [0.1] * 50, 1: [0.2] * 50})
        p = M.paired(a, a)
        self.assertEqual((p["d_kld_se"], p["z"], p["d_kld_upper95"], p["d_kld_p99"]), (0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(p["d_kld_window_signflip_p"], 1.0)

    def test_paired_symmetric_change_cancels_and_keeps_a_wide_bound(self):
        a = rows({c: [0.0] * 100 for c in range(4)})
        b = rows({0: [0.01] * 100, 1: [-0.01] * 100, 2: [0.01] * 100, 3: [-0.01] * 100})
        p = M.paired(a, b)
        se = math.sqrt((4 * 0.01 ** 2) / 3 / 4)
        self.assertAlmostEqual(p["d_kld_mean"], 0.0)
        self.assertAlmostEqual(p["d_kld_se"], se)
        self.assertAlmostEqual(p["z"], 0.0)
        self.assertAlmostEqual(p["d_kld_upper95"], 2.3534 * se, places=5)
        self.assertAlmostEqual(p["d_kld_window_signflip_p"], 11 / 16)

    def test_paired_one_sided_change_by_hand(self):
        deltas = [0.01, 0.02, 0.03, 0.04]
        a = rows({c: [0.0] * 100 for c in range(4)})
        b = rows({c: [d] * 100 for c, d in enumerate(deltas)})
        p = M.paired(a, b)
        se = math.sqrt(sum((x - 0.025) ** 2 for x in deltas) / 3 / 4)
        self.assertAlmostEqual(p["d_kld_mean"], 0.025)
        self.assertAlmostEqual(p["d_kld_se"], se, places=7)
        self.assertAlmostEqual(p["z"], 0.025 / se, places=4)
        self.assertAlmostEqual(p["d_kld_upper95"], 0.025 + 2.3534 * se, places=5)

    def test_paired_one_window_holding_all_changes_is_wide(self):
        a = rows({c: [0.0] * 500 for c in range(4)})
        b = rows({0: [0.02] * 500, 1: [0.0] * 500, 2: [0.0] * 500, 3: [0.0] * 500})
        p = M.paired(a, b)
        d = [0.02] * 500 + [0.0] * 1500
        m = sum(d) / len(d)
        iid_se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
        lo, hi = W.interval95([0.02, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(p["d_kld_se"], 0.005)
        self.assertAlmostEqual(p["z"], 1.0)
        self.assertAlmostEqual(p["d_kld_upper95"], 0.005 + 2.3534 * 0.005, places=5)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertGreater(hi - lo, 30 * 2 * 1.96 * iid_se)
        self.assertAlmostEqual(p["d_kld_upper95"] - p["d_kld_mean"], 2.3534 * 0.005, places=5)

    def test_bucket_stats_use_the_window_se_by_hand(self):
        s = M.bucket_stats(rows({0: [0.1, 0.1], 1: [0.2, 0.2], 2: [0.3, 0.3], 3: [0.4, 0.4]}))
        se = math.sqrt(0.05 / 3 / 4)
        self.assertEqual(s["kld_windows"], 4)
        self.assertAlmostEqual(s["kld_mean"], 0.25)
        self.assertAlmostEqual(s["kld_window_se"], se)
        self.assertAlmostEqual(s["kld_se"], se)
        self.assertEqual(s["top1_windows"], 4)


class PplGateTextTest(unittest.TestCase):
    def files(self):
        a = rows({0: [0.10] * 20, 1: [0.20] * 20})
        b = rows({0: [0.11] * 20, 1: [0.23] * 20})
        pa, pb = Path(tempfile.mkdtemp()) / "a.tsv", Path(tempfile.mkdtemp()) / "b.tsv"
        for path, r in ((pa, a), (pb, b)):
            path.write_text("".join(f"{c}\t{pos}\t1\t{nll}\t{nllb}\t{k}\t{s}\t5\t5\t0.0\n"
                                    for (c, pos), (nll, nllb, k, s, *_r) in sorted(r.items())))
        return pa, pb

    def test_summary_prints_the_window_split(self):
        pa, _ = self.files()
        out = P.summary(str(pa))
        self.assertIn("per window (2)", out)
        self.assertIn("too narrow", out)

    def test_diff_prints_window_delta_and_signflip(self):
        pa, pb = self.files()
        out = P.diff(str(pa), str(pb))
        self.assertIn("per window (2)", out)
        self.assertIn("dKLD mean +0.02000", out)
        self.assertIn("sign-flip p=0.250", out)


if __name__ == "__main__":
    unittest.main()
