"""exl3_kld's row arithmetic against a direct computation, and its reading of a synthetic base file (no exllamav3)."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exl3_kld as X  # noqa: E402


def quantize_row(logp: np.ndarray) -> np.ndarray:
    """llama-perplexity's stored row: scale and min log-prob as two floats, then uint16 log-probs over [min, max]."""
    mn, mx = float(logp.min()), float(logp.max())
    scale = (mx - mn) / 65535.0
    q = np.round((logp - mn) / scale).astype("<u2")
    head = np.frombuffer(struct.pack("<ff", scale, mn), dtype="<u2")
    pad = np.zeros(X.row_u16(len(logp)) - 4 - len(logp), dtype="<u2")
    return np.concatenate([head, q, pad])


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x - (x.max() + np.log(np.exp(x - x.max()).sum()))


class RowTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.V = 101                                   # odd: the stored row is padded
        self.base_lp = log_softmax(rng.standard_normal(self.V) * 3).astype(np.float32)
        self.stored = quantize_row(self.base_lp)
        self.lg = (rng.standard_normal(self.V) * 3).astype(np.float32)

    def test_matches_a_direct_computation(self):
        tgt = 5
        nll, nll_base, kld, same, top, top_b, dlogp = X.score_row(self.lg, self.stored, tgt)
        scale, mn = struct.unpack("<ff", self.stored[:4].tobytes())
        lb = scale * self.stored[4:4 + self.V].astype(np.float64) + mn
        lq = log_softmax(self.lg)
        self.assertAlmostEqual(nll, -lq[tgt], places=4)
        self.assertAlmostEqual(nll_base, -lb[tgt], places=4)
        m = lb > -16
        self.assertAlmostEqual(kld, float(np.sum(np.exp(lb[m]) * (lb[m] - lq[m]))), places=4)
        self.assertEqual(top, int(np.argmax(self.lg)))
        self.assertEqual(top_b, int(np.argmax(lb)))
        self.assertEqual(same, int(top == top_b))
        self.assertAlmostEqual(dlogp, abs(lq[top_b] - lb[top_b]), places=4)

    def test_the_base_against_itself_scores_near_zero(self):
        nll, nll_base, kld, same, *_ = X.score_row(self.base_lp, self.stored, 3)
        self.assertLess(abs(kld), 1e-6)
        self.assertEqual(same, 1)
        self.assertAlmostEqual(nll, nll_base, places=3)

    def test_row_line_is_ppl_gate_format(self):
        line = X.format_row(2, 300, 5, X.score_row(self.lg, self.stored, 5))
        f = line.rstrip("\n").split("\t")
        self.assertEqual(len(f), 10)
        self.assertEqual(f[:3], ["2", "300", "5"])


class BaseFileTest(unittest.TestCase):
    def test_reads_rows_where_the_engine_does(self):
        rng = np.random.default_rng(3)
        n_ctx, V, n_chunk = 8, 11, 2
        first = n_ctx // 2
        rows = n_ctx - 1 - first
        toks = rng.integers(0, V, size=n_ctx * n_chunk).astype("<i4")
        lps = [[log_softmax(rng.standard_normal(V)).astype(np.float32) for _ in range(rows)] for _ in range(n_chunk)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "base.kld"
            with open(p, "wb") as f:
                f.write(b"_logits_" + struct.pack("<Iii", n_ctx, V, n_chunk) + toks.tobytes())
                for c in range(n_chunk):
                    for r in range(rows):
                        f.write(quantize_row(lps[c][r]).tobytes())
            st = X.base_rows(str(p), n_ctx, V, n_chunk, first)
            self.assertEqual(st.shape, (n_chunk, rows, X.row_u16(V)))
            for c in range(n_chunk):
                for r in range(rows):
                    np.testing.assert_array_equal(st[c, r], quantize_row(lps[c][r]))


if __name__ == "__main__":
    unittest.main()
