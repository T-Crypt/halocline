"""Tests for sampling_dist.py against a fake OpenAI chat endpoint that samples from a fixed distribution per prompt.

    python3 -m unittest discover -s tools/sampling_dist -p 'test_*.py'"""
import io
import json
import math
import random
import sys
import tempfile
import threading
import unittest
from collections import Counter
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sampling_dist as S  # noqa: E402

TOKENS = [f"t{i}" for i in range(12)]


class Fake(BaseHTTPRequestHandler):
    """A model whose every row is the same softmax over 12 tokens, shifted by the prompt; `mode` picks the sampler:
    'fair' samples the distribution with the request's seed (or the fake server's own seed when absent), 'greedy'
    always takes the top token."""
    mode = "fair"
    seed_base = 0
    unseeded_next = 0
    seen_seeds = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen = body.get("seed")
        Fake.seen_seeds.append(seen)
        seed = seen
        if seed is None:
            Fake.unseeded_next += 1
            seed = Fake.seed_base + Fake.unseeded_next
        shift = sum(map(ord, body["messages"][0]["content"])) % 5
        w = [math.exp(-0.45 * ((i + shift) % len(TOKENS))) for i in range(len(TOKENS))]
        z = sum(w)
        lp = [math.log(x / z) for x in w]
        order = sorted(range(len(TOKENS)), key=lambda i: -lp[i])
        rng = random.Random(seed * 7919 + shift)
        content = []
        for _ in range(body["max_tokens"]):
            k = order[0] if self.mode == "greedy" else rng.choices(range(len(TOKENS)), weights=w)[0]
            content.append({"token": TOKENS[k], "logprob": lp[k],
                            "top_logprobs": [{"token": TOKENS[j], "logprob": lp[j]} for j in order[:body["top_logprobs"]]]})
        out = json.dumps({"choices": [{"logprobs": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class SamplingDistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Fake)
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        prompts = [{"id": f"p{i}", "prompt": f"question number {i} " + "x" * i} for i in range(12)]
        (self.t / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
        Fake.mode = "fair"
        Fake.seed_base = 0
        Fake.unseeded_next = 0
        Fake.seen_seeds = []

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, seeds, out, mode="fair", *, no_seed=False, requests=0, max_tokens=16, seed_base=0):
        Fake.mode = mode
        Fake.seed_base = seed_base
        Fake.unseeded_next = 0
        Fake.seen_seeds = []
        args = ["run", "--url", self.url, "--model", "m", "--prompts", str(self.t / "prompts.jsonl"),
                "--max-tokens", str(max_tokens), "--out", str(self.t / out)]
        if no_seed:
            args += ["--no-seed", "--requests", str(requests)]
        else:
            args += ["--seeds", seeds]
        with redirect_stdout(io.StringIO()):
            rc = S.main(args)
        self.assertEqual(rc, 0)
        return self.t / out

    def test_seeds_and_prompts(self):
        self.assertEqual(S.seeds_of("0-3,7"), [0, 1, 2, 3, 7])
        (self.t / "dup.jsonl").write_text('{"id":"a","prompt":"x"}\n{"id":"a","prompt":"y"}\n')
        with self.assertRaises(ValueError):
            S.load_prompts(self.t / "dup.jsonl")

    def test_run_records_every_prompt_and_seed(self):
        p = self.run_tool("0-3", "a.jsonl")
        meta, by = S.load_run(p)
        self.assertEqual(meta["seeds"], [0, 1, 2, 3])
        self.assertEqual(len(by), 12)
        self.assertTrue(all(len(r["picks"]) == 16 for recs in by.values() for r in recs))

    def test_the_same_build_passes_and_matches_exactly(self):
        a, b, c = self.run_tool("0-15", "a.jsonl"), self.run_tool("16-31", "b.jsonl"), self.run_tool("0-15", "c.jsonl")
        rows = S.compare(a, b, c)
        self.assertTrue(rows["pass"], rows)
        for k in S.METRICS:
            self.assertEqual(rows[k]["cand_minus_a"], 0.0)   # the candidate shares A's seeds and sampler
        self.assertEqual(rows["first_tv"]["cand_vs_a"], 0.0)
        top1 = rows["top1"]["a"]
        self.assertTrue(0.2 < top1 < 0.6, top1)               # the fake's top token holds about a third of the mass

    def test_a_greedy_sampler_fails(self):
        a, b = self.run_tool("0-15", "a.jsonl"), self.run_tool("16-31", "b.jsonl")
        c = self.run_tool("0-15", "c.jsonl", mode="greedy")
        rows = S.compare(a, b, c)
        self.assertFalse(rows["pass"])
        self.assertFalse(rows["top1"]["pass"])
        self.assertGreater(rows["top1"]["cand_minus_a"], 0.3)

    def test_the_pass_interval_is_symmetric_about_zero(self):
        # the 2026-12-04 QFN run: reference B - A in [-0.0004, +0.0162], candidate -0.0018, a build whose KLD rows
        # were bitwise the reference's; the old interval [min(lo, 0), max(hi, 0)] failed it
        lo, hi = S.ref_bound(-0.0004, 0.0162)
        self.assertEqual((lo, hi), (-0.0162, 0.0162))
        self.assertTrue(lo <= -0.0018 <= hi)
        self.assertEqual(S.ref_bound(-0.03, 0.01), (-0.03, 0.03))

    def test_compare_cli(self):
        a, b, c = self.run_tool("0-7", "a.jsonl"), self.run_tool("8-15", "b.jsonl"), self.run_tool("0-7", "c.jsonl")
        with redirect_stdout(io.StringIO()) as out:
            rc = S.main(["compare", str(a), str(b), str(c)])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", out.getvalue())

    def test_no_seed_run_omits_the_seed(self):
        p = self.run_tool("0-0", "u.jsonl", no_seed=True, requests=3, max_tokens=2, seed_base=500)
        meta, by = S.load_run(p)
        self.assertTrue(meta["no_seed"])
        self.assertEqual(meta["requests"], 3)
        self.assertIsNone(meta["seeds"])
        self.assertEqual(len(by), 12)
        self.assertTrue(all(len(recs) == 3 for recs in by.values()))
        self.assertTrue(all(r["seed"] is None for recs in by.values() for r in recs))
        self.assertTrue(Fake.seen_seeds and all(s is None for s in Fake.seen_seeds))

    def test_compare_unseeded_same_distribution_passes(self):
        a = self.run_tool("0-0", "u-a.jsonl", no_seed=True, requests=60, max_tokens=2, seed_base=1000)
        b = self.run_tool("0-0", "u-b.jsonl", no_seed=True, requests=60, max_tokens=2, seed_base=2000)
        rows = S.compare_unseeded(a, b)
        self.assertTrue(rows["pass"], rows)
        self.assertEqual([r["position"] for r in rows["positions"]], [0, 1])
        self.assertEqual(rows["requests"], {"ref": [60], "cand": [60]})

    def test_compare_unseeded_different_law_fails(self):
        a = self.run_tool("0-0", "u-r.jsonl", no_seed=True, requests=60, max_tokens=2, seed_base=1000)
        c = self.run_tool("0-0", "u-g.jsonl", no_seed=True, requests=60, max_tokens=2, seed_base=2000, mode="greedy")
        rows = S.compare_unseeded(a, c)
        self.assertFalse(rows["pass"])
        self.assertFalse(rows["positions"][0]["pass"])
        self.assertGreater(rows["first_tv"]["mean"], 0.3)

    def test_compare_unseeded_cli(self):
        p = self.run_tool("0-0", "u.jsonl", no_seed=True, requests=60, max_tokens=1)
        with redirect_stdout(io.StringIO()) as out:
            rc = S.main(["compare", "--no-seed", str(p), str(p)])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("PASS", text)
        self.assertIn("first_tv", text)

    def test_compare_unseeded_rejects_seeded_runs(self):
        a = self.run_tool("0-3", "s.jsonl")
        with self.assertRaises(ValueError):
            S.compare_unseeded(a, a)

    def test_chi_square_and_tail(self):
        self.assertAlmostEqual(S.chi2_sf(3.841458820694124, 1), 0.05, places=6)
        same = Counter({"x": 50, "y": 50})
        self.assertEqual(S.chi_square_2sample(same, same), (0.0, 1))
        shifted = Counter({"x": 90, "y": 10})
        x, df = S.chi_square_2sample(same, shifted)
        self.assertEqual(df, 1)
        self.assertGreater(x, 30)
        self.assertLess(S.chi2_sf(x, df), 1e-6)
        self.assertIsNone(S.chi_square_2sample(Counter({f"t{i}": 1 for i in range(20)}),
                                               Counter({f"t{i}": 1 for i in range(20)})))
        sparse = Counter({"x": 100, "r1": 4, "r2": 2})
        sparse2 = Counter({"x": 98, "r1": 4, "r2": 2})
        self.assertIsNotNone(S.chi_square_2sample(sparse, sparse2))


if __name__ == "__main__":
    unittest.main()
