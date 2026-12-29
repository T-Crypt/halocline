"""Tests for the long-context gate: the metric definitions, the RULER builder, and the whole kld / loops / resident /
compare / gate flow against mock_engine.py (no GPU).

    python3 -m unittest discover -s tools/longctx -p 'test_*.py'"""
import io
import json
import stat
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longctx_gate as G  # noqa: E402
import metrics as M  # noqa: E402
import ruler as R  # noqa: E402


class DegenerationTest(unittest.TestCase):
    def test_seq_rep_and_distinct(self):
        self.assertEqual(M.seq_rep_n([1, 2, 3, 4, 5, 6], 4), 0.0)
        self.assertAlmostEqual(M.seq_rep_n([1, 2, 1, 2, 1, 2, 1, 2], 4), 1 - 2 / 5)
        self.assertAlmostEqual(M.distinct_n([[1, 2, 3, 4], [1, 2, 3, 4]], 4), 0.5)
        self.assertEqual(M.distinct_n([[1, 2]], 4), 0.0)

    def test_longest_repeat(self):
        self.assertEqual(M.longest_repeat([1, 2, 3, 4]), 0)
        self.assertEqual(M.longest_repeat([9, 1, 2, 3, 8, 1, 2, 3, 7]), 3)
        self.assertEqual(M.longest_repeat([5] * 10), 9)   # overlapping occurrences count

    def test_tail_loop(self):
        self.assertIsNone(M.tail_loop(list(range(100))))
        seq = list(range(50)) + [7, 8, 9] * 20
        self.assertEqual(M.tail_loop(seq), (3, 50, 60))
        self.assertIsNone(M.tail_loop(list(range(50)) + [7, 8, 9] * 3))   # 9 tokens: under min_len
        d = M.degeneration(seq)
        self.assertEqual((d["loop"], d["loop_period"], d["loop_onset"]), (1, 3, 50))


class KldTest(unittest.TestCase):
    def rows(self, kld, same=1, first=3000):
        return {(0, first + i): (1.0, 0.9, k, same, 5, 5, f"line{i}{k}") for i, k in enumerate(kld)}

    def test_bucket_refuses_dense_positions(self):
        with self.assertRaises(ValueError):
            M.bucket_stats(self.rows([0.1, 0.2], first=2000), qsa_min=2052)
        s = M.bucket_stats(self.rows([0.1, 0.3]), qsa_min=2052)
        self.assertAlmostEqual(s["kld_mean"], 0.2)
        self.assertEqual(s["top1"], 1.0)

    def test_paired(self):
        a = self.rows([0.1, 0.2, 0.3, 0.4])
        p = M.paired(a, a)
        self.assertEqual((p["identical"], p["d_kld_mean"], p["d_kld_upper95"]), (4, 0.0, 0.0))
        b = self.rows([0.2, 0.3, 0.4, 0.5])
        p = M.paired(a, b)
        self.assertAlmostEqual(p["d_kld_mean"], 0.1)
        self.assertEqual(p["identical"], 0)


class RoutesTest(unittest.TestCase):
    def test_flips_and_split(self):
        recs_a = [(0, (1, 2)), (1, (3, 4)), (0, (1, 2)), (1, (3, 4))]
        recs_b = [(0, (2, 1)), (1, (3, 4)), (0, (1, 2)), (1, (3, 5))]
        pa, pb = M.route_positions(recs_a, 2), M.route_positions(recs_b, 2)
        r = M.route_flips(pa, pb)
        self.assertEqual(r["flip_mask"], [False, True])   # order inside a top-k set is not a flip
        self.assertEqual(r["per_layer_flip_rate"], [0.0, 0.5])
        self.assertEqual(r["first_flip_layer"], {1: 1})
        s = M.split_kld_by_flip([0.0, 0.2], r["flip_mask"])
        self.assertEqual(s["flipped_share_of_abs_d"], 1.0)
        with self.assertRaises(ValueError):
            M.route_positions(recs_a[:3], 2)


class FakeTok:
    """One token per character, so lengths are easy to reason about."""

    def encode(self, text, parse_special=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


class RulerTest(unittest.TestCase):
    def test_exact_length_and_needles_present(self):
        b = R.Builder(FakeTok())
        for task in R.TASKS:
            for pos in (0.0, 0.5, 1.0):
                c = b.build(task, 6000, pos, 0)
                self.assertEqual(len(c.ids), 6000, task)
                text = FakeTok().decode(c.ids)
                for e in c.expected:
                    self.assertIn(e, text)
                self.assertTrue(text.endswith(c.prefix))

    def test_position_moves_the_needle(self):
        b = R.Builder(FakeTok())
        early = FakeTok().decode(b.build("niah_single", 6000, 0.1, 0).ids)
        late = FakeTok().decode(b.build("niah_single", 6000, 0.9, 0).ids)
        self.assertLess(early.index("One of the special"), late.index("One of the special"))

    def test_same_seed_same_case(self):
        b = R.Builder(FakeTok())
        self.assertEqual(b.build("vt", 5000, 0.3, 2).ids, b.build("vt", 5000, 0.3, 2).ids)

    def test_score(self):
        self.assertEqual(M.retrieval_score("are 123 and 456.", ["123", "456", "789"]), 2 / 3)


def write_base(path, n_ctx, first, n_chunk=2, n_vocab=8):
    with open(path, "wb") as f:
        f.write(b"_logitsF" + struct.pack("<Iiii", n_ctx, n_vocab, n_chunk, first))
        f.write(struct.pack(f"<{n_ctx * n_chunk}i", *([1] * n_ctx * n_chunk)))


class FlowTest(unittest.TestCase):
    """kld -> compare -> gate, loops, resident, against the mock engine."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.eng = self.t / "engine"
        self.eng.write_text(f"#!/bin/sh\nshift\nexec {sys.executable} {HERE / 'mock_engine.py'} \"$@\"\n")
        self.eng.chmod(self.eng.stat().st_mode | stat.S_IEXEC)
        self.bases = []
        for first in (2100, 3000):
            p = self.t / f"b{first}.kld"
            write_base(p, first + 65, first)
            self.bases.append(str(p))

    def tearDown(self):
        self.tmp.cleanup()

    def run_gate(self, *argv):
        with redirect_stdout(io.StringIO()) as out:
            rc = G.main(list(argv))
        return rc, out.getvalue()

    def kld(self, name, kv):
        rc, _ = self.run_gate("kld", "--model", "/m.halo", "--engine-bin", str(self.eng), "--out", str(self.t / name),
                              "--bases", *self.bases, "--kv", kv)
        self.assertEqual(rc, 0)

    def test_kld_compare_gate(self):
        self.kld("main", "int8")
        self.kld("same", "int8")
        self.kld("worse", "q4_0")
        s = json.loads((self.t / "main" / "summary.json").read_text())
        self.assertEqual(sorted(s["buckets"]), ["2100", "3000"])
        self.assertEqual(s["buckets"]["2100"]["min_pos"], 2100)
        for cand in ("same", "worse"):
            self.assertEqual(self.run_gate("compare", str(self.t / "main"), str(self.t / cand), "--out",
                                           str(self.t / f"{cand}.json"))[0], 0)
        self.assertEqual(self.run_gate("gate", str(self.t / "same.json"), "--lossless")[0], 0)
        rc, out = self.run_gate("gate", str(self.t / "worse.json"))
        self.assertEqual(rc, 1)
        self.assertIn("depth_kld_mean", out)
        self.assertEqual(self.run_gate("gate", str(self.t / "worse.json"), "--lossless")[0], 1)

    def test_dense_base_refused(self):
        p = self.t / "shallow.kld"
        write_base(p, 600, 300)
        with self.assertRaises(SystemExit):
            self.run_gate("kld", "--model", "/m.halo", "--engine-bin", str(self.eng), "--out", str(self.t / "x"),
                          "--bases", str(p))

    def test_loops_flag_the_looping_arm(self):
        for name, kv in (("fp16", "fp16"), ("q4", "q4_0")):
            rc, _ = self.run_gate("loops", "--model", "/m.halo", "--engine-bin", str(self.eng), "--out", str(self.t / name),
                                  "--bases", *self.bases, "--chunks", "2", "--seeds", "0-1", "--max-new", "200", "--kv", kv)
            self.assertEqual(rc, 0)
        s = json.loads((self.t / "q4" / "summary.json").read_text())
        self.assertEqual(s["buckets"]["2100"]["loop_rate"], 1.0)
        self.run_gate("compare", str(self.t / "fp16"), str(self.t / "q4"), "--out", str(self.t / "lp.json"))
        rc, out = self.run_gate("gate", str(self.t / "lp.json"))
        # two prompts per bucket: below the 16 the bar needs, so the verdict is inconclusive, not a failure
        self.assertEqual(rc, 0)
        self.assertIn("INCONCLUSIVE", out)
        self.run_gate("compare", str(self.t / "fp16"), str(self.t / "fp16"), "--out", str(self.t / "lp0.json"))
        self.assertEqual(self.run_gate("gate", str(self.t / "lp0.json"))[0], 0)

    def test_loops_judge_needs_sixteen_prompts(self):
        th = json.loads((HERE / "thresholds.json").read_text())["gates"]
        def pair(prompts):
            return {"kind": "loops_pair", "buckets": {"2100": {
                "prompts": prompts, "loop": {"hi95": 0.9}, "seq_rep_4": {"hi95": 0.9},
                "distinct_4_cand": 0.1, "distinct_4_ref": 0.5}}}
        thin = G.judge(pair(4), th, False)
        self.assertTrue(all(r[6] for r in thin))
        full = G.judge(pair(20), th, False)
        self.assertFalse(any(r[6] for r in full))
        self.assertTrue(any(r[0] == "loops" and not r[4] for r in full))

    def test_profile_limits_lay_over_the_shared_ones(self):
        doc = json.loads((HERE / "thresholds.json").read_text())
        shared = G.gate_limits(doc, None)
        self.assertEqual(shared, G.gate_limits(doc, "no-such-profile"))
        self.assertTrue(shared["loops"]["provisional"])
        for prof in doc["profiles"]:
            th = G.gate_limits(doc, prof)
            self.assertEqual(sorted(th), sorted(shared))
            for g, v in doc["profiles"][prof]["gates"].items():
                self.assertFalse(th[g]["provisional"], (prof, g))
                # a profile entry keeps the shared limit values it does not restate
                for k in shared[g]:
                    if k not in v:
                        self.assertEqual(th[g][k], shared[g][k], (prof, g, k))
            self.assertTrue(th["depth_growth"]["provisional"])
        # the shared block itself is not changed by a lookup
        self.assertTrue(doc["gates"]["loops"]["provisional"])

    def test_gate_reads_the_profile_limits(self):
        pair = {"kind": "kld_pair", "growth_from_to": [32768, 261616], "growth_ref": 1.0, "growth_cand": 1.0,
                "buckets": {"32768": {"d_kld_upper95": 0.0, "d_kld_p99": 0.0, "ref_kld_p99": 0.1,
                                      "d_top1_lo95_pp": 0.0}}}
        (self.t / "p.json").write_text(json.dumps(pair))
        _, out = self.run_gate("gate", str(self.t / "p.json"))
        self.assertIn("depth_kld_mean         32768", out)
        line = lambda o: next(x for x in o.splitlines() if x.startswith("depth_kld_mean"))
        self.assertIn("provisional", line(out))
        _, out = self.run_gate("gate", "--profile", "qwen4-27b", str(self.t / "p.json"))
        self.assertNotIn("provisional", line(out))

    def test_loops_no_seed_sends_none(self):
        # the mock draws from the request's seed, 0 when it names none: unseeded repeats of a chunk come out alike,
        # seeded ones do not
        for name, more in (("seeded", ()), ("unseeded", ("--no-seed",))):
            rc, _ = self.run_gate("loops", "--model", "/m.halo", "--engine-bin", str(self.eng), "--out",
                                  str(self.t / name), "--bases", self.bases[0], "--chunks", "1", "--seeds", "0-1",
                                  "--max-new", "50", "--temperature", "0.7", *more)
            self.assertEqual(rc, 0)
        gens = {n: [json.loads(x)["tokens_out"] for x in (self.t / n / "generations.jsonl").read_text().splitlines()]
                for n in ("seeded", "unseeded")}
        self.assertNotEqual(gens["seeded"][0], gens["seeded"][1])
        self.assertEqual(gens["unseeded"][0], gens["unseeded"][1])
        self.assertTrue(json.loads((self.t / "unseeded" / "summary.json").read_text())["no_seed"])

    def test_invariance(self):
        rc, _ = self.run_gate("invariance", "--model", "/m.halo", "--engine-bin", str(self.eng), "--out",
                              str(self.t / "inv"), "--bases", *self.bases, "--widths", "1,3,8")
        self.assertEqual(rc, 0)
        s = json.loads((self.t / "inv" / "summary.json").read_text())
        self.assertEqual(sorted(s["buckets"]["3000"]), ["3", "8"])
        self.run_gate("compare", str(self.t / "inv"), str(self.t / "inv"), "--out", str(self.t / "i.json"))
        self.assertEqual(self.run_gate("gate", str(self.t / "i.json"), "--lossless")[0], 0)

    def test_routes_cli(self):
        def trace(path, sets):
            with open(path, "wb") as f:
                for layer, ids in sets:
                    f.write(struct.pack("<ii", layer, len(ids)) + struct.pack(f"<{len(ids)}i", *ids)
                            + struct.pack(f"<{len(ids)}f", *([0.0] * len(ids))))
        trace(self.t / "a.r", [(0, (1, 2)), (1, (3, 4))] * 3)
        trace(self.t / "b.r", [(0, (1, 2)), (1, (3, 9))] + [(0, (1, 2)), (1, (3, 4))] * 2)
        rc, out = self.run_gate("routes", str(self.t / "a.r"), str(self.t / "b.r"), "--moe-layers", "2")
        self.assertEqual(rc, 0)
        self.assertAlmostEqual(json.loads(out)["any_flip_rate"], 1 / 3)

    def test_profiles(self):
        # the dense 27B: no QSA floor, no routes, no streaming for 4-bit KV
        p = self.t / "shallow.kld"
        write_base(p, 600, 300)
        rc, _ = self.run_gate("kld", "--profile", "qwen4-27b", "--model", "/m.halo", "--engine-bin", str(self.eng),
                              "--out", str(self.t / "dense"), "--bases", str(p))
        self.assertEqual(rc, 0)
        with self.assertRaises(SystemExit):
            self.run_gate("resident", "--profile", "qwen4-27b", "--model", "/m.halo", "--engine-bin", str(self.eng),
                          "--out", str(self.t / "r"), "--bases", str(p), "--kv", "q4_0")
        with self.assertRaises(SystemExit):
            self.run_gate("routes", "a", "b", "--profile", "qwen4-27b")
        # past the context with the engine's 8-token margin
        deep = self.t / "deep.kld"
        write_base(deep, 262144, 261631, n_chunk=1)
        with self.assertRaises(SystemExit):
            self.run_gate("kld", "--profile", "qwen4-flash", "--model", "/m.halo", "--engine-bin", str(self.eng),
                          "--out", str(self.t / "x"), "--bases", str(deep))
        # a gate that does not apply is reported, not judged
        pair = self.t / "routes-like.json"
        pair.write_text(json.dumps({"kind": "invariance_pair", "ref": {}, "cand": {}}))
        prof = json.loads((HERE / "profiles.json").read_text())["profiles"]
        self.assertNotIn("routes", prof["qwen4-27b"]["gates"])
        for name, p_ in prof.items():
            self.assertLessEqual(max(p_["depths"]) + 513 + G.MARGIN, p_["context"], name)

    def test_resident_on_a_sparse_model_needs_a_fixed_cache(self):
        common = ("resident", "--profile", "qwen4-35b-a3b", "--model", "/m.halo", "--engine-bin", str(self.eng),
                  "--bases", *self.bases, "--kv", "int8")
        for bad in ((), ("--expert-cache", "auto")):
            with self.assertRaises(SystemExit):
                self.run_gate(*common, "--out", str(self.t / "unpinned"), *bad)
        rc, _ = self.run_gate(*common, "--out", str(self.t / "pinned"), "--expert-cache", "4600")
        self.assertEqual(rc, 0)
        # the dense 27B has no experts to place
        rc, _ = self.run_gate("resident", "--profile", "qwen4-27b", "--model", "/m.halo", "--engine-bin", str(self.eng),
                              "--bases", *self.bases, "--kv", "int8", "--out", str(self.t / "dense"))
        self.assertEqual(rc, 0)

    def test_generation_runs_pin_the_expert_tiers(self):
        # #104: a greedy run on a sparse model repeats only with the placement fixed
        sparse = G.load_profile("qwen4-35b-a3b")
        for bad in ([], ["--expert-cache", "auto"], ["--expert-cache", "3900", "--adapt-swaps", "96"]):
            with self.assertRaises(SystemExit):
                G.pinned_experts(sparse, ["--kv", "fp16", *bad])
        self.assertEqual(G.pinned_experts(sparse, ["--kv", "fp16", "--expert-cache", "3900"]),
                         ["--kv", "fp16", "--expert-cache", "3900", "--adapt-swaps", "0"])
        self.assertEqual(G.pinned_experts(sparse, ["--expert-cache", "3900", "--adapt-swaps", "0"]),
                         ["--expert-cache", "3900", "--adapt-swaps", "0"])
        self.assertEqual(G.pinned_experts(G.load_profile("qwen4-27b"), ["--kv", "int8"]), ["--kv", "int8"])
        for cmd, own in (("loops", ("--bases", *self.bases)), ("ruler", ("--tokenizer", "/t.gguf"))):
            with self.assertRaises(SystemExit):
                self.run_gate(cmd, "--profile", "qwen4-35b-a3b", "--model", "/m.halo", "--engine-bin", str(self.eng),
                              "--out", str(self.t / cmd), *own, "--kv", "fp16")

    def test_resident_identity(self):
        rc, _ = self.run_gate("resident", "--model", "/m.halo", "--engine-bin", str(self.eng), "--out", str(self.t / "res"),
                              "--bases", *self.bases)
        self.assertEqual(rc, 0)
        self.run_gate("compare", str(self.t / "res"), str(self.t / "res"), "--out", str(self.t / "r.json"))
        self.assertEqual(self.run_gate("gate", str(self.t / "r.json"))[0], 0)


if __name__ == "__main__":
    unittest.main()
