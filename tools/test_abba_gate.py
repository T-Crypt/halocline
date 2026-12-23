"""tools/abba_gate.py against a stand-in halocline-bench, and the archive commit stamp. No GPU, no pack."""
import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tools import abba_gate as G

ROOT = Path(__file__).resolve().parents[1]
MEM = {"available": 60000, "shmem": 10, "unevictable": 0, "swapped_in_pages": 0, "swapped_out_pages": 0, "major_faults": 0}
BENCH = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv; logs = a[a.index("--logs") + 1]; leg = os.path.basename(logs)
plan = json.load(open(os.environ["FAKE_PLAN"])).get(leg, {})
if plan.get("rc"): sys.exit(plan["rc"])
with open(logs + "/rows.tsv", "w") as f:
    for c in range(8):
        for p in range(plan.get("rows", 4)):
            f.write("\t".join(map(str, [c, p, 1, 2.0, 2.0, 0.1 + plan.get("kld", 0) * (1 + c % 3), 1, 1, 0, 0.0])) + "\n")
print(json.dumps({"summary": [{"test": "tg conv", "tok_s_mean": plan.get("conv", 100.0)},
                              {"test": "pp131072", "tok_s_mean": plan.get("pp", 6000.0)}]}))
'''


class Gate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.bench = self.d / "bench"
        self.bench.write_text(BENCH)
        self.bench.chmod(0o755)
        n_ctx, chunks = 10, 8                   # 4 scored rows a chunk
        (self.d / "base.kld").write_bytes(b"_logits_" + struct.pack("<Iii", n_ctx, 5, chunks) + bytes(4 * n_ctx * chunks))

    def gate(self, plan, *more, mem=None, gpu=None):
        (self.d / "plan.json").write_text(json.dumps(plan))
        out = self.d / "out"
        shutil.rmtree(out, ignore_errors=True)
        text = io.StringIO()
        with mock.patch.dict(os.environ, FAKE_PLAN=str(self.d / "plan.json")), redirect_stdout(text), \
             mock.patch.object(G, "host_memory", lambda: dict(mem or MEM)), \
             mock.patch.object(G, "gpu_state", lambda: gpu or {"used": 1, "power": 350.0}):
            rc = G.main([str(self.bench), str(self.bench), "--model", "m.halo", "--base", str(self.d / "base.kld"),
                         "--out", str(out), *more, "--", "--kv", "int8"])
        return rc, text.getvalue(), out

    def test_same_build_passes(self):
        rc, text, out = self.gate({})
        self.assertEqual(rc, 0, text)
        self.assertEqual(json.loads((out / "plan.json").read_text())["rows"], 32)

    def test_a_gain_is_not_a_failure(self):
        rc, text, _ = self.gate({"new1": {"pp": 7900.0}, "new2": {"pp": 7920.0}})
        self.assertEqual(rc, 0, text)
        self.assertIn("FASTER", text)

    def test_a_loss_fails(self):
        self.assertEqual(self.gate({"new1": {"conv": 95.0}, "new2": {"conv": 95.0}})[0], 1)

    def test_a_short_leg_stops_the_run(self):
        rc, text, out = self.gate({"new1": {"rows": 3}})
        self.assertEqual(rc, 2)
        self.assertIn("24 rows, 32 expected", text)
        self.assertFalse((out / "new2").exists())

    def test_a_crashed_leg_stops_the_run(self):
        rc, _, out = self.gate({"new1": {"rc": 9}})
        self.assertEqual(rc, 2)
        self.assertFalse((out / "new2").exists())

    def test_a_spread_inside_one_build_is_a_retry(self):
        self.assertEqual(self.gate({"ref2": {"pp": 5000.0}})[0], 4)

    def test_a_slow_host_is_a_retry_not_a_win(self):
        # the 2026-11-17 run: 1,841 and 2,428 t/s against a published 6,019
        plan = {"ref1": {"pp": 1841.0}, "ref2": {"pp": 1841.0}, "new1": {"pp": 2428.0}, "new2": {"pp": 2428.0}}
        self.assertEqual(self.gate(plan, "--expect", "pp131072=6019")[0], 4)

    def test_an_expectation_for_a_test_that_did_not_run(self):
        self.assertEqual(self.gate({}, "--expect", "pp999=1")[0], 2)

    def test_kld(self):
        self.assertEqual(self.gate({"new1": {"kld": 0.01}, "new2": {"kld": 0.01}})[0], 1)
        self.assertEqual(self.gate({"new1": {"kld": -0.01}, "new2": {"kld": -0.01}})[0], 0)
        # a KLD loss stands on a host that moved
        self.assertEqual(self.gate({"new1": {"kld": 0.01}, "new2": {"kld": 0.01}, "ref2": {"pp": 5000.0}})[0], 1)

    def test_refusals(self):
        self.assertEqual(self.gate({}, mem={**MEM, "available": 4000})[0], 3)
        self.assertEqual(self.gate({}, gpu={"used": 9000, "power": 350.0})[0], 3)
        self.assertEqual(self.gate({}, "--power", "350", gpu={"used": 1, "power": 450.0})[0], 3)

    def test_memory_that_ran_low_is_a_retry(self):
        self.assertEqual(self.gate({}, "--min-available", "1000", mem={**MEM, "available": 2000})[0], 4)

    def test_host_memory_reads_proc(self):
        self.assertGreater(G.host_memory()["available"], 0)


@unittest.skipUnless(shutil.which("cmake") and shutil.which("git"), "needs cmake and git")
class ArchiveStamp(unittest.TestCase):
    """cmake/git_stamp.cmake names the commit of a checkout and of a `git archive` tree, never a parent repository's."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def git(self, cwd, *args):
        return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def stamp(self, src):
        out = self.d / "stamp.h"
        subprocess.run(["cmake", f"-DSRC={src}", f"-DOUT={out}", "-P", str(ROOT / "cmake/git_stamp.cmake")], check=True)
        return out.read_text().split('"')[1]

    def test_checkout_archive_and_bare_tree(self):
        repo = self.d / "repo"
        (repo / "cmake").mkdir(parents=True)
        shutil.copy(ROOT / ".gitattributes", repo)
        (repo / "cmake/archive_commit.txt").write_text("$Format:%H$\n")
        self.git(repo, "init", "-q")
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-qm", "x")
        head = self.git(repo, "rev-parse", "HEAD")
        self.assertEqual(self.stamp(repo), head[:10])
        # unpacked inside another repository, whose commit must not be taken
        outer = self.d / "outer"
        tree = outer / "tree"
        tree.mkdir(parents=True)
        self.git(outer, "init", "-q")
        self.git(outer, "commit", "-q", "--allow-empty", "-m", "outer")
        tar = subprocess.run(["git", "-C", str(repo), "archive", "HEAD"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "x", "-C", str(tree)], input=tar, check=True)
        self.assertEqual(self.stamp(tree), head[:10])
        (tree / "cmake/archive_commit.txt").write_text("$Format:%H$\n")
        self.assertEqual(self.stamp(tree), "unknown")


if __name__ == "__main__":
    unittest.main()
