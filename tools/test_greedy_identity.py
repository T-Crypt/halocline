"""The greedy identity gate's argument handling on a dense and a sparse pack.

    python3 -m unittest tools.test_greedy_identity

Synthetic packs only: no engine, no GPU and no model weights.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tools.greedy_identity as gi
import model_file  # noqa: E402  (tools/ is on sys.path after the import above)


class GreedyIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, arch: str) -> Path:
        path = self.dir / f"{arch or 'unknown'}.halo"
        w = model_file.ModelWriter(str(path))
        w.add_bytes("meta", json.dumps({"arch": arch}).encode())
        w.close()
        return path

    def test_dense_pack_pins_no_expert_flags(self):
        pack = self.pack("qwen35")
        self.assertEqual(gi.pinned_flags(str(pack)), [])
        args = gi.engine_args(str(pack), ["--spec", "8"])
        self.assertEqual(args, ["--model", str(pack), "--spec", "8", "--max-context", "8192"])
        self.assertNotIn("--adapt-swaps", args)

    def test_sparse_pack_pins_adaptive_swaps_and_keeps_the_tier(self):
        pack = self.pack("qwen4exp")
        self.assertEqual(gi.pinned_flags(str(pack)), ["--adapt-swaps", "0"])
        self.assertEqual(gi.engine_args(str(pack), ["--spec", "0", "--expert-cache", "7000"]),
                         ["--model", str(pack), "--spec", "0", "--max-context", "8192",
                          "--adapt-swaps", "0", "--expert-cache", "7000"])

    def test_ppl_gate_places_experts_only_on_a_sparse_pack(self):
        import ppl_gate  # noqa: E402  (tools/ is on sys.path)
        # the dense engine refuses --adapt-swaps as unknown, so the 27B's gates need none
        self.assertEqual(ppl_gate.placement_flags(str(self.pack("qwen35"))), [])
        self.assertEqual(ppl_gate.placement_flags(str(self.pack("qwen4exp"))), ["--adapt-swaps", "0"])
        self.assertEqual(ppl_gate.placement_flags(str(self.dir / "missing.halo")), ["--adapt-swaps", "0"])

    def test_set_args_replaces_a_value_and_appends_a_bare_flag(self):
        self.assertEqual(gi.set_args(["--a", "1", "--b"], ["--a", "2", "--c"]), ["--a", "2", "--b", "--c"])
        self.assertEqual(gi.set_args(["--greedy", "--x", "1"], ["--greedy"]), ["--greedy", "--x", "1"])

    def compare(self, *extra, answers):
        """main() on a sparse pack with `run` faked: (exit code, stdout, the calls run() got)."""
        for i, name in enumerate(gi.PROMPTS):
            (self.dir / f"{name}.ids").write_text(f"{i}\n", encoding="utf-8")
        calls = []

        def fake(label, engine_bin, args, prompts, tokens, logs, show_done=False):
            calls.append((label, args, prompts, show_done))
            return answers(label, prompts)
        argv = ["greedy_identity.py", "bin", "bin", "--model", str(self.pack("qwen4exp")), "--fixtures", str(self.dir), *extra]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(gi, "run", fake), contextlib.redirect_stdout(out):
            code = gi.main()
        return code, out.getvalue(), calls

    def test_new_args_change_the_new_side_only(self):
        code, out, calls = self.compare("--new-args", "--spec 0", "--", "--expert-cache", "6400",
                                        answers=lambda label, prompts: [[1]] * len(prompts))
        self.assertEqual((code, len(calls)), (0, 2), out)
        ref, new = calls[0][1], calls[1][1]
        self.assertEqual((ref[ref.index("--spec") + 1], new[new.index("--spec") + 1]), ("7", "0"))
        for args in (ref, new):
            self.assertEqual(args[args.index("--expert-cache") + 1], "6400")

    def test_repeat_sends_each_prompt_in_a_row_and_names_the_read_that_differs(self):
        def answers(label, prompts):
            return [[1, 2 if label == "ref" and i in (2, 3) else 1] for i in range(len(prompts))]
        code, out, calls = self.compare("--repeat", "2", answers=answers)
        self.assertEqual(calls[0][2], ["0", "0", "1", "1", "2", "2"])
        self.assertTrue(calls[0][3])
        self.assertEqual(code, 1)
        self.assertIn("REPEATS IDENTICAL", out)
        self.assertIn("GREEDY DIFFERS: struct #1, token 1", out)

    def test_a_repeat_that_differs_from_its_first_read_fails(self):
        # both sides agree with each other, so only the check inside a side can see it
        code, out, _ = self.compare("--repeat", "2", answers=lambda label, prompts:
                                    [[1, 2 if i == 3 else 1] for i in range(len(prompts))])
        self.assertEqual(code, 1)
        self.assertIn("GREEDY DIFFERS: ref struct #2 from its first read, token 1", out)

    def test_a_file_that_is_not_a_pack_is_refused_before_the_engine(self):
        for name in gi.PROMPTS:
            (self.dir / f"{name}.ids").write_text("1,2\n", encoding="utf-8")
        bad = self.dir / "m.halo"
        bad.write_text("not a pack", encoding="utf-8")
        argv = ["greedy_identity.py", "ref", "new", "--model", str(bad), "--fixtures", str(self.dir)]
        err = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(err):
            self.assertEqual(gi.main(), 2)
        self.assertIn("cannot read", err.getvalue())


if __name__ == "__main__":
    unittest.main()
