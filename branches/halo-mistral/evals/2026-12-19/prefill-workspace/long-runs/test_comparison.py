import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from run_long_runs import SCENARIOS, comparison, main, parse_done, parse_info_lines, parse_p_line


class SelectionTest(unittest.TestCase):
    def test_invalid_selection_stops_before_validation(self):
        for value in ("typo", "long64k,typo", "", "cpu_spill,", "kv_stream,kv_stream"):
            with self.subTest(value=value), patch("run_long_runs.validate_cpu") as validate:
                errors = io.StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
                    main(["--only", value, "--validate-cpu"])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("argument --only:", errors.getvalue())
                validate.assert_not_called()

    def test_selected_scenarios_follow_suite_order(self):
        for flags, expected in (([], [s["name"] for s in SCENARIOS]),
                                (["--only", "abba262k,kv_stream"], ["kv_stream", "abba262k"])):
            with self.subTest(flags=flags), patch("run_long_runs.validate_cpu", return_value=0) as validate:
                self.assertEqual(main([*flags, "--validate-cpu"]), 0)
                self.assertEqual([s["name"] for s in validate.call_args.args[0].only], expected)


def run(line):
    return {"status": "ok", "exit_code": 0, "request": {
        "tokens": [271], "max_new": 1, "logprobs": 2,
        "logprobs_rows": [parse_p_line(line)],
        "done": parse_done("DONE 1 66617 1000.0 50.0 length 0 0 0 1 2 3 4 5.0 66617 6"),
    }}


class ComparisonTest(unittest.TestCase):
    def test_recorded_comparisons(self):
        runs = {}
        arenas = {
            "long64k-REF1": 44365, "long64k-NEW1": 44929,
            "kv_stream-REF1": 41342, "kv_stream-NEW1": 43055,
            "cpu_spill-REF1": 0, "cpu_spill-NEW1": 0,
            "abba262k-REF1": 44229, "abba262k-NEW1": 43729,
            "abba262k-NEW2": 44317, "abba262k-REF2": 45436,
        }
        for block in Path(__file__).with_name("traces.txt").read_text().strip().split("\n\n"):
            header, info, ends, *rows, done = block.splitlines()
            name = header.removeprefix("RUN ")
            self.assertNotIn(name, runs)
            fields = parse_info_lines([info])
            self.assertEqual(int(fields["arena_mib"]), arenas[name])
            self.assertEqual(int(fields["expert_slots"]), 146 if name.startswith("cpu_spill-") else 2323)
            self.assertEqual(int(fields["kv_resident"]), 20480 if name.startswith("kv_stream-") else 0)
            self.assertEqual([fields[k] for k in ("spec", "mtp_max", "lookup")], ["1", "0", "0"])
            chunk = {"abba262k-REF": 11264, "abba262k-NEW": 13568}.get(name[:-1], 4096)
            self.assertEqual(ends.split(), ["ENDS", *map(str, range(chunk, 66616, chunk)), "66616"])
            self.assertEqual([r.split()[0] for r in rows], ["P", "T"] * 8)
            self.assertEqual(parse_done(done)["read_n"], 66617)
            runs[name] = {"status": "ok", "exit_code": 0, "request": {
                "tokens": [int(r.split()[1]) for r in rows[1::2]], "max_new": 8, "logprobs": 5,
                "logprobs_rows": [parse_p_line(r) for r in rows[::2]], "done": parse_done(done),
            }}
        self.assertEqual(runs.keys(), arenas.keys())
        for name, delta in (("long64k", 0.325511), ("kv_stream", 0.401641), ("cpu_spill", 0), ("abba262k", 0.397811)):
            result = comparison(runs[name + "-REF1"], runs[name + "-NEW1"], 1e-4)
            self.assertNotIn("reason", result)
            self.assertTrue(result["tokens_equal"])
            self.assertAlmostEqual(result["max_abs_dlogp"], delta, places=6)
            self.assertEqual(result["ok"], name == "cpu_spill")
            self.assertEqual(result["alt_ids_equal"], name == "cpu_spill")
        for arm in ("abba262k-REF", "abba262k-NEW"):
            result = comparison(runs[arm + "1"], runs[arm + "2"], 1e-4)
            self.assertTrue(result["ok"] and result["exact_p_lines_equal"])

    def test_identical_corruption_must_not_pass(self):
        valid = "P 271 -0.123456 271:-0.123456 272:-1.000000"
        self.assertTrue(comparison(run(valid), run(valid), 1e-4)["ok"])
        for line in ("P 271", "P 271 nan 271:-0.123456 272:-1", "P 271 -0.123456 271:-0.123456 272:inf",
                     "P 271 -0.123456 271:-0.123456", "P 271 -0.123456 271:-0.123456 271:-1",
                     "P 99 -0.123456 99:-0.123456 272:-1", valid + " bad",
                     "P 271 -0.123456 271:-0.223456 272:-1", "P 271 -0.123456 271:-0.123456 -1:-1"):
            with self.subTest(line=line):
                result = comparison(run(line), run(line), 1e-4)
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], "invalid P row at step 0")
        for key, value in (("finish", "stop"), ("generated", 2), ("reused", 1), ("prompt_ms", float("nan")),
                           ("file_mb", None), ("drafts_offered", 1), ("read_n", 12)):
            with self.subTest(key=key):
                arm = run(valid)
                arm["request"]["done"][key] = value
                result = comparison(arm, arm, 1e-4)
                self.assertFalse(result["ok"])
                self.assertIn("DONE", result["reason"])
        arm = run(valid)
        arm["exit_code"] = 1
        self.assertEqual(comparison(arm, arm, 1e-4)["reason"], "expected a clean engine exit")
        arm = run(valid)
        arm["request"]["done"] = parse_done("DONE 1 66617 1000.0 50.0 length 0 0 0")
        self.assertFalse(comparison(arm, arm, 1e-4)["ok"])
        arm = run(valid)
        arm["request"]["logprobs_rows"].clear()
        self.assertEqual(comparison(arm, arm, 1e-4)["reason"], "incomplete P, T or DONE counts")
