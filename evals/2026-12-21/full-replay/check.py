import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import normal


def read(name):
    path = Path(name)
    if path.exists():
        return path.read_text()
    return gzip.open(str(path) + ".gz", "rt").read()


def data(name):
    return json.loads(read(name))


def suites():
    for selection, groups in [("cpu.json", ["cpu.xml"]), ("selection.json", [f"{i}/cases.xml" for i in range(3)])]:
        names = sorted(t["name"] for t in data(selection))
        passed, skipped = [], []
        for group in groups:
            cases = ET.fromstring(read(group)).findall("testcase")
            assert cases
            for case in cases:
                assert case.find("failure") is None and case.find("error") is None
                if case.find("skipped") is not None:
                    skipped.append(case.get("name"))
                else:
                    assert case.get("status") == "run"
                    passed.append(case.get("name"))
        assert sorted(set(names)) == names == sorted(passed + skipped)
        if selection == "cpu.json":
            assert "full_replay_test" in passed and not skipped
        print(selection, len(passed), "passed, skipped:", skipped)
    text = read("0/tools.err")
    assert data("0/tools.json")["exit"] == 0 and text.rstrip().endswith("OK (skipped=1)")
    print(text[text.rindex("Ran ") :])


def replay():
    r = data("full/NEW.json")
    log = read("full/NEW.err")
    assert r["exit"] == 0 and "--gpu-only-full" in r["argv"]
    assert ": error:" not in log and log.count("session is up") == 1
    result = read("full/NEW.out")
    assert len(result.splitlines()) == 4 and "48 x pre+post" in result and "ms LM head" in result
    print(result)


def check_normal(kind):
    auto = kind == "auto"
    values = []
    keys = ["REF0", "NEW1", "NEW2", "REF3"] if auto else ["REF0", "NEW1"]
    last = 0
    for key in keys:
        stem = kind + "/" + key
        r = data(stem + ".json")
        assert r["exit"] == 0 and last < r["host"][0] < r["finish"][0]
        last = r["finish"][0]
        cmd = r["argv"]
        normal.pack = data("pack.json")["path"]
        source = Path(cmd[cmd.index("--expert-profile") + 1]).parents[2]
        assert cmd[1:] == ["--serve", *normal.options(source, auto)]
        assert ("/base/" in cmd[0]) == key.startswith("REF")
        assert data("model.json")[cmd[0]] in read(kind + "/lease.log")
        lines, log = read(stem + ".out").splitlines(), read(stem + ".err")
        assert lines.count("READY 8192 stop") == 1 and ": error:" not in log
        info = dict(
            w.split("=", 1) for line in lines if line.startswith("INFO ") for w in line.split()[1:] if "=" in w
        )
        tiers = normal.tiers(info, log)
        answers, tokens = [], []
        for line in lines:
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("DONE "):
                fields = line.split()
                assert len(fields) == 16 and len(tokens) == int(fields[1]) > 0 and fields[6:8] == ["0", "0"]
                answers.append(tokens)
                tokens = []
        assert not tokens and len(answers) == (0 if auto else 3)
        result = normal.sizing(info, log) if auto else answers
        assert data(stem + ".metrics") == dict(placement=tiers, result=result)
        values.append((tiers, result))
        print(key, tiers, result if auto else list(map(len, answers)))
    if not auto:
        assert values[0] == values[1]
        print("Identical IDs:", sum(map(len, values[0][1])))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "suite":
            suites()
        elif name == "full":
            replay()
        else:
            assert name in ("auto", "greedy")
            check_normal(name)
