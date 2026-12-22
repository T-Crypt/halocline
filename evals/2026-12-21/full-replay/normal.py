import json, re, subprocess as sp, sys, time
from pathlib import Path

fixtures = ("conv", "struct", "prose")


def options(source, auto):
    return [
        "--model",
        str(pack),
        "--spec",
        "0",
        "--max-context",
        "8192",
        "--kv",
        "int8",
        "--expert-cache",
        "auto" if auto else "500",
        "--adapt-swaps",
        "0",
        "--resident-experts",
        "--resident-budget-gib",
        "32",
        "--expert-profile",
        str(source / "data/profiles/qwen4exp-48x512.prof"),
    ] + ["--gpu", "0"]


def tiers(info, log):
    assert info["kv"] == "int8" and info["lookup"] == "0" and info["logit_bias"] == "248320"
    assert (info["context"], info["kv_resident"], info["spec"]) == ("8192", "0", "1")
    assert info["expert_slots"] == info["expert_slots_primary"] and info["spill_total"] == "24576"
    assert int(info["expert_slots"]) >= 500 and 32750 <= int(info["arena_mib"]) <= 32768
    assert 0 <= int(info["spill_experts"]) < 24576 and int(info["spill_bytes"]) >= 0
    assert (int(info["spill_bytes"]) == 0) == (int(info["spill_experts"]) == 0)
    (row,) = re.findall(
        r"^halo generate: resident RAM mode: 32.00 GiB of experts in RAM \(([^)]+)\), (\d+) in the GPU cache; adaptive swaps off$",
        log,
        re.M,
    )
    assert row[1] == info["expert_slots"] and "cannot be kept" not in log and "OVERFLOW" not in log
    assert all(a == b == row[1] for a, b in re.findall(r"the expert cache (\d+) -> (\d+) slots", log))
    assert info["mtp_max"] == "0"
    return dict(
        {
            k: info[k]
            for k in "expert_slots expert_cache_mib pool_workers arena_mib spill_experts spill_bytes pcie_frac".split()
        },
        ram=row[0],
    )


def sizing(info, log):
    (planned,) = re.findall(
        r"^halo generate: expert cache auto: [0-9]+\.[0-9]{2} GiB free, .+ -> (\d+) slots$", log, re.M
    )
    ((slots, gib),) = re.findall(
        r"^halo generate: expert cache (\d+) slots, (\d+\.\d{2}) GiB of VRAM; policy is$", log, re.M
    )
    ((free, floor),) = re.findall(r"^halo serve: VRAM ok: (\d+) MiB free at READY, floor (\d+) MiB$", log, re.M)
    assert int(planned) > 0 and slots == info["expert_slots"] and float(gib) > 0
    assert int(free) >= int(floor) > 0 and int(info["vram_free_mib"]) > 0
    assert "LOW-VRAM" not in log and ": error:" not in log
    return dict(
        planned=int(planned), slots=int(slots), gib=gib, ready_mib=int(free), info_mib=int(info["vram_free_mib"])
    )


def serve(f, dest, key, source, auto):
    cmd = [f, "--serve", *options(source, auto)]
    print(key, cmd, flush=True)
    info = {}
    answers = []
    with (
        (dest / (key + ".err")).open("x") as err,
        (dest / (key + ".out")).open("x") as out,
        sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, text=True, cwd=source) as proc,
    ):

        def read():
            line = proc.stdout.readline()
            out.write(line)
            out.flush()
            if not line or line.startswith("ERR"):
                raise ValueError(line)
            return line

        try:
            while True:
                line = read()
                if line.startswith("INFO "):
                    info.update(dict(w.split("=", 1) for w in line.split()[1:] if "=" in w))
                if line.startswith("READY "):
                    assert line.strip() == "READY 8192 stop"
                    break
            eos = set(map(int, info["eos_ids"].split(",")))
            for name in () if auto else fixtures:
                prompt = (source / "data/bench" / (name + ".ids")).read_text().strip()
                proc.stdin.write("GEN 300 temperature=0 " + prompt + "\n")
                proc.stdin.flush()
                ids = []
                while True:
                    line = read()
                    if line.startswith("T "):
                        (token,) = line.split()[1:]
                        assert token.isdigit() and int(token) < 248320
                        ids.append(int(token))
                    if line.startswith("DONE "):
                        fields = line.split()
                        assert (
                            len(fields) == 16
                            and 0 < len(ids) == int(fields[1]) <= 300
                            and int(fields[2]) == len(prompt.split(","))
                        )
                        assert fields[6:8] == ["0", "0"] and int(fields[8]) + int(fields[14]) == int(fields[2])
                        assert not eos.intersection(ids[:-1])
                        assert (fields[5] == "length" and len(ids) == 300 and ids[-1] not in eos) or (
                            fields[5] == "stop" and ids[-1] in eos
                        )
                        print(name, line.strip(), flush=True)
                        answers.append(ids)
                        break
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            tail = proc.stdout.read()
            out.write(tail)
            assert proc.wait(timeout=20) == 0 and not any(
                l.startswith(("T ", "DONE ", "ERR")) for l in tail.splitlines()
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    log = (dest / (key + ".err")).read_text()
    return tiers(info, log), sizing(info, log) if auto else answers


if __name__ == "__main__":
    phase, ref, new, pack, source, dest = sys.argv[1:]
    auto = phase == "auto"
    results = []
    for i, (name, engine) in enumerate([("REF", ref), ("NEW", new), ("NEW", new), ("REF", ref)][: 4 if auto else 2]):
        if i:
            time.sleep(5)
        key = name + str(i)
        placement, result = serve(engine, Path(dest), key, Path(source), auto)
        results.append((placement, result))
        (Path(dest) / (key + ".metrics")).write_text(json.dumps(dict(placement=placement, result=result)))
    if not auto:
        assert results[0] == results[1]
