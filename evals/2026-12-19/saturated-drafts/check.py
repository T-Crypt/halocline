"""Check the captured replies or write the requests for a fresh engine process."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMITS = [64] * 6 + [40] * 2


def check(path):
    lines = path.read_text().splitlines()
    info, = [line for line in lines if line.startswith("INFO logit_bias=")]
    spill, = [line for line in lines if line.startswith("INFO spill_experts=")]
    fields = dict(pair.split("=") for row in (info, spill) for pair in row.split()[1:])
    placement = [fields[k] for k in ("expert_slots", "arena_mib", "spill_experts", "pool_workers")]
    assert [fields[k] for k in ("spec", "lookup", "slot_cache", "batch_slots", "slot0_solo")] == ["8", "0", "0", "8", "1"]
    assert lines.count("READY 8192 stop") == 1 and lines.count("REUSED 0") == 8
    admitted = []
    tokens = [[] for _ in LIMITS]
    finished = set()
    accepted = offered = 0
    batch = []
    for line in lines:
        tag, *args = line.split()
        assert tag != "ERR", line
        if tag == "T":
            assert not admitted and not tokens[0] and len(args) == 1
            tokens[0].append(int(args[0]))
        elif tag == "BADM":
            assert args == [str(len(admitted)), "2" if admitted else "1"] and len(tokens[0]) == 1
            admitted.append(int(args[0]))
        elif tag == "BT":
            slot = int(args[0])
            assert len(admitted) == 8 and slot in admitted and slot not in finished and len(args) > 1
            assert all(0 <= int(t) < int(fields["logit_bias"]) for t in args[1:])
            batch.append((slot, len(args) - 1))
            tokens[slot].extend(map(int, args[1:]))
        elif tag == "BDONE":
            index, count, finish, _, keep, drafts = args
            slot = int(index)
            assert slot in admitted and slot not in finished and finish == "length"
            assert int(count) == len(tokens[slot]) == LIMITS[slot]
            assert 0 <= int(keep) <= int(drafts)
            if not finished:
                assert slot == 6 and len(batch) == 39 * 8 + 7
            finished.add(slot)
            accepted += int(keep)
            offered += int(drafts)
    assert finished == set(range(8)) and offered > 0
    assert batch[:320] == [(i, 1) for i in range(8)] * 40
    print(path.name, placement, "tokens", sum(map(len, tokens)), "drafts", accepted, "of", offered)
    return placement, tokens, batch, accepted, offered


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    if sys.argv[1:] == ["requests"]:
        ids = (HERE.parents[2] / "data/bench/prose.ids").read_text().strip()
        for slot, limit in enumerate(LIMITS):
            print(f"BGEN {slot} {limit} temperature=0 seed=43 {ids}")
    else:
        _, first, repeat = sys.argv
        a = check(Path(first))
        b = check(Path(repeat))
        if a != b:
            raise SystemExit("The two runs differ.")
        print("Matching placement fields, token IDs, batch row sizes and draft totals.")
