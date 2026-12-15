"""Count in-place slot choices, not actual reused tokens or inference speed."""
from itertools import permutations
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from serve.engine.process import ProcessEngine


def local_choices(matrix, bound):
    count = 0
    for order in permutations(range(4)):
        engine = ProcessEngine('', [], lazy=True)
        engine.slot_order = list(range(4))
        engine.slot_used = list(range(4))
        engine.slot_busy = [False] * 4
        engine.slot_thread = [None] * 4
        engine.slot_held = [261775] * 4
        engine.slot_owner = {}
        engine.session_slot = {}
        if bound:
            for i in range(4):
                engine.claim_slot(i, str(i))
        for i in order:
            b = engine.pick_slot(matrix[i], 250276, str(i) if bound else None)
            assert b is not None
            engine.slot_busy[b] = True
            count += b == i
    return count


if len(sys.argv) != 2:
    raise SystemExit('usage: route.py CANDIDATE_REPLAY')
lines = subprocess.check_output([sys.argv[1]], text=True, timeout=10).splitlines()
matches = [[int(pair.split(':')[0]) for pair in line.split()[2:]] for line in lines if line.startswith('PMATCH ')]
assert len(matches) == 4 and all(len(row) == 4 for row in matches)
# The control reproduces the all-zero PMATCH matrix in the original engine trace.
for label, matrix, expected in [('zero control', [[0] * 4 for _ in range(4)], 24), ('replay', matches, 96)]:
    unbound, bound = local_choices(matrix, False), local_choices(matrix, True)
    print(label, 'unbound', unbound, 'bound', bound, 'out of 96')
    assert (unbound, bound) == (expected, 96)
