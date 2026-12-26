"""Check the two normal transcripts and the ordered diagnostic records after extraction."""
from pathlib import Path

answers = []
for name in ('A', 'B', 'trace'):
    root = Path(name)
    assert (root / 'exit').read_text().strip() == '0'
    log = (root / 'engine.log').read_text()
    assert '124 slots per layer (3596 slots' in log
    lines = (root / 'stdout').read_text().splitlines()
    assert any('spec=4 ' in s for s in lines) and any('kv=bf16' in s and 'drafter=mtp' in s for s in lines)
    if name == 'trace':
        break
    replies, tokens, counts = [], [], []
    for line in lines:
        row = line.split()
        if not row:
            continue
        if row[0] == 'T':
            assert len(row) == 2
            tokens.append(int(row[1]))
        if row[0] == 'DONE':
            assert len(row) == 16 and len(tokens) == int(row[1]) and row[5] == 'length'
            assert row[8] == '0' and row[2] == row[14]
            replies.append(tokens)
            tokens = []
            counts.append((int(row[6]), int(row[7])))
    assert not tokens and [len(r) for r in replies] == [64, 48, 32]
    answers.append(replies)
    print(name, 'distinct', [len(set(r)) for r in replies], 'accepted/offered', counts, list(map(sum, zip(*counts))))
assert answers[0] == answers[1]
print('IDs equal', sum(map(len, answers[0])))
expected = [f'tile cell={i} n=8' for i in range(0, 96, 8)] + ['rows=97 tile=8 fp8=0 tc=0 batched=1']
for mode, tiles, ends in [(0, [], [10]), (1, [(0, 8), (8, 2)], [10]), (2, [(0, 8)], [8, 9, 10])]:
    expected.append(f'mode={mode}')
    expected.extend(f'tile cell={cell} n={size}' for cell, size in tiles)
    expected.extend(f'{key} cells={n} guard=ok tail={n} changed=0' for n in ends for key in ('K', 'V', 'IK'))
    expected.append('anchor=15 drafts=4566,1063,3643 equal=1')
expected.append('complete')
assert [s[9:] for s in log.splitlines() if s.startswith('history: ')] == expected
print('ordered diagnostic records matched', len(expected))
