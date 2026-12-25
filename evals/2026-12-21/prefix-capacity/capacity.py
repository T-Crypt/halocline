"""Check both complete sizing grids and report byte budgets. Run in the extracted directory."""
from collections import Counter
import json
from pathlib import Path

job = json.loads(Path('job.json').read_text())
assert job['tag'] in ('sizing212', 'sizing220')
prefix_test = job['tag'] == 'sizing212'
chunks = range(256, 32769, 256)
keys = [(c, mode, p, t) for c in (32768, 262144) for mode in (0, 1)
        for p in (0, 4095, 4096, 4097, 24577, 66633, c - 1) if p <= c and (mode or not p) for t in chunks]


def read(arm):
    assert Path(arm, 'exit').read_text().strip() == '0'
    header, *lines = Path(arm, 'log').read_text().splitlines()
    assert header == 'context streamed prefix chunk ring fused gdn qsa moe hc used budget'
    rows = [tuple(map(int, line.split())) for line in lines]
    assert [r[:4] for r in rows] == keys and all(len(r) == 12 and r[5] == 0 for r in rows)
    assert all(r[11] - r[10] == 8 << 20 for r in rows)
    return dict(zip(keys, rows))


a, b = read('A'), read('B')
counts = Counter()
for k in keys:
    c, mode, p, t = k
    x, y = a[k], b[k]
    assert x == a[c, mode, 0, t][:2] + (p,) + a[c, mode, 0, t][3:]
    assert x[:8] == y[:8] and x[9] == y[9]
    delta = x[-1] - y[-1]
    if prefix_test:
        assert x[8] == y[8]
        def pool(cells):
            pages = (cells + 3) // 4
            return 2 * (2048 * pages + ((64 * pages + 255) // 256) * 256)
        assert delta == (pool(c) - pool(p) if mode and p else 0)
        counts['smaller' if delta else 'same'] += 1
    else:
        assert y == b[c, mode, 0, t][:2] + (p,) + b[c, mode, 0, t][3:]
        assert x[8] - y[8] == 8448 * t + 1024
        assert delta == max(x[6:10]) - max(y[6:10])
        if not p:
            counts['full' if delta == x[8] - y[8] else 'partial' if delta else 'masked'] += 1
print(len(keys), 'paired carves. Distinct sizing inputs:', dict(counts))
for c, mode, p in ([(262144, 1, 66633), (262144, 1, 24577), (262144, 1, 262143)] if prefix_test else
                   [(32768, 0, 0), (262144, 1, 0)]):
    print('context, streamed, prefix:', c, mode, p)
    for t in (256, 512, 768, 4096, 32768):
        x, y = a[c, mode, p, t], b[c, mode, p, t]
        print('chunk, QSA, MoE A/B, budget A/B, saved:', t, x[7], x[8], y[8], x[-1], y[-1], x[-1] - y[-1])
    for gib in (2, 4):
        print('GiB, largest grid chunks:', gib, *(max(t for t in chunks if arm[c, mode, p, t][-1] <= gib << 30)
                                                  for arm in (a, b)))
