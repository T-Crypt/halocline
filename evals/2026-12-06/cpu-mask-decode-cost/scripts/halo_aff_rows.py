#!/usr/bin/env python3
"""Print the affinity ABBA table from the JSON each arm left behind, and the weighted decode per mask.

    scripts/halo_aff_rows.py [OUT_DIR] [TAG=MASK ...]

Defaults to /var/tmp/halo_aff_abba and the four arms scripts/halo_aff_abba.sh runs. Every figure is the bench's own:
`halocline-bench -o json` writes the per-fixture rows (tokens, decode_ms, tok_s, acceptance, hit rate) and the engine's
per-window times, so nothing here is inferred from a log.
"""
import json
import re
import sys

DEFAULT_OUT = '/var/tmp/halo_aff_abba'
DEFAULT_ARMS = ['a1=0-7', 'b1=0-15', 'b2=0-15', 'a2=0-7']
FIXTURES = ('tg conv', 'tg struct', 'tg prose')

POOL = re.compile(r'(\d+) expert-pool workers')
SLOTS = re.compile(r'expert cache (\d+) slots, ([\d.]+) GiB')


def arm_rows(path):
    with open(path) as f:
        data = json.load(f)
    tok = sum(r['tokens'] for r in data['results'] if r['test'] in FIXTURES)
    ms = sum(r['decode_ms'] for r in data['results'] if r['test'] in FIXTURES)
    return data, tok, ms


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    arms = [a.split('=', 1) for a in (sys.argv[2:] or DEFAULT_ARMS)]
    print('arm   mask   pool  cache        conv      struct    prose     tokens  weighted')
    weighted_by_mask = {}
    for tag, mask in arms:
        data, tok, ms = arm_rows(f'{out}/{tag}.json')
        info = data['engine_info']
        with open(f'{out}/{tag}/engine.log', errors='replace') as f:
            log = f.read()
        rows = {r['test']: r for r in data['results']}
        cells = ' '.join(f"{rows[f]['tok_s']:8.1f}" if f in rows else '     --- ' for f in FIXTURES)
        pool = POOL.findall(log)
        slots = SLOTS.findall(log)
        cache = f'{slots[0][0]} slots {slots[0][1]} GiB' if slots else '?'
        print(f'{tag:<6} {mask:<6} {(pool[0] if pool else "?"):>4}  {cache:<14} {cells}  {tok:7d}  '
              f'{tok / ms * 1000:7.1f} tok/s')
        for r in data['results']:
            if r['test'] in FIXTURES:
                print(f"        {r['test']:<9} {r['tokens']:5d} tok  accept {r['acceptance_pct']:5.1f}%  "
                      f"draft {r['mean_draft_len']:4.2f}  hit {r['hit_pct']:5.2f}%  "
                      f"window {r['ms_per_window']:6.2f} ms over {r['windows']} windows")
        print(f'        pcie_frac {info.get("pcie_frac")}  power {data.get("power_limit")}  '
              f'sm_mhz_after {rows[FIXTURES[-1]]["sm_mhz_after"] if FIXTURES[-1] in rows else "?"}')
        weighted_by_mask.setdefault(mask, []).append(tok / ms * 1000)

    masks = list(weighted_by_mask)
    print()
    for mask in masks:
        vals = weighted_by_mask[mask]
        spread = (max(vals) - min(vals)) / min(vals) * 100 if len(vals) > 1 else 0.0
        print(f'weighted decode, mask {mask:<6}: ' + ' / '.join(f'{v:.1f}' for v in vals) +
              f'  (mean {sum(vals) / len(vals):.1f}, within-mask spread {spread:.2f}%)')
    if len(masks) > 1:
        base = masks[0]
        for mask in masks[1:]:
            a = sum(weighted_by_mask[base]) / len(weighted_by_mask[base])
            b = sum(weighted_by_mask[mask]) / len(weighted_by_mask[mask])
            print(f'mask {mask} over mask {base}: {(b / a - 1) * 100:+.1f}%')


main()
