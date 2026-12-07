#!/usr/bin/env python3
"""Where the time moved between two CPU masks: the engine's verify time per window, by window width, per arm.

    scripts/halo_aff_verify.py [OUT_DIR] [TAG=MASK ...]

`verify_ms_by_t` and `window_share_by_t` in `halocline-bench -o json` are the engine's own per-window figures, so a
change between arms is its accounting and not a derived number. The deterministic fixture (struct, temperature 0) gives
the same text in every arm and is printed last on its own; the sampled fixtures drift in length, which is why their
token counts appear next to their times.
"""
import json
import sys

DEFAULT_OUT = '/var/tmp/halo_aff_abba'
DEFAULT_ARMS = ['a1=0-7', 'b1=0-15', 'b2=0-15', 'a2=0-7']
SAMPLED = ('tg conv', 'tg prose')


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    arms = [a.split('=', 1) for a in (sys.argv[2:] or DEFAULT_ARMS)]
    for tag, mask in arms:
        with open(f'{out}/{tag}.json') as f:
            data = json.load(f)
        print(f'arm {tag}  mask {mask}')
        for r in data['results']:
            if r['test'] not in SAMPLED:
                continue
            v, share = r['verify_ms_by_t'], r['window_share_by_t']
            widths = sorted(v, key=int)
            print(f"    {r['test']:<10} mix {r['mix_verify_ms']:6.2f} ms  window {r['ms_per_window']:6.2f} ms  "
                  f"tokens {r['tokens']:5d}  " +
                  ' '.join(f't{w} {v[w]:5.2f} ({share.get(w, 0.0) * 100:.1f}%)' for w in widths))

    print('\nevery width, the deterministic fixture (identical text in every arm):')
    for tag, mask in arms:
        with open(f'{out}/{tag}.json') as f:
            data = json.load(f)
        r = next((x for x in data['results'] if x['test'] == 'tg struct'), None)
        if r is None:
            print(f'  {tag} {mask}: no struct row')
            continue
        v, share = r['verify_ms_by_t'], r['window_share_by_t']
        widths = sorted(v, key=int)
        print(f'  {tag} {mask:<6} window {r["ms_per_window"]:6.2f} ms  tokens {r["tokens"]}  ' +
              ' '.join(f't{w} {v[w]:5.2f} ({share.get(w, 0.0) * 100:.1f}%)' for w in widths))


main()
