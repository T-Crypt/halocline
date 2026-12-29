"""Offline content check for q796.py batch192 ABBA logs. No engine or process launches."""
import json
import math
import re
import sys
from pathlib import Path


CAP = (64,) * 6 + (40,) * 2
ORDER = ('REF0', 'NEW1', 'NEW2', 'REF3')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def one(pattern, text):
    rows = re.findall(pattern, text, re.M)
    require(len(rows) == 1, (pattern, rows))
    return rows[0]


def arm(root, key):
    out = (root / (key + '.out')).read_text()
    err = (root / (key + '.err')).read_text()
    info = {}
    ids = [[] for _ in CAP]
    active = set()
    admitted = 0
    prefilled = False
    done = {}
    events = []
    ready = False
    windows = 0
    pending = []
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        tag = p[0]
        require(not tag.startswith('ERR'), line)
        if tag == 'INFO':
            require(not ready, line)
            for word in p[1:]:
                if '=' in word:
                    name, value = word.split('=', 1)
                    require(name not in info or info[name] == value, word)
                    info[name] = value
        elif tag == 'READY':
            require(not ready and line == 'READY 8192 stop', line)
            ready = True
        elif tag == 'DONE':
            require(ready and not prefilled and admitted < len(CAP) and len(p) == 16, line)
            require(p[1:3] == ['0' if admitted else '1', '19'] and p[5] == 'length', line)
            prefilled = True
        elif tag in ('T', 'BADM', 'BT', 'BDONE'):
            require(ready, line)
            if tag == 'T':
                require(not admitted and not ids[0] and len(p) == 2, line)
                ids[0].append(int(p[1]))
                continue
            slot = int(p[1])
            require(0 <= slot < len(CAP), line)
            if tag == 'BADM':
                require(len(ids[0]) == 1 and slot == admitted and p[2:] == ['2' if slot else '1'], line)
                require(prefilled, line)
                prefilled = False
                active.add(slot)
                admitted += 1
                continue
            require(admitted == len(CAP) and slot in active, line)
            if tag == 'BT':
                if not pending:
                    pending = active.copy()
                    windows += 1
                require(slot in pending and 1 <= len(p) - 2 <= 8, line)
                pending.remove(slot)
                ids[slot].extend(map(int, p[2:]))
                events.append((slot, len(p) - 2))
            else:
                require(len(p) == 7 and p[3] == 'length' and slot not in pending, line)
                require(len(ids[slot]) == int(p[2]) == CAP[slot], line)
                require(math.isfinite(float(p[4])) and float(p[4]) > 0, line)
                a, offered = map(int, p[5:])
                require(sum(n - 1 for s, n in events if s == slot) == a <= offered, line)
                done[slot] = (a, offered)
                active.remove(slot)
        elif tag in ('YIELDED', 'BP', 'BDIG'):
            raise ValueError(line)
    require(not pending and len(done) == len(CAP), key)
    eos = set(map(int, info['eos_ids'].split(',')))
    require(all(0 <= i < int(info['logit_bias']) and i not in eos for row in ids for i in row), key)
    want = dict(context='8192', kv='int8', kv_resident='0', batch_slots='8', slot_cache='0',
                slot0_solo='1', spec='8', lookup='0', spill_total='24576', logit_bias='248320')
    require(all(info[k] == v for k, v in want.items()), info)
    require(32750 <= int(info['arena_mib']) <= 32768, info)
    spill = int(info['spill_experts'])
    require(0 <= spill < int(info['spill_total']) and int(info['spill_bytes']) >= 0, info)
    require((spill == 0) == (int(info['spill_bytes']) == 0), info)
    lock, slots = one(r'^halo generate: resident RAM mode: 32\.00 GiB of experts in RAM \(([^)]+)\), (\d+) in the GPU cache; adaptive swaps off$', err)
    require(slots == info['expert_slots'] == info['expert_slots_primary'] and int(slots) >= 500, info)
    require(not any(t in err for t in ('cannot be kept', 'OVERFLOW', 'LOW-VRAM', ': error:')), key)
    for line in err.splitlines():
        if 'the expert cache ' in line and ' -> ' in line:
            require(one(r'the expert cache (\d+) -> (\d+)', line) == (slots, slots), line)
    fields = 'expert_slots expert_cache_mib arena_mib pool_workers spill_experts spill_bytes pcie_frac mtp_max gpus quant eos_ids'
    placement = dict({k: info[k] for k in fields.split()}, ram_lock=lock)
    w, avg, ms, commit = one(r'^halo batch: (\d+) windows, avg ([\d.]+) rows, ([\d.]+) ms/window = run .*? \+ commit ([\d.]+) \+ emit ', err)
    accepted, offered = one(r'^halo batch spec: .*?drafts (\d+) accepted of (\d+), draft ', err)
    a, b = int(accepted), int(offered)
    require((a, b) == tuple(map(sum, zip(*done.values()))), done)
    require(0 < a < b and windows == int(w), (a, b, windows, w))
    require(abs(float(avg) - (len(events) + b) / windows) <= 0.005001, avg)
    require(0 < float(commit) <= float(ms) < math.inf, ms)
    metrics = dict(windows=windows, accepted=a, offered=b, ms_window=float(ms),
                   passes_s_from_rounded_ms=1000 / float(ms), commit_ms_window=float(commit))
    return (placement, ids, events, done), metrics


def main(root):
    reference = None
    results = {}
    for key in ORDER:
        control, results[key] = arm(root, key)
        if reference is None:
            reference = control
        for name, old, new in zip(('placement', 'tokens', 'window shape', 'draft counts'), reference, control):
            require(old == new, (key, name))
    print(json.dumps(dict(placement=reference[0], arms=results), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
