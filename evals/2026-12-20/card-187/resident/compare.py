#!/usr/bin/env python3
"""Offline transcript checks only. Never launches an engine or scores timing."""
import argparse
import math
from pathlib import Path

LIMITS = (64,) * 6 + (40,) * 2
SLOTS = range(len(LIMITS))
EXPECTED = dict(context='8192', kv='int8', kv_resident='0', spec='8', lookup='0',
                batch_slots='8', slot_cache='0', slot0_solo='1', quant='IQ4_XS',
                logit_bias='248320', spill_total='24576')
PLACEMENT = 'expert_slots expert_slots_primary expert_cache_mib expert_cache_primary_mib arena_mib pool_workers spill_experts spill_bytes pcie_frac gpus'.split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(s):
    require(s.isascii() and s.isdecimal(), f'invalid integer {s!r}')
    return int(s)


def token(s):
    value = number(s)
    require(value < int(EXPECTED['logit_bias']) and value not in (248044, 248046), f'invalid length-stream token {value}')
    return value


def parse(lines):
    rows = iter(lines)

    def take(tag):
        row = next(rows, '').split()
        require(row and row[0] == tag, f'expected {tag}, got {row}')
        return row[1:]

    info = {}
    for line in rows:
        if line.startswith('auto flags:') and not info:
            continue
        if line == 'READY 8192 stop':
            break
        parts = line.split()
        require(len(parts) > 1 and parts[0] == 'INFO', f'unexpected startup: {line}')
        for pair in parts[1:]:
            key, sep, value = pair.partition('=')
            require(key and sep and value and key not in info, f'invalid INFO {pair}')
            info[key] = value
    else:
        raise ValueError('missing READY')
    for key, value in dict(EXPECTED, eos_ids='248044,248046').items():
        require(info.get(key) == value, f'{key}: expected {value}, got {info.get(key)}')
    placement = {k: info[k] for k in PLACEMENT}
    for key in PLACEMENT[:-4]:
        require(number(info[key]) > 0, f'invalid placement {key}')
    require(info['expert_slots'] == info['expert_slots_primary'] and int(info['expert_slots']) >= 500
            and info['arena_mib'] == '46434' and info['spill_experts'] == info['spill_bytes'] == '0'
            and info['expert_slots'] == '5709' and info['pcie_frac'] == '0.55',
            f'unexpected placement {placement}')
    tokens = [[] for _ in SLOTS]
    for slot in SLOTS:
        require(take('RESUME') == ['0'], 'nonzero resume')
        pp = take('PP')
        require(len(pp) == 4 and pp[1] == '19', f'prompt progress {pp}')
        require(take('REUSED') == ['0'], 'prompt reuse')
        if not slot:
            solo, = take('T')
            tokens[0].append(token(solo))
        done = take('DONE')
        require(len(done) == 15 and done[:2] == [str(int(slot == 0)), '19'] and done[4] == 'length',
                f'admission DONE slot {slot}: {done}')
        require(take('BADM') == [str(slot), '2' if slot else '1'], f'admission slot {slot}')
    schedule = []
    accepted = [0] * len(LIMITS)
    drafts = {}
    for line in rows:
        parts = line.split()
        require(len(parts) >= 3 and parts[0] == 'BT', f'unexpected batch row: {line}')
        slot = number(parts[1])
        require(slot in SLOTS and slot not in drafts, f'inactive slot {slot}')
        width = len(parts) - 2
        if len(schedule) < 40 * len(LIMITS):
            require((slot, width) == (len(schedule) % len(LIMITS), 1), f'saturation row {len(schedule) + 1}')
        schedule.append((slot, width))
        tokens[slot].extend(map(token, parts[2:]))
        accepted[slot] += width - 1
        require(len(tokens[slot]) <= LIMITS[slot], f'overrun slot {slot}')
        if len(tokens[slot]) == LIMITS[slot]:
            index, count, finish, ms, keep, offered = take('BDONE')
            require((number(index), number(count), finish) == (slot, LIMITS[slot], 'length'), f'completion slot {slot}')
            require(math.isfinite(float(ms)) and float(ms) > 0, f'invalid duration slot {slot}')
            require(accepted[slot] == number(keep) <= number(offered), f'draft accounting slot {slot}')
            drafts[slot] = (int(keep), int(offered))
    require(set(drafts) == set(SLOTS), f'incomplete slots: {set(SLOTS) - set(drafts)}')
    require(drafts[6] == drafts[7] == (0, 0) and sum(accepted) > 0, 'expected no drafts at saturation and accepted drafts after shrink')
    return placement, tokens, schedule, drafts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    root = parser.parse_args().directory
    reference = None
    for name in ('REF0', 'NEW1', 'NEW2', 'REF3'):
        result = parse((root / (name + '.out')).read_text().splitlines())
        placement, tokens, _, drafts = result
        for slot in SLOTS[1:]:
            require(tokens[slot] == tokens[0][:LIMITS[slot]], f'{name}: cross-slot mismatch at slot {slot}')
        if reference is None:
            reference = result
        require(result == reference, f'{name}: placement, output, schedule or draft counts differ')
        print(name, placement, sum(map(len, tokens)), tuple(map(sum, zip(*drafts.values()))))


if __name__ == '__main__':
    main()
