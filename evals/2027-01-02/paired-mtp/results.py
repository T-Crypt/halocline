"""Check the protocol and measure only complete rounds with the entire group decoding."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from pairs import cases


def measure(stream, name, prompts):
    count = len(prompts)
    start, tag, case, slots = next(stream).split()
    assert (tag, case, int(slots)) == ('CASE', name, count)
    admitted, done, reading = {}, {}, set()
    ids = [[] for _ in prompts]
    early, pending, group, rounds = [], None, [], []
    while len(done) < count:
        stamp, tag, *fields = next(stream).split()
        if tag == 'T':
            early.extend(map(int, fields))
            continue
        if tag == 'DONE':
            assert not pending and int(fields[0]) == len(early) and fields[4] == 'length'
            pending = int(fields[1]), int(fields[7])
            continue
        slot = int(fields[0])
        assert slot in range(count) and slot not in done
        if tag == 'BADM':
            assert slot not in admitted and fields[1] in ('1', '2')
            if pending is None:
                assert not early and len(fields) == 4
                pending = int(fields[2]), int(fields[3])
                reading.add(slot)
            admitted[slot] = pending
            ids[slot], early, pending = early, [], None
        elif tag == 'BR':
            assert slot in reading
            if int(fields[1]) == admitted[slot][0] - 1:
                reading.remove(slot)
        elif tag == 'BT':
            assert slot in admitted and slot not in reading and len(fields) > 1
            ids[slot].extend(map(int, fields[1:]))
            if len(admitted) == count and not reading and not done:
                assert slot == len(group)
                group.append(len(fields) - 1)
                if len(group) == count:
                    rounds.append((int(stamp), group))
                    group = []
        else:
            assert tag == 'BDONE' and len(fields) == 6 and fields[2] == 'stop'
            assert len(ids[slot]) == int(fields[1]) and ids[slot][-1] == 2
            done[slot] = (int(fields[4]), int(fields[5]))
    assert not (pending or early or reading) and len(rounds) > 2
    assert all(length > 0 and not reused for length, reused in admitted.values())
    # Time from the end of round one. Omit the last round, which may include EOS.
    ns = rounds[-2][0] - rounds[0][0]
    overlap = [sum(col) for col in zip(*(row for _, row in rounds[1:-1]))]
    assert ns > 0 and min(overlap) >= len(rounds) - 2
    assert all(0 <= accepted <= offered for accepted, offered in done.values())
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return [name, len(rounds) - 2, ns, ':'.join(map(str, overlap)), round(sum(overlap)*1e9/ns, 3),
            int(stamp) - int(start), sum(map(len, ids)), sum(v[0] for v in done.values()),
            sum(v[1] for v in done.values()), digest]


def report(root):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['arm', 'case', 'rounds', 'ns', 'slot_tokens', 'tokens_s', 'total_ns', 'total_tokens',
                     'total_accepted', 'total_offered', 'token_sha256'])
    pins = set()
    for arm in ('A1', 'B1', 'B2', 'A2'):
        path = root / arm
        meta = json.loads((path / 'run.json').read_text())
        pins.add((meta['gpu'], meta['profile'], meta['pack'], tuple(meta['flags']), tuple(meta['cpus'])))
        with (path / 'stream.txt').open() as stream:
            assert next(stream).split()[1:] == ['READY', '8192', 'stop']
            for name, prompts in cases():
                writer.writerow([arm, *measure(stream, name, prompts)])
            assert not stream.read().strip()
    assert len(pins) == 1


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit('Usage: python3 results.py DIRECTORY')
    report(Path(sys.argv[1]))
