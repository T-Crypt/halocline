"""Check the recorded native protocol and reproduce both timing tables without a GPU."""
import csv
import itertools
import json
import lzma
import statistics
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from replay import groups

HERE = Path(__file__).resolve().parent


@cache
def fixture(model):
    return json.loads(lzma.decompress((HERE / (model + '.json.xz')).read_bytes()))


def archive(name):
    with lzma.open(HERE / (name + '.jsonl.xz'), 'rt') as f:
        for line in f:
            yield json.loads(line)


def cases(trace, plan):
    tasks = dict(groups(fixture(plan['model']), plan))
    seen = []
    ready = False
    lengths = []
    info = {}
    resume = None
    for line in trace.splitlines():
        stamp, tag, *fields = line.split()
        if tag == 'INFO':
            info.update(x.split('=', 1) for x in fields if '=' in x)
        elif tag == 'READY':
            assert fields == [str(plan['context']), 'stop'] and info['batch_prefill'] == '1'
            assert int(info['batch_slots']) == plan['batch'] and int(info['slot_cache']) == int(plan['tail'])
            ready = True
        elif tag == 'PROMPT':
            lengths.append(int(fields[1]))
        elif tag == 'START':
            key, = fields
            assert ready and lengths == [len(t['ids']) for t in tasks[key]]
            lengths.clear()
            seen.append(key)
            origin = int(stamp)
            slots = [dict(tokens=[], bursts=[], progress=[]) for _ in tasks[key]]
            submitted = 0
            done = set()
            pending = {}
            active = set()
            batch = set()
            passes = []
        elif tag == 'RESUME':
            assert resume is None
            resume = int(fields[0])
        elif tag not in ('PT', 'auto'):
            ms = (int(stamp) - origin) / 1e6
            if tag == 'SUBMIT':
                assert fields[0] == key
                first, end, trigger = map(int, fields[1:])
                assert first == submitted < end <= len(slots)
                if first:
                    assert first == plan['inc'] and end == len(slots) and trigger == 96
                    assert all(len(s['tokens']) >= trigger for s in slots[:first])
                else:
                    assert end == plan['inc'] and trigger == 0 and ms == 0
                for slot in slots[first:end]:
                    slot['submit'] = ms
                submitted = end
                continue
            i = int(fields[0])
            assert 0 <= i < submitted and i not in done
            slot = slots[i]
            task = tasks[key][i]
            size = len(task['ids'])
            if tag == 'BADM':
                reused = size - 4097 if key.endswith('tail') and i == len(slots) - 1 else 0
                assert list(map(int, fields[1:])) == [2, size, reused] and resume == reused and i not in active
                resume = None
                slot.update(admit=ms, prompt=size, reused=reused)
                pending[i] = reused
                active.add(i)
                continue
            assert i in active
            if tag == 'BR':
                if not batch:
                    batch = set(pending)
                    decoding = bool(active - batch)
                    rows = 0
                batch.remove(i)
                pos = int(fields[1])
                assert pending[i] < pos < size
                rows += pos - pending[i]
                pending[i] = pos
                slot['progress'].append((ms, pos))
                if pos == size - 1:
                    del pending[i]
                if not batch:
                    passes.append((ms, rows, decoding))
                continue
            assert not batch and i not in pending and slot['progress'][-1][1] == size - 1
            if tag == 'BT':
                assert len(fields) > 1 and (plan['policy'] != 'drain' or not pending)
                slot['tokens'].extend(map(int, fields[1:]))
                slot['bursts'].append((ms, len(fields) - 1))
            else:
                assert tag == 'BDONE' and fields[2] == 'stop' and int(fields[1]) == len(slot['tokens'])
                assert slot['tokens'] == task['answer'] and slot['tokens'][-1] in map(int, info['eos_ids'].split(','))
                slot['end'] = ms
                done.add(i)
                active.remove(i)
                if len(done) == len(slots):
                    assert not active and not pending
                    yield key, slots, passes
    assert seen == list(tasks) and len(done) == len(slots) and not lengths and resume is None


def measure(start, key, slots, passes, samples):
    plan = start['plan']
    n = plan['inc']
    old, late = slots[:n], slots[n:]
    target = late[-1]
    submit = target['submit']
    admit = target['admit']
    last = target['progress'][-1][0]
    first = target['bursts'][0][0]
    duration = (last - admit) / 1000
    assert submit <= admit < last <= first and all(s['end'] > admit for s in old)
    together = all(max(s['admit'] for s in wave) < min(s['progress'][0][0] for s in wave) for wave in (old, late))
    gap = max(b - a for s in old for (a, _), (b, _) in itertools.pairwise(s['bursts']) if b > submit and a < first)
    moved = sum(count for s in old for t, count in s['bursts'] if admit < t < last)
    reads = [(r, live) for t, r, live in passes if t >= min(s['admit'] for s in late)]
    assert sum(r for r, _ in reads) == sum(s['prompt'] - 1 - s['reused'] for s in late)
    total = target['prompt'] - 1 - target['reused']
    end = max(s['end'] for s in slots)
    return dict(lease=start['lease'], phase=start['phase'], job=start['job'], model=plan['model'],
                depth_k=int(key.removesuffix('fresh').removesuffix('tail')), mode='fresh' if key.endswith('fresh') else 'tail',
                incumbents=n, extra_4k_prompt=int(plan['mixed']), policy=plan['policy'], rep=int(start['job'].split('-')[-1]),
                included=together and start['phase'] != 'ring', submitted_tokens=target['prompt'],
                reused_tokens=target['reused'], target_read_rows=total, generated_tokens=sum(len(s['tokens']) for s in slots),
                exact_stops=len(slots), target_rows_per_s=total / duration, target_first_s=(first - submit) / 1000,
                first_arrival_first_s=(late[0]['bursts'][0][0] - submit) / 1000, target_done_s=(target['end'] - submit) / 1000,
                group_s=end / 1000, group_after_join_s=(end - submit) / 1000, worst_incumbent_gap_s=gap / 1000,
                incumbent_tokens_during_read=moved, incumbent_tokens_per_read_s=moved / duration,
                incumbents_finished_during_read=sum(s['end'] < last for s in old), shared_passes=len(reads),
                max_rows=max(r for r, _ in reads), max_rows_while_decoding=max((r for r, live in reads if live), default=0),
                target_admission_s=(admit - submit) / 1000, min_free_ram_mib=min(a[1] for a in samples),
                min_free_vram_mib=min(a[2] for a in samples), peak_anon_shmem_mib=max(a[3] + a[4] for a in samples),
                peak_temp_c=max(a[5] for a in samples))


def compare(filename, rows):
    with (HERE / filename).open() as f:
        for expected, row in zip(csv.DictReader(f), rows, strict=True):
            assert set(row) == set(expected)
            for name, value in row.items():
                assert str(value) == expected[name], (filename, row, name, expected[name])


def verify():
    if not __debug__:
        raise ValueError('Run Python without optimization.')
    variants = json.loads((HERE / 'variants.json').read_text())
    starts = [json.loads(line) for line in (HERE / 'starts.jsonl').read_text().splitlines()]
    assert starts and len({r['lease'] for r in starts}) == len(starts)
    measurements = []
    grouped = defaultdict(list)
    failures = []
    for start, (i, trace), (j, log), (k, mem) in zip(starts, archive('traces'), archive('engine'), archive('memory'), strict=True):
        plan = start['plan']
        assert i == j == k == start['lease'] and start['limit_W'] == 450
        assert start['exe'] == variants[plan['policy']]['exe'] and start['after_restarts'] == start['restarts'] + 1
        if start['driver_exit']:
            assert 'session(s) of' in log or 'ERR qwen35: the drafter failed' in trace
            failures.append(i)
            continue
        for key, slots, passes in cases(trace, plan):
            row = measure(start, key, slots, passes, mem)
            experts = ''
            if '--expert-profile' in start['argv']:
                experts = int(log.split(' in the GPU cache')[0].split()[-1])
            probe = start['pcie_probe'] if 'pcie_frac=' in trace else []
            row.update(gpu_experts=experts, pcie_fraction=probe[0] if probe else '')
            measurements.append(row)
            if row['included']:
                grouped[row['model'], plan['inc'], row['mode'], row['depth_k'], plan['policy']].append(row)
    assert grouped
    compare('measurements.csv', measurements)
    results = []
    for (model, n, mode, depth, policy), rows in sorted(grouped.items()):
        record = dict(model=model, incumbents=n, mode=mode, depth_k=depth, policy=policy, repetitions=len(rows))
        for field in ('target_rows_per_s', 'target_first_s', 'first_arrival_first_s', 'target_done_s', 'group_s',
                      'group_after_join_s', 'worst_incumbent_gap_s', 'incumbent_tokens_during_read',
                      'incumbent_tokens_per_read_s', 'incumbents_finished_during_read'):
            record[field] = statistics.median(r[field] for r in rows)
        record['worst_gap_peak_s'] = max(r['worst_incumbent_gap_s'] for r in rows)
        results.append(record)
    compare('results.csv', results)
    print(len(starts), 'starts, failed leases:', failures)
    print(len(measurements), 'groups, inclusion counts:', Counter(r['included'] for r in measurements))
    print(sum(r['exact_stops'] for r in measurements), 'exact stops,', len(results), 'result rows verified')


if __name__ == '__main__':
    verify()
