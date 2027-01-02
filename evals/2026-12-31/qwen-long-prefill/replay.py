from pathlib import Path
import json
import lzma
import subprocess as sp
import sys
import time
if not __debug__:
    raise ValueError('Run Python without optimization.')

def groups(d, plan):
    inc = plan['inc']
    used = 0
    for k in plan['depths']:
        base = d['prompts'][str(k)]
        for turn in ['fresh', 'tail'] if plan['tail'] else ['fresh']:
            items = d['active'][used:used + inc]
            used += inc
            if plan['mixed']:
                items = items + [d['prompts']['4']]
            if turn == 'fresh':
                items = items + [base]
            else:
                items = items + [dict(ids=base['ids'] + base['answer'] + base['tail'], answer=base['next'])]
            assert len(items) == plan['batch'] and all((len(t['ids']) + len(t['answer']) + 64 <= plan['context'] for t in items))
            yield (str(k) + turn, items)

def run(p, d, plan, tr, out):

    def send(text):
        p.stdin.write(text.encode())
        p.stdin.flush()

    def recv():
        while True:
            b = p.stdout.readline()
            now = time.monotonic_ns()
            if not b:
                raise EOFError('native stream ended')
            text = b.decode()
            tr.write(f'{now} {text}')
            f = text.split()
            if not f:
                continue
            if f[0] in ('ERR', 'BERR'):
                raise ValueError(text)
            if f[0] in ('CONV', 'PP', 'PL', 'PT', 'REUSED', 'PROGRESS', 'VIDEO', 'auto'):
                continue
            return (now, f)
    n = plan['batch']
    inc = plan['inc']
    rows = {}
    meta = {}
    while True:
        _, f = recv()
        if f[0] != 'INFO':
            break
        meta.update((v.split('=', 1) for v in f[1:] if '=' in v))
    assert f == ['READY', str(plan['context']), 'stop'] and meta['batch_prefill'] == '1' and (int(meta['batch_slots']) == n) and (meta['slot_cache'] == str(int(plan['tail']))), (meta, f)
    with (out / 'info').open('x') as h:
        json.dump(meta, h)
    prev = None
    for key, items in groups(d, plan):
        handles = []
        cmds = []
        slots = []
        for i, t in enumerate(items):
            send('PROMPTI ' + ','.join(map(str, t['ids'])) + '\n')
            _, f = recv()
            assert len(f) == 3 and f[0] == 'PROMPT' and (int(f[2]) == len(t['ids'])) and f[1].isdecimal() and (f[1] not in handles), f
            handles.append(f[1])
            cmds.append(f"BGEN {i} {len(t['answer']) + 64} #{f[1]}\n")
            slots.append(dict(prompt=len(t['ids']), tokens=[], bursts=[], progress=[]))
        sent = 0
        done = set()
        admitted = set()
        resumes = []
        origin = time.monotonic_ns()
        tr.write(f'{origin} START {key}\n')

        def submit(upto, trigger):
            nonlocal sent
            now = time.monotonic_ns() if sent else origin
            for row in slots[sent:upto]:
                row['submit'] = (now - origin) / 1000000.0
            tr.write(f'{now} SUBMIT {key} {sent} {upto} {trigger}\n')
            send(''.join(cmds[sent:upto]))
            sent = upto
        submit(inc, 0)
        while len(done) < n:
            now, f = recv()
            ms = (now - origin) / 1000000.0
            tag = f[0]
            if tag == 'RESUME':
                resumes.append(int(f[1]))
                continue
            assert tag in ('BADM', 'BT', 'BR', 'BDONE'), f
            i = int(f[1])
            assert 0 <= i < sent and i not in done
            row = slots[i]
            if tag == 'BADM':
                assert i not in admitted and len(f) == 5 and (f[2:4] == ['2', str(row['prompt'])]), f
                reuse = int(f[4])
                assert resumes in ([], [reuse]), (resumes, f)
                resumes.clear()
                if key.endswith('tail') and i == n - 1:
                    assert prev and reuse == prev['prompt'] + len(prev['tokens']) - 1, (key, i, f)
                else:
                    assert reuse == 0, (key, i, f)
                row.update(admit=ms, reused=reuse)
                admitted.add(i)
                continue
            assert i in admitted
            if tag == 'BR':
                pos = int(f[2])
                assert not row['tokens'] and row['reused'] < pos < row['prompt'] and (not row['progress'] or pos > row['progress'][-1][1]), f
                row['progress'].append([ms, pos])
                continue
            if tag == 'BT':
                assert row['progress'] and row['progress'][-1][1] == row['prompt'] - 1 and (len(f) > 2), (key, 'BT before final BR', i)
                row['tokens'].extend(map(int, f[2:]))
                row['bursts'].append([ms, len(f) - 2])
                if sent < n and all((len(r['tokens']) >= 96 for r in slots[:inc])):
                    submit(n, 96)
            else:
                assert len(f) == 7 and int(f[2]) == len(row['tokens']) and row['tokens'] and (f[3] in ('stop', 'length')), f
                row.update(end=ms, finish=f[3], accepted=int(f[5]), drafted=int(f[6]), exact=row['tokens'] == items[i]['answer'])
                done.add(i)
        assert len(admitted) == n and (not resumes) and (key not in rows)
        send(''.join((f'PFREE {k}\n' for k in handles)))
        tr.flush()
        rows[key] = slots
        prev = slots[-1]
        print(key, round(ms, 1), [(r['prompt'], r['reused'], len(r['tokens']), r['finish'], r['exact']) for r in slots], flush=True)
        with (out / key).open('x') as h:
            json.dump(slots, h)
        assert all((r['finish'] == 'stop' and r['exact'] for r in slots)), (key, 'response mismatch')
    send('QUIT\n')
    return rows

def select_record(here, lease_text):
    lease = int(lease_text)
    with (here / 'starts.jsonl').open() as starts:
        record, = (r for r in map(json.loads, starts) if r['lease'] == lease)
    return record

def engine_args(record, binary, pack, profile):
    argv = record['argv']
    assert argv[0] == 'BIN/' + record['plan']['policy'] + '/halocline'
    paths = {'PACK': pack, 'PROFILE': profile}
    return [binary, *(paths.get(value, value) for value in argv[1:])]

def main():
    if len(sys.argv) != 6:
        raise SystemExit('usage: python3 -B replay.py LEASE BINARY PACK PROFILE OUT')
    lease, binary, pack, profile, folder = sys.argv[1:]
    here = Path(__file__).resolve().parent
    record = select_record(here, lease)
    plan = record['plan']
    model = plan['model']
    fixture = here / (model + '.json.xz')
    d = json.loads(lzma.decompress(fixture.read_bytes()))
    if d.get('model') != model:
        raise ValueError('Fixture model does not match the selected plan')
    args = engine_args(record, binary, pack, profile)
    out = Path(folder)
    out.mkdir()
    with (out / 'trace').open('x') as tr, (out / 'engine.log').open('x') as log:
        with sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log) as child:
            try:
                rows = run(child, d, plan, tr, out)
                status = child.wait(timeout=15)
                if status != 0:
                    raise RuntimeError(f'Engine exited with status {status}')
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
    expected = [key for key, _ in groups(d, plan)]
    if list(rows) != expected:
        raise RuntimeError('Rows do not match the planned groups')
    with (out / 'rows.json').open('x') as h:
        json.dump(rows, h)
if __name__ == '__main__':
    main()
