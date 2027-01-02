import json, lzma, subprocess as sp, sys, time
from pathlib import Path as P

def run(child, d, groups, trace):

    def send(text):
        child.stdin.write(text.encode())
        child.stdin.flush()

    def recv():
        while True:
            raw = child.stdout.readline()
            t = time.monotonic_ns()
            if not raw:
                raise EOFError('native stream ended')
            text = raw.decode()
            trace.write(f'{t} {text}')
            f = text.split()
            if not f:
                continue
            if f[0] in ('ERR', 'BERR'):
                raise RuntimeError(text)
            if f[0] == 'RESUME':
                assert f[1] == '0'
                continue
            if f[0] in ('CONV', 'PP', 'PL', 'PT', 'REUSED', 'PROGRESS', 'VIDEO', 'auto'):
                continue
            return (t, f)
    meta = {}
    results = {}
    n = d['slots']
    inc = d['inc']
    while True:
        _, f = recv()
        if f[0] == 'INFO':
            meta.update((v.split('=', 1) for v in f[1:] if '=' in v))
        else:
            break
    assert f == ['READY', '65536' if n == 6 else '4096', 'stop'] and meta['slot_cache'] == '0' and (meta['batch_prefill'] == '1') and (int(meta['batch_slots']) == n), (f, meta)
    for name, mode in groups:
        key = name + '-' + mode
        assert key not in results
        tasks = d['jobs'][name]
        handles = []
        cmds = []
        for i, task in enumerate(tasks):
            send('PROMPTI ' + ','.join(map(str, task['ids'])) + '\n')
            _, f = recv()
            assert len(f) == 3 and f[0] == 'PROMPT' and (int(f[2]) == len(task['ids'])) and f[1].isdecimal() and (f[1] not in handles), f
            handles.append(f[1])
            cmds.append(f"BGEN {i} {task['limit']} #{f[1]}\n")
        rows = [dict(prompt=len(t['ids']), tokens=[], bursts=[], progress=[]) for t in tasks]
        assert len(rows) == n
        thresholds = {'together': [(0, n)], 'late': [(0, inc), (96, n)], 'rolling': [(0, inc), (24, inc + 1), (56, n - 1), (88, n)]}[mode]
        if n == 4 and mode == 'rolling':
            assert thresholds == [(0, 1), (24, 2), (56, 3), (88, 4)]
        sent = 0
        done = set()
        admitted = set()
        origin = time.monotonic_ns()
        trace.write(f'{origin} START {key}\n')

        def submit():
            nonlocal sent
            while thresholds:
                at, upto = thresholds[0]
                if at and any((i not in done and len(rows[i]['tokens']) < at for i in range(inc))):
                    return
                thresholds.pop(0)
                stamp = time.monotonic_ns() if sent else origin
                for r in rows[sent:upto]:
                    r['submit'] = (stamp - origin) / 1000000.0
                trace.write(f'{stamp} SUBMIT {key} {sent} {upto} {at}\n')
                send(''.join(cmds[sent:upto]))
                sent = upto
        submit()
        while len(done) < n:
            t, f = recv()
            ms = (t - origin) / 1000000.0
            tag = f[0]
            assert tag in ('BADM', 'BR', 'BT', 'BDONE'), f
            i = int(f[1])
            assert 0 <= i < sent and i not in done
            row = rows[i]
            if tag == 'BADM':
                assert i not in admitted and f[2:] == ['2', str(row['prompt']), '0'], f
                admitted.add(i)
                row['admit'] = ms
                continue
            assert i in admitted
            if tag == 'BR':
                pos = int(f[2])
                assert not row['tokens'] and 0 < pos < row['prompt'] and (not row['progress'] or pos > row['progress'][-1][1])
                row['progress'].append([ms, pos])
                continue
            if tag == 'BT':
                assert row['progress'][-1][1] == row['prompt'] - 1 and len(f) > 2
                row['tokens'].extend(map(int, f[2:]))
                row['bursts'].append([ms, len(f) - 2])
            else:
                assert len(f) == 7 and int(f[2]) == len(row['tokens']) and row['tokens'] and (f[3] in ('stop', 'length')), f
                row.update(end=ms, finish=f[3], accepted=int(f[5]), drafted=int(f[6]), exact=row['tokens'] == tasks[i]['expected'])
                done.add(i)
            if i < inc:
                submit()
        assert not thresholds and len(admitted) == n
        send(''.join((f'PFREE {k}\n' for k in handles)))
        trace.flush()
        results[key] = rows
        print(key, len(rows), round(ms, 2), sum((r['exact'] for r in rows)), [r['finish'] for r in rows], flush=True)
    send('QUIT\n')
    return results

def main():
    here = P(__file__).resolve().parent
    job, binary, pack, profile, folder = sys.argv[1:]
    model, suite, policy, rep = job.split('-')
    record, = (r for r in map(json.loads, (here / 'starts.jsonl').read_text().splitlines()) if r['job'] == job)
    d = json.loads(lzma.decompress((here / (model + '.json.xz')).read_bytes()))
    args = [binary, *[{'PACK': pack, 'PROFILE': profile}.get(v, v) for v in record['argv'][1:]]]
    out = P(folder)
    out.mkdir()
    with (out / 'trace').open('x') as trace, (out / 'engine.log').open('x') as log:
        with sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log) as child:
            try:
                results = run(child, d, d['groups'][suite], trace)
                if child.wait(timeout=15):
                    raise RuntimeError('Engine failed')
            finally:
                if child.poll() is None:
                    child.kill()
    (out / 'rows.json').write_text(json.dumps(results))
    assert all((r['finish'] == 'stop' and (r['exact'] or suite == 'agents') for rows in results.values() for r in rows))
if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without Python optimization.')
    main()
