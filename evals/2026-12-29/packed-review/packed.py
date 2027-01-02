"""Score paired Qwen prompts with the unmodified engine. Run from the PR root."""
import math
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path.cwd() / 'tools'))
import ppl_gate


def arguments(pack, base, output, sparse):
    args = ['--serve', '--model', str(pack), '--gpu', '0', '--kv', 'int8', '--max-context', '4096',
            '--batch', '2', '--prompt-cache', '1', '--spec', '5', '--ppl-base', str(base), '--ppl-out', str(output)]
    if sparse:
        args += ['--resident-experts', '--expert-cache', '6000', '--adapt-swaps', '0', '--prefill', '4096',
                 '--expert-profile', str(Path('data/profiles/qwen4exp-48x512.prof').resolve()),
                 '--suffix-draft', '0', '--pool-affinity', 'all', '--pool-workers', '12', '--short-read', '0']
    return args


def validate(rows, chunks, start, end):
    expected = ((k, pos) for k in range(start, end) for pos in range(256, 511))
    with ppl_gate.open_rows(str(rows)) as data:
        for (k, pos), line in zip(expected, data, strict=True):
            row = line.split()
            assert len(row) == 10 and all(math.isfinite(float(x)) for x in row)
            assert tuple(map(int, row[:3])) == (k, pos, chunks[k][pos + 1])
            same, top, ref = map(int, row[6:9])
            assert 0 <= top < 248320 and 0 <= ref < 248320 and same == int(top == ref)


def score(child, log, chunks, start, end):
    def send(command):
        child.stdin.write(command + '\n')
        child.stdin.flush()

    def read():
        for line in child.stdout:
            log.write(line)
            fields = line.split()
            if fields and fields[0] in ('ERR', 'BERR'):
                raise RuntimeError(line)
            if fields:
                return fields
        raise EOFError('engine stopped')

    info = {}
    while True:
        f = read()
        if f[0] == 'INFO':
            info.update(word.split('=', 1) for word in f[1:] if '=' in word)
        if f[0] == 'READY':
            break
    assert f[1:] == ['4096', 'stop'] and info['batch_slots'] == '2' and info['batch_prefill'] == '1'

    def hold(k):
        handles = []
        for chunk in chunks[k:k+2]:
            send('PROMPTI ' + ','.join(map(str, chunk[:256])))
            tag, handle, length = read()
            assert tag == 'PROMPT' and length == '256' and handle not in handles
            handles.append(handle)
        return handles

    def pair(handles):
        # BGEN reads 255 rows and feeds token 255 to the first batch window. The pick is not in the cache.
        return '\n'.join(f'BGEN {i} 1 #{handle}' for i, handle in enumerate(handles))

    handles = hold(start)
    send(pair(handles))
    for k in range(start, end, 2):
        admitted, progress, picked, done = set(), set(), set(), set()
        headers = []
        while len(done) != 2:
            f = read()
            tag = f[0]
            if tag in ('PT', 'RESUME'):
                assert not progress and f[1:] == (['256', '1', '256', '1'] if tag == 'PT' else ['0'])
                headers.append(tag)
                continue
            slot = int(f[1])
            assert slot in (0, 1)
            if tag == 'BADM':
                assert headers == ['PT', 'RESUME']
                headers.clear()
                assert slot not in admitted and f[2:] == ['2', '256', '0']
                admitted.add(slot)
            elif tag == 'BR':
                assert len(admitted) == 2 and slot not in progress and f[2] == '255'
                progress.add(slot)
            elif tag == 'BT':
                assert len(progress) == 2 and slot not in picked and len(f) == 3
                picked.add(slot)
            else:
                assert tag == 'BDONE' and slot in picked and slot not in done
                assert f[2] == '1' and f[3] in ('length', 'stop')
                done.add(slot)
        following = hold(k + 2) if k + 2 < end else []
        for slot, handle in enumerate(handles):
            index = k + slot
            tokens = chunks[index]
            request = f'SGEN {slot} 255 ppl={index} ppl_t=3 #{handle}+{tokens[256]}'
            if slot == 1 and following:
                # The reader queues lines separately. Let it queue both BGENs while this SGEN runs.
                request += '\n' + pair(following)
            send(request)
            out, reuse = [], []
            while True:
                f = read()
                if f[0] == 'PT':
                    assert f[1:] == ['257', '255', '257', '255']
                    reuse.append(f[0])
                elif f[0] in ('RESUME', 'REUSED'):
                    assert f[1:] == ['256']
                    reuse.append(f[0])
                elif f[0] == 'T':
                    out.append(int(f[1]))
                else:
                    assert f[0] == 'DONE' and f[1:3] == ['255', '257'] and f[5] == 'length'
                    assert f[8] == '256' and f[14] == '1' and int(f[12]) == 0
                    break
            assert reuse == ['PT', 'RESUME', 'REUSED'] and out == list(tokens[257:])
            send('PFREE ' + handle)
        handles = following
        log.flush()
    send('QUIT')


def main():
    engine, model, pack, base, path, lo, hi = sys.argv[1:]
    assert __debug__ and model in ('dense', 'sparse')
    start, end = int(lo), int(hi)
    assert 0 <= start < end <= 100 and start % 2 == end % 2 == 0
    n, v, count, offset, chunks = ppl_gate.read_base(base)
    assert (n, v, count, offset) == (512, 248320, 100, 256)
    folder = Path(path)
    folder.mkdir()
    rows = folder / 'rows.tsv'
    args = arguments(pack, base, rows, model == 'sparse')
    with (folder / 'engine.log').open('x') as log, (folder / 'protocol.txt').open('x') as raw:
        with subprocess.Popen([engine, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, text=True) as child:
            try:
                score(child, raw, chunks, start, end)
                assert child.wait(timeout=20) == 0
            finally:
                if child.poll() is None:
                    child.kill()
    engine_log = (folder / 'engine.log').read_text()
    assert 'prompt kept the ids of' not in engine_log
    passes = re.findall(r'halo batch: prefill (\d+) slots, (\d+) rows', engine_log)
    assert passes == [('2', '510')] * ((end - start) // 2), passes
    validate(rows, chunks, start, end)
    print(model, start, end, len(passes), 'packed pairs', (end - start) * 255, 'scored rows')


if __name__ == '__main__':
    main()
