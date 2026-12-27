"""Read the retained engine transcripts without running the model."""
import json
import re
import tarfile
from pathlib import Path

from fixture import command, prompt

here = Path(__file__).resolve().parent
with tarfile.open(here / 'raw.tar.xz') as archive:
    raw = {member.name: archive.extractfile(member).read().decode() for member in archive}


def one(pattern, text):
    match, = re.findall(pattern, text, re.MULTILINE)
    return match


for run in ('parity', 'probe'):
    assert json.loads(raw[run + '/exit.json']) == 0 and 'mflashkv_kv_parity: pass' in raw[run + '/stdout']
probe = raw['probe/stdout']
append = float(one(r'^append ([\d.]+) ms$', probe))
ids = prompt(here.parents[2] / 'data/bench', 102400).strip().replace(',', ' ')
first = json.loads(raw['8192-A1/command.json'])
inputs = [first[0]] + [first[first.index(k) + 1] for k in ('--model', '--expert-profile', '--tokens-file')]
last = 0
print('Flash-Next INT8, 450 W. A: RAM, B: MFlashKV. Times include expert refill.')
print('arm       prefill_ms    tok/s   KV_GiB  loan_slots  CPU_experts  swap_in/out_pages')
for chunk in (8192, 4096):
    times = {'A': [], 'B': []}
    outputs = {}
    for arm in ('A1', 'B1', 'B2', 'A2'):
        name = f'{chunk}-{arm}'
        prefix = name + '/'
        ssd = arm[0] == 'B'
        assert json.loads(raw[prefix + 'command.json']) == command(*inputs, chunk, ssd)
        assert json.loads(raw[prefix + 'exit.json']) == 0
        before, after = [json.loads(raw[prefix + phase + '.json']) for phase in ('before', 'after')]
        assert last < before['time'] < after['time'] and before['power'] == after['power'] == 450
        last = after['time']
        swaps = [after[k] - before[k] for k in ('pswpin', 'pswpout')]
        err, out = raw[prefix + 'stderr'], raw[prefix + 'stdout']
        assert '35.00 GiB of experts in RAM (page-locked), 6411 in the GPU cache; adaptive swaps off' in err
        assert '2861 experts on SSD' in err and '-> pcie_frac 0.55' in err
        kv = one(r'KV streaming: 20480 of 106496 cells per QSA layer in VRAM, the K/V in ([\d.]+) GiB', err)
        assert kv == ('0.00' if ssd else '1.26')
        loan = one(r'prompt path borrows (\d+) cache slots', err)
        chunks, cpu = one(r'prefill 102399 tokens in (\d+) chunks, .*on the CPU (\d+)', err)
        assert int(chunks) == (102399 + chunk - 1) // chunk
        assert one(r'^prompt  : (.*)$', out) == ids
        tokens = list(map(int, one(r'^output  : (.*)$', out).split()))
        assert len(tokens) == 32 and all(0 <= t < 248320 for t in tokens)
        outputs[arm] = tokens
        ms, rate = map(float, one(r'^prefill\s+102399 tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s', out))
        assert abs(rate - 102399000 / ms) < 0.02
        times[arm[0]].append(ms)
        print(f'{name}  {ms:10.1f}  {rate:7.2f}   {kv}    {loan:>8}  {cpu:>11}  {swaps[0]}/{swaps[1]}')
    assert outputs['A1'] == outputs['A2'] and outputs['B1'] == outputs['B2']
    diff = next(((i, a, b) for i, (a, b) in enumerate(zip(outputs['A1'], outputs['B1']), 1) if a != b), None)
    print('First difference (1-based position, RAM ID, SSD ID):', diff)
    ram, ssd = (sum(times[k]) / 2000 for k in ('A', 'B'))
    read = float(one(rf'^prefix{chunk} ([\d.]+) ms$', probe))
    print(f'Mean seconds: A {ram:.3f}, B {ssd:.3f}, B-A {ssd-ram:.3f}')
    print(f'Isolated one-layer timings x 12 (s): append {12*append/1000:.3f}, prefix {12*read/1000:.3f}, sum {12*(append+read)/1000:.3f}')

print('Full-context projections, not batch runs:')
for slots in (1, 4, 8):
    ram_bytes = slots * 12 * (262144 * 1056 + 1024)
    ssd_bytes = slots * 12 * (262144 // 4) * 2 * 4096
    print(f'slots={slots}: {ram_bytes/2**30:.2f} GiB of pinned main KV or {ssd_bytes/2**30:.0f} GiB on NVMe')
