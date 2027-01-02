"""Run one cold native process. The caller supplies an idle GPU and a fresh output directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def args(engine, pack, profile):
    return [str(engine), '--serve', '--model', str(pack), '--expert-profile', str(profile),
            '--resident-experts', '--expert-cache', '6300', '--adapt-swaps', '0', '--trunk', 'bf16',
            '--max-context', '8192', '--kv', 'bf16', '--prefill', '512', '--short-read', '0',
            '--batch', '4', '--spec', '3', '--suffix-draft', '0', '--prompt-cache', '0']


def cases():
    def count(start):
        return f'Write all integers from {start} through {start + 63}, separated by commas. No other text.'

    def explain(topic):
        return f'Explain {topic} to a software engineer. Write about 150 words and give a concrete example.'

    yield 'list', [count(101), count(201)]
    yield 'prose', [explain('file cache reuse'), explain('message passing')]
    yield 'mixed', [explain('queueing delays'), count(301)]
    yield 'three', [count(401), count(501), count(601)]
    yield 'one', [count(701)]


def request(slot, prompt):
    text = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]' + prompt +
            '[/INST][THINK][/THINK]').encode()
    return f'BGENT {slot} 640 temperature=0 {len(text)}\n'.encode() + text


def receive(child, log):
    while True:
        line = child.stdout.readline()
        if not line:
            raise RuntimeError('engine closed')
        stamp = time.monotonic_ns()
        fields = line.decode().split()
        if not fields or fields[0] in {'INFO', 'CONV', 'VIDEO', 'PP', 'PL', 'PT', 'RESUME', 'REUSED', 'PROGRESS'}:
            continue
        if fields[0] not in {'READY', 'T', 'DONE', 'BADM', 'BR', 'BT', 'BDONE'}:
            raise RuntimeError(line.decode())
        log.write(str(stamp) + ' ' + line.decode())
        return fields


def drive(child, log):
    assert receive(child, log) == ['READY', '8192', 'stop']
    for name, prompts in cases():
        payload = b''.join(request(i, t) for i, t in enumerate(prompts))
        log.write(f'{time.monotonic_ns()} CASE {name} {len(prompts)}\n')
        child.stdin.write(payload)
        child.stdin.flush()
        done = set()
        while len(done) < len(prompts):
            fields = receive(child, log)
            if fields[0] == 'BDONE':
                slot = int(fields[1])
                assert slot in range(len(prompts)) and slot not in done and fields[3] == 'stop', fields
                done.add(slot)
        log.flush()
    child.stdin.write(b'QUIT\n')
    child.stdin.flush()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(engine, pack, profile, out):
    out.mkdir()
    cmd = args(engine, pack, profile)
    power = subprocess.check_output(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'], text=True)
    meta = dict(gpu=power.strip(), engine=sha(engine), profile=sha(profile), pack=pack.name,
                flags=cmd[6:], started=time.time(), load=os.getloadavg(), cpus=sorted(os.sched_getaffinity(0)))
    with (out / 'stream.txt').open('x') as log, (out / 'engine.log').open('xb') as err:
        child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        try:
            drive(child, log)
            assert child.wait(timeout=20) == 0
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            child.stdin.close()
            child.stdout.close()
    lines = (out / 'engine.log').read_text().splitlines()
    markers = ['expert cache: 6300 slots', 'profile: pre-filled 6300 slots', 'resident RAM mode:', 'PCIe probe:']
    assert all(any(key in line for line in lines) for key in markers)
    assert not any('error:' in line or 'experts on SSD' in line or 'batch is off' in line for line in lines)
    meta['placement'] = [s for s in lines if any(key in s for key in markers)]
    meta['ended'] = time.time()
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 5:
        raise SystemExit('Usage: python3 pairs.py ENGINE PACK PROFILE OUT')
    run(*map(Path, sys.argv[1:]))
