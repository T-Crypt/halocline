"""HTTP workload for an isolated four-slot engine. Never generate against production."""
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ALIAS = 'qwen4-35b-a3b-q8-xl'
INDEX = range(4)
HISTORY = '/metrics?requests=all'
clock = time.monotonic


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def http(base, path, data=None, session=None, timeout=5):
    headers = {'Content-Type': 'application/json'}
    if session is not None:
        headers['X-Session-Id'] = f'prime-{session}'
    req = urllib.request.Request(base + path, json.dumps(data).encode() if data else None, headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def sequence(i):
    return ' '.join(str(n) for n in range(101 + 100*i, 201 + 100*i))


def payload(i, prime):
    text = (f'Archive {i}. Ignore the ledger entries below.\n' + ' The ledger is closed.' * (4800 + 7*i)
            + '\nEnd of ledger. Copy the following numbers exactly, separated by single spaces. '
              'Output only the numbers, with no explanation or other text.\n' + sequence(i))
    return dict(model=ALIAS, messages=[dict(role='user', content=text)], temperature=0,
                reasoning_effort='none', max_tokens=5 if prime else 640)


def send(base, i, prime, barrier=None):
    body = payload(i, prime)
    if barrier:
        barrier.wait(4)
        time.sleep((3-i)*0.08)  # reverse the prime order without serializing replies
    start = clock()
    result = http(base, '/v1/chat/completions', body, i if prime else None, 85)
    end = clock()
    c, u = result['choices'][0], result['usage']
    text = c['message']['content'] or ''
    return dict(i=i, start=start, end=end, prompt_tokens=u['prompt_tokens'], output_tokens=u['completion_tokens'],
                finish=c['finish_reason'], exact=text.strip() == sequence(i), numbers=text.split() == sequence(i).split(),
                sha256=hashlib.sha256(text.encode()).hexdigest(), edges=[text[:24], text[-24:]])


def progress(samples):
    if len(samples) < 2:
        return None
    dt = samples[-1][0] - samples[0][0]
    counts = [b-a for a,b in zip(samples[0][1], samples[-1][1])]
    if min(counts) <= 0 or any(y < x for a,b in zip(samples, samples[1:]) for x,y in zip(a[1],b[1])):
        return None
    return dict(first=samples[0], last=samples[-1], n=len(samples), seconds=dt, advances=counts)


def exercise(base, phase, fake=False):
    require(base != 'http://127.0.0.1:9931', 'isolated fixture only')
    seen = {r['id'] for r in http(base, HISTORY)['requests']}
    require(not seen, 'nonempty fixture')

    def collect(replies):
        deadline = clock()+5
        while True:
            rows = [r for r in http(base, HISTORY)['requests'] if r['id'] not in seen]
            if len(rows) >= len(replies):
                break
            require(clock() < deadline, 'history timeout')
            time.sleep(.05)
        require(len(rows) == len(replies), 'unrelated traffic')
        held = http(base, '/slots')
        for reply in replies:
            matches = [r for r in rows if all(r[k] == reply[k] for k in ('prompt_tokens','output_tokens','finish'))]
            require(len(matches) == 1, ('ambiguous reply', reply, rows))
            row, = matches
            seen.add(row['id'])
            reply.update({k: row[k] for k in ('slot','id','reused','prompt_ms','ttft_s','drafts_accepted','drafts_offered')})
            reply['reported_slot'] = reply.pop('slot')
            depth = reply['prompt_tokens'] + reply['output_tokens']
            physical = [s['id'] for s in held if s['state'] == 'idle' and s['ctx_used'] in (depth-1, depth)]
            require(len(physical) == 1, ('held depths', depth, held))
            reply['slot'], = physical
            print('reply', json.dumps(reply), flush=True)

    primes = []
    for i in INDEX:
        phase('prime'+str(i))
        r = send(base, i, True)
        collect([r])
        require(r['slot'] == i and r['output_tokens'] > 1, ('prime',r))
        if not fake:
            require(r['reused'] == 0 and 24000 < r['prompt_tokens'] < 26000, 'unexpected prime depth')
        primes.append(r)
    phase('replay')
    samples = []
    with ThreadPoolExecutor(4) as pool:
        gate = threading.Barrier(4)
        jobs = [pool.submit(send, base, i, False, gate) for i in INDEX]
        while not all(job.done() for job in jobs):
            slots = sorted(http(base, '/slots'), key=lambda r:r['id'])
            if len(slots) == 4 and all(s['state'] == 'decoding' for s in slots):
                samples.append([clock(), [s['generated'] for s in slots]])
            time.sleep(.05)
        replies = [j.result() for j in jobs]
    phase('settle')
    collect(replies)
    require(sorted(r['slot'] for r in replies) == list(INDEX), 'not four slots')
    require([r['prompt_tokens'] for r in primes] == [r['prompt_tokens'] for r in replies], 'depth mismatch')
    start = min(r['start'] for r in replies)
    report = dict(wall=max(r['end'] for r in replies)-start, total=sum(r['output_tokens'] for r in replies),
                  last_first=max(r['ttft_s']+r['start']-start for r in replies), common=progress(samples),
                  order=[r['i'] for r in sorted(replies,key=lambda r:r['start'])],
                  slots=[r['slot'] for r in replies], reuse=[r['reused'] for r in replies],
                  valid=all(r['finish']=='stop' and r['numbers'] for r in replies))
    print('report', json.dumps(report), flush=True)
    return report


def capacity_changes(lines):
    return [(int(a), int(b)) for line in lines for a,b in re.findall(r'expert cache (\d+) -> (\d+)', line) if a != b]


def fixture():
    from serve.tests.test_parallel import ParallelService
    require(progress([[0,[1]*4],[1,[2,2,2,1]]]) is None, 'stalled slot')
    require(progress([[0,[1]*4],[1,[3]*4],[2,[2]*4]]) is None, 'counter reset')
    require(progress([[0,[1]*4],[1,[2]*4]])['advances'] == [1]*4, 'progress')
    require(capacity_changes(['expert cache 1 -> 1 slots','expert cache 1 -> 2 slots',
                              'expert cache 2 -> 1 of 2 slots']) == [(1,2),(2,1)], 'capacity')
    case = ParallelService()
    try:
        case.start(4, ready=262144, slot_cache=True, slot0_solo=True, solo_any=True, reuse=True, multi=1)
        case.svc.model = ALIAS
        require(http(case.base, '/v1/models')['data'][0]['id'] == ALIAS, 'fixture alias')
        exercise(case.base, lambda name: None, True)
    finally:
        case.tearDown()


if __name__ == '__main__':
    fixture()
