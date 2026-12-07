#!/usr/bin/env python3
"""What the serving unit's CPU mask looks like while the engine decodes: per-CPU busy % and the engine's thread masks.

    .venv/bin/python scripts/halo_live_cpu.py

It puts a decode load on the live unit (two long chat completions), reads /proc/stat around the decode window so the
percentages are that window's, and prints /proc/<pid>/task/*/status Cpus_allowed_list for the engine's threads so a busy
core can be tied to the mask that confines it. This machine's SMT siblings are cpuN and cpuN+16, and its two L3 domains
are 0-7,16-23 and 8-15,24-31 (/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list), so the sibling column shows
what each physical core was doing. It stops nothing and changes nothing.
"""
import glob
import json
import os
import subprocess
import time
import urllib.request

BASE = 'http://127.0.0.1:9931'
PROMPT = ('Enumerate and explain, in as much detail as you can, every way a hybrid MoE decoder can place experts, '
          'and the cost of each.')
MAX_TOKENS = 1800
CONCURRENCY = 2
START_WAIT = 3                    # let prefill finish and the decode window start
WINDOW = 12                       # the rest of the decode window
NCPU = 32


def snapshot():
    """Busy and total jiffies per CPU, from two reads of /proc/stat."""
    out = {}
    with open('/proc/stat') as f:
        for line in f:
            if not line.startswith('cpu'):
                continue
            parts = line.split()
            vals = [int(v) for v in parts[1:]]
            busy = sum(vals[:4]) - vals[3]        # user + nice + system, less idle and iowait
            out[parts[0]] = (busy, sum(vals[:8]))
    return out


def model_id():
    with urllib.request.urlopen(BASE + '/v1/models', timeout=10) as r:
        return json.loads(r.read().decode())['data'][0]['id']


def engine_pid():
    return subprocess.run(['pgrep', '-f', 'halocline --serve'], capture_output=True,
                          text=True).stdout.split()[0]


def engine_threads(pid):
    rows = []
    for task in sorted(glob.glob(f'/proc/{pid}/task/*/status')):
        name = mask = None
        with open(task) as f:
            for ln in f:
                if ln.startswith('Name:'):
                    name = ln.split()[1]
                elif ln.startswith('Cpus_allowed_list:'):
                    mask = ln.split()[1]
        rows.append((os.path.basename(os.path.dirname(task)), name, mask))
    return rows


def unit_cpu_affinity():
    env = dict(os.environ, XDG_RUNTIME_DIR='/run/user/1000',
               DBUS_SESSION_BUS_ADDRESS='unix:path=/run/user/1000/bus')
    out = subprocess.run(['systemctl', '--user', 'show', 'halocline.service', '-p', 'CPUAffinity', '--value'],
                         capture_output=True, text=True, env=env).stdout.strip()
    return out or '(unset)'


def start_completions(model):
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': PROMPT}],
                       'max_tokens': MAX_TOKENS, 'temperature': 0, 'stream': False})
    return [subprocess.Popen(['curl', '-s', '-o', '/dev/null', '-X', 'POST', BASE + '/v1/chat/completions',
                              '-H', 'Content-Type: application/json', '--data', body])
            for _ in range(CONCURRENCY)]


def main():
    a = snapshot()
    kids = start_completions(model_id())
    time.sleep(START_WAIT)
    b = snapshot()
    time.sleep(WINDOW)
    c = snapshot()
    for k in kids:
        k.wait()

    pid = engine_pid()
    threads = engine_threads(pid)
    masks = {}
    for tid, name, mask in threads:
        masks[mask] = masks.get(mask, 0) + 1
    single = [f'tid {t} {n}' for t, n, m in threads if '-' not in m and ',' not in m]
    main_thread = [f'tid {t} {n} mask {m}' for t, n, m in threads if t == str(pid)]
    print(f'unit CPUAffinity: {unit_cpu_affinity()}   engine pid {pid}   {len(threads)} threads')
    print(f'thread mask -> count: {masks}')
    print('main thread: ' + (', '.join(main_thread) if main_thread else 'not found'))
    print('threads confined to one cpu: ' + ', '.join(single))
    print(f'\nper-CPU busy % over the {START_WAIT + WINDOW} s window two long completions spent decoding '
          f"(ccd = this core's L3 domain):")
    for cpu in range(NCPU):
        n = f'cpu{cpu}'
        first = (b[n][0] - a[n][0]) / max(1, b[n][1] - a[n][1]) * 100
        rest = (c[n][0] - b[n][0]) / max(1, c[n][1] - b[n][1]) * 100
        sib = cpu + 16 if cpu < 16 else cpu - 16
        ccd = 'ccd0' if cpu in list(range(0, 8)) + list(range(16, 24)) else 'ccd1'
        print(f'  {n:<6} {ccd}  sibling cpu{sib:<3} start {first:5.1f}%  decode window {rest:5.1f}%')


main()
