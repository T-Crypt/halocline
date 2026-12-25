"""Run the pinned benchmark. Sample the host and the benchmark's engine at request boundaries."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from bench import snapshot


def observe(parent, engine):
    counters = snapshot()
    proc = Path('/proc') / str(parent)
    children = (proc / 'task' / str(parent) / 'children').read_text().split()
    matches = [proc.parent / pid for pid in children if (proc.parent / pid / 'exe').resolve() == engine]
    child, = matches
    assert (child / 'cmdline').read_bytes().split(b'\0')[0] == os.fsencode(engine)
    stats = (child / 'stat').read_text().rsplit(') ', 1)[1].split()
    counters['pid'] = int(child.name)
    counters['start_ticks'] = int(stats[19])
    counters['engine_majflt'] = int(stats[9])
    counters['engine_read_bytes'] = int(next(x.split()[1] for x in (child / 'io').read_text().splitlines()
                                             if x.startswith('read_bytes:')))
    counters['allowed'] = sorted(os.sched_getaffinity(0))
    counters['threads'] = {}
    counters['exited'] = []
    for thread in (child / 'task').iterdir():
        try:
            stat = (thread / 'stat').read_text().rsplit(') ', 1)[1].split()
            sched = dict(line.split(':', 1) for line in (thread / 'sched').read_text().splitlines() if ':' in line)
            sched = {key.strip(): value.strip() for key, value in sched.items()}
            counters['threads'][thread.name] = dict(start=int(stat[19]), last_cpu=int(stat[36]),
                switches=int(sched['nr_involuntary_switches']), migrations=int(sched['se.nr_migrations']),
                mask=sorted(os.sched_getaffinity(int(thread.name))),
                schedstat=list(map(int, (thread / 'schedstat').read_text().split())))
        except (FileNotFoundError, ProcessLookupError):
            if thread.exists() or child.name == thread.name:
                raise
            counters['exited'].append(thread.name)
    assert child.name in counters['threads']
    counters['memory'] = {line.split(':')[0]: int(line.split()[1]) for line in (child / 'status').read_text().splitlines()
                          if line.startswith(('VmLck:', 'VmPin:', 'RssAnon:', 'RssFile:', 'VmSwap:'))}
    nodes = {}
    for line in (child / 'numa_maps').read_text().splitlines():
        for key, count in re.findall(r' (N[0-9]+)=([0-9]+)', line):
            nodes[key] = nodes.get(key, 0) + int(count)
    assert nodes and counters['threads']
    counters['pages'] = nodes
    return counters


def event(line):
    if line.startswith('halocline-bench: engine ready in '):
        return 'ready'
    match = re.match(r'^  run 1 (conv|struct|prose)\s+', line)
    return match[1] if match else None


def run(out, cmd):
    assert Path(cmd[0]).name == 'halocline-bench' and cmd[1] == '--engine'
    assert cmd[cmd.index('--logs') + 1] == str(out)
    engine = Path(cmd[2])
    gpu = sp.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks_event_reasons.active',
                           '--format=csv,noheader,nounits'], text=True).strip().split(', ')
    assert float(gpu[0]) == 450 and not (int(gpu[1], 16) & 0xcc)
    print('gpu', gpu, 'command', cmd, flush=True)
    with (out / 'result.json').open('xb') as f, (out / 'stderr').open('xb') as err, (out / 'phases.jsonl').open('x') as phases:
        before = snapshot()
        assert before['available_kib'] >= 52 * 1048576
        with sp.Popen(cmd, stdout=f, stderr=sp.PIPE) as child:
            for line in child.stderr:
                label = event(line.decode())
                if label:
                    print(json.dumps([label, observe(child.pid, engine)]), file=phases, flush=True)
                err.write(line)
            code = child.wait()
        after = snapshot()
    print('host', before, after, flush=True)
    assert code == 0, code
    j = json.loads((out / 'result.json').read_text())
    print(j['engine_info'], [row['test'] for row in j['results']])
    assert j['power_limit'] == '450 W' and (out / 'draft.log').stat().st_size > 0


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:])
