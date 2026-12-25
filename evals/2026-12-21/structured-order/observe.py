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
