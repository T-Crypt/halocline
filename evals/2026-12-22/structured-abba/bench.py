"""Record a fresh halocline-bench arm and passive host counters under an exclusive lease."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time


def snapshot():
    keys = {'pswpin', 'pswpout', 'pgmajfault', 'pgscan_direct', 'pgscan_kswapd'}
    values = {k: int(v) for k, v in map(str.split, Path('/proc/vmstat').read_text().splitlines()) if k in keys}
    assert set(values) == keys
    values['available_kib'] = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                                       if s.startswith('MemAvailable:')))
    values['time'] = time.time()
    values['load'] = os.getloadavg()
    return values


def run(out, cmd):
    assert Path(cmd[0]).name == 'halocline-bench' and cmd[1] == '--engine'
    assert cmd[cmd.index('--logs') + 1] == str(out)
    gpu = sp.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks_event_reasons.active',
                           '--format=csv,noheader,nounits'], text=True).strip().split(', ')
    assert float(gpu[0]) == 450 and not (int(gpu[1], 16) & 0xcc)
    print('gpu', gpu, 'command', cmd, flush=True)
    with (out / 'result.json').open('xb') as f, (out / 'bench.err').open('xb') as err:
        before = snapshot()
        assert before['available_kib'] >= 52 * 1048576
        r = sp.run(cmd, stdout=f, stderr=err)
        after = snapshot()
    print('host', before, after, flush=True)
    r.check_returncode()
    j = json.loads((out / 'result.json').read_text())
    print(j['engine_info'], [row['test'] for row in j['results']])
    assert j['power_limit'] == '450 W' and (out / 'draft.log').stat().st_size > 0


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:])
