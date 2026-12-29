import json, os, sys, time, subprocess as sp
from pathlib import Path


def snapshot(pid):
    p=Path('/proc')/str(pid)
    data={k:int(v) for k,v in (line.split() for line in Path('/proc/vmstat').read_text().splitlines()) if k in ('pswpin','pswpout','pgscan_direct','pgscan_kswapd','pgmajfault')}
    data['read_bytes']=int(dict(row.split(': ') for row in (p/'io').read_text().splitlines())['read_bytes'])
    data['time_ns']=time.monotonic_ns()
    data['masks']={t.name:sorted(os.sched_getaffinity(int(t.name))) for t in (p/'task').iterdir()}
    return data


def play(key,cmd):
    request=Path(sys.argv[2]).read_text().strip()
    assert len(request.split(','))==19
    caps=[64]*6+[40]*2
    if key.startswith('natural'):caps[1]=3072
    packet=''.join(f'BGEN {i} {limit} temperature=0 seed=43 {request}\n' for i,limit in enumerate(caps)).encode()
    assert len(packet)<=4096
    done=set()
    with open(key+'.out','x') as out,open(key+'.err','x') as err,sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE,stderr=err,text=True) as proc:
        try:
            for line in proc.stdout:
                out.write(line)
                parts=line.split()
                if not parts:continue
                assert parts[0]!='ERR',line
                if parts[0]=='READY':
                    p=Path('/proc')/str(proc.pid)
                    assert (p/'exe').resolve()==Path(cmd[0]) and (p/'cmdline').read_bytes().split(b'\0')==[os.fsencode(a) for a in cmd]+[b'']
                    assert (p/'cgroup').read_text()==Path('/proc/self/cgroup').read_text()
                    before=snapshot(proc.pid)
                    assert os.write(proc.stdin.fileno(),packet)==len(packet)
                if parts[0]=='BDONE':
                    slot=int(parts[1]);assert slot not in done and 0<=slot<8
                    done.add(slot)
                    if len(done)==8:
                        after=snapshot(proc.pid)
                        proc.stdin.write('QUIT\n');proc.stdin.flush();break
            assert len(done)==8 and proc.wait(timeout=12)==0
            print(json.dumps(dict(argv=cmd,before=before,after=after,exit=proc.returncode)))
        finally:
            if proc.poll() is None:proc.kill();proc.wait()

if __name__=='__main__':play(sys.argv[1],sys.argv[3:])
