"""Check the native logs after stream.py. Run in the extracted results directory."""
import gzip
from pathlib import Path
from statistics import mean, median


def score(path):
    stdout = [s.split() for s in (path / 'engine.stdout').read_text().splitlines() if s.strip()]
    info = dict(w.split('=', 1) for line in stdout if line[0] == 'INFO' for w in line[1:] if '=' in w)
    assert [info[k] for k in ('context', 'kv_resident', 'kv', 'expert_slots', 'spill_experts', 'pcie_frac', 'mtp_max')] == [
        '262144', '20480', 'int8', '6411', '2861', '0.55', '0']
    log_path = path / 'engine.log'
    log = (gzip.open(log_path.with_suffix('.log.gz'), 'rt').read() if not log_path.exists() else log_path.read_text())
    assert 'KV streaming: 20480 of 262144' in log and 'RAM budget 35.00 GiB' in log
    assert '0 exchanged with the VRAM tier' in log
    assert [int(s[1]) for s in stdout if s[0] == 'PP'] == list(range(4096, 65537, 4096)) + [66627, 66633]
    tokens = [int(s[1]) for s in stdout if s[0] == 'T']
    done, = [s for s in stdout if s[0] == 'DONE']
    assert len(done) == 16 and done[2] == '66634' and done[5:9] == ['stop', '0', '0', '0']
    draft = [s.split() for s in (path / 'draft.log').read_text().splitlines() if s.strip()]
    assert draft[0] == ['R', 'temp=0.6', 'S=1']
    windows = draft[1:]
    assert len(windows) == len(tokens) == int(done[1]) > 0
    assert all(s[:4] == ['W', '1', '0', '0'] and len(s) == 8 for s in windows)
    verify = [float(s[5]) for s in windows]
    elapsed = float(done[4]) / len(windows)
    stats = [66634000 / float(done[3]), elapsed, 1000 / elapsed, mean(verify), median(verify)]
    print(path, *('%.5f' % x for x in stats), info['arena_mib'])
    return (tokens, done[9:13]), stats


print('arm prompt_tok/s ms/window passes/s verify_mean_ms verify_median_ms host_arena_MiB')
results = [score(Path(k)) for k in ('A1', 'B1', 'B2', 'A2')]
assert all(x == results[0][0] for x, _ in results)
ids, hits = results[0][0]
print('identical IDs, unique IDs, hits/lookups/RAM/file:', len(ids), len(set(ids)), *hits)
for name, values in zip(('prefill', 'decode'), zip(*(r[1] for r in results))):
    a1, b1, b2, a2 = values
    a, b = mean([a1, a2]), mean([b1, b2])
    print(name, 'A %.5f B %.5f delta %.5f control span %.5f' % (a, b, b - a, abs(a1 - a2)))
