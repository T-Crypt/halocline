"""Check the two head configurations separately against their controls from the extracted record."""
import hashlib
import json
from pathlib import Path
import re

job = json.loads(Path('job.json').read_text())
assert job['parts'] == [['PA', 'PB'], ['EA', 'EB']]
forms = {'PA': ('PROXYREF', 'proxy'), 'PB': ('PROXYNEW', 'proxy'), 'EA': ('REF', 'exact-control'), 'EB': ('NEW', 'no-proxy')}
results, traces = {}, {}
settings = []
print('RTX 4090, 450 W. A control, B candidate. P proxy, E exact Q6_K.')
for part in job['parts']:
    lease = Path(part[0] + '.lease').read_text()
    assert lease.count('status=0/SUCCESS') == lease.count('released ActiveState=inactive') == 1
    assert re.findall(r'^([EP][AB]) 0 ', lease, re.M) == part and lease.count('Gen1 x16') == 2
    assert set(re.findall(r'^NRestarts=(\d+)', lease, re.M)) == {'0'}
    for key in part:
        root = Path(key)
        report = json.loads((root/'report.json').read_text())
        arm, form = forms[key]
        cmd = report['command']
        assert cmd[0] == job['pair'][arm] and job['commands'][key]['argv'][6:] == cmd
        assert report['pack']['path'] == job['model']['path'] and report['expected_head'] == form
        assert report['pack']['output_type_id'] == 14 and report['pack']['output_shape'] == [2560, 248320]
        assert (root/'exit').read_text() == '0\n' and report['engine_rc'] == 0 and not report['problems']
        assert (root/'log').read_text().splitlines().count('RESULT: PASS') == 1
        log = (root/'verifier_staging_card.log').read_text().splitlines()
        proxy = int(key[0] == 'P')
        storage = 'staging' if key == 'EB' else 'separate'
        markers = [l for l in log if l.startswith('halo verify: head proxy=')]
        assert markers == [f'halo verify: head proxy={proxy} logits={storage} ple=1']
        assert [l for l in log if l.startswith('halo verify: q6 ')] == [f'halo verify: q6 weights=1 vhead={proxy} vocab=248320']
        info, ev = report['info'], report['evidence']
        settings.append((cmd[1:], [info[k] for k in ('spec','context','kv','batch_slots','slot0_solo','pcie_frac','expert_slots')]))
        assert settings[-1][1][:5] == ['8', '8192', 'fp16', '2', '1'] and info['lookup'] == '0'
        assert int(info['expert_slots']) == ev['expert_cache_slots'] == ev['prefilled_slots'] > 0
        assert ev['ple_rows'] > 0 and ev['batch_admitted_slots'] == [0,1]
        assert report['prompts'] == ['prose', 'conv'] and report['tokens'] == 16
        assert set(report['batch']) == set(report['batch_done']) == {'0', '1'}
        assert len(ev['solo_decode_timing']) == 2 and all(v['cpu_experts'] > 0 and v['avg_t'] > 1 for v in ev['solo_decode_timing'])
        for slot, name in enumerate(report['prompts']):
            ids = report['solo'][name]
            done = report['solo_done'][name]
            assert ids == report['batch'][str(slot)] and len(ids) == done['generated'] == 16 and len(set(ids)) > 4
            assert done['finish'] == 'length' and done['draft_offered'] > 0 and done['hits'] < done['lookups']
            assert report['batch_done'][str(slot)].split()[:4] == ['BDONE', str(slot), '16', 'length']
        summary, = ev['batch_summaries']
        batch, = ev['batch_spec']
        assert batch['slots_per_window'] > 1 and batch['drafts_offered'] > 0 and summary['cpu_experts'] > 0
        print(key, markers[0], 'GPU slots', info['expert_slots'], 'solo CPU experts',
              [v['cpu_experts'] for v in ev['solo_decode_timing']], 'batch CPU experts', summary['cpu_experts'],
              'slots/window', batch['slots_per_window'], '16 picks per prompt match solo')
        results[key] = report['solo']
        if not proxy:
            rows = [line.split() for line in (root/'rows.tsv').read_text().splitlines()]
            assert [r[:-1] for r in rows] == [l.split()[1:] for l in log if l.startswith('ROW ')]
            assert all(len(r) == 9 and re.fullmatch('[a-f0-9]{64}',r[-1]) for r in rows)
            index, counts, dual = 0, {'solo': 0, 'batch': 0}, 0
            while index < len(rows):
                mode, width, _, segments = rows[index][:4]
                group = rows[index:index+int(width)]
                assert 1 <= int(width) <= 8 and [int(r[2]) for r in group] == list(range(int(width)))
                assert all(r[0] == mode and r[1] == width and r[3] == segments for r in group)
                slots = {int(r[4]) for r in group}
                assert slots <= {0,1} and len(slots) == int(segments)
                dual += int(mode == 'batch' and len(slots) == 2)
                counts[mode] += 1
                index += int(width)
            assert counts['solo'] >= sum(x['windows'] for x in ev['solo_decode_timing'])
            assert counts['batch'] == summary['windows'] and dual > 0
            print(key, 'windows', counts, 'two-slot windows', dual, 'rows',
                  {m: sum(r[0] == m for r in rows) for m in counts}, 'full rows', len(rows), 'values', 248320*len(rows))
            traces[key] = rows
assert all(x == settings[0] for x in settings)
for head in ('P','E'):
    assert results[head+'A'] == results[head+'B']
    print(head, 'control and candidate picks match:', results[head+'A'])
assert results['EA'] == results['PA']
a, b = traces['EA'], traces['EB']
assert a == b
print('Row keys, picks and FP32 digests match across exact-head builds:', hashlib.sha256(Path('EA/rows.tsv').read_bytes()).hexdigest())
