import re
import subprocess as sp
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else here.parents[3]
source = root / 'src/models/qwen4exp/prefill'
compiler = sys.argv[1] if len(sys.argv) > 1 else 'c++'
text = (here / 'prefill_gather_schedule_fixture.in').read_text()
expr, = re.findall('const bool group_gather = [^;]+;', (source / 'experts.hpp').read_text())
text = text.replace('EXPR', expr)
for name, method in [('experts', 'bool execute'), ('expert_stream', 'bool start_staging'), ('expert_mmq', 'void prepare_products')]:
    body = (source / (name + '.cpp')).read_text().replace('Prefill::Run::Chunk::Experts::Group::', 'Group::')
    start = method.replace(' ', ' Group::') + '()'
    assert body.count(start) == 1
    text += '\n' + body[body.index(start):body.rindex('}  // namespace halo::prefill')]

with tempfile.TemporaryDirectory(prefix='gather-schedule-') as directory:
    dest = Path(directory)
    cpp = dest / 'schedule.cpp'
    cpp.write_text(text)
    exe = dest / 'schedule'
    sp.run([compiler, '-std=c++20', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-D_GLIBCXX_ASSERTIONS',
            cpp, '-o', exe], check=True)
    for mode in ('native', 'ahead', 'unaligned', 'stream', 'q2'):
        raw = sp.check_output([exe, mode], text=True)
        lines = raw.splitlines()
        waits = [int(l.split()[1]) for l in lines if l.startswith('W ')]
        groups = [l for l in lines if l.startswith('G ')]
        print(mode, 'waits', waits, 'groups', groups, flush=True)
        if mode == 'stream':
            assert waits == [2, 5] and groups == ['G 0 3', 'G 3 2']
            assert [l for l in lines if l.startswith(('U ', 'B '))] == ['U 2', 'U 3', 'B 4', 'U 5', 'B 6']
        elif mode == 'ahead':
            assert waits == [39] and groups == ['G 0 3']
            assert lines[-3:] == ['U 33', 'M 33 33', 'M 39 33']
        elif mode == 'q2':
            assert not groups and waits == [j % 32 for j in range(48)]
            assert [l for l in lines if l.startswith('Q ')] == [f'Q {j}' for j in range(49)]
        else:
            assert waits == [12, 28, 12, 13], 'one wait per flush on the last issued copy'
            assert [l for l in lines if l.startswith('U ')] == ['U 33', 'U 28', 'U 12', 'U 13']
            assert [l for l in lines if l.startswith('R ')] == ['R 33'] * 13 + ['R 28']
            if mode == 'native':
                assert groups == ['G 0 16'] * 3 + ['G 0 1']
            else:
                assert not groups and [l for l in lines if l.startswith('I ')] == [f'I {j}' for j in range(49)]
    # A pruned pack has fewer experts than the mapped bounds table was sized for. The relative offsets must
    # fit 2*(E + E/16 + 2) ints and end at the layer's rows.
    fields = sp.check_output([exe, 'pruned'], text=True).split()
    assert fields[0] == 'P' and len(fields) == 3
    size, last = int(fields[1]), int(fields[2])
    assert size <= 2 * (10 + 10 // 16 + 2), f'bounds table size {size} exceeds the pruned allocation'
    assert last == 40, f'the last group offset is {last}, expected 40'
    print('pruned bounds', size, last, flush=True)
