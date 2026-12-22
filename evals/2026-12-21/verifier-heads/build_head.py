"""Build a diagnostic from a Release Ninja checkout. Do not modify its engine or model file."""
import hashlib
from pathlib import Path
import shlex
import subprocess as sp
import sys

root, out, name = sys.argv[1:]
root, out = Path(root).resolve(), Path(out).resolve()
assert name in ('baseEXACT', 'newEXACT', 'basePROXY', 'newPROXY')
exact = name.endswith('EXACT')
build = root / 'build'
cache = (build / 'CMakeCache.txt').read_text().splitlines()
assert 'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(root) in cache and 'CMAKE_BUILD_TYPE:STRING=Release' in cache
lines = sp.check_output(['ninja', '-t', 'commands', 'bin/halocline'], cwd=build, text=True).splitlines()
work = out / (name + '.inputs')
work.mkdir(parents=True)
exe = out / name
assert not exe.exists()
objects = []


def run(args):
    print(shlex.join(args), flush=True)
    p = sp.run(args, cwd=build, text=True, capture_output=True)
    print(p.stdout, p.stderr)
    p.check_returncode()
    assert not p.stderr and 'warning' not in p.stdout.lower()


def change(path, old, new, prefix=''):
    unit = root / 'src/models/qwen4exp/decode' / path
    original = unit.read_text()
    assert original.count(old) == 1 and new not in original
    probe = work / unit.name
    probe.write_text(prefix + original.replace(old, new))
    cc, = [shlex.split(x) for x in lines if x.endswith(' -c ' + str(unit))]
    obj = work / (unit.name + '.o')
    run(cc[:cc.index('-MD')] + ['-Werror', '-iquote', str(unit.parent), '-c', str(probe), '-o', str(obj)])
    objects.append(str(obj))
    for p in (unit, probe, obj):
        print(p, hashlib.sha256(p.read_bytes()).hexdigest())


anchor = '    if (!dm_init(err)) return false;'
change('verify/lifecycle.cpp', anchor, anchor + '''
    if (!head_ || !head_->loaded() || head_->type() != 14 || !staging_ || !head_logits_) return false;
    halo::log::info("halo verify", "head proxy=%d logits=%s ple=%d", int(head_->vproxy() != nullptr),
                    head_logits_ == reinterpret_cast<float*>(staging_) ? "staging" : "separate", int(ple_on));
    halo::log::info("halo verify", "q6 weights=%d vhead=%d vocab=%lld", int(head_->weights() != nullptr),
                    int(vhead_scratch_ != nullptr), (long long)n_vocab_);''')
if exact:
    src = root / 'src/models/qwen4exp/decode/native_head.cpp'
    text = src.read_text()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == 'ce00b167f2ad15de0d0d8532c4e631833137304227a021a00b9af8218f73b5f3'
    a = text.index("        // the verify head's 2-bit copy")
    b = text.index('        return true;', a)
    change('native_head.cpp', text[a:b], '        if (type_ != 14 || !weights_ || vproxy_) return false;\n')
    prefix = Path(__file__).with_name('snapshot.inc').read_text() + '\n'
    line = '    gm.mark(3);'
    change('verify/execution.cpp', line, '''    if (out && !snapshot("solo", head_logits_, T, n_vocab_, h_tok_, out, pos0, nullptr, nullptr, nullptr, 1)) {
        err = "solo head snapshot failed";
        return false;
    }
''' + line, prefix)
    line = '    for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];'
    change('verify/batch_execution.cpp', line, line + '''
    if (!snapshot("batch", head_logits_, R, n_vocab_, tokens, out, 0, rows, lens, pos, S)) {
        err = "batch head snapshot failed";
        return false;
    }''', prefix)
ld = shlex.split(lines[-1])
assert ld[:2] == [':', '&&'] and ld[-2:] == ['&&', ':']
ld = [x for x in ld[2:-2] if not x.startswith('-Wl,--dependency-file=')]
i = ld.index('-o') + 1
print('link', build, ld[i], (build / ld[i]).resolve())
assert ld[i] == 'bin/halocline' and (build / ld[i]).is_file()
ld[i] = str(exe)
ld[i-1:i-1] = objects
run(ld)
print(exe, hashlib.sha256(exe.read_bytes()).hexdigest())
