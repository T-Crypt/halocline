"""Compare the two committed Dm layouts without a CUDA runtime or a pack."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

OWNER = Path(__file__).resolve().parent
ROOT = OWNER.parents[2]
ARMS = {'base': '93fa64f4fbb897049e1126c33fff22696a6f6ce6',
        'head': '584900df4928e058adb95c4a0ddc6d2f71c630d7'}
P = 'src/models/qwen4exp/prefill/'
I = 'include/halo/models/qwen4exp/'
LAYOUT = P + 'layout.cpp'
TEST = 'tests/models/qwen4exp/prefill/prefill_layout_test.cpp'
FILES = (LAYOUT, P + 'layout.hpp', P + 'common.hpp', P + 'state.hpp', I + 'decode/layout.hpp',
         I + 'kernels/dims.hpp', I + 'kernels/qsa.hpp', 'src/models/qwen4exp/meta.hpp', TEST)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def inputs(arm):
    pin = ARMS[arm]

    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args])

    require(git('rev-parse', '--show-toplevel').decode().strip() == str(ROOT), 'wrong root')
    require(git('rev-parse', pin + '^{commit}').decode().strip() == pin, 'wrong revision')
    result = {}
    for path in FILES:
        data = git('show', pin + ':' + path)
        result[path] = data.decode('utf-8')
        print(arm, pin, path, hashlib.sha256(data).hexdigest(), flush=True)
    return result


def once(text, anchor):
    require(text.count(anchor) == 1, 'nonunique or absent: ' + anchor)
    return text.index(anchor)


def span(text, first, stop):
    start = once(text, first)
    end = once(text, stop)
    require(start < end, first)
    return text[start:end]


def chunks(src):
    matches = re.findall(r'for \(int64_t T : \{([0-9, ]+)\}\)', src[TEST])
    require(len(matches) == 1, 'chunk list')
    values = tuple(int(item) for item in matches[0].split(','))
    require(values == tuple(sorted(set(values))) and values[0] == 1 and values[-1] == 32768, 'chunk limits')
    return values


def translation(src, arm):
    layout = src[LAYOUT]
    body = span(layout, 'namespace halo::prefill {\nusing namespace detail;', 'bool Prefill::relayout(')
    once(body, 'bool Prefill::carve(size_t T, void* alloc) {')
    once(body, 'uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused) {')
    once(body, 'm.Dm = c.take<float>(T * K * N, ok);')
    require(body.endswith('    m.T = (int64_t) T;\n    return ok;\n}\n\n'), 'truncated carve')
    if arm == 'base':
        once(body, 'm.logits = c.take<float>(T * m.g->n_expert, ok);')
        require('take_projections(' not in body, 'base alias')
    else:
        once(body, 'early.cap = T * (K - 1) * N * sizeof(float);')
        once(body, 'const auto p = take_projections(early, T, g.n_expert, ok);')
        once(body, 'if (c.used != moe) return false;')
    state = src[P + 'state.hpp']
    dims = src[I + 'kernels/dims.hpp']
    dims_start = once(dims, 'namespace halo::kernels::qwen4exp_dims {')
    pieces = {
        'DIMS': dims[dims_start:],
        'GEOMETRY': span(src[I + 'decode/layout.hpp'], 'struct ModelGeometry {', '/// True for the full-attention layers.'),
        'A3B': span(src['src/models/qwen4exp/meta.hpp'], 'inline core::ModelGeometry a3b_geometry()', 'inline bool is_a3b_shape('),
        'QSA': span(src[I + 'kernels/qsa.hpp'], 'struct QsaShapes {', '/// THE PER-TOKEN VALUES EVERY QSA KERNEL NEEDS'),
        'COMMON': span(src[P + 'common.hpp'], 'inline int64_t N = 2560,', 'inline double ms_since('),
        'ALLOC': span(src[P + 'layout.hpp'], 'struct Alloc {', 'constexpr size_t al256('),
        'BUFFERS': span(state, '    std::vector<void*> owned;', '    std::vector<int32_t> ids_host,'),
        'PRODUCTION': body,
        'CHUNKS': ','.join(str(t) for t in chunks(src)),
        'HEAD': 'constexpr bool head_arm = ' + ('true' if arm == 'head' else 'false') + ';',
    }
    template = (OWNER / 'front_control.cpp.in').read_text()
    result = template
    for key, value in pieces.items():
        token = '@@' + key + '@@'
        once(result, token)
        require(value and value not in result, key)
        before = result
        result = before.replace(token, value, 1)
        at = before.index(token)
        require(once(result, value) == at and result.replace(value, token, 1) == before, 'splice ' + key)
    require('@@' not in result and result.count(body) == 1, 'incomplete source binding')
    return result.encode()


def main(out):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'hide CUDA devices')
    sources = {arm: inputs(arm) for arm in ARMS}
    require([p for p in FILES if sources['base'][p] != sources['head'][p]] == [LAYOUT], 'binding drift')
    units = {arm: translation(src, arm) for arm, src in sources.items()}
    expected = [(shape, t) for shape in ('FlashNext', 'A3B') for t in chunks(sources['head'])]
    env = dict(os.environ, TMPDIR=str(out))
    for arm, unit in units.items():
        cmd = ['/usr/bin/g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', '-pedantic-errors',
               '-x', 'c++', '-', '-o', arm]
        print(cmd, hashlib.sha256(unit).hexdigest(), flush=True)
        subprocess.run(cmd, input=unit, check=True, env=env, cwd=out)
    records = {}
    for arm in ARMS:
        run = subprocess.run([str(out / arm)], stdout=subprocess.PIPE, text=True, env=env)
        print(run.stdout, end='', flush=True)
        run.check_returncode()
        rows = []
        for line in run.stdout.splitlines():
            fields = line.split()
            require(len(fields) == 14 and fields[0] == arm, 'row: ' + line)
            rows.append((fields[1], *map(int, fields[2:])))
        require([(r[0], r[1]) for r in rows] == expected, 'shape/chunk membership')
        records[arm] = rows
    for old, new in zip(records['base'], records['head'], strict=True):
        # shape T NE FF N K moe Dm logits gate up hidden shared (byte offsets from region)
        require(old[:6] == new[:6], 'geometry mismatch')
        shape, t, ne, ff, n, k = new[:6]
        def padded(payload):
            return ((payload + 255) // 256 + 1) * 256
        sizes = [padded(t * width) for width in (4 * ne, 4 * ff, 4 * ff, 2 * ff)]
        require(old[6] - new[6] == sum(sizes), 'MoE count delta')
        require(old[7] - new[7] == sizes[0] and old[12] - new[12] == sum(sizes), 'offset delta')
        require(old[8] == 0 and old[8] != old[7], 'base must fail front equality')
        require(new[8] == new[7] and new[11] + sizes[-1] <= new[7] + 4*t*(k-1)*n, 'front bound')
        print('comparison', shape, t, 'base_front=false head_front=true moe_delta=', old[6] - new[6])
    print('compared', len(expected), 'pairs; head exact-fit and over-cap guards passed for both geometries')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        main(Path(directory))
