"""Supply a Release checkout, output directory and image name."""
from pathlib import Path
import sys
from relink import build, change

root, out, name = sys.argv[1:]
f = 'src/models/mistral5/model.cpp'
code = (Path(root) / f).read_text()
if name in ('before', 'probe'):
    start = '    Result prefill_chunk(const model::PrefillRequest& r) override {'
    code = change(code, start, Path(__file__).with_name('history.inc').read_text() + '\n' + start)
    done = '            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the prompt chunk failed");'
    code = change(code, done, '            if (p == 0) check_history(r.tokens + at, n);\n' + done)
    store = '            store_indexer_k_rows(mtp_ik_cache_, (int) cell, mtp_hist_ik_, kIdxDim, n, stream_);'
    code = change(code, store, store + '\n            record_history((int) cell, n, true);')
    a = code.index('    bool mtp_history_row(')
    b = code.index('    bool mtp_step(', a)
    store = '        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);'
    code = code[:a] + change(code[a:b], store, store + '\n        record_history((int) cell, 1, false);') + code[b:]
elif name in ('draftA', 'draftB'):
    line = '            conf[k] = std::exp(row[3]);'
    code = change(code, line, line + '\n            std::fprintf(stderr, "DRAFT %d %d %a %a\\n", k, id, (double)row[3], (double)conf[k]);')
elif name == 'engine':
    code = None
else:
    raise ValueError(name)
build(root, out, name, f, code)
