#!/usr/bin/env bash
set -euo pipefail
# From the repository root: bash steps.sh MODE MODEL ARM BIN_DIR PACK OUT [BF16_BASE]
mode=$1 model=$2 arm=$3 bin=$4 pack=$5 out=$6
here=$(dirname "$0")
flags=(--gpu 0 --kv int8)
case $model in
    dense) ;;
    sparse) flags+=(--resident-experts --expert-cache 6000 --expert-profile data/profiles/qwen4exp-48x512.prof
                    --adapt-swaps 0 --prefill 4096 --suffix-draft 0 --pool-affinity all --pool-workers 12) ;;
    *) exit 2 ;;
esac
engine=$bin/halocline
mkdir "$out"
case $mode in
    batch)
        python3 -B - "$here" "$model" "$arm" "$out" "$engine" --serve --model "$pack" "${flags[@]}" \
            --max-context 4096 --prompt-cache 0 --batch 4 --spec 4 <<'PY'
import hashlib, json, runpy, subprocess, sys
from pathlib import Path

here, model, arm, folder, *argv = sys.argv[1:]
out = Path(folder)
probe = runpy.run_path(str(Path(here) / 'requests.py'))
groups = probe['fixtures'](argv[argv.index('--model') + 1])
with (out / 'engine.log').open('x') as log, (out / 'protocol.txt').open('x') as stream:
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as child:
        try:
            result = probe['run'](child, groups, stream)
            if child.wait(timeout=30):
                raise RuntimeError('engine failed')
        finally:
            if child.poll() is None:
                child.kill()
(out / 'reply.json').write_text(json.dumps(result))
with (out / 'requests.txt').open('x') as rows:
    for group, jobs in groups.items():
        for slot, (job, reply) in enumerate(zip(jobs, result[group], strict=True)):
            assert reply['tokens'] == job['expected'] and reply['finish'] == 'stop'
            if arm.startswith('B') and group != 'solo':
                assert reply['progress'][-1] == reply['prompt'] - 1
            digest = hashlib.sha256(json.dumps(reply['tokens']).encode()).hexdigest()
            print(model, arm, group, slot, reply['prompt'], len(reply['tokens']), reply['finish'],
                  reply['first_s'], reply['end_s'], ','.join(map(str, reply['progress'])) or '-', digest, file=rows)
PY
        ;;
    bench)
        "$bin/halocline-bench" --engine "$engine" --model "$pack" -t conv,struct,prose --seed 7 \
            --logs "$out" --fixtures data/bench -o json -- "${flags[@]}" --max-context 8448 --spec 4 >"$out/bench.json"
        ;;
    quality)
        python3 -B tools/ppl_gate.py --engine-bin "$engine" --model "$pack" --base "$7" --out "$out" \
            --chunks 100 --t 3 "${flags[@]}" --max-context 4096 --prompt-cache 0
        ;;
    *) exit 2 ;;
esac
