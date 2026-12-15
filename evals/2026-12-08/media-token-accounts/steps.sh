#!/usr/bin/env bash
# The media token accounts, run 2026-12-08 on the host that serves the pack named in README.md.
#
#   steps.sh              the three probes below, plus run-record.txt
#
# Each probe talks to the running server on 127.0.0.1:9931 and writes its raw output beside this script. They are
# cheap: the two that price media use URLs the server never reads (a count reads and encodes nothing), and
# ceiling-vs-completion.py sends one small picture so the encoder really runs once.
#
# cpu-suite-engine-serving.txt and cpu-suite-engine-down.txt are not produced here. They are the cpu leg of
# `tools/verify.sh build` as it ran against this tree, and the same leg with the serving engine stopped; both
# are described in README.md.
#
# media-readiness.txt is not produced here either. Its two halves run `serve/tests/test_vision_media_readiness.py`, one
# against a `--detach` worktree at the branch head before the fix and one against this tree, so neither starts an
# engine. The commands, the interpreter and the load average are recorded inside the file, because producing it adds and
# removes a worktree, which is more than this script promises to do.
#
# The server answering is the user unit named by SCRATCH_UNIT, defaulting to halocline.service (this host's served
# unit). Nothing here installs, restarts or reconfigures anything: it asks a running server to price a request.
set -uo pipefail
cd "$(dirname "$0")"
REPO=${REPO:-/home/sam/projects/halocline}
UNIT=${SCRATCH_UNIT:-halocline.service}
PY=$REPO/.venv/bin/python

{
    date --iso-8601=seconds
    echo "host: $(uname -sr)"
    echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,power.limit --format=csv,noheader
    echo "engine: $(sha256sum "$REPO/bin/halocline")"
    echo "sidecar: $(sha256sum "$REPO/bin/halocline-vision")"
    echo "model: $(curl -s http://127.0.0.1:9931/v1/models | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
    echo "unit: $(XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
        systemctl --user show "$UNIT" -p Id -p ExecMainStartTimestamp -p NRestarts | tr '\n' ' ')"
    echo "toolchain: $("$PY" -c 'import PIL,sys; print("pillow", PIL.__version__, "python", sys.version.split()[0])')"
    # the ceilings the installed sidecar states, from its own start lines (no GPU needed to ask it)
    echo "sidecar start lines:"
    "$REPO/bin/halocline-vision" --model "$REPO/models/QFN-UD-IQ3_XXS-draft64.halo" < /dev/null 2>&1 |
        grep -E '^(VIDEO|INFO|READY)' | head -3
} > run-record.txt 2>&1

"$PY" count-ceilings.py          > count-ceilings.txt          2>&1
"$PY" ceiling-vs-completion.py   > ceiling-vs-completion.txt   2>&1
"$PY" overflow-fields.py         > overflow-fields.txt         2>&1

echo "run-record.txt:"
sed -n '1,14p' run-record.txt
echo
for f in count-ceilings.txt ceiling-vs-completion.txt overflow-fields.txt; do
    echo "--- $f"; cat "$f"
done
