#!/bin/sh
# Cascade-2 IQ4_XS first-light run on aphotic (2026-12-19). Run on aphotic as tcrypt; one GPU job at a time.
set -eu
PACK=/mnt/models/halocline/packs/Nemotron-Cascade-2-30B-A3B-IQ4_XS.halo
GGUF=/mnt/models/halocline/gguf-src/cascade2/nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf
REL=/home/tcrypt/halocline/releases/halo-nvidia-de0bc00
PY=$REL/.venv/bin/python

# Convert and verify the pack (already built: c8ae3766ea3e10d847912337906d5d99a4a720ea3546f0ef0e3e10375079c5aa)
$PY "$REL/lib/halocline/tools/convert/convert.py" --gguf "$GGUF" --out "$PACK" --name Nemotron-Cascade-2-30B-A3B-IQ4_XS
$PY "$REL/lib/halocline/tools/convert/gguf_nemotron_h.py" verify "$PACK" "$GGUF"

# Halocline
$REL/bin/halocline serve "$PACK" --python "$PY" --host 127.0.0.1 --port 8095 --alias Nemotron-Cascade-2 \
    --max-context 262144 --kv fp16 --no-api-key > /tmp/final_halo.log 2>&1 &
echo $! > /tmp/halo-c2-serve.pid
sleep 3
python3 - <<'EOF'
import json, urllib.request
for n in ("short", "long", "ctx982", "tool"):
    body = open(f"/tmp/final_{n}_req.json").read()
    req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", data=body.encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    json.dump(r, open(f"/tmp/final_halo_{n}.json", "w"))
EOF
kill "$(cat /tmp/halo-c2-serve.pid)"; sleep 2

# llama.cpp baseline on the same GGUF and requests
/usr/local/bin/llama-server -m "$GGUF" -ngl 99 -c 262144 --host 127.0.0.1 --port 8096 \
    --alias Nemotron-Cascade-2 --jinja --no-webui > /tmp/final_llama.log 2>&1 &
echo $! > /tmp/llama-c2.pid
for i in $(seq 1 40); do curl -4 -sS -m 1 http://127.0.0.1:8096/health 2>/dev/null | grep -q ok && break; sleep 1; done
python3 - <<'EOF'
import json, urllib.request
for n in ("short", "long", "ctx982", "tool"):
    body = open(f"/tmp/final_{n}_req.json").read()
    req = urllib.request.Request("http://127.0.0.1:8096/v1/chat/completions", data=body.encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    json.dump(r, open(f"/tmp/final_llama_{n}.json", "w"))
EOF
kill "$(cat /tmp/llama-c2.pid)"
