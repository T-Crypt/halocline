#!/usr/bin/env python3
"""Wait until the Halocline server answers a real request again.

One argument: the seconds to wait (default 240).  It polls /v1/models for a model id and then posts a one-token
completion, because a completion is the entry point a request actually uses.  Exit 0 once the completion comes back,
1 when the wait runs out (the last error is printed).
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:9931"
LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
start = time.time()
last = "nothing tried yet"


def get_models():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        return [m.get("id") for m in json.loads(r.read().decode()).get("data", []) if m.get("id")]


def one_token(model):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "ping"}],
                       "max_tokens": 1, "temperature": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return bool(json.loads(r.read().decode()).get("choices"))


model = None
while time.time() - start < LIMIT:
    try:
        ids = get_models()
        if ids:
            model = ids[0]
            break
    except Exception as exc:                       # the server is not listening yet
        last = repr(exc)
    time.sleep(2)

if model is None:
    print(f"halo ready: no model id from /v1/models within {LIMIT:.0f} s; last error {last}")
    sys.exit(1)

while time.time() - start < LIMIT:
    try:
        if one_token(model):
            print(f"halo ready: model {model} answered a one-token completion after "
                  f"{time.time() - start:.1f} s of waiting")
            sys.exit(0)
    except Exception as exc:                       # the engine is still loading weights and graphs
        last = repr(exc)
    time.sleep(2)

print(f"halo ready: no completion within {LIMIT:.0f} s; last error {last}")
sys.exit(1)
