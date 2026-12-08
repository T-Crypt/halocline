# One phase of the --vision-weights A/B: /proc rows for the engine, N images through
# /v1/chat/completions, and the engine's own "image encoder" lines from GET /api/logs.
#
#   python3 measure.py <seed-base> [count]      # count defaults to 2
#
# Fresh seeds per phase because an image that has already been encoded is served from the
# encoded-image disk cache and never reaches the encoder.  The engine and the server are the
# live unit on 127.0.0.1:9931; the mode is whatever that process was started with, so a phase
# is one restart.  Run the phase, then the script again against the other mode.
import base64
import io
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

API = "http://127.0.0.1:9931"
ENCODER_LINE = re.compile("image encoder|video encoder")


def engine_pid():
    out = subprocess.run(["pgrep", "-f", "bin/halocline --serve"], capture_output=True, text=True).stdout
    return out.split()[0]


def snapshot(tag):
    st = {}
    with open("/proc/" + engine_pid() + "/status") as f:
        for line in f:
            for k in ("VmRSS", "RssAnon", "VmHWM"):
                if line.startswith(k + ":"):
                    st[k] = int(line.split()[1])
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                st["MemAvailable"] = int(line.split()[1])
    with open("/proc/loadavg") as f:
        load = f.read().split()[:3]
    print("%-8s VmRSS %d kB  RssAnon %d kB  VmHWM %d kB  MemAvailable %d kB  load %s"
          % (tag, st["VmRSS"], st["RssAnon"], st["VmHWM"], st["MemAvailable"], " ".join(load)), flush=True)


def png(seed):
    im = Image.new("RGB", (448, 448))
    px = im.load()
    for y in range(448):
        for x in range(0, 448, 4):        # coarse stripes, a different phase per seed
            v = (x * 3 + y * 5 + seed * 71) & 0xFF
            for dx in range(4):
                px[x + dx, y] = (v, (v + seed * 13) & 0xFF, 255 - v)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def logs_after(after):
    with urllib.request.urlopen(API + "/api/logs?after=%d&limit=500" % after, timeout=30) as r:
        log = json.load(r)
    for line in log["lines"]:
        if ENCODER_LINE.search(line["msg"]):
            print("         %s" % line["msg"], flush=True)
    return log["last"]


def log_tail():
    # the ring already holds this session's earlier phases; start after its newest line.
    # limit picks the page size, and "last" is the ring's newest id either way.
    with urllib.request.urlopen(API + "/api/logs?after=0&limit=500", timeout=30) as r:
        return json.load(r)["last"]


def ask(image, model):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "One word."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode()}},
        ]}],
        "max_tokens": 1,
        "temperature": 0,
    }
    req = urllib.request.Request(API + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
        ms = (time.time() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        ms = (time.time() - t0) * 1000.0
        print("image HTTP %d in %d ms: %s" % (e.code, ms, e.read()[:300].decode(errors="replace")), flush=True)
        return None
    usage = out.get("usage", {})
    print("image %d ms, prompt %s tokens, completion %s"
          % (ms, usage.get("prompt_tokens"), usage.get("completion_tokens")), flush=True)
    return usage.get("prompt_tokens")


def main():
    base = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    with urllib.request.urlopen(API + "/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    last = log_tail()
    snapshot("before")
    for seed in range(base + 1, base + 1 + count):
        ask(png(seed), model)
        time.sleep(1.0)
        last = logs_after(last)
    snapshot("after")


main()
