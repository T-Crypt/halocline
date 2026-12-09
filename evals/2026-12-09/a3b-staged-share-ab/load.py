#!/usr/bin/env python3
"""Decode load for the staged-share A/B: rounds of N concurrent greedy chat requests against one server.

    load.py --url http://127.0.0.1:8212 --concurrency 1,3 --rounds 3 --max-tokens 512 --out arm.jsonl

Every request has its own prompt (an essay subject and a numbered preamble), so no two requests share a prefix past
the template. Each line of --out is one request: the round, its concurrency, client wall time, time to the first
streamed token, streamed tokens and the decode rate measured client-side from the first token to the last. The
engine's own `done` lines in the server log carry the per-request rate and PCIe share that the README reads.
"""
import argparse
import json
import threading
import time
import urllib.request

SUBJECTS = ["the history of the printing press", "how bridges carry load", "the water cycle", "the life of bees",
            "how a compiler works", "the Roman road network", "the chemistry of bread", "how tides form",
            "the invention of the telescope", "how vaccines train the immune system", "the economics of shipping",
            "how glaciers shape valleys"]


def model_of(url):
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        return json.loads(r.read().decode())["data"][0]["id"]


def one(url, model, idx, max_tokens, out, lock, meta):
    pre = " ".join(f"Note {i}: keep the essay factual and plain." for i in range(idx * 7 % 40 + 20))
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": f"Request {idx}. {pre}\n\nWrite a long, detailed essay about "
                          f"{SUBJECTS[idx % len(SUBJECTS)]}. Do not stop early."}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    first = last = None
    n = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ch = json.loads(line[5:]).get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                now = time.time()
                first = first or now
                last = now
                n += 1
    row = {**meta, "idx": idx, "wall_s": time.time() - t0, "ttft_s": (first - t0) if first else None,
           "chunks": n, "client_tok_s": (n - 1) / (last - first) if first and last and last > first else None}
    with lock:
        out.write(json.dumps(row) + "\n")
        out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", default="1,3")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = model_of(a.url)
    lock = threading.Lock()
    idx = 0
    with open(a.out, "w") as out:
        for c in [int(x) for x in a.concurrency.split(",")]:
            for rnd in range(a.rounds):
                ts = []
                for _ in range(c):
                    ts.append(threading.Thread(target=one, args=(a.url, model, idx, a.max_tokens, out, lock,
                                                                 {"concurrency": c, "round": rnd})))
                    idx += 1
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
                print(f"concurrency {c} round {rnd} done", flush=True)


if __name__ == "__main__":
    main()
