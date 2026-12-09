#!/usr/bin/env python3
"""KV-cache quality per KV type: the first generated token over many questions on one long document.

Why the first token: greedy generation diverges between two caches on near-ties, after which position-by-position
comparison means nothing. Every question here is a *fresh* request over the same long prefix, so every probe scores
the same 48K (or 262K) context under each cache and differs only in the last few prompt tokens. All runs see exactly
the same context, so any difference in the next-token distribution is the cache's.

    python3 kv_probe.py run --url URL --label int8 --depth 3 --out int8-48k.json
    python3 kv_probe.py compare --ref fp16-48k.json --var int8-48k.json k8v4-48k.json q4_0-48k.json

Metrics per variant, over the probes: the reference's top-1 token's logprob delta, and the KL between the two next-token
distributions over their common top-k (renormalised), with the mass that covers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PROMPTS = json.load(open(os.environ.get("PROMPTS") or os.path.join(REPO, "local_bench", "bench_prompts.json")))
TOP = 20

QUESTIONS = [
    "In one sentence, what is this document about?",
    "In one sentence, who or what does the document describe first?",
    "In one sentence, what happens at the end of the document?",
    "What is the single most important number in the document? Answer in one short sentence.",
    "List, in one short sentence, the first thing mentioned after the introduction.",
    "In one sentence, how would a careful reader summarise the middle of the document?",
    "In one sentence, what kind of text is this (report, story, manual, paper)?",
    "In one sentence, what would someone search for to find this document?",
    "In one sentence, what is the document's subject's main activity?",
    "In one sentence, what is the last named place in the document?",
    "In one sentence, what date or period does the document refer to?",
    "In one sentence, what is the document's tone?",
]


def first_model(url: str) -> str:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as r:
        d = json.loads(r.read().decode()).get("data") or []
    if not d:
        raise SystemExit(f"{url} lists no model")
    return d[0]["id"]


def post(url: str, body: dict, timeout: float = 3600.0) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def document(depth: int) -> str:
    p = PROMPTS["prefill"]
    return p["head"] + "\n" + p["body"] * depth + p["tail"]


def run(args) -> int:
    model = args.model or first_model(args.url)
    doc = document(args.depth)
    out = {"label": args.label, "url": args.url, "model": model, "depth_copies": args.depth, "probes": []}
    for i, q in enumerate(QUESTIONS):
        prompt = doc + "\n\n" + q
        t0 = time.time()
        r = post(args.url, {"model": model, "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 1, "temperature": 0, "seed": 1,
                            "logprobs": True, "top_logprobs": TOP,
                            "chat_template_kwargs": {"enable_thinking": False}})
        ch = (r.get("choices") or [{}])[0]
        lp = (ch.get("logprobs") or {})
        rows = lp.get("content") or lp.get("reasoning_content") or []
        row = rows[0] if rows else {}
        out["probes"].append({"q": q, "usage": r.get("usage"), "wall_s": time.time() - t0,
                              "tok": row.get("token"), "logp": row.get("logprob"),
                              "top": [{"tok": t.get("token"), "logp": t.get("logprob")}
                                      for t in (row.get("top_logprobs") or [])]})
        print(f"  probe {i:2d}: {row.get('token')!r} {row.get('logprob')}  ({out['probes'][-1]['usage']})")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{args.label}: {len(out['probes'])} probes -> {args.out}")
    return 0


def topmap(p: dict) -> dict:
    m = {t["tok"]: float(t["logp"]) for t in p.get("top") or []}
    m.setdefault(p["tok"], float(p["logp"]))
    return m


def compare(args) -> int:
    ref = json.load(open(args.ref))
    print(f"reference {ref['label']}: {len(ref['probes'])} probes, depth {ref['depth_copies']} copies")
    for path in args.var:
        var = json.load(open(path))
        drift, kls, cover, agree, n = [], [], [], 0, 0
        for a, b in zip(ref["probes"], var["probes"]):
            ma, mb = topmap(a), topmap(b)
            n += 1
            agree += a["tok"] == b["tok"]
            if a["tok"] in mb:
                drift.append(abs(float(a["logp"]) - mb[a["tok"]]))
            keep = [t for t in ma if t in mb]
            if not keep:
                continue
            za = sum(math.exp(ma[t]) for t in keep)
            zb = sum(math.exp(mb[t]) for t in keep)
            ca = za / sum(math.exp(v) for v in ma.values())
            cb = zb / sum(math.exp(v) for v in mb.values())
            kl = sum((math.exp(ma[t]) / za) * (ma[t] - mb[t]) for t in keep)
            kls.append(kl)
            cover.append(min(ca, cb))
        print(f"{var['label']:>6}: same top-1 {agree}/{n}; |dlogp| mean {sum(drift) / max(len(drift), 1):.4f} "
              f"max {max(drift) if drift else 0:.4f}; KL over {100 * min(cover) if cover else 0:.0f}"
              f"-{100 * max(cover) if cover else 0:.0f}% of the mass: mean {sum(kls) / max(len(kls), 1):.4f} "
              f"max {max(kls) if kls else 0:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8200")
    r.add_argument("--model", default=None)
    r.add_argument("--label", required=True)
    r.add_argument("--depth", type=int, default=3)
    r.add_argument("--out", required=True)
    r.set_defaults(func=run)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--var", nargs="+", required=True)
    c.set_defaults(func=compare)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
