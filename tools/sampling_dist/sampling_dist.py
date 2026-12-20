"""The sampling-distribution gate (docs/roadmap.md P0): requests against an OpenAI-compatible chat endpoint (`halo
serve`, llama.cpp's llama-server), then the frequencies of the sampled tokens compared with a reference build.

Seeded runs compare with a reference build's run-to-run interval:

    sampling_dist.py run --url http://127.0.0.1:8091 --model NAME --prompts prompts.jsonl --seeds 0-31 --out ref-a.jsonl
    sampling_dist.py run ... --seeds 32-63 --out ref-b.jsonl          # the reference build again, other seeds
    sampling_dist.py run ... --seeds 0-31 --out cand.jsonl            # the candidate build, the first run's seeds
    sampling_dist.py compare ref-a.jsonl ref-b.jsonl cand.jsonl

A seeded request keeps the plain path, so the drawn path (a sampled request without its own seed) uses unseeded
runs and a histogram comparison:

    sampling_dist.py run --no-seed --requests 400 --max-tokens 8 --url ... --out plain.jsonl
    sampling_dist.py run --no-seed --requests 400 --max-tokens 8 --url ... --out drawn.jsonl
    sampling_dist.py compare --no-seed plain.jsonl drawn.jsonl

Per seeded run, every sampled position gives: was the pick the row's top-1 (`top1`), was it among the row's 10
likeliest (`top10`), and its log-probability (`logprob`), all from the endpoint's own `top_logprobs`. Per prompt,
the first picked token across seeds is a sample of one distribution; `first_tv` is the total-variation distance
between two runs' first-token histograms.

`compare` takes, per prompt, the candidate's metric minus reference A's and checks it against the reference build's
own spread: B minus A (other seeds), resampled over prompts (bootstrap, 95%), made symmetric about 0 (ref_bound). The
candidate passes a metric when its mean difference lies inside that interval. The candidate shares A's seeds, so an
identical build differs by 0.

`compare --no-seed` treats each request as an independent draw. Per prompt and position, a two-sample chi-square
test compares the reference's and candidate's token histograms; the per-prompt statistics sum to one test per position,
with Bonferroni correction over positions (alpha, default 0.05). `first_tv` reports the mean and max per-prompt
distance between first-token histograms. The gate passes when no per-position test rejects. At 400 requests per
prompt with 24 prompts, the first-token test has over 99% power against a 0.101 total-variation shift over a
20-candidate list after correction over 8 positions.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

METRICS = ("top1", "top10", "logprob")


def seeds_of(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def load_prompts(path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if "messages" not in r:
                r["messages"] = [{"role": "user", "content": r["prompt"]}]
            rows.append(r)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: prompt ids repeat")
    return rows


def request_body(a, prompt: dict, seed: int | None) -> dict:
    body = {"model": a.model, "messages": prompt["messages"], "temperature": a.temperature, "top_p": a.top_p,
            "top_k": a.top_k, "max_tokens": a.max_tokens, "logprobs": True, "top_logprobs": 10, "stream": False}
    if seed is not None:
        body["seed"] = seed
    body.update(json.loads(a.extra) if a.extra else {})
    return body


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def picks(resp: dict) -> list[dict]:
    """Each sampled position as {token, logprob, top1, top10}, from choices[0].logprobs.content."""
    content = ((resp.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
    out = []
    for e in content:
        alts = [x["token"] for x in e.get("top_logprobs") or []]
        out.append({"token": e["token"], "logprob": e["logprob"], "top1": bool(alts) and alts[0] == e["token"],
                    "top10": e["token"] in alts[:10]})
    return out


def run(a) -> int:
    prompts = load_prompts(a.prompts)
    seeds = seeds_of(a.seeds)
    if a.no_seed:
        if a.requests < 0:
            print("run: --requests needs a count above zero", file=sys.stderr)
            return 2
        count = a.requests if a.requests else len(seeds)
        if count <= 0:
            print("run: --no-seed needs at least one request", file=sys.stderr)
            return 2
        draws = [None] * count
    else:
        if a.requests:
            print("run: --requests needs --no-seed", file=sys.stderr)
            return 2
        draws = seeds
    t0 = time.time()
    meta = {"url": a.url, "model": a.model, "seeds": None if a.no_seed else seeds, "requests": len(draws),
            "no_seed": bool(a.no_seed), "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
            "max_tokens": a.max_tokens, "extra": a.extra, "prompts": str(a.prompts), "label": a.label}
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for p in prompts:
            for i, s in enumerate(draws):
                ps = picks(post(a.url, request_body(a, p, s), a.timeout))
                if not ps:
                    where = f"request {i}" if a.no_seed else f"seed {s}"
                    print(f"run: prompt {p['id']} {where}: no logprobs in the reply", file=sys.stderr)
                    return 1
                f.write(json.dumps({"id": p["id"], "seed": s, "picks": ps}) + "\n")
            label = "requests" if a.no_seed else "seeds"
            print(f"  {p['id']}: {len(draws)} {label}, {time.time() - t0:.0f} s", flush=True)
    return 0


def load_run(path) -> tuple[dict, dict]:
    """(meta, {prompt id: [records]})."""
    meta, by = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "meta" in r:
            meta = r["meta"]
        else:
            by.setdefault(r["id"], []).append(r)
    return meta, by


def per_prompt(by: dict) -> dict:
    """{prompt id: {metric: mean over its seeds' positions, "first": Counter of first tokens}}."""
    out = {}
    for pid, recs in by.items():
        allp = [x for r in recs for x in r["picks"]]
        m = {k: sum(float(x[k]) for x in allp) / len(allp) for k in METRICS}
        m["first"] = Counter(r["picks"][0]["token"] for r in recs)
        out[pid] = m
    return out


def tv(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))


def interval(diffs: list[float], n_boot: int, rng: random.Random) -> tuple[float, float]:
    """The 95% bootstrap interval of the mean of `diffs` (resampling prompts)."""
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def ref_bound(lo: float, hi: float) -> tuple[float, float]:
    """The pass interval for (candidate - A) from the reference's (B - A) bootstrap interval [lo, hi]: symmetric about 0,
    as wide as the farther end. A candidate that matches the reference differs from A by run-to-run noise centred on 0,
    so the reference's spread bounds |candidate - A|; B - A's own mean is not where the candidate should land."""
    m = max(abs(lo), abs(hi))
    return -m, m


def chi2_sf(x: float, df: int) -> float:
    """Upper tail P(chi-square with `df` degrees of freedom >= x), from the regularized incomplete gamma."""
    if df <= 0 or x <= 0.0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1.0:
        # series for P(a, z), then return 1 - P
        term = total = 1.0 / a
        for n in range(1, 10000):
            term *= z / (a + n)
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        p = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    # continued fraction for Q(a, z)
    tiny = 1e-300
    b = z + 1.0 - a
    if abs(b) < tiny:
        b = tiny
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def chi_square_2sample(a: Counter, b: Counter) -> tuple[float, int] | None:
    """Pearson chi-square for two token histograms. Categories with an expected cell below 5 pool into one
    `other` cell (or into the smallest kept cell when `other` is still small); returns None when no test is left."""
    na, nb = sum(a.values()), sum(b.values())
    n = na + nb
    if na == 0 or nb == 0:
        return None
    totals = sorted(((a[k] + b[k], k) for k in set(a) | set(b)), key=lambda kv: (kv[0], str(kv[1])))

    def low(total: int) -> bool:
        return min(na, nb) * total / n < 5.0

    big = [k for total, k in totals if not low(total)]
    rare = [k for total, k in totals if low(total)]
    cells: list[tuple[int, int]] = []
    if rare:
        ra = sum(a[k] for k in rare)
        rb = sum(b[k] for k in rare)
        if low(ra + rb):
            if not big:
                return None
            k0 = big.pop(0)
            cells.append((a[k0] + ra, b[k0] + rb))
        else:
            cells.append((ra, rb))
    cells += [(a[k], b[k]) for k in big]
    if len(cells) < 2:
        return None
    x = 0.0
    for ca, cb in cells:
        total = ca + cb
        ea, eb = na * total / n, nb * total / n
        x += (ca - ea) ** 2 / ea + (cb - eb) ** 2 / eb
    return x, len(cells) - 1


def token_histograms(by: dict) -> dict:
    """{prompt id: {position: Counter of token over requests}}."""
    out = {}
    for pid, recs in by.items():
        positions: dict[int, Counter] = {}
        for rec in recs:
            for t, pick in enumerate(rec["picks"]):
                positions.setdefault(t, Counter())[pick["token"]] += 1
        out[pid] = positions
    return out


def compare_unseeded(ref, cand, alpha: float = 0.05) -> dict:
    """Compare two unseeded runs by per-prompt token histograms: `first_tv` (mean and max first-token TV) and
    a two-sample chi-square test per position (summed over prompts), with Bonferroni correction over positions."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    mr, R = load_run(ref)
    mc, C = load_run(cand)
    if not (mr.get("no_seed") and mc.get("no_seed")):
        raise ValueError("compare --no-seed takes runs made with run --no-seed")
    if set(R) != set(C):
        raise ValueError(f"the runs share {len(set(R) & set(C))} of {len(set(R) | set(C))} prompts")
    ids = sorted(R)
    if not ids:
        raise ValueError("the runs have no prompts")
    for pid in ids:
        if not R[pid] or not C[pid] or any(not rec["picks"] for rec in R[pid] + C[pid]):
            raise ValueError(f"prompt {pid}: a request has no sampled token")
    first = [tv(Counter(rec["picks"][0]["token"] for rec in R[pid]),
                 Counter(rec["picks"][0]["token"] for rec in C[pid])) for pid in ids]
    hr, hc = token_histograms(R), token_histograms(C)
    positions = sorted(set().union(*(set(h) for h in hr.values()), *(set(h) for h in hc.values())))
    rows = []
    for t in positions:
        chi2, df, tested = 0.0, 0, 0
        for pid in ids:
            a, b = hr[pid].get(t), hc[pid].get(t)
            if not a or not b:
                continue
            result = chi_square_2sample(a, b)
            if result is None:
                continue
            x, d = result
            chi2 += x
            df += d
            tested += 1
        if df > 0:
            rows.append({"position": t, "chi2": chi2, "df": df, "prompts": tested, "p": chi2_sf(chi2, df)})
    if not rows:
        raise ValueError("the runs share no sampled position with two or more token categories")
    for row in rows:
        row["p_adjusted"] = min(1.0, row["p"] * len(rows))
        row["pass"] = row["p_adjusted"] >= alpha
    return {
        "prompts": len(ids),
        "requests": {"ref": sorted({len(v) for v in R.values()}), "cand": sorted({len(v) for v in C.values()})},
        "alpha": alpha,
        "first_tv": {"mean": sum(first) / len(first), "max": max(first)},
        "positions": rows,
        "pass": all(row["pass"] for row in rows),
    }


def compare(ref_a, ref_b, cand, n_boot: int = 2000, seed: int = 0) -> dict:
    """The comparison table: per metric the candidate's mean difference to A, the reference spread's interval and the
    verdict. `first_tv` passes when TV(candidate, A) is at most the upper end of TV(B, A)'s interval."""
    A, B, C = (per_prompt(load_run(p)[1]) for p in (ref_a, ref_b, cand))
    ids = sorted(set(A) & set(B) & set(C))
    if not ids or len(ids) < len(A):
        raise ValueError(f"the runs share {len(ids)} of {len(A)} prompts")
    rng = random.Random(seed)
    rows = {}
    for k in METRICS:
        d_ref = [B[i][k] - A[i][k] for i in ids]
        d_c = sum(C[i][k] - A[i][k] for i in ids) / len(ids)
        lo, hi = ref_bound(*interval(d_ref, n_boot, rng))
        rows[k] = {"cand_minus_a": d_c, "ref_interval": [lo, hi], "a": sum(A[i][k] for i in ids) / len(ids),
                   "pass": lo <= d_c <= hi}
    t_ref = [tv(B[i]["first"], A[i]["first"]) for i in ids]
    t_c = sum(tv(C[i]["first"], A[i]["first"]) for i in ids) / len(ids)
    lo, hi = interval(t_ref, n_boot, rng)
    rows["first_tv"] = {"cand_vs_a": t_c, "ref_interval": [lo, hi], "pass": t_c <= hi}
    rows["prompts"] = len(ids)
    rows["pass"] = all(rows[k]["pass"] for k in (*METRICS, "first_tv"))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="seeded requests (or --no-seed independent draws), one JSON line per request")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.jsonl")))
    p.add_argument("--seeds", default="0-31")
    p.add_argument("--no-seed", action="store_true", help="omit seed: every request draws from the server's own seed")
    p.add_argument("--requests", type=int, default=0, help="requests per prompt with --no-seed (default: count of --seeds)")
    p.add_argument("--temperature", type=float, default=1.0)   # Qwen3.8's sampling defaults (general.sampling.*)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--extra", help='JSON merged into every request, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    p.add_argument("--label", default="")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare", help="reference A, reference B (other seeds), candidate (A's seeds); or --no-seed REF CAND")
    p.add_argument("ref_a")
    p.add_argument("ref_b")
    p.add_argument("cand", nargs="?")
    p.add_argument("--no-seed", action="store_true", help="compare two unseeded runs by per-prompt token histograms")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    if a.no_seed:
        if a.cand is not None:
            ap.error("compare --no-seed takes two run files: REF CAND")
        rows = compare_unseeded(a.ref_a, a.ref_b, alpha=a.alpha)
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            print(f"{'pos':<4} {'chi2':>10} {'df':>5} {'p':>10} {'p_adj':>10}  verdict   ({rows['prompts']} prompts, alpha {rows['alpha']})")
            for r in rows["positions"]:
                print(f"{r['position']:<4} {r['chi2']:>10.2f} {r['df']:>5} {r['p']:>10.3g} {r['p_adjusted']:>10.3g}"
                      f"  {'pass' if r['pass'] else 'FAIL'}")
            print(f"first_tv  mean {rows['first_tv']['mean']:.4f}  max {rows['first_tv']['max']:.4f}")
            print("PASS" if rows["pass"] else "FAIL")
        return 0 if rows["pass"] else 1
    if a.cand is None:
        ap.error("compare takes REF_A REF_B CAND (or --no-seed REF CAND)")
    rows = compare(a.ref_a, a.ref_b, a.cand)
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        print(f"{'metric':<10} {'A':>9} {'cand - A':>10} {'reference B - A, 95%':>24}  verdict   ({rows['prompts']} prompts)")
        for k in METRICS:
            r = rows[k]
            print(f"{k:<10} {r['a']:>9.4f} {r['cand_minus_a']:>+10.4f} [{r['ref_interval'][0]:+.4f}, {r['ref_interval'][1]:+.4f}]"
                  f"  {'pass' if r['pass'] else 'FAIL'}")
        r = rows["first_tv"]
        print(f"{'first_tv':<10} {'':>9} {r['cand_vs_a']:>10.4f} [{r['ref_interval'][0]:.4f}, {r['ref_interval'][1]:.4f}]"
              f"  {'pass' if r['pass'] else 'FAIL'}")
        print("PASS" if rows["pass"] else "FAIL")
    return 0 if rows["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
