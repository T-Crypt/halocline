#!/usr/bin/env python3
"""The long-context quality gate for the Qwen4 family (docs/longctx-gates.md): depth KLD at each model's buckets (on the
sparse models every scored position past QSA's dense range),
degeneration on long generations, verify-width invariance, KV-streaming identity, RULER-style retrieval at depth and
the MoE route-flip split. Each run command writes DIR/summary.json; `compare` pairs a reference run (main) with a
candidate run; `gate` applies tools/longctx/thresholds.json to the comparisons and exits non-zero on a failure.

  # --profile qwen4-35b-a3b | qwen4-flash | qwen4-27b (profiles.json) sets depths, the QSA floor and which gates apply
  # depth KLD per bucket (bases from tools/depth_kld at the profile's depths)
  longctx_gate.py kld --profile qwen4-35b-a3b --model PACK.halo --bases B32K.kld B128K.kld B262K.kld --out DIR [--t 3] [--chunks N] [ENGINE FLAGS]
  # the same positions through verify windows of 1, 3 and 8 tokens, and with the KV streamed
  longctx_gate.py invariance --model PACK.halo --bases ... --out DIR [--widths 1,3,8]
  longctx_gate.py resident --model PACK.halo --bases ... --out DIR [--resident 20480]
  # long generations from each base's prefix, seeded, one arm per KV format
  longctx_gate.py loops --model PACK.halo --bases ... --out DIR --kv fp16 [--seeds 0-3] [--max-new 2048]
  # retrieval at depth
  longctx_gate.py ruler --profile qwen4-27b --model PACK.halo --tokenizer MODEL.gguf --out DIR --long-context
  # MoE route flips between two --dump-routing traces, optionally splitting the KLD delta of two rows.tsv
  longctx_gate.py routes A.routing B.routing --profile qwen4-flash [--rows A/rows.tsv B/rows.tsv]   (sparse models only)
  # pair and judge
  longctx_gate.py compare REF_DIR CAND_DIR --out PAIR.json
  longctx_gate.py gate PAIR.json [PAIR.json ...] --profile NAME [--thresholds thresholds.json] [--lossless]

Engine flags this tool does not know go to the engine unchanged (as with tools/ppl_gate.py), e.g. --kv int8.
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import metrics as M  # noqa: E402

ENGINE_BIN = ROOT / "build" / "bin" / "halocline"
QSA_MIN = 2052   # qsa_selection_width(n_kv) = min(n_kv, 2048 + 4 - 1): at n_kv <= 2051 the selection is every cell
THRESHOLDS = HERE / "thresholds.json"
PROFILES = HERE / "profiles.json"
MARGIN = 8       # the engine admits prompt + max_new + 8 <= --max-context


def load_profile(name):
    """The model's entry of profiles.json, or an open profile (sparse defaults, every gate) when no name is given."""
    profiles = json.loads(PROFILES.read_text())["profiles"]
    if name is None:
        return {"name": None, "context": 262144, "qsa_min": QSA_MIN, "moe_layers": 0, "depths": [32768, 131072, 261616],
                "kv_resident_formats": None, "gates": None}
    if name not in profiles:
        raise SystemExit(f"--profile {name}: one of {', '.join(profiles)}")
    return {"name": name, **profiles[name]}


def gate_limits(doc: dict, profile: str | None) -> dict:
    """The limits for one profile: the shared `gates` block, with the profile's calibrated entries from `profiles`
    laid over it gate by gate. A profile with no entry, or no --profile, gets the shared (provisional) limits."""
    th = {g: dict(v) for g, v in doc["gates"].items()}
    for g, v in doc.get("profiles", {}).get(profile or "", {}).get("gates", {}).items():
        th.setdefault(g, {}).update(v)
    return th


def kv_of(extra: list[str]) -> str | None:
    return extra[extra.index("--kv") + 1] if "--kv" in extra and extra.index("--kv") + 1 < len(extra) else None


def check_bases(prof: dict, bases, qsa_min: int) -> None:
    """Every base scores past the model's dense-attention range and fits its context with the engine's margin."""
    for b in bases:
        h = read_base_header(b)
        if h["first"] < qsa_min:
            raise SystemExit(f"{b}: scored window starts at {h['first']}, below {qsa_min} (dense attention); "
                             f"write the base with LLAMA_KL_FIRST >= {qsa_min}")
        if h["n_ctx"] + MARGIN > prof["context"]:
            raise SystemExit(f"{b}: n_ctx {h['n_ctx']} + {MARGIN} is past the model's {prof['context']} context; "
                             f"the deepest window of {h['n_ctx'] - 1 - h['first']} rows starts at "
                             f"{prof['context'] - MARGIN - (h['n_ctx'] - h['first'])}")


# ------------------------------------------------------------------ helpers
def read_base_header(path) -> dict:
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] not in (b"_logits_", b"_logitsF"):
        raise SystemExit(f"{path}: not a llama.cpp KL-divergence base")
    n_ctx, n_vocab, n_chunk = struct.unpack_from("<Iii", head, 8)
    first = struct.unpack_from("<i", head, 20)[0] if head[:8] == b"_logitsF" else n_ctx // 2
    return {"n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunk": n_chunk, "first": first, "hdr": 24 if head[:8] == b"_logitsF" else 20}


def base_prefix(path, chunk: int) -> list[int]:
    """Chunk `chunk`'s first `first` + 1 tokens: the prompt the depth gate reads."""
    h = read_base_header(path)
    with open(path, "rb") as f:
        f.seek(h["hdr"] + 4 * chunk * h["n_ctx"])
        return list(struct.unpack(f"<{h['first'] + 1}i", f.read(4 * (h["first"] + 1))))


def seeds_of(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def write_summary(out: Path, summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


def engine_bin(a) -> str:
    if a.engine_bin:
        return a.engine_bin
    if ENGINE_BIN.is_file():
        return str(ENGINE_BIN)
    raise SystemExit("no engine binary: pass --engine-bin")


def ppl_run(a, base: str, out: Path, t: int, extra: list[str]) -> Path:
    """tools/ppl_gate.py on one base; returns its rows.tsv. --spec is raised to the window so a T-token window fits."""
    cmd = [sys.executable, str(ROOT / "tools" / "ppl_gate.py"), "--model", a.model, "--base", base, "--out", str(out),
           "--engine-bin", engine_bin(a), "--t", str(t), "--chunks", str(a.chunks), "--progress", "0",
           "--spec", str(max(5, t)), *extra]
    print("+", " ".join(cmd), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ppl_gate.txt", "w") as log:   # its report, beside the engine log it writes
        if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
            raise SystemExit(f"ppl_gate failed on {base}; see {out}/ppl_gate.txt and {out}/engine.log")
    return out / "rows.tsv"


def kld_summary(rows_by_bucket: dict, qsa_min: int) -> dict:
    return {str(d): M.bucket_stats(M.load_rows(r), qsa_min) for d, r in sorted(rows_by_bucket.items())}


# ------------------------------------------------------------------ run commands
def cmd_kld(a, extra) -> int:
    out = Path(a.out)
    check_bases(a.prof, a.bases, a.qsa_min)
    rows = {}
    for b in a.bases:
        first = read_base_header(b)["first"]
        rows[first] = ppl_run(a, b, out / f"depth{first}", a.t, extra)
    write_summary(out, {"kind": "kld", "profile": a.prof["name"], "model": a.model, "t": a.t, "engine_flags": extra,
                        "rows_files": {str(d): str(r) for d, r in rows.items()}, "buckets": kld_summary(rows, a.qsa_min)})
    return 0


def cmd_invariance(a, extra) -> int:
    """The same depth positions through verify windows of each width. A width-invariant engine writes identical rows;
    today's is not (past 5 rows the GEMV switches to MMQ, docs/roadmap.md S1c), so the gate compares the candidate's
    variation with main's instead of demanding zero."""
    out = Path(a.out)
    check_bases(a.prof, a.bases, a.qsa_min)
    widths = [int(x) for x in a.widths.split(",")]
    runs = {t: {read_base_header(b)["first"]: ppl_run(a, b, out / f"t{t}" / f"depth{read_base_header(b)['first']}", t, extra)
                for b in a.bases} for t in widths}
    ref = widths[0]
    res = {}
    for d in runs[ref]:
        r0 = M.load_rows(runs[ref][d])
        res[str(d)] = {str(t): M.paired(r0, M.load_rows(runs[t][d])) for t in widths[1:]}
    write_summary(out, {"kind": "invariance", "widths": widths, "engine_flags": extra, "buckets": res,
                        "rows_files": {str(t): {str(d): str(p) for d, p in v.items()} for t, v in runs.items()}})
    return 0


def cmd_resident(a, extra) -> int:
    """--kv-resident R against the whole cache in VRAM. Streaming keeps every cell in a host copy and makes each
    selected block resident before attention (kv_stream.hpp), so no token is ever dropped: the rows must be
    byte-identical. StreamingLLM (arXiv:2309.17453) is why this is checked: dropping the first tokens' K/V collapses a
    model, and a residency bug that served a stale or missing block would look like exactly that.

    On a sparse model both arms must compute the same experts on the GPU: under `--expert-cache auto` the VRAM that
    streaming frees goes to expert slots, and CPU and GPU experts round differently, so an unpinned pair differs for
    that reason alone (evals/2026-12-09/a3b-kv-resident-identity: 0/12 probes identical unpinned, 12/12 pinned). The
    gate therefore takes one fixed `--expert-cache N` for both arms, sized to the arm with the least free VRAM (the
    whole cache in VRAM); ppl_gate.py already turns the adaptive swaps off."""
    out = Path(a.out)
    check_bases(a.prof, a.bases, a.qsa_min)
    if a.prof.get("moe_layers", 0):
        at = extra.index("--expert-cache") if "--expert-cache" in extra[:-1] else -1
        if at < 0 or not extra[at + 1].isdigit():
            raise SystemExit("resident on a sparse model needs one fixed --expert-cache N for both arms, the fit of "
                             "the arm with the whole cache in VRAM: auto gives the streamed arm more GPU experts")
    fmts, kv = a.prof.get("kv_resident_formats"), kv_of(extra)
    if fmts is not None and (kv or "fp16") not in fmts:
        raise SystemExit(f"--kv {kv} does not stream on {a.prof['name']}: --kv-resident takes {', '.join(fmts)}")
    res, files = {}, {}
    for b in a.bases:
        d = read_base_header(b)["first"]
        full = ppl_run(a, b, out / "full" / f"depth{d}", a.t, extra + ["--kv-resident", "0"])
        streamed = ppl_run(a, b, out / f"resident{a.resident}" / f"depth{d}", a.t, extra + ["--kv-resident", str(a.resident)])
        res[str(d)] = M.paired(M.load_rows(full), M.load_rows(streamed))
        files[str(d)] = [str(full), str(streamed)]
    write_summary(out, {"kind": "resident", "resident": a.resident, "engine_flags": extra, "buckets": res,
                        "rows_files": files})
    return 0


def pinned_experts(prof: dict, extra: list[str]) -> list[str]:
    """The engine flags for a generation run (`loops`, `ruler`) with the expert tiers pinned.

    On a sparse model the served engine moves experts between VRAM and the CPU as it decodes (`--adapt-swaps`), and
    under `--expert-cache auto` it lends the cache's last slots to KV when a deep prompt needs them. CPU and GPU experts
    round differently, so the placement a request meets depends on every request before it, and a greedy generation
    changes between two runs of one build (#104). Measured on the A3B at 32,768 (evals/2026-12-13/a3b-loops-pinning): unpinned, 2
    of 4 generations of 512 tokens diverged between runs, and seeds 0 and 1 of one greedy prompt disagreed in the same
    run; with `--adapt-swaps 0 --expert-cache 3900`, all 4 matched and the seeds agreed. A fixed cache below what the
    arm's whole KV leaves keeps the lending off, so the run takes one fixed `--expert-cache N`; the adaptive swaps are
    turned off here. The dense 27B has no experts to place."""
    if not prof.get("moe_layers", 0):
        return list(extra)
    at = extra.index("--expert-cache") if "--expert-cache" in extra[:-1] else -1
    if at < 0 or not extra[at + 1].isdigit():
        raise SystemExit("loops and ruler on a sparse model need one fixed --expert-cache N, below the slots the arm's "
                         "whole KV leaves (auto lends slots to KV and moves experts between requests, #104)")
    if "--adapt-swaps" in extra[:-1] and extra[extra.index("--adapt-swaps") + 1] != "0":
        raise SystemExit("loops and ruler pin the expert tiers: --adapt-swaps must be 0 (#104)")
    return list(extra) if "--adapt-swaps" in extra else list(extra) + ["--adapt-swaps", "0"]


def cmd_loops(a, extra) -> int:
    extra = pinned_experts(a.prof, extra)
    from engine import Engine
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    limit = a.context_limit or a.prof["context"]
    n_ctx = min(limit, max(read_base_header(b)["first"] + 1 for b in a.bases) + a.max_new + MARGIN)
    args = ["--model", str(Path(a.model).resolve()), "--max-context", str(n_ctx), *extra]
    eng = Engine(engine_bin(a), args, out / "engine.log")
    seeds = seeds_of(a.seeds)
    keys = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p}
    rows = []
    try:
        with open(out / "generations.jsonl", "w") as f:
            for b in a.bases:
                h = read_base_header(b)
                for c in range(min(a.chunks, h["n_chunk"])):
                    prompt = base_prefix(b, c)[: limit - a.max_new - MARGIN]   # the deepest bucket leaves room to generate
                    for s in seeds:
                        # --no-seed: s only numbers the repeat (a seeded request keeps drafts by its own draws alone)
                        r = eng.gen(prompt, a.max_new, seed=None if a.no_seed else s, **keys)
                        m = M.degeneration(r["tokens"], max_period=a.max_period, min_reps=a.min_reps)
                        row = {"bucket": h["first"], "chunk": c, "seed": s, "prompt_tokens": len(prompt), **m, "finish": r["finish"],
                               "reused": r["reused"], "tokens_out": r["tokens"]}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        rows.append(row)
                    print(f"  depth {h['first']} chunk {c}: {len(seeds)} seeds", flush=True)
    finally:
        eng.close()
    write_summary(out, {"kind": "loops", "engine_flags": extra, "sampling": keys, "seeds": seeds, "no_seed": a.no_seed,
                        "max_new": a.max_new,
                        "buckets": loops_summary(rows), "generations": str(out / "generations.jsonl")})
    return 0


def loops_summary(rows) -> dict:
    out = {}
    for d in sorted({r["bucket"] for r in rows}):
        rs = [r for r in rows if r["bucket"] == d]
        n = len(rs)
        out[str(d)] = {"generations": n, "loop_rate": sum(r["loop"] for r in rs) / n,
                       "seq_rep_4": sum(r["seq_rep_4"] for r in rs) / n,
                       "longest_repeat_frac": sum(r["longest_repeat_frac"] for r in rs) / n,
                       "distinct_4": M.distinct_n([r["tokens_out"] for r in rs], 4),
                       "mean_onset": sum(r["loop_onset"] for r in rs if r["loop"]) / max(1, sum(r["loop"] for r in rs))}
    return out


def cmd_ruler(a, extra) -> int:
    extra = pinned_experts(a.prof, extra)
    from engine import Engine
    from ruler import NOISE, TASKS, Builder
    from tokenizer import Tokenizer
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_gguf(a.tokenizer)
    hay = Path(a.haystack).read_text(encoding="utf-8") if a.haystack else NOISE
    bld = Builder(tok, hay, think_off=not a.think)
    depths = [int(x) for x in a.depths.split(",")] if a.depths else \
        [min(d, a.prof["context"] - a.max_new - MARGIN) for d in a.prof["depths"]]
    positions = [float(x) for x in a.positions.split(",")]
    tasks = a.tasks.split(",") if a.tasks else list(TASKS)
    if max(depths) + a.max_new + MARGIN > a.prof["context"]:
        raise SystemExit(f"depth {max(depths)} + {a.max_new} new + {MARGIN} is past the {a.prof['context']} context")
    args = ["--model", str(Path(a.model).resolve()), "--max-context", str(max(depths) + a.max_new + MARGIN), *extra]
    eng = Engine(engine_bin(a), args, out / "engine.log")
    rows = []
    try:
        with open(out / "cases.jsonl", "w") as f:
            for d in depths:
                for task in tasks:
                    for pos in (positions if task == "niah_single" else [positions[len(positions) // 2]]):
                        for i in range(a.samples):
                            case = bld.build(task, d, pos, i, a.seed)
                            r = eng.gen(case.ids, a.max_new)   # greedy: RULER scores the model's argmax answer
                            text = tok.decode(r["tokens"])
                            row = {"depth": d, "task": task, "position": pos, "index": i, "prompt_tokens": len(case.ids),
                                   "expected": case.expected, "output": text,
                                   "score": M.retrieval_score(text, case.expected)}
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            rows.append(row)
                print(f"  depth {d}: done", flush=True)
    finally:
        eng.close()
    write_summary(out, {"kind": "ruler", "engine_flags": extra, "tokenizer": a.tokenizer, "seed": a.seed,
                        "haystack": a.haystack or "noise", "buckets": ruler_summary(rows), "cases": str(out / "cases.jsonl")})
    return 0


def ruler_summary(rows) -> dict:
    out = {}
    for d in sorted({r["depth"] for r in rows}):
        rs = [r for r in rows if r["depth"] == d]
        by_task = {t: sum(r["score"] for r in rs if r["task"] == t) / max(1, sum(r["task"] == t for r in rs))
                   for t in sorted({r["task"] for r in rs})}
        single = [r for r in rs if r["task"] == "niah_single"]
        by_pos = {str(p): sum(r["score"] for r in single if r["position"] == p) / max(1, sum(r["position"] == p for r in single))
                  for p in sorted({r["position"] for r in single})}
        out[str(d)] = {"cases": len(rs), "mean": sum(by_task.values()) / len(by_task), "by_task": by_task,
                       "niah_single_by_position": by_pos, "worst_position": min(by_pos.values()) if by_pos else None}
    return out


def read_routing(path) -> list:
    """The engine's --dump-routing records: int32 layer, int32 k, k int32 ids, k float weights."""
    data = Path(path).read_bytes()
    recs, o = [], 0
    while o + 8 <= len(data):
        layer, k = struct.unpack_from("<ii", data, o)
        if not 0 < k <= 64:
            raise SystemExit(f"{path}: record at byte {o} has k {k}")
        ids = struct.unpack_from(f"<{k}i", data, o + 8)
        recs.append((layer, ids))
        o += 8 + 8 * k
    return recs


def cmd_routes(a, _extra) -> int:
    n_l = a.moe_layers or a.prof.get("moe_layers", 0)
    if not n_l:
        raise SystemExit(f"{a.prof['name'] or 'this model'} has no MoE layers: route flips do not apply "
                         f"(pass --moe-layers for a model without a profile)")
    pa = M.route_positions(read_routing(a.trace_a), n_l)
    pb = M.route_positions(read_routing(a.trace_b), n_l)
    res = M.route_flips(pa, pb)
    if a.rows:
        ra, rb = M.load_rows(a.rows[0]), M.load_rows(a.rows[1])
        keys = sorted(set(ra) & set(rb))
        mask = res["flip_mask"][a.skip:a.skip + len(keys)]
        if len(mask) != len(keys):
            raise SystemExit(f"{len(keys)} scored rows but {len(res['flip_mask']) - a.skip} traced positions after "
                             f"--skip {a.skip}: the traces do not cover the scored window")
        res["kld_split"] = M.split_kld_by_flip([rb[k][2] - ra[k][2] for k in keys], mask)
    res.pop("flip_mask")
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"kind": "routes", **res}, indent=1) + "\n")
    return 0


# ------------------------------------------------------------------ compare and gate
def compare(ref: dict, cand: dict) -> dict:
    kind = ref["kind"]
    if cand["kind"] != kind:
        raise SystemExit(f"cannot compare a {kind} run with a {cand['kind']} run")
    common = sorted(set(ref["buckets"]) & set(cand["buckets"]), key=int)
    if kind == "kld":
        b = {}
        for d in common:
            p = M.paired(M.load_rows(ref["rows_files"][d]), M.load_rows(cand["rows_files"][d]))
            p["ref_kld_mean"], p["cand_kld_mean"] = ref["buckets"][d]["kld_mean"], cand["buckets"][d]["kld_mean"]
            b[d] = p
        lo, hi = common[0], common[-1]
        growth = lambda s: s["buckets"][hi]["kld_mean"] / max(1e-12, s["buckets"][lo]["kld_mean"])
        return {"kind": "kld_pair", "buckets": b, "growth_ref": growth(ref), "growth_cand": growth(cand),
                "growth_from_to": [int(lo), int(hi)]}
    if kind in ("loops", "ruler"):
        return {"kind": f"{kind}_pair", "buckets": {d: pair_generations(kind, ref, cand, int(d)) for d in common}}
    if kind in ("invariance", "resident"):
        return {"kind": f"{kind}_pair", "ref": ref["buckets"], "cand": cand["buckets"]}
    raise SystemExit(f"nothing to compare for kind {kind}")


def pair_generations(kind: str, ref: dict, cand: dict, depth: int) -> dict:
    def load(s):
        path = s["generations"] if kind == "loops" else s["cases"]
        by = {}
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if (r.get("bucket") if kind == "loops" else r["depth"]) != depth:
                continue
            pid = (r["chunk"],) if kind == "loops" else (r["task"], r["position"], r["index"])
            by.setdefault(str(pid), {})[r.get("seed", 0)] = r
        return by
    rb, cb = load(ref), load(cand)
    mets = ("loop", "seq_rep_4", "longest_repeat_frac") if kind == "loops" else ("score",)
    out = {m: M.bootstrap_delta(rb, cb, m) for m in mets}
    if kind == "loops":
        out["prompts"] = len(rb)   # distinct prompts in the reference arm; the loops bar needs 16
        out["distinct_4_ref"] = ref["buckets"][str(depth)]["distinct_4"]
        out["distinct_4_cand"] = cand["buckets"][str(depth)]["distinct_4"]
    else:
        out["mean_ref"], out["mean_cand"] = ref["buckets"][str(depth)]["mean"], cand["buckets"][str(depth)]["mean"]
        out["worst_position_ref"] = ref["buckets"][str(depth)]["worst_position"]
        out["worst_position_cand"] = cand["buckets"][str(depth)]["worst_position"]
    return out


def judge(pair: dict, th: dict, lossless: bool) -> list:
    """[(gate, bucket, value, limit, ok, provisional)] for one comparison."""
    kind, res = pair["kind"], []

    def add(gate, bucket, value, limit, ok, inconclusive=False):
        res.append((gate, bucket, value, limit, bool(ok), th[gate].get("provisional", True), inconclusive))

    if kind == "kld_pair":
        for d, p in pair["buckets"].items():
            if lossless:
                add("depth_kld_identity", d, p["identical"] / p["rows"], 1.0, p["identical"] == p["rows"])
                continue
            add("depth_kld_mean", d, p["d_kld_upper95"], th["depth_kld_mean"]["max_upper95"],
                p["d_kld_upper95"] <= th["depth_kld_mean"]["max_upper95"])
            lim = th["depth_kld_p99"]["max_rel_delta"] * p["ref_kld_p99"]
            add("depth_kld_p99", d, p["d_kld_p99"], lim, p["d_kld_p99"] <= lim)
            add("depth_top1", d, p["d_top1_lo95_pp"], -th["depth_top1"]["max_drop_pp"],
                p["d_top1_lo95_pp"] >= -th["depth_top1"]["max_drop_pp"])
        if not lossless:
            g = th["depth_growth"]["max_ratio_over_ref"]
            add("depth_growth", "%d->%d" % tuple(pair["growth_from_to"]), pair["growth_cand"] / max(1e-12, pair["growth_ref"]),
                g, pair["growth_cand"] <= g * pair["growth_ref"])
    elif kind == "loops_pair":
        t = th["loops"]
        need = t.get("min_prompts", 16)
        for d, p in pair["buckets"].items():
            thin = p.get("prompts", need) < need
            add("loops", d + " loop_rate", p["loop"]["hi95"], t["max_loop_rate_hi95"],
                p["loop"]["hi95"] <= t["max_loop_rate_hi95"], thin)
            add("loops", d + " seq_rep_4", p["seq_rep_4"]["hi95"], t["max_seq_rep_4_hi95"],
                p["seq_rep_4"]["hi95"] <= t["max_seq_rep_4_hi95"], thin)
            dd = p["distinct_4_cand"] - p["distinct_4_ref"]
            add("loops", d + " distinct_4", dd, -t["max_distinct_4_drop"], dd >= -t["max_distinct_4_drop"], thin)
    elif kind == "ruler_pair":
        t = th["ruler"]
        for d, p in pair["buckets"].items():
            add("ruler", d + " mean", p["score"]["lo95"], -t["max_mean_drop_lo95"], p["score"]["lo95"] >= -t["max_mean_drop_lo95"])
            if p["worst_position_ref"] is not None:
                dw = p["worst_position_cand"] - p["worst_position_ref"]
                add("ruler", d + " worst_position", dw, -t["max_worst_position_drop"], dw >= -t["max_worst_position_drop"])
    elif kind == "resident_pair":
        for d, p in pair["cand"].items():
            add("kv_resident_identity", d, p["identical"] / p["rows"], 1.0, p["identical"] == p["rows"])
    elif kind == "invariance_pair":
        for d, by_t in pair["cand"].items():
            for t, p in by_t.items():
                ref = pair["ref"].get(d, {}).get(t)
                if lossless or ref is None:
                    add("width_invariance", f"{d} T={t}", p["argmax_changed"], 0, p["argmax_changed"] == 0)
                else:
                    lim = ref["argmax_changed"] + int(th["width_invariance"]["max_extra_argmax_frac"] * p["rows"])
                    add("width_invariance", f"{d} T={t}", p["argmax_changed"], lim, p["argmax_changed"] <= lim)
    return res


def cmd_compare(a, _extra) -> int:
    ref = json.loads((Path(a.ref) / "summary.json").read_text())
    cand = json.loads((Path(a.cand) / "summary.json").read_text())
    pair = compare(ref, cand)
    Path(a.out).write_text(json.dumps(pair, indent=1) + "\n")
    print(json.dumps(pair, indent=1))
    return 0


GATE_OF_KIND = {"kld_pair": "depth_kld", "loops_pair": "loops", "ruler_pair": "ruler", "resident_pair": "kv_resident",
                "invariance_pair": "width_invariance"}


def cmd_gate(a, _extra) -> int:
    th = gate_limits(json.loads(Path(a.thresholds).read_text()), a.prof["name"])
    applies = a.prof.get("gates")
    fails = 0
    print(f"{'gate':22} {'bucket':26} {'value':>12} {'limit':>12}  verdict")
    for path in a.pairs:
        pair = json.loads(Path(path).read_text())
        if applies is not None and GATE_OF_KIND.get(pair["kind"]) not in applies:
            print(f"{GATE_OF_KIND.get(pair['kind'], pair['kind']):22} {'(all)':26} {'':>12} {'':>12}  n/a on {a.prof['name']}")
            continue
        for gate, bucket, value, limit, ok, prov, thin in judge(pair, th, a.lossless):
            fails += (not ok) and not thin
            if thin:
                verdict = "INCONCLUSIVE (too few prompts; the loops bar needs 16 per bucket)"
            else:
                verdict = ("PASS" if ok else "FAIL") + (" (provisional limit)" if prov else "")
            print(f"{gate:22} {bucket:26} {value:12.6g} {limit:12.6g}  {verdict}")
    print("FAIL" if fails else "PASS", f"({fails} failing)" if fails else "")
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def engine_cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--profile", help="qwen4-35b-a3b, qwen4-flash or qwen4-27b (tools/longctx/profiles.json)")
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--engine-bin")
        return p

    for name, h in (("kld", "depth KLD per bucket"), ("invariance", "the same rows at several verify widths"),
                    ("resident", "--kv-resident R against the whole cache in VRAM")):
        p = engine_cmd(name, h)
        p.add_argument("--bases", nargs="+", required=True)
        p.add_argument("--t", type=int, default=3)
        p.add_argument("--chunks", type=int, default=0, help="the first N chunks of each base (0: all)")
        p.add_argument("--qsa-min", type=int, default=None, help="default: the profile's (2052 sparse, 0 dense)")
        if name == "invariance":
            p.add_argument("--widths", default="1,3,8")
        if name == "resident":
            p.add_argument("--resident", type=int, default=20480, help="cells kept in VRAM (the engine's floor is 20,480)")
    p = engine_cmd("loops", "seeded long generations from each base's prefix")
    p.add_argument("--bases", nargs="+", required=True)
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--seeds", default="0-3")
    p.add_argument("--no-seed", action="store_true",
                   help="send no seed (--seeds then numbers the repeats): the sampled arm where drafts are drawn")
    p.add_argument("--max-new", type=int, default=2048)
    p.add_argument("--qsa-min", type=int, default=None)
    p.add_argument("--context-limit", type=int, default=0, help="default: the profile's context; prompts are cut to fit")
    p.add_argument("--temperature", type=float, default=0.0, help="0: greedy, the most loop-prone decoding (1904.09751)")
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--max-period", type=int, default=256)
    p.add_argument("--min-reps", type=int, default=4)
    p = engine_cmd("ruler", "RULER-style retrieval at depth")
    p.add_argument("--tokenizer", required=True, help="a GGUF of the same model (header only: the tokenizer)")
    p.add_argument("--depths", default="", help="default: the profile's depths, the deepest cut to fit --max-new")
    p.add_argument("--positions", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    p.add_argument("--tasks", default="")
    p.add_argument("--samples", type=int, default=4, help="cases per task, depth and position")
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--haystack", help="a text file for the haystack (default: RULER's noise sentences)")
    p.add_argument("--think", action="store_true", help="leave thinking on (default: an empty think block)")
    p = sub.add_parser("routes", help="MoE route flips between two --dump-routing traces")
    p.add_argument("trace_a")
    p.add_argument("trace_b")
    p.add_argument("--moe-layers", type=int, default=0, help="default: the profile's")
    p.add_argument("--profile")
    p.add_argument("--rows", nargs=2)
    p.add_argument("--skip", type=int, default=0, help="traced positions before the first scored row")
    p.add_argument("--out")
    p = sub.add_parser("compare", help="pair a reference run directory with a candidate's")
    p.add_argument("ref")
    p.add_argument("cand")
    p.add_argument("--out", required=True)
    p = sub.add_parser("gate", help="apply the thresholds to comparisons")
    p.add_argument("pairs", nargs="+")
    p.add_argument("--thresholds", default=str(THRESHOLDS))
    p.add_argument("--lossless", action="store_true", help="the change claims unchanged output: demand identical rows")
    p.add_argument("--profile", help="skip the gates that do not apply to this model")
    a, extra = ap.parse_known_args(argv)
    if a.cmd != "compare":
        a.prof = load_profile(getattr(a, "profile", None))
        if getattr(a, "qsa_min", 0) is None:
            a.qsa_min = a.prof["qsa_min"]
    if extra and a.cmd in ("routes", "compare", "gate"):
        ap.error(f"unknown arguments: {' '.join(extra)}")
    return {"kld": cmd_kld, "invariance": cmd_invariance, "resident": cmd_resident, "loops": cmd_loops,
            "ruler": cmd_ruler, "routes": cmd_routes, "compare": cmd_compare, "gate": cmd_gate}[a.cmd](a, extra)


if __name__ == "__main__":
    sys.exit(main())
