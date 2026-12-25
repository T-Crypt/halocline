#!/usr/bin/env python3
"""Long-context prefill gate runs for PR #117 (fix117 against main 4275fc5).

Runs the card gate the maintainer asked for, one fresh `halocline --serve` process per run:

  1. long64k   : a 66,617-token prompt (>64K) in 4,096-token chunks, int8 KV, REF vs NEW.
  2. kv_stream : the same prompt with --kv int8 --kv-resident 20480 at --max-context 262144, REF vs NEW.
  3. cpu_spill : the same prompt with --expert-cache 128 --mmap-experts --prefill-cpu-share 1.0
                 (small expert cache, file-backed experts, CPU prompt experts), REF vs NEW.
  4. abba262k  : --max-context 262144 with --kv int8 and --prefill auto, order REF NEW NEW REF.

The prompt is built from data/bench/prefill.ids exactly as the bench does (before + nonce + body * 4 + after).
The engine protocol is the one tools/longctx/engine.py drives (GEN over stdin, PP/PL progress, P logprobs, T
tokens, DONE/ERR), extended here to keep PP/PL lines and P logprob rows for comparison and speed tables.

Usage:
  python3 run_long_runs.py --validate-cpu          # CPU-only syntax/flag/prompt validation, no engine start
  python3 run_long_runs.py --out DIR               # the card run (checks GPU idle before every run)

Outputs: DIR/<scenario>/<run>/{engine.log,stdout.log,run.json}, DIR/summary.json, and the README results table
between its <!-- results:start --> and <!-- results:end --> markers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_repo_root() -> Path:
    p = HERE
    for parent in [p, *p.parents]:
        if (parent / "tools" / "longctx" / "engine.py").is_file() and (parent / "data" / "bench").is_dir():
            return parent
    raise SystemExit("cannot find the halocline repository root above %s" % HERE)


REPO = find_repo_root()
DEFAULT_PACK = Path("/home/sam/projects/halocline/models/QFN-UD-IQ4_XS-draft64.halo")
DEFAULT_REF = Path("/home/sam/halopr2-notes/buildmain/bin/halocline")
DEFAULT_NEW = Path("/home/sam/halopr2-notes/build117/bin/halocline")
REF_SHA_PREFIX = "6710cb12"
NEW_SHA_PREFIX = "754be3c1"
DEFAULT_PROFILE = REPO / "data" / "profiles" / "qwen4exp-48x512.prof"
DEFAULT_OUT = Path("/home/sam/halopr2-notes/long-runs-117")
README = HERE / "README.md"
RESULTS_START = "<!-- results:start -->"
RESULTS_END = "<!-- results:end -->"
NONCE = [1001, 2002, 3003, 4004]
COMMON_FLAGS = [
    "--gpu", "0",
    "--spec", "0",
    "--adapt-swaps", "0",
    "--prompt-cache", "0",
    "--prompt-cache-every", "0",
]

SCENARIOS = [
    {
        "name": "long64k",
        "kind": "pair",
        "runs": ["REF", "NEW"],
        "flags": ["--kv", "int8", "--max-context", "131072", "--expert-cache", "2000",
                  "--prefill", "4096", "--resident-experts"],
        "why": "long multi-chunk prompt over 64K: output equivalence and prefill speed",
    },
    {
        "name": "kv_stream",
        "kind": "pair",
        "runs": ["REF", "NEW"],
        "flags": ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
                  "--expert-cache", "2000", "--prefill", "4096", "--resident-experts"],
        "why": "streamed KV at 20480 resident cells over the same long prompt",
    },
    {
        "name": "cpu_spill",
        "kind": "pair",
        "runs": ["REF", "NEW"],
        "flags": ["--kv", "int8", "--max-context", "131072", "--expert-cache", "128",
                  "--prefill", "4096", "--mmap-experts", "--prefill-cpu-share", "1.0"],
        "why": "small expert cache, file-backed (spill) experts and CPU prompt experts",
    },
    {
        "name": "abba262k",
        "kind": "abba",
        "runs": ["REF", "NEW", "NEW", "REF"],
        "flags": ["--kv", "int8", "--max-context", "262144", "--expert-cache", "2000",
                  "--prefill", "auto", "--resident-experts"],
        "why": "ABBA timing at --max-context 262144 on the long prompt",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_id_lines(path: Path) -> list[list[int]]:
    lines = []
    for line in path.read_text().splitlines():
        ids = [int(x) for x in re.split(r"[,\s]+", line.strip()) if x]
        if ids:
            lines.append(ids)
    return lines


def build_prompt(copies: int = 4) -> tuple[list[int], dict]:
    lines = read_id_lines(REPO / "data" / "bench" / "prefill.ids")
    if len(lines) != 3:
        raise SystemExit("data/bench/prefill.ids must have three lines (before, body, after)")
    before, body, after = lines
    ids = before + list(NONCE) + body * copies + after
    meta = {
        "fixture": str(REPO / "data" / "bench" / "prefill.ids"),
        "fixture_sha256": sha256_file(REPO / "data" / "bench" / "prefill.ids"),
        "before": len(before), "body": len(body), "after": len(after), "copies": copies,
        "nonce": list(NONCE), "total": len(ids),
        "sha256": sha256_text(",".join(str(t) for t in ids)),
        "min_id": min(ids), "max_id": max(ids),
    }
    if len(ids) <= 65536:
        raise SystemExit("prompt is %d tokens, not over 64K" % len(ids))
    return ids, meta


def gpu_idle_report() -> dict:
    """Only kwin_wayland may be listed among the compute apps."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "apps": [], "busy": [], "error": "%s: %s" % (type(e).__name__, e)}
    if r.returncode != 0:
        return {"ok": False, "apps": [], "busy": [],
                "error": "nvidia-smi exit %d: %s" % (r.returncode, (r.stderr or "").strip())}
    apps = []
    busy = []
    for line in r.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        pid = int(parts[0]) if parts and parts[0].isdigit() else None
        name = parts[1] if len(parts) > 1 else ""
        mem = parts[2] if len(parts) > 2 else ""
        app = {"pid": pid, "name": name, "memory": mem}
        apps.append(app)
        base = os.path.basename(name).lower()
        if "kwin_wayland" not in base:
            busy.append(app)
    return {"ok": not busy, "apps": apps, "busy": busy, "error": ""}


def parse_info_lines(lines: list[str]) -> dict:
    info = {}
    for line in lines:
        s = line[5:] if line.startswith("INFO ") else line
        for m in re.finditer(r"([A-Za-z0-9_]+)=([^\s]*)", s):
            info[m.group(1)] = m.group(2)
    return info


def info_int(info: dict, key: str, default=None):
    try:
        return int(float(info.get(key, "")))
    except (TypeError, ValueError):
        return default


def parse_done(line: str) -> dict:
    f = line.split()
    if len(f) != 16 or f[0] != "DONE":
        return {"error": "invalid DONE row"}

    def gi(i, default=None):
        try:
            return int(f[i])
        except (IndexError, ValueError):
            return default
    def gf(i, default=None):
        try:
            return float(f[i])
        except (IndexError, ValueError):
            return default
    return {
        "generated": gi(1), "prompt_tokens": gi(2),
        "prompt_ms": gf(3), "decode_ms": gf(4),
        "finish": f[5] if len(f) > 5 else None,
        "drafts_accepted": gi(6), "drafts_offered": gi(7),
        "reused": gi(8), "hits": gi(9), "lookups": gi(10),
        "ram_blobs": gi(11), "file_blobs": gi(12), "file_mb": gf(13),
        "read_n": gi(14), "offloaded": gi(15),
    }


def parse_p_line(line: str) -> dict:
    parts = line.split()
    try:
        tag, pick, lp, *items = parts
        pick_id, pick_lp = int(pick), float(lp)
        alts = [[int(a), float(b)] for a, b in (item.split(":") for item in items)]
        if tag != "P" or not math.isfinite(pick_lp) or not all(math.isfinite(b) for _, b in alts):
            raise ValueError("invalid log probability")
    except ValueError:
        return {"error": "invalid P row", "raw": line.strip()}
    return {"pick": pick_id, "lp": pick_lp, "alts": alts, "raw": line.strip()}


def is_error_line(line: str) -> bool:
    low = line.lower()
    return (": error: " in low or line.startswith("ERR ") or "halo error:" in low
            or "stall report" in low or "no progress for" in low)


def parse_engine_log(text: str) -> dict:
    lines = text.splitlines()
    errors = [l for l in lines if is_error_line(l)]
    warnings = [l for l in lines if ": warning: " in l.lower() or l.lower().startswith("halo warning:")]
    chunk_lines = [l for l in lines if ("prompt chunk" in l or "prompt path borrows" in l
                                        or "prompt path allocates" in l or "prompt path lends" in l)]
    read_lines = [l for l in lines if re.search(r"prompt \d+ tokens =", l)]
    tier_lines = [l for l in lines if any(s in l for s in (
        "experts live in VRAM", "resident RAM mode", "RAM floor", "experts on SSD",
        "expert cache ", "elastic KV", "spill_experts", "VRAM ok", "VRAM free with everything",
        "prompt path allocates", "prompt path borrows", "RAM top-up", "FileExpertSource: copied"))]
    return {
        "errors": errors, "warnings": warnings, "chunk_lines": chunk_lines,
        "prompt_read_lines": read_lines, "expert_tier_lines": tier_lines,
        "line_count": len(lines), "tail": lines[-8:] if lines else [],
    }


def classify_start_failure(rc, stderr_text: str) -> tuple[str, str]:
    lines = [l.strip() for l in stderr_text.splitlines() if l.strip()]
    err_lines = [l for l in lines if is_error_line(l)]
    reason = err_lines[-1] if err_lines else (lines[-1] if lines else "engine exited before READY")
    low = (stderr_text + " " + reason).lower()
    refused_marks = ("no vram is left for the expert cache", "refused", "too high:",
                     "invalid flag", "unknown flag", "unknown argument", "needs a value",
                     "not fit", "no vram")
    if rc == 78 or any(m in low for m in refused_marks):
        return "refused", reason
    return "start_failed", reason


def run_engine(bin_path: Path, flags: list[str], prompt_ids: list[int], max_new: int,
               logprobs: int, outdir: Path, timeout: int, scenario: str, run_name: str,
               arm: str, order: int) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    stdout_path = outdir / "stdout.log"
    stderr_path = outdir / "engine.log"
    cmd = [str(bin_path), "--serve", *flags]
    result = {
        "scenario": scenario, "run": run_name, "arm": arm, "order": order,
        "binary": str(bin_path), "binary_sha256": sha256_file(bin_path) if bin_path.is_file() else None,
        "argv": cmd, "engine_flags": flags,
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
        "status": None, "exit_code": None, "reason": None,
        "ready_context": None, "load_s": None, "info": {},
        "raw_logs": {"stdout": str(stdout_path), "stderr": str(stderr_path)},
        "request": {}, "log": {},
    }
    if not bin_path.is_file():
        result["status"] = "missing_binary"
        result["reason"] = "no engine binary at %s" % bin_path
        return result
    errf = open(stderr_path, "w", encoding="utf-8", errors="replace")
    outf = open(stdout_path, "w", encoding="utf-8", errors="replace")
    timed_out = threading.Event()
    proc = None
    timer = None
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
                                text=True, encoding="utf-8", errors="replace", bufsize=1, cwd=str(REPO))
        def _kill():
            timed_out.set()
            try:
                proc.kill()
            except Exception:
                pass
        timer = threading.Timer(timeout, _kill)
        timer.daemon = True
        timer.start()
        info = {}
        info_lines = []
        extra_before_ready = []
        ready = False
        ready_ctx = None
        # ---- start: INFO lines, then READY <ctx>
        while True:
            line = proc.stdout.readline()
            if line == "":
                break
            outf.write(line)
            outf.flush()
            s = line.rstrip("\n")
            if s.startswith("INFO "):
                info_lines.append(s)
            if s.startswith("READY"):
                ready = True
                parts = s.split()
                ready_ctx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                break
            if not s.startswith(("INFO ", "AUTO_FLAGS", "conv ")):
                extra_before_ready.append(s)
        result["info"] = info
        result["load_s"] = time.perf_counter() - started
        result["ready_context"] = ready_ctx
        if not ready:
            errf.flush()
            if timed_out.is_set():
                result["status"] = "timeout"
                result["reason"] = "engine did not reach READY within %d s" % timeout
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except Exception:
                    pass
            else:
                try:
                    rc = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=10)
                stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
                status, reason = classify_start_failure(rc, stderr_text)
                result["status"] = status
                result["exit_code"] = rc
                result["reason"] = reason
            result["log"] = parse_engine_log(stderr_path.read_text(encoding="utf-8", errors="replace"))
            return result
        info = parse_info_lines(info_lines)
        result["info"] = info
        # ---- one GEN request
        pp = []
        pl_count = 0
        plog = []
        tokens = []
        reused = resume = None
        done = None
        err_line = None
        first_token_t = None
        request_timeout = False
        req = "GEN %d logprobs=%d temperature=0 %s\n" % (
            max_new, logprobs, ",".join(str(t) for t in prompt_ids))
        t_write0 = time.perf_counter()
        try:
            proc.stdin.write(req)
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            err_line = "writing GEN failed: %s" % e
        t_sent = time.perf_counter()
        if err_line is None:
            prev_done = 0
            while True:
                line = proc.stdout.readline()
                if line == "":
                    break
                outf.write(line)
                outf.flush()
                s = line.rstrip("\n")
                if s.startswith("PP "):
                    parts = s.split()
                    if len(parts) >= 5:
                        try:
                            done_at = int(parts[1]); total = int(parts[2])
                            ms = float(parts[3]); tok_s = float(parts[4])
                            pp.append({"done": done_at, "total": total, "ms": ms,
                                       "tok_s": tok_s, "delta": done_at - prev_done})
                            prev_done = done_at
                        except ValueError:
                            pass
                elif s.startswith("PL "):
                    pl_count += 1
                elif s.startswith("P "):
                    plog.append(parse_p_line(s))
                elif s.startswith("T "):
                    parts = s.split()
                    if len(parts) > 1:
                        try:
                            tokens.append(int(parts[1]))
                            if first_token_t is None:
                                first_token_t = time.perf_counter()
                        except ValueError:
                            pass
                elif s.startswith("REUSED "):
                    try: reused = int(s.split()[1])
                    except (IndexError, ValueError): pass
                elif s.startswith("RESUME "):
                    try: resume = int(s.split()[1])
                    except (IndexError, ValueError): pass
                elif s.startswith("DONE"):
                    done = parse_done(s)
                    break
                elif s.startswith("ERR"):
                    err_line = s.strip()
                    break
        # close cleanly
        try:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            rc = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait(timeout=10)
            request_timeout = True
        t_end = time.perf_counter()
        result["exit_code"] = rc
        prompt_ms = done.get("prompt_ms") if done else None
        read_n = done.get("read_n") if done else None
        if read_n is None and done is not None:
            read_n = done.get("prompt_tokens")
        request = {
            "prompt_tokens_sent": len(prompt_ids), "max_new": max_new, "logprobs": logprobs,
            "tokens": tokens, "logprobs_rows": plog,
            "pp": pp, "pp_chunks": len(pp), "pl_count": pl_count,
            "pp_deltas": [p["delta"] for p in pp],
            "reused": reused if reused is not None else (done or {}).get("reused"),
            "resume": resume, "done": done, "err": err_line,
            "write_s": t_sent - t_write0,
            "ttft_s": (first_token_t - t_sent) if first_token_t is not None else None,
            "wall_s": t_end - t_sent,
            "prompt_ms": prompt_ms,
            "read_n": read_n,
            "prefill_tok_s": (float(read_n) / (prompt_ms / 1000.0)) if prompt_ms else None,
        }
        result["request"] = request
        if timed_out.is_set() or request_timeout:
            result["status"] = "timeout"
            result["reason"] = "request did not finish within %d s" % timeout
        elif err_line is not None:
            result["status"] = "request_failed"
            result["reason"] = err_line
        elif done is None:
            result["status"] = "request_failed"
            result["reason"] = "engine exited mid-request (exit %s)" % rc
        else:
            result["status"] = "ok"
        errf.flush()
        result["log"] = parse_engine_log(stderr_path.read_text(encoding="utf-8", errors="replace"))
        return result
    finally:
        if timer is not None:
            timer.cancel()
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        try:
            outf.close()
        except Exception:
            pass
        try:
            errf.close()
        except Exception:
            pass


def trace_error(run: dict) -> str | None:
    req = run.get("request", {})
    done = req.get("done") or {}
    tokens, rows = req.get("tokens", []), req.get("logprobs_rows", [])
    if run.get("exit_code") != 0:
        return "expected a clean engine exit"
    if (done.get("finish") != "length" or done.get("reused") != 0 or req.get("reused", 0) != 0
            or done.get("drafts_accepted") != 0 or done.get("drafts_offered") != 0
            or done.get("read_n") != done.get("prompt_tokens")
            or any(v is None or v < 0 or not math.isfinite(v) for k, v in done.items() if k != "finish")):
        return "invalid DONE for a fresh greedy request without drafting"
    if not tokens or not (len(rows) == len(tokens) == done.get("generated") == req.get("max_new")):
        return "incomplete P, T or DONE counts"
    width = req.get("logprobs", 0)
    for i, (token, row) in enumerate(zip(tokens, rows)):
        alts = row.get("alts", [])
        if (row.get("pick") != token or not alts or len(alts) != width or len({a for a, _ in alts}) != width
                or alts[0] != [token, row["lp"]] or not math.isfinite(row["lp"])
                or not all(a >= 0 and math.isfinite(b) and b <= 0 for a, b in alts)):
            return f"invalid P row at step {i}"
    return None


def comparison(ref: dict | None, new: dict | None, lp_tol: float) -> dict:
    out = {"ref_run": ref.get("run") if ref else None, "new_run": new.get("run") if new else None,
           "ref_status": ref.get("status") if ref else None,
           "new_status": new.get("status") if new else None,
           "ok": False}
    if not ref or not new:
        out["reason"] = "missing run"
        return out
    if ref.get("status") != "ok" or new.get("status") != "ok":
        out["reason"] = "ref=%s new=%s" % (ref.get("status"), new.get("status"))
        return out
    for arm in (ref, new):
        error = trace_error(arm)
        if error:
            out["reason"] = error
            return out
    rq, nq = ref["request"], new["request"]
    rt, nt = rq.get("tokens", []), nq.get("tokens", [])
    rp, np_ = rq.get("logprobs_rows", []), nq.get("logprobs_rows", [])
    tokens_equal = rt == nt
    exact_p_lines = [r.get("raw") for r in rp] == [r.get("raw") for r in np_]
    pick_equal = True
    alt_ids_equal = True
    max_lp_diff = 0.0
    first_diff = None
    for i in range(min(len(rp), len(np_))):
        a, b = rp[i], np_[i]
        if a.get("pick") != b.get("pick"):
            pick_equal = False
            first_diff = first_diff if first_diff is not None else {"step": i, "kind": "pick",
                                                                     "ref": a.get("pick"), "new": b.get("pick")}
        if a.get("lp") is not None and b.get("lp") is not None:
            d = abs(float(a["lp"]) - float(b["lp"]))
            max_lp_diff = max(max_lp_diff, d)
        a_ids = [x[0] for x in a.get("alts", [])]
        b_ids = [x[0] for x in b.get("alts", [])]
        if a_ids != b_ids:
            alt_ids_equal = False
            first_diff = first_diff if first_diff is not None else {"step": i, "kind": "alt_ids",
                                                                     "ref": a_ids, "new": b_ids}
        else:
            for (_, la), (_, lb) in zip(a.get("alts", []), b.get("alts", [])):
                max_lp_diff = max(max_lp_diff, abs(float(la) - float(lb)))
    if not tokens_equal:
        idx = next((i for i in range(min(len(rt), len(nt))) if rt[i] != nt[i]), min(len(rt), len(nt)))
        first_diff = first_diff if first_diff is not None else {
            "kind": "token", "index": idx,
            "ref": rt[idx] if idx < len(rt) else None, "new": nt[idx] if idx < len(nt) else None}
    lp_len_equal = len(rp) == len(np_)
    out.update({
        "tokens_equal": tokens_equal, "tokens_ref": rt, "tokens_new": nt,
        "pick_equal": pick_equal, "alt_ids_equal": alt_ids_equal,
        "logprob_rows_equal": lp_len_equal, "exact_p_lines_equal": exact_p_lines,
        "max_abs_dlogp": max_lp_diff, "lp_tol": lp_tol, "first_diff": first_diff,
        "pp_chunks_ref": rq.get("pp_chunks"), "pp_chunks_new": nq.get("pp_chunks"),
        "pp_deltas_ref": rq.get("pp_deltas"), "pp_deltas_new": nq.get("pp_deltas"),
        "pp_sizes_equal": rq.get("pp_deltas") == nq.get("pp_deltas"),
        "prompt_tokens_ref": rq.get("prompt_tokens_sent"), "prompt_tokens_new": nq.get("prompt_tokens_sent"),
    })
    out["ok"] = (tokens_equal and pick_equal and alt_ids_equal and lp_len_equal
                 and max_lp_diff <= lp_tol and len(rt) == len(nt) and len(rt) > 0)
    return out


def run_checks(scenario: str, run: dict, prompt_len: int) -> list[str]:
    """Gate checks that should hold for a successful run; returns failure strings."""
    fails = []
    if run.get("status") != "ok":
        return fails
    req = run.get("request", {})
    done = req.get("done") or {}
    if done.get("prompt_tokens") != prompt_len:
        fails.append("prompt tokens %s != expected %d" % (done.get("prompt_tokens"), prompt_len))
    error = trace_error(run)
    if error:
        fails.append(error)
    if req.get("pp_chunks", 0) < 2:
        fails.append("only %d PP chunk lines for a multi-chunk long prompt" % req.get("pp_chunks", 0))
    errors = run.get("log", {}).get("errors", [])
    if errors:
        fails.append("engine log has errors: %s" % errors[-1][:160])
    info = run.get("info", {})
    ctx = info_int(info, "context")
    if ctx is None:
        fails.append("INFO context missing")
    if scenario == "kv_stream":
        kv_res = info_int(info, "kv_resident", 0)
        if not kv_res or kv_res <= 0:
            fails.append("streamed KV not observed: INFO kv_resident=%s" % info.get("kv_resident"))
    if scenario == "cpu_spill":
        spill = info_int(info, "spill_experts", 0) or 0
        slots = info_int(info, "expert_slots")
        if spill <= 0:
            fails.append("spill path not observed: INFO spill_experts=%s" % info.get("spill_experts"))
        if slots is None:
            fails.append("INFO expert_slots missing")
        elif slots > 1000:
            fails.append("expert cache not small: INFO expert_slots=%s" % slots)
        file_mb = done.get("file_mb")
        if file_mb is not None and file_mb <= 0:
            fails.append("no file-backed expert bytes reported: file_mb=%s" % file_mb)
    return fails


def timing_summary(runs: list[dict]) -> dict:
    recs = []
    for r in runs:
        if r.get("status") != "ok":
            continue
        req = r.get("request", {})
        recs.append({
            "run": r.get("run"), "arm": r.get("arm"),
            "prompt_ms": req.get("prompt_ms"),
            "prefill_tok_s": req.get("prefill_tok_s"),
            "ttft_s": req.get("ttft_s"),
            "wall_s": req.get("wall_s"),
            "pp_chunks": req.get("pp_chunks"),
        })
    out = {"runs": recs}
    for arm in ("REF", "NEW"):
        xs = [x["prompt_ms"] for x in recs if x["arm"] == arm and x["prompt_ms"] is not None]
        ys = [x["prefill_tok_s"] for x in recs if x["arm"] == arm and x["prefill_tok_s"] is not None]
        zs = [x["ttft_s"] for x in recs if x["arm"] == arm and x["ttft_s"] is not None]
        if xs:
            out[arm] = {
                "n": len(xs), "prompt_ms_mean": sum(xs) / len(xs),
                "prompt_ms_min": min(xs), "prompt_ms_max": max(xs),
                "prefill_tok_s_mean": (sum(ys) / len(ys)) if ys else None,
                "ttft_s_mean": (sum(zs) / len(zs)) if zs else None,
            }
    return out


def results_table(summary: dict) -> str:
    lines = [
        "| Scenario | Run | Arm | Status | PP chunks | Prompt tokens | Prompt ms | Prefill tok/s | TTFT s | Note |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    runs_by_scn = {}
    for r in summary.get("runs", []):
        runs_by_scn.setdefault(r["scenario"], []).append(r)
        req = r.get("request", {})
        done = req.get("done") or {}
        note = "; ".join(r.get("checks_failed") or []) if r.get("checks_failed") else ""
        status = r.get("status") or "?"
        if status != "ok" and r.get("reason"):
            status = "%s: %s" % (status, str(r["reason"]).replace("|", "/")[:120])
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["scenario"], r["run"], r["arm"], status.replace("|", "/"),
            req.get("pp_chunks", "-"),
            done.get("prompt_tokens", "-"),
            ("%.0f" % req["prompt_ms"]) if req.get("prompt_ms") is not None else "-",
            ("%.1f" % req["prefill_tok_s"]) if req.get("prefill_tok_s") is not None else "-",
            ("%.2f" % req["ttft_s"]) if req.get("ttft_s") is not None else "-",
            note.replace("|", "/")[:160]))
    comps = summary.get("comparisons", {})
    if comps:
        lines += ["", "| Comparison | Status | Tokens equal | max abs dlogp | PP chunks (ref/new) | Notes |",
                  "|---|---|---|---:|---|---|"]
        for name, c in comps.items():
            if "pairs" in c:
                for pname, p in c["pairs"].items():
                    note = p.get("reason", "")
                    if p.get("first_diff"):
                        note = note or ("first diff: %s" % json.dumps(p["first_diff"])[:120])
                    if p.get("pp_sizes_equal") is False:
                        note = (note + "; " if note else "") + "chunk sizes differ"
                    if p.get("ref_status") not in (None, "ok") or p.get("new_status") not in (None, "ok"):
                        verdict = "N/A (%s/%s)" % (p.get("ref_status"), p.get("new_status"))
                    else:
                        verdict = "PASS" if p.get("ok") else "FAIL"
                    lines.append("| %s %s | %s | %s | %s | %s/%s | %s |" % (
                        name, pname, verdict,
                        p.get("tokens_equal", "-"),
                        ("%.2g" % p["max_abs_dlogp"]) if p.get("max_abs_dlogp") is not None else "-",
                        p.get("pp_chunks_ref", "-"), p.get("pp_chunks_new", "-"),
                        str(note).replace("|", "/")))
            else:
                note = c.get("reason", "")
                if c.get("ref_status") not in (None, "ok") or c.get("new_status") not in (None, "ok"):
                    verdict = "N/A (%s/%s)" % (c.get("ref_status"), c.get("new_status"))
                else:
                    verdict = "PASS" if c.get("ok") else "FAIL"
                lines.append("| %s | %s | %s | %s | %s/%s | %s |" % (
                    name, verdict, c.get("tokens_equal", "-"),
                    ("%.2g" % c["max_abs_dlogp"]) if c.get("max_abs_dlogp") is not None else "-",
                    c.get("pp_chunks_ref", "-"), c.get("pp_chunks_new", "-"),
                    str(note).replace("|", "/")))
        abba = summary.get("abba")
        if abba:
            lines += ["", "ABBA timing (ok runs): " + json.dumps(abba, sort_keys=True)]
    return "\n".join(lines)


def update_readme(summary: dict) -> None:
    if not README.is_file():
        return
    text = README.read_text()
    if RESULTS_START not in text or RESULTS_END not in text:
        return
    start = text.index(RESULTS_START) + len(RESULTS_START)
    end = text.index(RESULTS_END)
    new = text[:start] + "\n" + results_table(summary) + "\n" + text[end:]
    README.write_text(new)


def write_summary(out: Path, summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    update_readme(summary)


def scenario_flags(scn: dict, args) -> list[str]:
    flags = ["--model", str(args.pack), *COMMON_FLAGS, "--expert-profile", str(args.expert_profile),
             *scn["flags"]]
    if scn["name"] == "abba262k" and args.abba_resident <= 0:
        # --abba-resident N switches ABBA to streamed KV if whole-KV int8 does not fit the card.
        pass
    if scn["name"] == "abba262k" and args.abba_resident > 0:
        flags += ["--kv-resident", str(args.abba_resident)]
    return flags


def validate_cpu(args) -> int:
    """CPU-only checks: binaries, sha prefixes, --help, --gpu-plan under CUDA_VISIBLE_DEVICES=-1, prompt fit."""
    ok = True
    report = {}
    prompt_ids, prompt_meta = build_prompt(args.prompt_copies)
    report["prompt"] = prompt_meta
    print("prompt: %d tokens (before %d + nonce %d + body %d x %d + after %d), max id %d, sha %s" % (
        prompt_meta["total"], prompt_meta["before"], len(NONCE), prompt_meta["body"],
        prompt_meta["copies"], prompt_meta["after"], prompt_meta["max_id"], prompt_meta["sha256"][:16]))
    if not args.expert_profile.is_file():
        print("VALIDATION FAIL: expert profile missing: %s" % args.expert_profile)
        ok = False
    if not args.pack.is_file():
        print("VALIDATION FAIL: pack missing: %s" % args.pack)
        ok = False
    for arm, bin_path, expected_prefix in (("REF", args.ref_bin, REF_SHA_PREFIX),
                                           ("NEW", args.new_bin, NEW_SHA_PREFIX)):
        rec = {"path": str(bin_path), "exists": bin_path.is_file()}
        if not bin_path.is_file():
            report[arm] = rec
            print("VALIDATION FAIL: %s binary missing: %s" % (arm, bin_path))
            ok = False
            continue
        digest = sha256_file(bin_path)
        rec["sha256"] = digest
        rec["sha_prefix_ok"] = digest.startswith(expected_prefix) or args.allow_any_binary
        if not rec["sha_prefix_ok"]:
            print("VALIDATION FAIL: %s sha %s does not start %s" % (arm, digest[:16], expected_prefix))
            ok = False
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        # --help works CPU-only and lists the flags these commands use.
        r = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True, env=env, timeout=60)
        help_text = (r.stdout or "") + (r.stderr or "")
        rec["help_rc"] = r.returncode
        needed = ["--serve", "--model", "--max-context", "--kv", "--kv-resident", "--prefill",
                  "--expert-cache", "--resident-experts", "--mmap-experts", "--resident-cpu-experts",
                  "--prefill-cpu-share", "--adapt-swaps", "--spec", "--prompt-cache",
                  "--expert-profile", "--gpu-plan"]
        missing = [f for f in needed if f not in help_text]
        rec["help_missing"] = missing
        if r.returncode != 0 or missing:
            print("VALIDATION FAIL: %s --help rc=%s missing=%s" % (arm, r.returncode, missing))
            ok = False
        # Each scenario's flags parse under -1; --gpu-plan stops at the GPU choice with its JSON error.
        rec["scenarios"] = {}
        for scn in args.only:
            flags = scenario_flags(scn, args)
            cmd = [str(bin_path), "--gpu-plan", *flags]
            rp = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
            entry = {"rc": rp.returncode, "cmd": cmd}
            try:
                j = json.loads(rp.stdout.strip().splitlines()[-1])
                entry["plan"] = j
                entry["parsed"] = True
                err = j.get("error", "")
                entry["flag_parse_ok"] = bool(j.get("arch") == "qwen4exp" and j.get("spec") == 0
                                              and j.get("max_context") and err)
                if not entry["flag_parse_ok"]:
                    print("VALIDATION FAIL: %s %s --gpu-plan parse: %s" % (arm, scn["name"], err))
                    ok = False
            except (ValueError, IndexError) as e:
                entry["parsed"] = False
                entry["error"] = str(e)
                print("VALIDATION FAIL: %s %s --gpu-plan not JSON: %s" % (arm, scn["name"], rp.stdout[:200]))
                ok = False
            rec["scenarios"][scn["name"]] = entry
        report[arm] = rec
    # prompt fits every scenario context (prompt + max_new + 8 <= --max-context)
    for scn in args.only:
        flags = scenario_flags(scn, args)
        ctx = int(flags[flags.index("--max-context") + 1])
        if len(prompt_ids) + args.max_new + 8 > ctx:
            print("VALIDATION FAIL: %s prompt %d + %d + 8 > context %d" % (
                scn["name"], len(prompt_ids), args.max_new, ctx))
            ok = False
    # self-check parsers on synthetic lines
    assert parse_done("DONE 8 66617 1000.0 50.0 length 0 0 0 1 2 3 4 5.0 66617 6")["read_n"] == 66617
    assert parse_p_line("P 271 -0.123456 271:-0.123456 272:-1.000000")["pick"] == 271
    assert parse_info_lines(["INFO logit_bias=248320 context=131072 kv=int8 kv_resident=0 spill_experts=7"])["spill_experts"] == "7"
    print("CPU-only validation: %s" % ("PASS" if ok else "FAIL"))
    print(json.dumps({"ok": ok, "prompt": prompt_meta,
                      "validation": {k: {"path": v.get("path"), "sha256": v.get("sha256"),
                                         "help_rc": v.get("help_rc"),
                                         "scenarios": {n: {"rc": x.get("rc"), "flag_parse_ok": x.get("flag_parse_ok")}
                                                       for n, x in (v.get("scenarios") or {}).items()}}
                                     for k, v in report.items() if k in ("REF", "NEW")}}, indent=1))
    return 0 if ok else 1


def select_scenarios(value):
    names = value.split(",")
    selected = [s for s in SCENARIOS if s["name"] in names]
    if len(selected) != len(names):
        choices = ", ".join(s["name"] for s in SCENARIOS)
        raise argparse.ArgumentTypeError(f"Use each scenario at most once. Choose from: {choices}.")
    return selected


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Long-context prefill gate runs for PR #117")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--profile", dest="expert_profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--ref-bin", type=Path, default=DEFAULT_REF)
    ap.add_argument("--new-bin", type=Path, default=DEFAULT_NEW)
    ap.add_argument("--prompt-copies", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--logprobs", type=int, default=5)
    ap.add_argument("--run-timeout", type=int, default=3600)
    ap.add_argument("--lp-tol", type=float, default=1e-4)
    ap.add_argument("--abba-resident", type=int, default=0,
                    help="use --kv-resident N for ABBA at 262144 (0: whole KV in VRAM)")
    ap.add_argument("--only", type=select_scenarios, default=SCENARIOS,
                    help="comma-separated unique scenario names (default: all)")
    ap.add_argument("--validate-cpu", action="store_true")
    ap.add_argument("--allow-any-binary", action="store_true")
    args = ap.parse_args(argv)
    if args.logprobs < 1 or args.max_new < 1 or not math.isfinite(args.lp_tol) or args.lp_tol < 0:
        ap.error("Use positive token and logprob counts and a finite nonnegative tolerance.")
    if args.validate_cpu:
        return validate_cpu(args)
    prompt_ids, prompt_meta = build_prompt(args.prompt_copies)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    binaries = {"REF": args.ref_bin, "NEW": args.new_bin}
    summary = {
        "meta": {
            "started_at": dt.datetime.now().isoformat(timespec="seconds"),
            "repo": str(REPO), "pack": str(args.pack),
            "pack_sha256": sha256_file(args.pack) if args.pack.is_file() else None,
            "expert_profile": str(args.expert_profile),
            "expert_profile_sha256": sha256_file(args.expert_profile) if args.expert_profile.is_file() else None,
            "ref_bin": str(args.ref_bin), "new_bin": str(args.new_bin),
            "ref_sha256": sha256_file(args.ref_bin) if args.ref_bin.is_file() else None,
            "new_sha256": sha256_file(args.new_bin) if args.new_bin.is_file() else None,
            "common_flags": COMMON_FLAGS, "max_new": args.max_new, "logprobs": args.logprobs,
            "lp_tol": args.lp_tol, "run_timeout": args.run_timeout,
            "abba_resident": args.abba_resident,
            "note": "one fresh --serve process per run; GEN protocol as tools/longctx/engine.py",
        },
        "prompt": prompt_meta,
        "runs": [],
        "comparisons": {},
        "checks": {},
        "abba": None,
    }
    ok_all = True
    for arm, b in binaries.items():
        digest = summary["meta"]["%s_sha256" % arm.lower()]
        prefix = REF_SHA_PREFIX if arm == "REF" else NEW_SHA_PREFIX
        if not args.allow_any_binary and (digest is None or not digest.startswith(prefix)):
            print("ERROR: %s binary %s sha %s does not start %s (use --allow-any-binary to override)" % (
                arm, b, digest, prefix))
            return 2
    if not args.pack.is_file():
        print("ERROR: pack missing: %s" % args.pack)
        return 2
    if not args.expert_profile.is_file():
        print("ERROR: expert profile missing: %s" % args.expert_profile)
        return 2
    all_runs = []
    for scn in args.only:
        scn_runs = []
        flags = scenario_flags(scn, args)
        arm_counts = {"REF": 0, "NEW": 0}
        for idx, arm in enumerate(scn["runs"]):
            arm_counts[arm] += 1
            run_name = "%s-%s%d" % (scn["name"], arm, arm_counts[arm])
            gpu = gpu_idle_report()
            if not gpu["ok"]:
                msg = "GPU not idle before %s: %s" % (run_name, gpu.get("error") or gpu.get("busy"))
                print("ERROR: %s" % msg)
                rec = {"scenario": scn["name"], "run": run_name, "arm": arm, "order": idx,
                       "status": "gpu_busy", "reason": msg, "gpu": gpu,
                       "binary": str(binaries[arm]), "argv": [str(binaries[arm]), "--serve", *flags],
                       "started_at": dt.datetime.now().isoformat(timespec="seconds"),
                       "request": {}, "log": {}, "info": {}}
                all_runs.append(rec); scn_runs.append(rec); summary["runs"] = all_runs
                write_summary(out, summary)
                ok_all = False
                print("aborting remaining runs: GPU must show only kwin_wayland")
                summary["meta"]["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                write_summary(out, summary)
                return 1
            print("== %s (%s, order %d) GPU apps: %s" % (
                run_name, arm, idx + 1, [a["name"] for a in gpu["apps"]] or "none"), flush=True)
            run_dir = out / scn["name"] / run_name
            rec = run_engine(binaries[arm], flags, prompt_ids, args.max_new, args.logprobs,
                             run_dir, args.run_timeout, scn["name"], run_name, arm, idx)
            rec["gpu"] = gpu
            fails = run_checks(scn["name"], rec, len(prompt_ids))
            rec["checks_failed"] = fails
            if fails:
                ok_all = False
            (run_dir / "run.json").write_text(json.dumps(rec, indent=1) + "\n")
            all_runs.append(rec); scn_runs.append(rec)
            summary["runs"] = all_runs
            req = rec.get("request", {})
            done = req.get("done") or {}
            print("   status=%s exit=%s chunks=%s prompt_ms=%s pref_tok_s=%s ttft=%s errors=%s" % (
                rec.get("status"), rec.get("exit_code"), req.get("pp_chunks"), req.get("prompt_ms"),
                ("%.1f" % req["prefill_tok_s"]) if req.get("prefill_tok_s") else None,
                ("%.2f" % req["ttft_s"]) if req.get("ttft_s") is not None else None,
                (rec.get("log", {}).get("errors") or [None])[-1]), flush=True)
            if rec.get("status") != "ok":
                print("   reason: %s" % rec.get("reason"), flush=True)
            for f in fails:
                print("   CHECK FAIL: %s" % f, flush=True)
            write_summary(out, summary)
        # comparisons within the scenario
        if scn["kind"] == "pair":
            ref = next((r for r in scn_runs if r["arm"] == "REF"), None)
            new = next((r for r in scn_runs if r["arm"] == "NEW"), None)
            c = comparison(ref, new, args.lp_tol)
            summary["comparisons"][scn["name"]] = c
            if not c.get("ok"):
                ok_all = False
        else:
            ref1 = next((r for r in scn_runs if r["run"].endswith("REF1")), None)
            ref2 = next((r for r in scn_runs if r["run"].endswith("REF2")), None)
            new1 = next((r for r in scn_runs if r["run"].endswith("NEW1")), None)
            new2 = next((r for r in scn_runs if r["run"].endswith("NEW2")), None)
            pairs = {
                "REF1_vs_NEW1": comparison(ref1, new1, args.lp_tol),
                "REF1_vs_REF2": comparison(ref1, ref2, args.lp_tol),
                "NEW1_vs_NEW2": comparison(new1, new2, args.lp_tol),
            }
            # Keep refusals reported as such; do not fail ABBA timing comparison on a refused arm.
            for name, p in pairs.items():
                if p.get("ref_status") not in (None, "ok") or p.get("new_status") not in (None, "ok"):
                    p["ok"] = None if p["ref_status"] == p["new_status"] else False
            summary["comparisons"][scn["name"]] = {"pairs": pairs}
            summary["abba"] = timing_summary(scn_runs)
            # ABBA gate requires all four runs ok and the same-build repetitions equal
            if not all(r.get("status") == "ok" for r in scn_runs):
                ok_all = False
            else:
                if not pairs["REF1_vs_NEW1"].get("ok") or not pairs["REF1_vs_REF2"].get("ok") or not pairs["NEW1_vs_NEW2"].get("ok"):
                    ok_all = False
    summary["meta"]["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
    write_summary(out, summary)
    # final report lines
    print("\n== summary")
    for r in summary["runs"]:
        print("  %-22s %-10s %-10s %s" % (r["run"], r["arm"], r.get("status"), r.get("reason") or ""))
    print("== checks: %s" % ("PASS" if ok_all else "FAIL"))
    if summary["abba"]:
        print("== abba: %s" % json.dumps(summary["abba"], sort_keys=True))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
