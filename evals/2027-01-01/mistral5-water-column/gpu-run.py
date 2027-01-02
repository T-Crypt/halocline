#!/usr/bin/env python3
"""rc062 gate items 1-5: Mistral 5 crash/long + water column + viewer cost + Qwen water column + page dumps."""
import json, os, shutil, statistics, struct, subprocess, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

RC = Path("/home/tcrypt/halo-gates/rc062")
BIN = RC / "bin" / "halocline"
PY = "/home/tcrypt/halocline/releases/v0.6.0/.venv/bin/python"
PACK_M5 = "/mnt/models/halocline/packs/NemoChonk-Nano-95B-UD-Q8_K_XL-vision.halo"
PACK_QFN = "/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo"
PROF_M5 = str(RC / "prof" / "run-rc062-m5.prof")
PROF_QFN = str(RC / "prof" / "run-rc062-qfn.prof")
PROF_GREEDY = str(RC / "prof" / "run-rc062-greedy.prof")
PORT = 43123
URL = f"http://127.0.0.1:{PORT}"
ALIAS_M5 = "Halocline-NemoChonk-95B"
ALIAS_QFN = "Halocline-QFN-UD-IQ4_XS"
LOGDIR = Path("/home/tcrypt/halo-gates/logs/rc062")
PAGES = RC / "pages"
STATE = RC / "state"
sys.path.insert(0, "/home/tcrypt/halo-gates/m5-reliability")
from make_prompt import make
sys.path.insert(0, str(RC / "lib" / "halocline"))
from console import telemetry

MEASURE_PROMPT = ("Count from 1 to 2000, one number per line, each followed by a colon and a short list "
                  "of its divisors. Continue to 2000 without stopping.")

def wait_models(timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(URL + "/v1/models", timeout=2).read()
            return True
        except Exception:
            time.sleep(2)
    return False

def chat(alias, messages, max_tokens, session=None, temperature=0.7, timeout=1200):
    body = {"model": alias, "messages": messages, "max_tokens": max_tokens, "stream": False,
            "temperature": temperature, "top_p": 0.95}
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if session:
        headers["x-session-id"] = session
    req = urllib.request.Request(URL + "/v1/chat/completions", data=data, headers=headers)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            st = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace"); st = e.code
    except Exception as e:
        raw = f"{type(e).__name__}: {e}"; st = -1
    dt = time.time() - t0
    rec = {"status": st, "dt": round(dt, 1)}
    try:
        j = json.loads(raw)
        u = j.get("usage") or {}
        rec.update(prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                   finish_reason=(j.get("choices") or [{}])[0].get("finish_reason"),
                   timings=j.get("timings"))
        rec["ok"] = st == 200 and rec.get("prompt_tokens") is not None
    except Exception:
        rec["ok"] = False; rec["error"] = raw[:400]
    return rec

def slots_active():
    try:
        rows = json.load(urllib.request.urlopen(URL + "/slots", timeout=2))
        return sum(1 for r in rows if r.get("is_processing"))
    except Exception:
        return -1

def newest_engine_log(after):
    best = None
    for p in Path("/home/tcrypt/.cache/halo").glob("*/engine.log"):
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if mt >= after - 5 and (best is None or mt > best[0]):
            best = (mt, p)
    return best[1] if best else None

def slots_from_engine_log(after, server_log):
    for lf in (newest_engine_log(after), Path(server_log) if server_log else None):
        if lf is None or not Path(lf).exists():
            continue
        try:
            for line in Path(lf).read_text(errors="replace").splitlines():
                if "expert cache:" in line and "slots" in line:
                    import re
                    m = re.search(r"expert cache: (\d+) slots", line)
                    if m:
                        return int(m.group(1)), str(lf), line.strip()
        except OSError:
            pass
    return None, None, None

def start_server(model, alias, extra, logname):
    from datetime import datetime
    t0 = time.time()
    log = LOGDIR / logname
    if log.exists():
        log.rename(log.with_suffix(f".{int(t0)}.old"))
    cmd = [str(BIN), "serve", model, "--python", PY, "--host", "127.0.0.1", "--port", str(PORT),
           "--alias", alias, "--no-api-key", "--request-lines"] + extra
    lf = open(log, "w")
    env = dict(os.environ)
    env["HALO_TELEM_PORT"] = str(PORT)
    env["TMPDIR"] = "/var/tmp/halocline"
    env["LD_LIBRARY_PATH"] = "/var/tmp/halo-cuda/p135/nvidia/cu13/lib"
    env.pop("CUDA_VISIBLE_DEVICES", None)
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    if not wait_models():
        proc.kill(); raise RuntimeError(f"server did not come up; log {log}")
    return proc, t0, log, lf

def stop_server(proc, lf):
    try:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
    finally:
        try: lf.close()
        except Exception: pass
    time.sleep(2)

class Viewer:
    def __init__(self, page, hz=4.0):
        self.page, self.period = page, 1.0 / hz
        self.stop_ev = threading.Event(); self.thread = None
        self.reads = 0; self.torn = 0; self.last_seq = None; self.seq_changes = 0
        self.max_inflight = 0; self.max_slots_inflight = 0; self.errors = []
    def start(self):
        self.stop_ev.clear(); self.thread = threading.Thread(target=self.loop, daemon=True); self.thread.start()
    def loop(self):
        while not self.stop_ev.is_set():
            try:
                self.page.touch_viewer()
                h = self.page.read()
                if h is None:
                    self.torn += 1
                else:
                    self.reads += 1
                    if self.last_seq is not None and h["seq"] != self.last_seq:
                        self.seq_changes += 1
                    self.last_seq = h["seq"]
                    if h.get("inflight_count", 0) > self.max_inflight:
                        self.max_inflight = h["inflight_count"]
                    if h.get("slots_inflight", 0) > self.max_slots_inflight:
                        self.max_slots_inflight = h["slots_inflight"]
            except Exception as e:
                self.errors.append(f"{type(e).__name__}: {e}")
            self.stop_ev.wait(self.period)
    def stop(self):
        self.stop_ev.set()
        if self.thread:
            self.thread.join(timeout=5)

def poll_loop(page, stop_ev, stats, heartbeat=None):
    period = 0.05
    while not stop_ev.is_set():
        try:
            if heartbeat:
                page.touch_viewer()
            h = page.read()
            if h is None:
                stats["torn"] += 1
            else:
                stats["reads"] += 1
                seqs = h["seq"]
                if stats["seq_first"] is None: stats["seq_first"] = seqs
                if stats["seq_last"] is None or seqs > stats["seq_last"]:
                    if stats["seq_last"] is not None and seqs > stats["seq_last"]:
                        stats["seq_moves"] += 1
                    stats["seq_last"] = seqs
                stats["max_inflight"] = max(stats.get("max_inflight", 0), h.get("inflight_count", 0))
                stats["max_slots_inflight"] = max(stats.get("max_slots_inflight", 0), h.get("slots_inflight", 0))
                stats["stages"].add(h.get("stage", ""))
                stats["last"] = h
        except Exception as e:
            stats["errors"].append(f"{type(e).__name__}: {e}")
        time.sleep(period)

def resident_cells(h):
    cells = h.get("_cells") or b""
    n = min(len(cells), int(h.get("n_layers", 0)) * int(h.get("n_experts", 0)))
    cnt = 0
    tiers = {0: 0, 1: 0, 2: 0, 3: 0}
    for c in cells[:n]:
        t = (c >> 6) & 3
        tiers[t] = tiers.get(t, 0) + 1
        if t >= 2:
            cnt += 1
    return cnt, tiers, n

def dump_page(page, name, h):
    PAGES.mkdir(parents=True, exist_ok=True)
    raw = bytes(page._mm[:telemetry.PAGE_SIZE]) if page and page._mm else b""
    (PAGES / f"{name}.page.bin").write_bytes(raw)
    summary = {k: v for k, v in h.items() if not k.startswith("_")}
    rc, tiers, n = resident_cells(h)
    summary["resident_cells_counted"] = rc
    summary["tiers"] = tiers
    summary["cells_counted"] = n
    (PAGES / f"{name}.page.json").write_text(json.dumps(summary, indent=1))

def run(restart_mode=False):
    LOGDIR.mkdir(parents=True, exist_ok=True); STATE.mkdir(parents=True, exist_ok=True)
    res = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "items": {}}
    save = lambda: (RC / "results.json").write_text(json.dumps(res, indent=1, default=str))

    # ---------------- Mistral 5 session
    proc = lf = None
    try:
        extra_m5 = ["--fit-max-tokens", "--max-context", "262144", "--kv", "bf16", "--resident-experts",
                    "--vision", "dynamic", "--ram-reserve-mib", "2048", "--parallel", "2",
                    "--expert-profile-save", PROF_M5]
        proc, t0, slog, lf = start_server(PACK_M5, ALIAS_M5, extra_m5, "server-m5.log")
        time.sleep(2)
        n_slots, slot_log, slot_line = slots_from_engine_log(t0, slog)
        res["m5_load"] = {"engine_log": slot_log, "slot_line": slot_line, "slots": n_slots}
        page_path = telemetry.page_path(PORT)
        baseline = None
        if os.path.exists(page_path):
            try:
                p0 = telemetry.TelemetryPage(PORT)
                baseline = p0.read()
                if baseline is not None:
                    baseline = {"seq": baseline.get("seq"), "flags": baseline.get("flags"),
                                "n_layers": baseline.get("n_layers"), "stage": baseline.get("stage")}
                p0.close()
            except Exception as e:
                baseline = {"error": str(e)}
        res["m5_baseline_page_at_load"] = baseline

        # Item 1: 10 long prompts, then 5 rounds with two active sessions
        it1 = {"long": [], "two_session": []}
        for i in range(10):
            text = make(9000 + i, 142500)
            r = chat(ALIAS_M5, [{"role": "user", "content": text}], 1024)
            it1["long"].append(r)
            print(f"[item1] long {i} status={r['status']} prompt={r.get('prompt_tokens')} out={r.get('completion_tokens')} ok={r['ok']}", flush=True)
        for rnd in range(5):
            out = {}
            ta = threading.Thread(target=lambda: out.__setitem__("a", chat(ALIAS_M5, [{"role": "user", "content": make(9100 + rnd * 2, 142500)}], 1024, session=f"rcA-{rnd}")))
            tb = threading.Thread(target=lambda: out.__setitem__("b", chat(ALIAS_M5, [{"role": "user", "content": make(9101 + rnd * 2, 142500)}], 1024, session=f"rcB-{rnd}")))
            ta.start(); tb.start()
            peak = 0
            while ta.is_alive() or tb.is_alive():
                peak = max(peak, slots_active())
                ta.join(timeout=0.3); tb.join(timeout=0.3)
            ta.join(); tb.join()
            it1["two_session"].append({"a": out.get("a"), "b": out.get("b"), "peak_active_slots": peak})
            print(f"[item1] two-session {rnd} peak_slots={peak} A={out.get('a',{}).get('ok')} B={out.get('b',{}).get('ok')}", flush=True)
        it1["all_ok"] = all(r["ok"] for r in it1["long"]) and all(x["a"]["ok"] and x["b"]["ok"] for x in it1["two_session"])
        res["items"]["item1_long_and_two_session"] = it1
        save()

        # Item 2: water column on Mistral 5
        it2 = {"checks": {}}
        page = telemetry.TelemetryPage(PORT)
        viewer = Viewer(page, 4.0)
        viewer.start()
        time.sleep(1.0)
        h = page.read()
        if h:
            res_cells, tiers, ncell = resident_cells(h)
            it2["checks"]["flags_mistral5_bit"] = bool(int(h.get("flags", 0)) & 1)
            it2["checks"]["n_layers_29"] = int(h.get("n_layers", 0)) == 29
            it2["checks"]["resident_cells_equal_slots"] = (res_cells == n_slots)
            it2["resident_cells"] = res_cells; it2["tiers"] = tiers; it2["n_cells"] = ncell; it2["engine_slots"] = n_slots
            it2["header"] = {k: h.get(k) for k in ("flags", "n_layers", "n_experts", "n_routed", "slots_live", "slots_full", "seq", "stage", "mtp_layer")}
            it2["present_state_not_start"] = {"baseline": baseline, "opened_after_requests": True,
                                              "seq_now": h.get("seq"),
                                              "seq_advanced": (baseline is None or baseline.get("seq") is None or
                                                               (h.get("seq") or 0) > (baseline.get("seq") or 0)),
                                              "stage_now": h.get("stage")}
            dump_page(page, "mistral5", h)
        else:
            it2["checks"]["page_valid"] = False
        # inflight + seq moves during swaps in a long request
        stats = {"torn": 0, "reads": 0, "seq_first": None, "seq_last": None, "seq_moves": 0, "stages": set(), "errors": []}
        stop_ev = threading.Event()
        poller = threading.Thread(target=poll_loop, args=(page, stop_ev, stats), daemon=True)
        poller.start()
        r = chat(ALIAS_M5, [{"role": "user", "content": make(9200, 142500)}], 1024)
        stop_ev.set(); poller.join(timeout=3)
        viewer.stop()
        it2["during_long_request"] = {"status": r.get("status"), "ok": r.get("ok"), "reads": stats["reads"],
                                       "torn_during_request": stats["torn"], "max_inflight": stats.get("max_inflight", 0),
                                       "max_slots_inflight": stats.get("max_slots_inflight", 0),
                                       "seq_moves": stats["seq_moves"], "stages": sorted(stats["stages"]),
                                       "seq_first": stats["seq_first"], "seq_last": stats["seq_last"]}
        it2["checks"]["inflight_above_0"] = stats.get("max_inflight", 0) > 0
        it2["checks"]["seq_moves_during_decode"] = stats["seq_moves"] > 0
        # 2-minute torn-read check at 4 Hz heartbeat
        viewer2 = Viewer(page, 4.0); viewer2.start()
        t_start = time.time(); torn = 0; reads = 0; seqs = set()
        while time.time() - t_start < 120.0:
            h = page.read()
            if h is None:
                torn += 1
            else:
                reads += 1; seqs.add(h.get("seq"))
                viewer2.last_seq = h.get("seq")
            time.sleep(0.1)
        viewer2.stop()
        it2["two_minute_read"] = {"seconds": round(time.time() - t_start, 1), "reads": reads, "torn": torn,
                                  "distinct_seqs": len(seqs), "viewer_reads": viewer2.reads, "viewer_torn": viewer2.torn}
        it2["checks"]["no_torn_read_2min"] = (torn == 0)
        h = page.read()
        if h: dump_page(page, "mistral5", h); it2["dump"] = str(PAGES / "mistral5.page.bin")
        page.close()
        it2["pass"] = all(it2["checks"].values())
        res["items"]["item2_water_mistral5"] = it2
        save()
        print(f"[item2] checks={it2['checks']}", flush=True)

        # Item 3: viewer cost ABBA (A no viewer, B viewer), 640 tokens
        it3 = {"order": [], "values": {}}
        r = chat(ALIAS_M5, [{"role": "user", "content": MEASURE_PROMPT}], 64, temperature=0.0)
        it3["warmup"] = r
        def view_on():
            p = telemetry.TelemetryPage(PORT); v = Viewer(p, 4.0); v.start(); return p, v
        for label in ("A1", "B1", "B2", "A2"):
            with_viewer = label.startswith("B")
            p = v = None
            if with_viewer:
                p, v = view_on(); time.sleep(0.6)
            else:
                time.sleep(2.6)
            r = chat(ALIAS_M5, [{"role": "user", "content": MEASURE_PROMPT}], 640, temperature=0.0)
            if v: v.stop(); p.close()
            tok_s = (r.get("timings") or {}).get("predicted_per_second")
            it3["order"].append(label)
            it3["values"][label] = {"ok": r.get("ok"), "completion_tokens": r.get("completion_tokens"),
                                    "decode_tok_s": tok_s, "dt": r.get("dt")}
            print(f"[item3] {label} viewer={with_viewer} tok_s={tok_s} out={r.get('completion_tokens')}", flush=True)
        a = [it3["values"][k]["decode_tok_s"] for k in ("A1", "A2") if it3["values"][k].get("decode_tok_s") is not None]
        b = [it3["values"][k]["decode_tok_s"] for k in ("B1", "B2") if it3["values"][k].get("decode_tok_s") is not None]
        it3["median_no_viewer"] = round(statistics.median(a), 2) if a else None
        it3["median_with_viewer"] = round(statistics.median(b), 2) if b else None
        it3["pass"] = len(a) == 2 and len(b) == 2 and all(it3["values"][k]["completion_tokens"] == 640 for k in it3["values"])
        res["items"]["item3_viewer_cost"] = it3
        save()
    finally:
        if proc is not None: stop_server(proc, lf)

    # Greedy identity check for item 1 against recorded ac7e849d tokens
    itg = {"ok": False}
    try:
        recpath = Path("/home/tcrypt/halo-gates/m5-reliability/runs/correct-fix-on/result.json")
        recorded = json.loads(recpath.read_text())["fresh"][0]
        fixed_text = make(4242, 4000)
        cmd = [str(BIN), "--serve", "--model", PACK_M5, "--kv", "bf16", "--max-context", "262144",
               "--resident-experts", "--ram-reserve-mib", "2048", "--spec", "0",
               "--expert-profile-save", PROF_GREEDY]
        env = dict(os.environ); env["LD_LIBRARY_PATH"] = "/var/tmp/halo-cuda/p135/nvidia/cu13/lib"
        env.pop("CUDA_VISIBLE_DEVICES", None)
        glog = LOGDIR / "greedy-engine.log"
        with open(glog, "w") as ge:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=ge, env=env)
            try:
                line = p.stdout.readline().decode()
                while line and not line.startswith("READY"):
                    line = p.stdout.readline().decode()
                payload = fixed_text.encode()
                p.stdin.write(f"GENT 256 temperature=0 {len(payload)}\n".encode() + payload); p.stdin.flush()
                ids = []
                while True:
                    line = p.stdout.readline()
                    if not line: break
                    s = line.decode().strip()
                    if s.startswith("T "): ids.append(int(s.split()[1]))
                    elif s.startswith("DONE"): break
                p.stdin.write(b"QUIT\n"); p.stdin.flush()
                p.wait(timeout=30)
            finally:
                if p.poll() is None: p.kill()
        diff = next((k for k in range(min(len(ids), len(recorded))) if ids[k] != recorded[k]), None)
        itg = {"ok": ids == recorded, "tokens": len(ids), "recorded_tokens": len(recorded),
               "first_diff": diff, "ids_head": ids[:8], "recorded_head": recorded[:8],
               "record": str(recpath), "log": str(glog)}
    except Exception as e:
        itg = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    res["items"]["item1_greedy_identity"] = itg
    save()
    print(f"[item1] greedy_identity={itg}", flush=True)

    # ---------------- QFN session (item 4 + page dump)
    proc = lf = None
    try:
        extra_qfn = ["--fit-max-tokens", "--spec", "8", "--prefill", "auto", "--max-context", "262144",
                     "--kv", "int8", "--vision", "dynamic", "--ram-reserve-mib", "2048",
                     "--expert-profile-save", PROF_QFN]
        try: os.unlink(telemetry.page_path(PORT))
        except OSError: pass
        proc, t0, slog, lf = start_server(PACK_QFN, ALIAS_QFN, extra_qfn, "server-qfn.log")
        time.sleep(2)
        n_slots, slot_log, slot_line = slots_from_engine_log(t0, slog)
        res["qfn_load"] = {"engine_log": slot_log, "slot_line": slot_line, "slots": n_slots}
        page_path = telemetry.page_path(PORT)
        baseline = None
        if os.path.exists(page_path):
            try:
                p0 = telemetry.TelemetryPage(PORT); b = p0.read(); p0.close()
                if b: baseline = {"seq": b.get("seq"), "flags": b.get("flags"), "n_layers": b.get("n_layers"), "stage": b.get("stage")}
            except Exception as e:
                baseline = {"error": str(e)}
        # one request before opening viewer
        r0 = chat(ALIAS_QFN, [{"role": "user", "content": make(9300, 142500)}], 1024)
        it4 = {"checks": {}, "before_viewer_request": r0, "baseline_page_at_load": baseline}
        page = telemetry.TelemetryPage(PORT)
        viewer = Viewer(page, 4.0); viewer.start(); time.sleep(1.0)
        h = page.read()
        if h:
            rcells, tiers, ncell = resident_cells(h)
            it4["checks"]["flags_mistral5_bit_clear"] = (int(h.get("flags", 0)) & 1) == 0
            it4["checks"]["n_layers_matches_log"] = int(h.get("n_layers", 0)) > 0 and int(h.get("n_layers", 0)) == 48
            it4["checks"]["resident_cells_equal_slots"] = (rcells == n_slots)
            it4["resident_cells"] = rcells; it4["tiers"] = tiers; it4["n_cells"] = ncell; it4["engine_slots"] = n_slots
            it4["header"] = {k: h.get(k) for k in ("flags", "n_layers", "n_experts", "n_routed", "slots_live", "slots_full", "seq", "stage", "mtp_layer")}
            it4["present_state_not_start"] = {"baseline": baseline, "seq_now": h.get("seq"),
                                              "seq_advanced": (baseline is None or baseline.get("seq") is None or
                                                               (h.get("seq") or 0) > (baseline.get("seq") or 0)),
                                              "stage_now": h.get("stage")}
            dump_page(page, "qwen", h)
        else:
            it4["checks"]["page_valid"] = False
        stats = {"torn": 0, "reads": 0, "seq_first": None, "seq_last": None, "seq_moves": 0, "stages": set(), "errors": []}
        stop_ev = threading.Event()
        poller = threading.Thread(target=poll_loop, args=(page, stop_ev, stats), daemon=True)
        poller.start()
        r = chat(ALIAS_QFN, [{"role": "user", "content": make(9301, 142500)}], 1024)
        stop_ev.set(); poller.join(timeout=3); viewer.stop()
        it4["during_long_request"] = {"status": r.get("status"), "ok": r.get("ok"), "reads": stats["reads"],
                                       "torn_during_request": stats["torn"], "max_inflight": stats.get("max_inflight", 0),
                                       "max_slots_inflight": stats.get("max_slots_inflight", 0),
                                       "seq_moves": stats["seq_moves"], "stages": sorted(stats["stages"])}
        it4["checks"]["inflight_above_0"] = stats.get("max_inflight", 0) > 0
        it4["checks"]["seq_moves_during_decode"] = stats["seq_moves"] > 0
        viewer2 = Viewer(page, 4.0); viewer2.start()
        t_start = time.time(); torn = 0; reads = 0
        while time.time() - t_start < 120.0:
            h = page.read()
            if h is None: torn += 1
            else: reads += 1
            time.sleep(0.1)
        viewer2.stop()
        it4["two_minute_read"] = {"seconds": round(time.time() - t_start, 1), "reads": reads, "torn": torn,
                                  "viewer_reads": viewer2.reads, "viewer_torn": viewer2.torn}
        it4["checks"]["no_torn_read_2min"] = (torn == 0)
        h = page.read()
        if h: dump_page(page, "qwen", h)
        page.close()
        it4["pass"] = all(it4["checks"].values())
        res["items"]["item4_water_qwen"] = it4
        save()
        print(f"[item4] checks={it4['checks']}", flush=True)
    finally:
        if proc is not None: stop_server(proc, lf)

    # item 5: page dumps exist
    dumps = sorted(p.name for p in PAGES.glob("*"))
    res["items"]["item5_page_dumps"] = {"files": dumps, "dir": str(PAGES),
                                        "pass": any(x.startswith("mistral5") for x in dumps) and any(x.startswith("qwen") for x in dumps)}
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    ok = True
    for k in ("item1_greedy_identity",):
        if not res["items"].get(k, {}).get("ok"): ok = False
    it1 = res["items"].get("item1_long_and_two_session", {})
    if not it1.get("all_ok"): ok = False
    for k in ("item2_water_mistral5", "item3_viewer_cost", "item4_water_qwen", "item5_page_dumps"):
        if not res["items"].get(k, {}).get("pass"): ok = False
    res["all_pass"] = ok
    save()
    print("RESULT all_pass=" + str(ok), flush=True)
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(run())
