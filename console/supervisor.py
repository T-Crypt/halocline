"""The supervisor: starts one model's engine at a time, swaps between them and stops them.

Each model's engine is its own release's `bin/halocline serve`, optionally wrapped in `berth run` so the card is
leased (berth drains whatever else holds it first). A model is in one of these states:

    unloaded   nothing answers on its port
    starting   the console started it; its port does not answer yet
    loading    its /health answers and says it is loading (with a percent)
    ready      its /health says loaded
    stopping   the console is draining or stopping it
    failed     its last start ended before it was ready (the error and the log tail say why)
    external   something the console did not start answers on its port (shown, never stopped)
"""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from console.fleet import Fleet, Model, mask_args
from console.launch import with_parallel
from serve.util.loglevel import LevelReader

UNLOADED, STARTING, LOADING, READY, STOPPING, FAILED, EXTERNAL = (
    "unloaded", "starting", "loading", "ready", "stopping", "failed", "external")
LIVE = (STARTING, LOADING, READY, STOPPING)
LOG_KEEP = 4000                       # engine output lines kept in memory per model
LOG_FILE_MAX = 32 * 2**20             # the per-model log file rolls over at this size
GATEWAY_LOAD_S = 900                  # gateway mode: how long a switch may take before the model is marked failed


def fetch_json(url: str, timeout: float = 2.0, key: str | None = None) -> tuple[int, object]:
    """The HTTP status and the URL's JSON: status 0 when nothing answers, None when the answer is not JSON. `key` is
    the API key the engine requires; without it an engine started with --api-key answers 401 here too."""
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        e.close()
        return e.code, None
    except (OSError, ValueError):
        return 0, None


def get_json(url: str, timeout: float = 2.0, key: str | None = None):
    """The URL's JSON, or None when nothing answers or the answer is not JSON."""
    return fetch_json(url, timeout, key)[1]


class EngineRun:
    """One start of one model: its process, its output and how the start went."""

    def __init__(self, model: Model, argv: list[str], log_path: Path, on_line):
        self.model, self.argv = model, argv
        self.started = time.time()
        self.ready_at: float | None = None
        self.ended_at: float | None = None
        self.exit_code: int | None = None
        self.percent: float | None = None
        env = {**os.environ, **model.env}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists() and log_path.stat().st_size > LOG_FILE_MAX:
            log_path.replace(log_path.with_suffix(".log.1"))
        self.log_file = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
        try:
            self.log_file.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {' '.join(mask_args(argv))}\n")
            self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, start_new_session=True,
                                         cwd=model.release if os.path.isdir(model.release) else None)
        except BaseException:
            self.log_file.close()
            raise
        self.on_line = on_line
        threading.Thread(target=self._read, daemon=True, name=f"out-{model.name}").start()

    def _read(self):
        with self.log_file as log, self.proc.stdout as output:
            for raw in output:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                log.write(line + "\n")
                self.on_line(self.model.name, line)
            self.exit_code = self.proc.wait()
            self.ended_at = time.time()
            log.write(f"=== exit {self.exit_code}\n")

    def alive(self) -> bool:
        return self.proc.poll() is None

    def signal(self, sig) -> None:
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


class Supervisor:
    def __init__(self, fleet: Fleet, history=None, poll_s: float = 1.0):
        self.fleet = fleet
        self.history = history
        self.lock = threading.RLock()
        self.switch = threading.Lock()                       # one load or swap at a time
        self.runs: dict[str, EngineRun] = {}                 # the console's current (or last) run per model
        self.state: dict[str, str] = {m.name: UNLOADED for m in fleet.models}
        self.health: dict[str, dict | None] = {m.name: None for m in fleet.models}
        self.errors: dict[str, str] = {}
        self.output: dict[str, collections.deque] = {m.name: collections.deque(maxlen=LOG_KEEP) for m in fleet.models}
        self.levels = {m.name: LevelReader() for m in fleet.models}     # per model: a traceback spans lines
        self.out_id = 0
        self.swap: dict | None = None                        # {"from", "to", "phase", "since"}
        self.swaps = 0
        self.stopping = threading.Event()
        self.poll_s = poll_s
        self.pending: dict[str, float] = {}                  # gateway mode: switch asked, engine not answering yet
        self.gw_started: dict[str, float] = {}
        self.gw_ready: dict[str, float] = {}
        threading.Thread(target=self._watch, daemon=True, name="supervisor").start()

    # ------------------------------------------------------------------ the engine's output, for the page's log
    def _line(self, name: str, line: str) -> None:
        with self.lock:
            lvl = "warn" if line.startswith("console: ") else self.levels[name].read(line)   # the console's own notes
            self.out_id += 1
            self.output[name].append({"id": self.out_id, "t": time.time(), "src": "out", "lvl": lvl,
                                      "msg": line})

    def output_since(self, name: str, after: int, limit: int = 500) -> list[dict]:
        with self.lock:
            rows = [r for r in self.output.get(name, ()) if r["id"] > after]
        return rows[-limit:]

    # ------------------------------------------------------------------ state
    def active(self) -> str | None:
        """The model on the card: the console's live run, else one that answers on its port."""
        with self.lock:
            for want in (READY, LOADING, STARTING, STOPPING, EXTERNAL):
                for m in self.fleet.models:
                    if self.state[m.name] == want:
                        return m.name
        return None

    def snapshot(self) -> dict:
        with self.lock:
            out = []
            for m in self.fleet.models:
                run = self.runs.get(m.name)
                h = self.health.get(m.name) or {}
                started = run.started if run else self.gw_started.get(m.name)
                ready = run.ready_at if run else self.gw_ready.get(m.name)
                out.append({**m.public(), "state": self.state[m.name], "error": self.errors.get(m.name),
                            "percent": h.get("percent") if self.state[m.name] == LOADING else None,
                            "pid": run.proc.pid if run and run.alive() else None,
                            "started": started, "ready_at": ready,
                            "load_s": round(ready - started, 1) if started and ready and ready >= started else None,
                            "exit_code": run.exit_code if run else None,
                            "max_context": h.get("max_context"), "images": h.get("images")})
            return {"models": out, "active": self.active(), "swap": dict(self.swap) if self.swap else None,
                    "swaps": self.swaps, "mode": "berth" if self.fleet.gateway else "console"}

    def _event(self, model: str, kind: str, detail: dict | None = None) -> None:
        if self.history is not None:
            self.history.event(model, kind, detail or {})

    # ------------------------------------------------------------------ watching
    def transitioning(self) -> bool:
        with self.lock:
            return self.swap is not None or bool(self.pending) or \
                any(s in (STARTING, LOADING, STOPPING) for s in self.state.values())

    def _watch(self):
        """Every second while something starts, loads or stops; otherwise the model on the card every 3 s and the rest
        (only to notice an engine started elsewhere) every 15 s."""
        n = 0
        while not self.stopping.is_set():
            hot = self.transitioning()
            for m in self.fleet.models:
                if not (hot or n % 5 == 0 or self.state[m.name] != UNLOADED):
                    continue
                try:
                    self._check(m)
                except Exception as e:  # noqa: BLE001 - the watcher must keep running
                    self._line(m.name, f"console: health check failed: {e}")
            n += 1
            self.stopping.wait(self.poll_s if hot else 3 * self.poll_s)

    def _check(self, m: Model) -> None:
        if self.fleet.gateway:
            return self._check_gw(m)
        h = get_json(m.base + "/health", timeout=1.5)
        with self.lock:
            self.health[m.name] = h
            run = self.runs.get(m.name)
            ours = run is not None and run.alive()
            state = self.state[m.name]
            if ours:
                if state == STOPPING:
                    return
                if h is None:
                    self.state[m.name] = STARTING
                elif h.get("loading") or not h.get("loaded", True):
                    self.state[m.name] = LOADING
                    run.percent = h.get("percent")
                else:
                    if state != READY:
                        run.ready_at = time.time()
                        self.errors.pop(m.name, None)
                        self._event(m.name, "ready", {"load_s": round(run.ready_at - run.started, 1)})
                    self.state[m.name] = READY
                return
            if run is not None and state in LIVE and state != STOPPING:
                # our run ended on its own: a failed start, a crash, or berth drained it for another engine
                tail = [r["msg"] for r in list(self.output[m.name])[-12:]]
                if run.ready_at is None:
                    # the engine's own last error line names the cause, else the server's; without one there is the code
                    errs = [r["msg"] for r in self.output[m.name] if r["lvl"] == "err"]
                    cause = next((e for e in reversed(errs) if e.startswith("halo")), errs[-1] if errs else "")
                    cause = re.sub(r"^(?:\[server\]|halo[\w -]*:)\s*error:?\s+", "", cause)
                    why = f"exited with code {run.exit_code}" + (f": {cause[:300]}" if cause else "")
                    self.state[m.name] = FAILED
                    self.errors[m.name] = why
                    self._event(m.name, "failed", {"exit": run.exit_code, "tail": tail})
                else:
                    self.state[m.name] = UNLOADED
                    self._event(m.name, "exited", {"exit": run.exit_code})
                return
            if state == STOPPING:
                return
            if h is not None and h.get("status") == "ok":
                if state != EXTERNAL:
                    self._event(m.name, "external", {})
                self.state[m.name] = EXTERNAL
            elif state == EXTERNAL:
                self.state[m.name] = UNLOADED
                self._event(m.name, "external-gone", {})

    def _check_gw(self, m: Model) -> None:
        """Gateway mode: berth starts and stops the engine, so whatever answers on the model's port is berth's (and ours
        to control through it). Starting means a switch was asked and the port does not answer yet."""
        h = get_json(m.base + "/health", timeout=1.5)
        now = time.time()
        with self.lock:
            self.health[m.name] = h
            state = self.state[m.name]
            if state == STOPPING and h is not None:
                return
            if h is not None and h.get("status") == "ok":
                self.pending.pop(m.name, None)
                if h.get("loading") or not h.get("loaded", True):
                    self.state[m.name] = LOADING
                    self.gw_started.setdefault(m.name, now)
                else:
                    if state != READY:
                        self.gw_ready[m.name] = now
                        self.errors.pop(m.name, None)
                        if self._choose(m, None):               # nobody took the choice: berth started it another way
                            self.errors[m.name] = "it started without the parallel value you chose: its start command in " \
                                "berth.toml does not go through console/launch.py (docs/console.md)"
                        started = self.gw_started.get(m.name)
                        self._event(m.name, "ready", {"load_s": round(now - started, 1) if started else None})
                    self.state[m.name] = READY
                return
            if m.name in self.pending:
                if now - self.pending[m.name] > GATEWAY_LOAD_S:
                    self.pending.pop(m.name)
                    self._choose(m, None)
                    self.state[m.name] = FAILED
                    self.errors[m.name] = f"no answer on :{m.port} {GATEWAY_LOAD_S // 60} min after berth was asked"
                    self._event(m.name, "failed", {"error": self.errors[m.name]})
                else:
                    self.state[m.name] = STARTING
                return
            if state in (READY, LOADING, STOPPING):
                self._event(m.name, "stopped" if state == STOPPING else "exited", {})
                self.gw_started.pop(m.name, None)
                self.gw_ready.pop(m.name, None)
            if state != FAILED:
                self.state[m.name] = UNLOADED

    def _gateway(self, path: str, body: dict, timeout: float = 30.0) -> tuple[int, dict]:
        key = self.fleet.gateway_key()
        req = urllib.request.Request(self.fleet.gateway.rstrip("/") + path, data=json.dumps(body).encode(),
                                     method="POST", headers={"Content-Type": "application/json",
                                                             **({"Authorization": f"Bearer {key}"} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                code = r.status
        except urllib.error.HTTPError as e:
            with e:
                raw, code = e.read(), e.code
        except OSError as e:
            return 0, {"error": {"message": f"berth gateway: {e}"}}
        try:
            return code, json.loads(raw or b"{}")
        except ValueError:
            return code, {"message": raw[:300].decode("utf-8", "replace")}

    def _choose(self, m: Model, n: int | None) -> bool:
        """Berth mode: leave `n` requests at once for the model's next start (console/launch.py takes it), or take back
        what waits there. True when something was waiting."""
        f = self.fleet.choice_file(m)
        if n is not None and n > 1:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + ".new")
            tmp.write_text(str(n), encoding="ascii")
            tmp.replace(f)
            return False
        try:
            f.unlink()
            return True
        except OSError:
            return False

    def running_parallel(self, m: Model) -> int | None:
        """How many requests at once the running engine serves, by its own slots; None when it does not say."""
        rows = get_json(m.base + "/slots", key=m.engine_key())
        return len(rows) if isinstance(rows, list) and rows else None

    def _must_reload(self, m: Model, parallel: int | None) -> bool:
        return parallel is not None and self.state[m.name] == READY and self.running_parallel(m) != parallel

    def _load_gw(self, m: Model, parallel: int | None = None) -> dict:
        reload = self._must_reload(m, parallel)
        if reload:
            with self.lock:
                self.swap = {"from": m.name, "to": m.name, "phase": "draining", "since": time.time()}
            try:
                self._unload_gw(m)
            finally:
                with self.lock:
                    self.swap = None
            if self.state[m.name] != UNLOADED:
                with self.lock:
                    self.errors.setdefault(m.name, "it is still answering a request, so it was not reloaded. Berth stops it "
                                                   "when that ends; load it again then")
                return {"status": self.state[m.name], "error": self.errors[m.name]}
        with self.lock:
            if self.state[m.name] in (READY, LOADING, STARTING):
                return {"status": self.state[m.name]}
            self._choose(m, parallel)
            current = next((o.name for o in self.fleet.models if o.name != m.name and self.state[o.name] in (READY, LOADING)), None)
            now = time.time()
            self.pending[m.name] = now
            self.gw_started[m.name] = now
            self.gw_ready.pop(m.name, None)
            self.state[m.name] = STARTING
            self.errors.pop(m.name, None)
            self.swap = {"from": current, "to": m.name, "phase": "draining" if current else "starting", "since": now}
            if current:
                self.swaps += 1
        self._event(m.name, "start", {"from": current, "via": "berth", **({"parallel": parallel} if parallel else {})})
        try:
            code, body = self._gateway("/v1/berth/switch", {"engine": m.engine or m.lease or m.name, "model": m.name},
                                       timeout=GATEWAY_LOAD_S)
        finally:
            with self.lock:
                self.swap = None
        if code >= 400 or code == 0:
            why = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else \
                body.get("error") or body.get("message") or f"HTTP {code}"
            with self.lock:
                self.pending.pop(m.name, None)
                self._choose(m, None)
                self.state[m.name] = FAILED
                self.errors[m.name] = f"berth refused the switch: {why}"
            self._event(m.name, "failed", {"error": self.errors[m.name]})
            return {"status": FAILED, "error": self.errors[m.name]}
        return {"status": STARTING}

    def _unload_gw(self, m: Model) -> dict:
        with self.lock:
            if self.state[m.name] in (UNLOADED, FAILED) and self.health.get(m.name) is None:
                return {"status": "unloaded"}
            self.state[m.name] = STOPPING
            self.pending.pop(m.name, None)
            self._choose(m, None)
            self.errors.pop(m.name, None)
        self._event(m.name, "stop", {"via": "berth"})
        code, body = self._gateway("/v1/berth/stop", {"engine": m.engine or m.lease or m.name}, timeout=300)
        end = time.time() + 180
        while time.time() < end and get_json(m.base + "/health", timeout=1.5) is not None:
            time.sleep(1.0)
        with self.lock:
            self.state[m.name] = UNLOADED if get_json(m.base + "/health", timeout=1.5) is None else READY
            if code >= 400 or code == 0:
                self.errors[m.name] = f"berth stop: {body}"
        return {"status": self.state[m.name]}

    # ------------------------------------------------------------------ control
    def argv(self, m: Model, parallel: int | None = None) -> list[str]:
        engine = with_parallel(m.engine_argv(), parallel)
        if self.fleet.gateway and m.parallel:       # what the model's `start` in berth.toml has to be
            launcher = Path(__file__).resolve().with_name("launch.py")
            return ["python3", str(launcher), "--choice", str(self.fleet.choice_file(m)), "--", *engine]
        if not (self.fleet.berth and m.lease):
            return engine
        own = f"http://{_loopback(self.fleet.host)}:{self.fleet.port}"
        argv = [self.fleet.berth, "run", "--as", m.lease, "--priority", m.priority]
        if self.fleet.berth_config:
            argv += ["--config", self.fleet.berth_config]
        if m.min_turn:
            argv += ["--min-turn", m.min_turn]
        # berth asks the console to unload, so a drain goes through the same idle wait a click does
        argv += ["--drain-post", f"{own}/api/models/{m.name}/unload", "--drain-slots", m.base, "--"]
        return argv + engine

    def load(self, name: str, parallel: int | None = None) -> dict:
        """Make `name` the model on the card: stop the console's other engine first. Returns once it is started;
        the watcher follows it to ready. `parallel` is how many requests at once this one start serves; a running model
        that serves another number is stopped and started again. Without it a load starts the model's own arguments and
        leaves a running one as it is."""
        m = self.fleet.get(name)
        if m is None:
            raise KeyError(name)
        if self.fleet.gateway:
            with self.switch:
                return self._load_gw(m, parallel)
        with self.switch:
            reload = self._must_reload(m, parallel)
            with self.lock:
                if self.state[name] in (READY, LOADING, STARTING) and not reload:
                    return {"status": self.state[name]}
                if self.state[name] == EXTERNAL:
                    return {"status": "external"}
                current = m if reload else \
                    next((o for o in self.fleet.models if o.name != name and self.state[o.name] in LIVE), None)
                self.swap = {"from": current.name if current else None, "to": name,
                             "phase": "draining" if current else "starting", "since": time.time()}
            try:
                if current is not None:
                    if not reload:
                        self._event(current.name, "swap-out", {"to": name})
                    self._stop(current, drain=True)
                if not os.path.exists(m.binary()):
                    with self.lock:
                        self.state[name] = FAILED
                        self.errors[name] = f"no engine binary at {m.binary()}"
                    self._event(name, "failed", {"error": self.errors[name]})
                    return {"status": FAILED, "error": self.errors[name]}
                with self.lock:
                    self.swap["phase"] = "starting"
                    self.output[name].clear()
                    run = EngineRun(m, self.argv(m, parallel), self.fleet.data_dir / "logs" / f"{name}.log", self._line)
                    self.runs[name] = run
                    self.state[name] = STARTING
                    self.errors.pop(name, None)
                    if current is not None and not reload:
                        self.swaps += 1
                self._event(name, "start", {"from": current.name if current else None, "argv": mask_args(run.argv),
                                            **({"parallel": parallel} if parallel else {})})
                return {"status": STARTING}
            finally:
                with self.lock:
                    self.swap = None

    def unload(self, name: str, drain: bool = True) -> dict:
        m = self.fleet.get(name)
        if m is None:
            raise KeyError(name)
        if self.fleet.gateway:
            return self._unload_gw(m)
        with self.lock:
            run = self.runs.get(name)
            if self.state[name] == EXTERNAL:
                return {"status": "external"}
            if run is None or not run.alive():
                return {"status": "unloaded"}
        self._stop(m, drain=drain)
        return {"status": "unloaded"}

    def _stop(self, m: Model, drain: bool = True, drain_max: float = 180.0, grace: float = 60.0) -> None:
        with self.lock:
            run = self.runs.get(m.name)
            if run is None or not run.alive():
                self.state[m.name] = UNLOADED
                return
            self.state[m.name] = STOPPING
        self._event(m.name, "stop", {"drain": drain})
        if drain:                                   # let running requests finish, up to drain_max
            end = time.time() + drain_max
            while time.time() < end and run.alive():
                slots = get_json(m.base + "/slots", timeout=2.0, key=m.engine_key())
                if not isinstance(slots, list) or not any(s.get("is_processing") for s in slots):
                    break
                time.sleep(1.0)
        run.signal(signal.SIGTERM)
        end = time.time() + grace
        while time.time() < end and run.alive():
            time.sleep(0.25)
        if run.alive():
            self._line(m.name, f"console: no exit after {grace:.0f} s, killing")
            run.signal(signal.SIGKILL)
            run.proc.wait(timeout=10)
        with self.lock:
            self.state[m.name] = UNLOADED
            self.health[m.name] = None
        self._event(m.name, "stopped", {"exit": run.exit_code})

    def shutdown(self) -> None:
        self.stopping.set()
        if self.fleet.gateway:              # berth's engines outlive the console
            return
        for m in self.fleet.models:
            run = self.runs.get(m.name)
            if run and run.alive():
                self._stop(m, drain=False, grace=30.0)


def _loopback(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
