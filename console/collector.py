"""The collector: reads the model on the card once a second and the host always.

The engine's /metrics carries its shape, live state, request rows, bests and totals; /slots each slot's progress. The
host readings come from serve.util.telemetry (NVML through ctypes: no CUDA context, no VRAM), so the page shows the
card while no engine is loaded. Every few seconds it lists the processes holding the card, so a squatter shows up.
"""
from __future__ import annotations

import collections
import shutil
import subprocess
import threading
import time

from console import berth as berth_mod
from console import telemetry as telem
from console.fleet import mask_args
from console.supervisor import Supervisor, fetch_json, get_json
from serve.util.telemetry import Telemetry

LIVE_POINTS = 300            # 5 minutes of one-second points for the live charts
SAMPLE_EVERY = 10.0          # seconds between history rows
APPS_EVERY = 5.0             # card holders while a page watches
APPS_IDLE = 60.0             # and while none does
IDLE_TICK = 5.0              # the engine and host while no page watches and nothing generates


class Collector:
    def __init__(self, sup: Supervisor, history=None, telemetry: Telemetry | None = None):
        self.sup, self.history = sup, history
        if telemetry is None:
            telemetry = Telemetry()
            telemetry.stop()             # its own 1 Hz thread: the collector samples on its own clock instead
        self.tel = telemetry
        self.host: dict = {}
        self.viewers = 0                 # open /api/stream connections: a page watching gets one-second readings
        self.lock = threading.Lock()
        self.metrics: dict[str, dict] = {}        # the last /metrics each model answered, kept after it unloads
        self.metrics_at: dict[str, float] = {}
        self.facts: dict[str, dict] = {}          # what each engine says it offers (read_facts), kept after it unloads
        self.facts_for: dict[str, object] = {}    # the start those facts belong to
        self.refused: dict[str, bool] = {}        # models whose engine answered 401 to the console's key
        self.slots: dict[str, list] = {}
        self.engine_logs: dict[str, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=3000))
        self.log_after: dict[str, int] = {}
        self.live = collections.deque(maxlen=LIVE_POINTS)   # one row per second: speeds and the host
        self.apps: list[dict] = []
        self.apps_at = 0.0
        self.sampled = 0.0
        self.read_prev: dict = {}                                   # (model, slot) -> (time, prefill_done) during a read
        self.seen: dict[str, set] = collections.defaultdict(set)    # request ids already turned into prefill points
        self.prefill_done: list[tuple[float, float]] = []            # (time, t/s) of requests finished since the sample
        self.telem_page: telem.TelemetryPage | None = None          # /dev/shm/halo-telem-<port> of the active model
        self.telem_port: int | None = None
        self.telem_prev: bytes | None = None                        # last dense payload sent to viewers (XOR basis)
        self.telem_prev_seq: int | None = None                      # seq of the payload telem_prev belongs to
        self.telem_frame: dict | None = None                        # newest binary delta frame for /api/stream
        self.telem_reading: dict | None = None                      # last good page snapshot (full frames on demand)
        self.telem_reset = False                                    # a viewer joined: send the next frame full
        self.berth: dict = {}                                       # {model: lease pill} from Berth, when known
        self.berth_at = 0.0
        self.stopping = threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="collector").start()

    # ------------------------------------------------------------------ the loop
    def _loop(self):
        while not self.stopping.is_set():
            t0 = time.time()
            try:
                self.tick(t0)
            except Exception as e:  # noqa: BLE001 - collection must never stop
                self.sup._line(self.sup.active() or self.sup.fleet.models[0].name, f"console: collector: {e}")
            busy = (self.live[-1].get("tok_s") or 0) > 0 if self.live else False
            fast = self.viewers > 0 or busy or self.sup.transitioning()
            self.stopping.wait(max(0.05, (1.0 if fast else IDLE_TICK) - (time.time() - t0)))

    def tick(self, now: float) -> None:
        name = self.sup.active()
        m = self.sup.fleet.get(name) if name else None
        metrics = slots = None
        if m is not None and self.sup.state[name] in ("ready", "loading", "external", "stopping"):
            key = m.engine_key()
            status, metrics = fetch_json(m.base + "/metrics", timeout=2.0, key=key)
            self.refused[name] = status in (401, 403)
            slots = get_json(m.base + "/slots", timeout=2.0, key=key)
            if self.viewers:
                self._pull_logs(m, key)
            start = self._start_of(metrics)
            if start is not None and self.facts_for.get(name) != start and \
                    ((metrics or {}).get("live") or {}).get("state") not in (None, "loading"):
                self.facts_for[name] = start
                self.facts[name] = {**read_facts(m.base, key), "at": now}
        with self.lock:
            if isinstance(metrics, dict) and "engine" in metrics:
                self.metrics[name] = metrics
                self.metrics_at[name] = now
            if isinstance(slots, list):
                self.slots[name] = slots
        if isinstance(metrics, dict) and self.history is not None and metrics.get("requests"):
            self.history.requests(name, metrics["requests"])
        # A prompt read is usually over between two readings (a cached prompt reads in milliseconds), so live.phase
        # rarely says prefill. Each finished request reports its own read rate: that is the prefill point.
        finished = self._new_prefill(name, metrics) if isinstance(metrics, dict) else []
        if hasattr(self.tel, "sample"):
            try:
                self.host = self.tel.sample()
            except Exception:  # noqa: BLE001 - host readings must never stop collection
                pass
            host = self.host
        else:
            host = self.host = self.tel.snapshot()["now"]
        live = (metrics or {}).get("live") or {}
        gpu = (host.get("gpus") or [{}])[0]
        slot_rows = slots if isinstance(slots, list) else []
        row = {
            "t": now, "model": name, "state": self.sup.state.get(name) if name else None,
            "tok_s": live.get("tok_s") or 0.0,
            "prefill_tok_s": self._read_rate(name, slot_rows, now)
                             or (live.get("prefill_tok_s_mean") if live.get("phase") == "prefill" else None)
                             or (max(finished) if finished else 0.0),
            "active": (live.get("slots") or {}).get("active"), "queued": live.get("queued"),
            "ctx_used": max((s.get("ctx_used") or 0 for s in slot_rows), default=None),
            "gpu_util": gpu.get("util"), "gpu_power": gpu.get("power"),
            "power_limit": gpu.get("power_limit"), "gpu_temp": gpu.get("temp"),
            "vram_used": gpu.get("mem_used"), "vram_total": gpu.get("mem_total"), "clock_sm": gpu.get("clock_sm_mhz"),
            "pcie_rx": gpu.get("pcie_rx_mb"), "pcie_tx": gpu.get("pcie_tx_mb"), "cpu": host.get("cpu"),
            "ram_used": host.get("ram_used"), "ram_total": host.get("ram_total"), "disk_read": host.get("disk_read_mb"),
            "slot_tok_s": [s.get("tok_s") or 0.0 for s in slot_rows],
        }
        with self.lock:
            self.live.append(row)
        self._telemetry_tick(m, now)
        if now - self.berth_at >= (5.0 if self.viewers else 30.0):
            self.berth_at = now
            try:
                self.berth = berth_mod.read_pills(self.sup.fleet)
            except Exception:  # noqa: BLE001 - Berth is optional; never stop collection
                self.berth = {}
        if self.history is not None and now - self.sampled >= SAMPLE_EVERY:
            self.sampled = now
            recent = [r for r in self.live if r["t"] > now - SAMPLE_EVERY]
            agg = dict(row)
            for k in ("tok_s", "prefill_tok_s"):
                vals = [r[k] for r in recent if r.get(k)]
                agg[k] = sum(vals) / len(vals) if vals else 0.0
            if self.prefill_done:                       # requests that finished since the last sample, between polls too
                agg["prefill_tok_s"] = sum(v for _, v in self.prefill_done) / len(self.prefill_done)
                self.prefill_done = []
            self.history.sample(agg)
        if now - self.apps_at >= (APPS_EVERY if self.viewers else APPS_IDLE):
            self.apps_at = now
            self.apps = gpu_apps()

    # ------------------------------------------------------------------ glass-box telemetry (phase 2 page)
    def _telem_clear(self) -> None:
        """Forget the published frame and the XOR basis (no viewer, no page, or the model is not serving)."""
        with self.lock:
            self.telem_prev, self.telem_prev_seq = None, None
            self.telem_frame, self.telem_reading = None, None

    def _telem_close(self) -> None:
        if self.telem_page is not None:
            self.telem_page.close()
        self.telem_page, self.telem_port = None, None
        self.telem_reset = False
        self._telem_clear()

    def viewer_joined(self) -> None:
        """A new /api/stream connection: count it and hand every viewer a full frame (built from the last good
        reading when one exists). A delta frame is only valid against a payload the viewer already holds, so a
        new viewer never decodes an XOR against someone else's snapshot."""
        with self.lock:
            self.viewers += 1
            reading = self.telem_reading
            frame = None
            if reading is not None:
                try:
                    frame, payload = telem.build_frame(None, reading)
                except (KeyError, TypeError, ValueError):
                    frame = None
            if frame is not None:
                self.telem_frame, self.telem_prev, self.telem_prev_seq = frame, payload, frame.get("seq")
                self.telem_reset = False
            else:
                self.telem_prev, self.telem_prev_seq = None, None
                self.telem_frame = None
                self.telem_reset = True

    def viewer_left(self) -> None:
        with self.lock:
            self.viewers = max(0, self.viewers - 1)
            if self.viewers == 0:
                self.telem_prev, self.telem_prev_seq = None, None
                self.telem_frame, self.telem_reading = None, None
                self.telem_reset = False

    def telem_full(self) -> dict | None:
        """A full frame of the newest reading, for a viewer whose delta basis does not match the frame in flight
        (its connection skipped a frame). None before the first good read of a page."""
        with self.lock:
            reading = self.telem_reading
            if reading is None:
                return None
            try:
                frame, payload = telem.build_frame(None, reading)
            except (KeyError, TypeError, ValueError):
                return None
            self.telem_frame, self.telem_prev, self.telem_prev_seq = frame, payload, frame.get("seq")
            return frame

    def _telemetry_tick(self, m, now: float) -> None:
        """Read the engine's shm page while a viewer watches, write viewer_ns so the engine packs, and turn the dense
        arrays into one XOR + zlib + base64 delta frame.  No viewer, no viewer_ns write and no frame."""
        if m is None:
            self._telem_close()
            return
        if self.telem_port != m.port:
            self._telem_close()
            self.telem_port = m.port
            self.telem_page = telem.try_open(m.port)
        if self.viewers <= 0:
            self._telem_clear()
            return
        if self.sup.state.get(m.name) not in ("ready", "loading", "external", "stopping"):
            self._telem_clear()
            return
        if self.telem_page is None or not self.telem_page.awake():
            self.telem_page = telem.try_open(m.port)
        if self.telem_page is None:
            self._telem_clear()
            return
        try:
            self.telem_page.touch_viewer()
            reading = self.telem_page.read()
        except (OSError, ValueError):
            reading = None
        if reading is None:
            # The writer held the seqlock (or the page was torn). Keep the last good frame on every viewer and
            # make the next good read a full frame, so no viewer is left holding a basis the next delta is not
            # against. Clearing the frame here left the water column on "waiting" for good after one failed read.
            with self.lock:
                self.telem_prev, self.telem_prev_seq = None, None
            return
        with self.lock:
            prev, pseq = self.telem_prev, self.telem_prev_seq
            if self.telem_reset:
                prev, pseq, self.telem_reset = None, None, False
            try:
                frame, payload = telem.build_frame(prev, reading, pseq)
            except (KeyError, TypeError, ValueError):
                frame, payload = telem.build_frame(None, reading)
            self.telem_prev, self.telem_prev_seq = payload, frame.get("seq")
            self.telem_frame, self.telem_reading = frame, reading

    @staticmethod
    def _start_of(metrics) -> object:
        """What tells one start of an engine from the next: when its server began counting."""
        return ((metrics or {}).get("totals") or {}).get("since") if isinstance(metrics, dict) else None

    def _read_rate(self, name: str, slots: list, now: float) -> float | None:
        """Live prefill t/s from the slots' read progress: a long prompt shows its rate while it reads, not only at the
        end. None when no slot is reading."""
        total, reading = 0.0, False
        for s in slots:
            key = (name, s.get("id"))
            done = s.get("prefill_done")
            if s.get("state") != "prefill" or not isinstance(done, (int, float)):
                self.read_prev.pop(key, None)
                continue
            reading = True
            prev = self.read_prev.get(key)
            self.read_prev[key] = (now, done)
            if prev and now > prev[0] and done >= prev[1]:
                total += (done - prev[1]) / (now - prev[0])
        return total if reading and total > 0 else None

    def _new_prefill(self, name: str, metrics: dict) -> list[float]:
        """Read rates (t/s) of the requests this engine finished since the last reading. The first reading after the
        console starts only marks what is already there, so old requests do not show as a burst."""
        seen = self.seen[name]
        first = not seen
        out = []
        for r in metrics.get("requests") or []:
            key = (r.get("id"), r.get("time"))
            if key in seen:
                continue
            seen.add(key)
            rate = (r.get("timings") or {}).get("prompt_per_second")
            if not first and rate and (r.get("timings") or {}).get("prompt_n"):
                out.append(float(rate))
        if len(seen) > 2000:
            seen.clear()
            seen.update((r.get("id"), r.get("time")) for r in metrics.get("requests") or [])
        self.prefill_done += [(time.time(), v) for v in out]
        return out

    def _pull_logs(self, m, key: str | None = None) -> None:
        after = self.log_after.get(m.name)
        url = m.base + "/api/logs" + (f"?after={after}" if after is not None else "?limit=400")
        got = get_json(url, timeout=2.0, key=key)
        if not isinstance(got, dict):
            return
        lines = got.get("lines") or []
        last = got.get("last")
        if after is not None and isinstance(last, int) and last < after:      # the engine restarted: ids began again
            self.log_after.pop(m.name, None)
            return
        with self.lock:
            buf = self.engine_logs[m.name]
            for ln in lines:
                buf.append(ln)
        if isinstance(last, int):
            self.log_after[m.name] = last

    # ------------------------------------------------------------------ reads
    def snapshot(self, points: int = 120) -> dict:
        with self.lock:
            live = list(self.live)[-points:]
            name = self.sup.active()
            metrics = self.metrics.get(name) if name else None
            return {"live": live, "metrics": metrics, "metrics_model": name if metrics else None,
                    "metrics_at": self.metrics_at.get(name) if name else None,
                    "metrics_refused": bool(name and self.refused.get(name)),
                    "slots": self.slots.get(name, []) if name else [], "apps": self.apps,
                    "telem": getattr(self, "telem_frame", None),
                    "leases": getattr(self, "berth", {}),
                    "telem_ready": bool(getattr(self, "telem_page", None) and self.telem_page.valid()),
                    "static": self.tel.static, "hw": self.host}

    def model_metrics(self, name: str) -> dict | None:
        with self.lock:
            m = self.metrics.get(name)
            return {"metrics": m, "at": self.metrics_at.get(name)} if m else None

    def logs(self, name: str, after: int = 0, limit: int = 400) -> list[dict]:
        with self.lock:
            rows = [r for r in self.engine_logs.get(name, ()) if (r.get("id") or 0) > after]
        return rows[-limit:]

    def last_log(self, name: str) -> int:
        """The newest engine line's id. It goes back to small numbers when the engine starts again."""
        with self.lock:
            buf = self.engine_logs.get(name)
            return (buf[-1].get("id") or 0) if buf else 0


def read_facts(base: str, key: str | None = None) -> dict:
    """What an engine says it offers, from its own /props, /v1/status and /v1/models. A field an older release does not
    send is None, never a guess."""
    props = get_json(base + "/props", timeout=3.0, key=key)
    status = get_json(base + "/v1/status", timeout=3.0, key=key)
    models = get_json(base + "/v1/models", timeout=3.0, key=key)
    props, status, models = (x if isinstance(x, dict) else {} for x in (props, status, models))
    sampling = {k: v for k, v in ((props.get("default_generation_settings") or {}).get("params") or {}).items()
                if k != "n_predict"} if props else None
    caps = props.get("chat_template_caps")
    row = next((m for m in models.get("data") or [] if isinstance(m, dict)), {})
    return {"apis": status.get("dialects"), "structured": status.get("structured_output"),
            "slots": props.get("total_slots"), "sampling": sampling,
            "template": caps if isinstance(caps, dict) else None,
            "capabilities": (props.get("halo") or {}).get("capabilities"),
            "inputs": (row.get("architecture") or {}).get("input_modalities"),
            "context": (props.get("default_generation_settings") or {}).get("n_ctx")}


def gpu_apps() -> list[dict]:
    """The processes holding the card (nvidia-smi's compute apps): pid, name, MiB. [] without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    apps = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                mib = int(parts[2])
            except ValueError:
                mib = None
            apps.append({"pid": int(parts[0]), "name": parts[1].rsplit("/", 1)[-1], "path": parts[1], "mib": mib,
                         "cmd": _cmdline(int(parts[0]))})
    return apps


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            words = f.read().split(b"\0")
    except OSError:
        return ""
    words = mask_args([w.decode("utf-8", "replace") for w in words if w])
    return " ".join(w.rsplit("/", 1)[-1] if i == 0 else w for i, w in enumerate(words[:4]))
