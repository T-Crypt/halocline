"""What the page's Support view reads: this console and engine, first checks, and the report a user files with a problem.

The report follows .github/ISSUE_TEMPLATE/bug.yml field for field, so the page can copy it, save a bundle or open the
issue form pre-filled. Nothing leaves the machine by itself: the page builds the link, the user sends it.

Every text that goes into a report is redacted here (Redactor), and what the preview shows is what a bundle holds: the
page asks for the bundle by the report's id. The parts are capped, so a broken engine cannot turn one report into an
unbounded download, and GitHub takes the Markdown as an issue body.
"""
from __future__ import annotations

import collections
import io
import ipaddress
import json
import os
import platform
import re
import secrets
import shutil
import socket
import struct
import subprocess
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

from console import __version__
from console.fleet import mask_args

ROOT = Path(__file__).resolve().parent.parent
REPO = "T-Crypt/halocline"
GITHUB = f"https://github.com/{REPO}"
DOCS = f"{GITHUB}/blob/main/docs"
# every address here is one the README, SUPPORT.md or .github/ names (console/tests holds them to it)
LINKS = {
    "docs": f"{DOCS}/console.md",
    "running": f"{DOCS}/running.md",
    "settings": f"{DOCS}/configuration/index.md",
    "api_key": f"{DOCS}/configuration/index.md#api-key",
    "models": f"{DOCS}/models/index.md",
    "changelog": f"{DOCS}/changelog/index.md",
    "readme": f"{GITHUB}#readme",
    "support": f"{GITHUB}/blob/main/SUPPORT.md",
    "site": "https://t-crypt.github.io/halocline/",
    "issues": f"{GITHUB}/issues",
    "known": f"{GITHUB}/issues?q=is%3Aissue+is%3Aopen+label%3Abug",
    "new_issue": f"{GITHUB}/issues/new?template=bug.yml",
    "feature": f"{GITHUB}/issues/new?template=feature.yml",
    "security": f"{GITHUB}/security/advisories/new",
    "discord": "https://discord.gg/CkAG4sW58G",
}

MAX_FIELD = 6000
MAX_LOG_LINES = 2000
MAX_LOG_CHARS = 240_000
MAX_BODY_LOG = 36_000          # the log inside the Markdown: GitHub refuses an issue body over 65,536 characters
MAX_REPORTS = 8                # built reports kept for their bundles
NO_MATCH_LINES = 40            # log lines a report carries when none of them is a warning or an error

_NAMED = r"(?:api[_-]?key|access[_-]?key|secret|password|passwd|credential)s?"
_VALUE = r"""["']?\s?[=:]\s?["']?(?!\[hidden\])[^\s"',;&]+"""
_SECRETS = [re.compile(p) for p in (
    r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    r"\bsk-[A-Za-z0-9_-]{16,}", r"\bhf_[A-Za-z0-9]{16,}", r"\bgh[pousr]_[A-Za-z0-9]{20,}", r"\bgithub_pat_\w{20,}",
    r"\bxox[abeoprs]-[A-Za-z0-9-]{10,}", r"\bAKIA[0-9A-Z]{16}\b", r"\bhalo-[A-Za-z0-9_-]{40,}",
    r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*",
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}",
    r"(?i)discord(?:app)?\.com/api/webhooks/[\w/-]+",
    r"(?<=://)[^\s/@:]{1,200}:[^\s/@]{1,200}(?=@)",
    r"(?i)" + _NAMED + _VALUE,
    r"""(?i)(?<![a-z])token["']?\s?[=:]\s?["']?(?!-?\d+\b)[^\s"',;&]+""",
    r"""(?i)--(?!no-)(?:[a-z0-9]+-)*(?:api[_-]?key|token|secret|password)(?:["'],\s*["']|\s+)(?!-)(?!-?\d+\b)(?!\[hidden\])[^\s"',]+""",
)]
_HOME = re.compile(r"(?<![\w.~/-])/(?:home|Users)/[A-Za-z0-9._-]+")
_USER_DIR = re.compile(r"(/(?:home|Users)/|\b[A-Za-z]:\\+Users\\+)(?!\[user\])[A-Za-z0-9._-]+")
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w.]*\w)")
_IPV6 = re.compile(r"(?<![\w:.])[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?![\w:])")
# what `serve --debug` writes: the start of the last message, and the raw model text
_PROMPT = re.compile(r"(?m)((?:^|\s)raw: |\blast=(?:None|'[a-z]+'):)(?!\[text removed\]).*$")
_PROBLEM = re.compile(r"(?i)\b(error|failed|failure|fatal|panic|exception|traceback|abort|segfault|"
                      r"out of memory|oom|cuda error|assert|watchdog|timeout|refused)\b|=== exit [1-9]\d*")


class Redactor:
    """Takes private values out of one report's texts and counts them by kind.

    `known` holds the keys this console can read (its own, each engine's, the gateway's): they go whatever they look
    like. The patterns catch the rest: key-shaped values, home folders, this user's name in a path, this machine's
    name, network addresses, and the message text an engine started with --debug writes to its log."""

    def __init__(self, known=(), hostname: str = "", home: str = ""):
        self.known = sorted({k for k in known if k and len(k) >= 6}, key=len, reverse=True)
        self.home = home if home not in ("", "/", "/root") else ""
        self.user = Path(self.home).name if self.home else ""
        self.host = hostname if len(hostname) >= 3 and hostname.lower() != "localhost" else ""
        self.counts: collections.Counter = collections.Counter()

    def _sub(self, kind: str, pattern, repl, text: str) -> str:
        text, n = pattern.subn(repl, text) if hasattr(pattern, "subn") else re.subn(pattern, repl, text)
        if n:
            self.counts[kind] += n
        return text

    def _address(self, m) -> str:
        try:
            ip = ipaddress.ip_address(m[0])
        except ValueError:
            return m[0]
        if ip.is_loopback or ip.is_unspecified:
            return m[0]
        self.counts["addresses"] += 1
        return "[address]"

    def __call__(self, text: str) -> str:
        for k in self.known:
            text = self._sub("keys", re.escape(k), "[redacted]", text)
        for p in _SECRETS:
            text = self._sub("keys", p, "[redacted]", text)
        text = self._sub("message text", _PROMPT, r"\1[text removed]", text)
        if self.home:
            text = self._sub("paths", re.escape(self.home) + r"(?![\w.-])", "~", text)
        text = self._sub("paths", _HOME, "~", text)
        text = self._sub("paths", _USER_DIR, r"\1[user]", text)
        if self.user:
            text = self._sub("paths", rf"(?<=/){re.escape(self.user)}(?![\w.-])", "[user]", text)
        if self.host:
            text = self._sub("host names", rf"(?<![\w-]){re.escape(self.host)}(?![\w-])", "[host]", text)
        text = _IPV4.sub(self._address, text)
        return _IPV6.sub(self._address, text)

    def tree(self, obj):
        """`obj` with every string in it redacted, so its JSON stays JSON."""
        if isinstance(obj, str):
            return self(obj)
        if isinstance(obj, dict):
            return {k: self.tree(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.tree(v) for v in obj]
        return obj


def known_keys(con) -> list[str]:
    """Every key this console can read, to be taken out of a report whatever it looks like."""
    keys = [con.api_key, con.fleet.gateway_key()]
    for m in con.fleet.models:
        keys.append(m.engine_key())
        keys += [v for k, v in m.env.items() if re.search(r"(?i)key|token|secret|password", k)]
    return [k for k in keys if k]


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "\n..."


def _clip_head(text: str, limit: int) -> str:
    """The end of a log, on a line start: the newest lines say what broke."""
    if len(text) <= limit:
        return text
    return "...\n" + text[-limit:].partition("\n")[2]


def _os_pretty() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()


def source(root: Path = ROOT) -> dict:
    """The checkout's branch and commit when the console runs from one. Reads .git, runs no command."""
    git = refs = root / ".git"
    try:
        if git.is_file():                       # a worktree: "gitdir: /path/to/.git/worktrees/name"
            line = git.read_text().strip()
            if not line.startswith("gitdir:"):
                return {}
            git = refs = Path(line.split(":", 1)[1].strip())
            if (git / "commondir").is_file():   # its HEAD is its own; the branches are the main checkout's
                refs = (git / (git / "commondir").read_text().strip()).resolve()
        head = (git / "HEAD").read_text().strip()
    except (OSError, IndexError):
        return {}
    if not head.startswith("ref: "):
        return {"commit": head[:12]}
    ref = head[5:]
    branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else None
    try:
        return {"branch": branch, "commit": (refs / ref).read_text().strip()[:12]}
    except OSError:
        pass
    try:                                        # a packed ref
        for line in (refs / "packed-refs").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return {"branch": branch, "commit": parts[0][:12]}
    except OSError:
        pass
    return {"branch": branch} if branch else {}


def _model_version(con, name: str) -> str | None:
    last = con.col.model_metrics(name) or {}
    version = ((last.get("metrics") or {}).get("engine") or {}).get("version")
    if version:
        return str(version)
    spec = con.fleet.get(name)
    if spec is None:
        return None
    try:                                        # an unloaded model still has the version its binary was built at
        return json.loads((Path(spec.binary()).parent / "BUILD.json").read_text()).get("version")
    except (OSError, ValueError, TypeError):
        return None


def about(con) -> dict:
    """The Support view's facts: the console, the engine, this machine, and where to read and report."""
    static = getattr(con.col.tel, "static", None) or {}
    gpu = (static.get("gpus") or [{}])[0] if isinstance(static.get("gpus"), list) else {}
    snap = con.sup.snapshot()
    models = []
    engine_version = None
    for m in snap["models"]:
        spec = con.fleet.get(m["name"])
        specs = spec.specs() if spec else {}
        version = _model_version(con, m["name"])
        if version and engine_version is None:
            engine_version = version
        models.append({"name": m["name"], "label": m["label"], "release": m["release"], "branch": m["branch"],
                       "state": m["state"], "port": m["port"], "version": version,
                       "pack": specs.get("pack"), "quant": specs.get("quant"), "params": specs.get("params"),
                       "context": specs.get("context"), "kv": specs.get("kv"),
                       "aliases": m.get("aliases"), "args": m.get("args"), "notes": m.get("notes"),
                       "error": m.get("error")})
    active = snap.get("active")
    if active:
        engine_version = _model_version(con, active)
    return {
        "console": {"version": __version__, "asks_for_key": bool(con.api_key),
                    "local_without_key": con.local_without_key,
                    "listens": f"{con.fleet.host}:{con.fleet.port}", "title": con.fleet.title, "host": socket.gethostname(),
                    "mode": snap.get("mode"), "started": con.started,
                    "uptime_s": max(0, round(time.time() - con.started)),
                    "python": platform.python_version(), "platform": platform.platform(),
                    "data_dir": str(con.fleet.data_dir), "source": source(ROOT)},
        "engine": {"name": "Halocline", "version": engine_version,
                   "active": snap.get("active"), "models": models},
        "machine": {"hostname": socket.gethostname(), "os": _os_pretty(), "kernel": platform.release(),
                    "arch": platform.machine(), "cpu": static.get("cpu_name"), "cores": static.get("cores"),
                    "threads": static.get("threads"), "gpu": gpu.get("name"), "driver": static.get("driver"),
                    "cuda": static.get("cuda")},
        "links": LINKS,
    }


# ------------------------------------------------------------------------------------------------ first checks
def _pack_of(spec) -> str | None:
    return next((a for a in spec.args if a.endswith((".halo", ".basalt"))), None)


def _exists(path: str) -> bool | None:
    try:
        return os.path.exists(path)
    except (OSError, ValueError):
        return None


def checks(con) -> list[dict]:
    """What to look at before a report, each read from this machine now: {ok: true, false or null, title, detail, link}.
    null is a fact to know, not a fault."""
    out = []

    def add(ok, title, detail="", link=None):
        out.append({"ok": ok, "title": title, "detail": detail, "link": link})

    static = getattr(con.col.tel, "static", None) or {}
    gpus = static.get("gpus") or []
    if gpus:
        add(True, "The console reads the card", f"{gpus[0].get('name') or 'GPU 0'}, driver {static.get('driver') or 'not reported'}")
    else:
        add(False, "The console reads no card", "NVML gave no GPU. Run nvidia-smi in a terminal: if it fails too, the "
            "NVIDIA driver is not loaded.")
    missing = [m for m in con.fleet.models if _exists(m.binary()) is False]
    if missing:
        add(False, f"No engine binary for {len(missing)} of {len(con.fleet.models)} models",
            "; ".join(f"{m.name}: {m.binary()}" for m in missing) + ". Build that release, or correct its release entry in the fleet file.",
            LINKS["docs"])
    else:
        add(True, "Every model has its engine binary")
    lost = [(m, _pack_of(m)) for m in con.fleet.models if _pack_of(m) and os.path.isabs(_pack_of(m)) and _exists(_pack_of(m)) is False]
    if lost:
        add(False, f"No pack file for {len(lost)} of {len(con.fleet.models)} models",
            "; ".join(f"{m.name}: {p}" for m, p in lost) + ". Mount the disk, or correct the path in the fleet file.", LINKS["docs"])
    snap = con.sup.snapshot()
    for m in snap["models"]:
        if m["state"] == "failed" and m["name"] not in {x.name for x in missing}:
            add(False, f"{m['label']} did not start", (m.get("error") or "No reason was recorded").rstrip(".") +
                ". Its log has the lines before the exit; a report takes them along.")
    active = snap.get("active")
    cur = con.col.snapshot(1)
    eng = (cur.get("metrics") or {}).get("engine") or {}
    if cur.get("metrics_refused"):
        add(False, "The engine refused the console's API key",
            f"{active} answers 401, so it has no figures here. The console finds the key in the model's args or env, "
            "then in the default key file. Name the engine's key there.", LINKS["api_key"])
    held = [a for a in con.holders(cur["apps"]) if not a["ours"]]
    if held:
        add(False, "Another program holds VRAM", "; ".join(f"{a['name']} (PID {a['pid']})" + (f": {a['mib']} MiB" if a.get("mib") is not None else "")
            for a in held) + ". The engine sizes its expert cache from what is free when it starts.")
    vram = eng.get("vram_check") or {}
    if vram.get("low"):
        add(False, "The engine started with little free VRAM", f"{vram.get('free_mib')} MiB free, the floor is "
            f"{vram.get('floor_mib')} MiB. Requests can stall. Close other programs on the card, then load again.", LINKS["running"])
    spill = eng.get("spill") or {}
    if spill.get("experts"):
        add(False, f"{spill['experts']} experts are read from the SSD", f"{(spill.get('bytes') or 0) / 2**30:.1f} GiB of experts did not "
            "fit in RAM, and each read from the SSD slows decode. Free that much RAM, then load the model again.", LINKS["running"])
    guard = next((r for r in reversed(con.col.logs(active, 0, 3000)) if "RAM guard: " in str(r.get("msg"))), None) if active else None
    if guard:
        add(None, "The RAM guard acted", f"{_stamp(guard.get('t'))}  {guard['msg']}", LINKS["running"])
    if con.api_key:
        add(True, "This console asks for its API key", "Programs and browsers on this machine pass without it."
            if con.local_without_key else "Every request needs it.")
    else:
        add(None, "This console asks for no API key", "Whoever can open this address can load models and send requests: the console adds each "
            "engine's key itself. Start it without --no-api-key to ask for one.", LINKS["docs"])
    return out


# ------------------------------------------------------------------------------------------------ settings in use
_ROW = re.compile(r"^\|(.+)\|\s*$")
_REFERENCE: dict | None = None


def _plain(cell: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cell).replace("`", "").replace("**", "").strip()


def reference(path: Path | None = None) -> dict:
    """Each setting's default and meaning, from the tables in docs/configuration/index.md beside the console: the page
    explains a flag in the documentation's words. Empty when the console runs without its docs."""
    global _REFERENCE
    if path is None and _REFERENCE is not None:
        return _REFERENCE
    out = {}
    try:
        lines = (path or ROOT / "docs" / "configuration" / "index.md").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        m = _ROW.match(line)
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", m[1])] if m else []
        if len(cells) != 5 or not cells[0].startswith("`"):
            continue
        what = _plain(re.sub(r"\s*\[[^\]]+\]\([^)]*\)\.?$", "", cells[4]))     # a closing "read more" link says nothing here
        # the first sentences, up to about two lines on the page; the link has the rest
        short = ""
        for part in re.split(r"(?<=[.])\s+(?=[A-Z0-9`])", what):
            if short and len(short) + len(part) > 200:
                break
            short = f"{short} {part}".strip()
        for name in re.findall(r"`([a-z][a-z0-9-]*)`", cells[0]):
            out[name] = {"default": _plain(cells[3]), "what": short}
    if path is None:
        _REFERENCE = out
    return out


def settings(args: list[str]) -> list[dict]:
    """The flags one model starts with, each with its value and the reference's words (None where it has none)."""
    ref, out = reference(), []
    args = mask_args(args)
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        if not a.startswith("--"):
            continue
        name, eq, value = a[2:].partition("=")
        if not eq:
            vals = []
            while i < len(args) and not args[i].startswith("--"):
                vals.append(args[i])
                i += 1
            value = " ".join(vals)
        doc = ref.get(name) or {}
        out.append({"flag": f"--{name}", "value": value or None, "default": doc.get("default"), "what": doc.get("what")})
    return out


def _is_problem(row: dict) -> bool:
    return (str(row.get("lvl") or "").lower() in ("warn", "warning", "error", "err")
            or bool(_PROBLEM.search(str(row.get("msg") or ""))))


def _stamp(t) -> str:
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(t)))
    except (TypeError, ValueError, OSError):
        return "-"


def _log_rows(con, name: str, errors_only: bool, limit: int) -> list[dict]:
    """The engine's own log ring plus the process output the console captured, oldest first."""
    rows = []
    for r in con.col.logs(name, 0, limit):
        rows.append({"t": r.get("t"), "src": "engine", "lvl": r.get("lvl"), "msg": str(r.get("msg") or "")})
    for r in con.sup.output_since(name, 0, limit):
        rows.append({"t": r.get("t"), "src": "output", "lvl": r.get("lvl"), "msg": str(r.get("msg") or "")})
    rows.sort(key=lambda r: r.get("t") or 0)
    kept = []
    for r in rows:                              # the engine's ring and its process output carry the same lines
        if any(k["msg"] == r["msg"] and k["src"] != r["src"]
               and abs((k.get("t") or 0) - (r.get("t") or 0)) <= 2 for k in kept[-40:]):
            continue
        kept.append(r)
    rows = kept
    if errors_only:
        rows = [r for r in rows if _is_problem(r)]
    return rows[-limit:]


def _console_log(con, name: str) -> Path:
    """What the console captured of the engine's output. Only an engine the console started itself has one."""
    return con.fleet.data_dir / "logs" / f"{name}.log"


def _engine_log(spec) -> Path | None:
    """The engine's own log, ~/.cache/halo/<id>/engine.log: the one place a start under Berth, or one outside the
    console, leaves its reason. The id comes from the pack's header, so the pack has to be readable."""
    pack = _pack_of(spec)
    if not pack:
        return None
    try:
        from serve.engine.modelfile import ModelFile, cache_dir
        path = cache_dir(ModelFile(pack)) / "engine.log"
        return path if path.is_file() else None
    except (ImportError, OSError, ValueError, KeyError, IndexError, struct.error):
        return None


def _disk_tail(path: Path, limit: int = MAX_LOG_LINES) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 1_500_000))
            data = f.read()
    except OSError:
        return []
    return data.decode("utf-8", "replace").splitlines()[-limit:]


def _coredumps() -> list[str] | None:
    """Recent systemd-coredump entries naming halocline. None when coredumpctl is absent or not readable."""
    exe = shutil.which("coredumpctl")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "list", "--no-pager", "--since", "24 hours ago"],
                             check=False, capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode not in (0, 1):
        return None
    lines = [line for line in out.stdout.splitlines() if "halocline" in line.lower()]
    return lines


def _event_lines(events: list[dict]) -> list[str]:
    out = []
    for e in events:
        t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.get("t") or 0))
        detail = e.get("detail") if isinstance(e.get("detail"), dict) else {}
        extra = ", ".join(f"{k}={detail[k]}" for k in ("exit", "load_s", "to", "error", "via")
                          if detail.get(k) is not None)
        out.append(f"{t}  {e.get('model') or '-'}  {e.get('kind') or '-'}" + (f"  {extra}" if extra else ""))
    return out


def _environment(info: dict, model: dict | None, engine_version: str | None, card: dict) -> str:
    c, mach = info["console"], info["machine"]
    src = c.get("source") or {}
    commit = " ".join(x for x in (src.get("branch"), ("@" + src["commit"]) if src.get("commit") else None) if x)
    pack = [str(x) for x in ((model or {}).get("pack"), (model or {}).get("quant"), (model or {}).get("params"))
            if x not in (None, "")]
    ctx = (model or {}).get("context")
    kv = (model or {}).get("kv")
    shaped = " · ".join(pack) or "no pack"
    more = [x for x in (f"context {ctx}" if ctx else None, f"KV {kv}" if kv else None) if x]
    if more:
        shaped += " · " + " · ".join(more)
    gpu = [mach.get("gpu") or "not named",
           f"{card['mem_total'] / 2**30:.0f} GB" if card.get("mem_total") else None,
           f"power limit {card['power_limit']:.0f} W" if card.get("power_limit") else None]
    lines = [
        f"OS: {mach.get('os') or platform.platform()} (kernel {mach.get('kernel') or '-'})",
        f"GPU: {' · '.join(x for x in gpu if x)}",
        f"Driver: {mach.get('driver') or '-'}",
        f"CUDA: {mach.get('cuda') or '-'}",
        f"Python: {c.get('python')} · console {c.get('version')} ({c.get('mode')} mode)",
        f"Engine: {engine_version or 'not reported'}",
        f"Model and pack: {(model or {}).get('label') or '-'} ({shaped})",
        f"Commit: {commit or 'not a checkout'}",
    ]
    return "\n".join(lines)


def _issue_url(title: str, fields: dict) -> tuple[str, bool]:
    """A pre-filled bug form, and whether a part had to be shortened for it. GitHub fills a field whose id matches the
    query key; over long, it answers 414. A log keeps its end, a text its start."""
    short = {k: _clip(str(fields.get(k) or ""), 1400 if k in ("what", "expected", "steps") else 900)
             for k in ("what", "expected", "steps", "environment")}
    short["logs"] = _clip_head(str(fields.get("logs") or ""), 1500)

    def build() -> str:
        params = [("template", "bug.yml"), ("title", title)] + [(k, short[k]) for k in
                                                               ("what", "expected", "steps", "environment", "logs")]
        return f"https://github.com/{REPO}/issues/new?" + urlencode(params)

    url = build()
    for _ in range(24):                     # shrink one part at a time; each step can only shorten the URL
        if len(url) <= 7200:
            break
        for key in ("logs", "what", "expected", "steps"):
            if short[key]:
                half = len(short[key]) // 2
                short[key] = short[key][-half:] if key == "logs" and half else short[key][:half]
                break
        url = build()
    return url, any(short[k] != str(fields.get(k) or "") for k in short)


def _fence(text: str) -> str:
    """A code fence longer than any run of backticks in `text`, so a log cannot end its own block."""
    return "`" * max(3, max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)


def _block(text: str) -> list[str]:
    f = _fence(text)
    return [f + "text", text, f]


def _report_log(con, name: str, errors_only: bool) -> tuple[str, str, list[dict]]:
    """The log for one model's report: its text, one sentence on where it comes from, and the files a bundle adds."""
    rows = _log_rows(con, name, False, MAX_LOG_LINES)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name) or "model"
    lines = [(f"{_stamp(r['t'])} {r['src']:<6} {r['lvl'] or 'info':<5} {r['msg']}", _is_problem(r)) for r in rows]
    where = "the engine lines this console holds"
    files = []
    disk = _disk_tail(_console_log(con, name))
    if disk:
        files.append({"name": f"logs/{safe}.log", "text": "\n".join(disk) + "\n"})
    own = _engine_log(con.fleet.get(name))
    own_lines = _disk_tail(own) if own else []
    if own_lines:
        written = time.strftime("%Y-%m-%d %H:%M", time.localtime(own.stat().st_mtime))
        files.append({"name": f"logs/{safe}.engine.log", "text": "\n".join(own_lines) + "\n"})
    if not lines and disk:
        lines, where = [(x, bool(_PROBLEM.search(x))) for x in disk], "the engine output the console saved"
    if not lines and own_lines:
        # a model file has one engine log, whichever fleet entry started it last
        lines = [(x, bool(_PROBLEM.search(x))) for x in own_lines if not re.match(r"halo load: \w+ \d+ \d+$", x)]
        where = f"the engine's own log for this pack, last written {written}"
    if not lines:
        return "", "No log: this console has held no output of this model, and its pack has no engine log here.", files
    if errors_only:
        bad = [x for x, problem in lines if problem]
        if bad:
            return "\n".join(bad), f"Warnings and errors from {where} ({len(bad)} of {len(lines)} lines).", files
        return ("\n".join(x for x, _ in lines[-NO_MATCH_LINES:]),
                f"No warning or error in {where}; these are its last {min(len(lines), NO_MATCH_LINES)} lines.", files)
    return "\n".join(x for x, _ in lines), f"From {where} ({len(lines)} lines).", files


def report(con, form: dict) -> dict:
    """The report for one problem: Markdown for the form, the form's fields, and the files a bundle carries. The built
    report is kept under its id, so a bundle holds what the preview showed."""
    if not isinstance(form, dict):
        raise TypeError("a report is a JSON object")
    now = time.time()
    name = str(form.get("model") or con.sup.active() or con.fleet.models[0].name)
    if con.fleet.get(name) is None:
        raise ValueError(f"no model {name!r} in the fleet")
    info = about(con)
    entry = next((m for m in info["engine"]["models"] if m["name"] == name), None) or {}
    engine_version = entry.get("version")
    red = Redactor(known_keys(con), socket.gethostname(), str(Path.home()))

    def clean(text, limit: int = MAX_FIELD) -> str:
        return _clip(red(str(text or "").strip()), limit)

    def picked(key: str) -> bool:
        return form.get(key, True) not in (False, 0, "0", "false", "off")

    what, expected, steps = clean(form.get("what")), clean(form.get("expected")), clean(form.get("steps"))
    title = clean(form.get("title"), 160)
    if not title:
        first = next((line.strip() for line in what.splitlines() if line.strip()), "")
        title = "[bug] " + (_clip(first, 150).partition("\n")[0] or f"{name} on the console")
    elif not title.startswith("["):
        title = "[bug] " + title

    files = []
    log_text, log_note = "", "Not included."
    if picked("logs"):
        log_text, log_note, files = _report_log(con, name, picked("errors"))
        log_text = _clip_head(red(log_text), MAX_LOG_CHARS)
        files = [{**f, "text": _clip_head(red(f["text"]), 2 * MAX_LOG_CHARS)} for f in files]
    body_log = _clip_head(log_text, MAX_BODY_LOG)
    if body_log != log_text:
        log_note += " Shortened to its end here; the bundle holds the rest."

    events = con.history.events(now - 24 * 3600, 200) if picked("events") else []
    failure_text = clean("\n".join(_event_lines([e for e in events if e.get("kind") in ("failed", "exited")][:8])))
    cores = _coredumps() if picked("events") else None
    cores_text = clean("\n".join(cores)) if cores else ""
    card = ((getattr(con.col, "host", None) or {}).get("gpus") or [{}])[0]
    environment = clean(_environment(info, entry, engine_version, card))

    def dash(v) -> str:
        return str(v) if v not in (None, "") else "-"

    mach, cons = info["machine"], info["console"]
    details = [
        (f"- Console: {cons['version']} · {cons['mode']} mode · Python {cons['python']} · started "
         f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(con.started))}"),
        f"- Engine: Halocline {dash(engine_version)}",
        (f"- Model: {dash(entry.get('label'))} ({name}) · {dash(entry.get('state'))} · release {dash(entry.get('release'))}"
         f"{' · branch ' + entry['branch'] if entry.get('branch') else ''}"),
        (f"- Pack: {dash(entry.get('pack'))} · {dash(entry.get('quant'))} · {dash(entry.get('params'))} · "
         f"context {dash(entry.get('context'))} · KV {dash(entry.get('kv'))}"),
        f"- Arguments: `{dash(entry.get('args'))}`",
        f"- Machine: {dash(mach.get('cpu'))} · {dash(mach.get('cores'))} cores / {dash(mach.get('threads'))} threads",
    ]
    if entry.get("error"):
        details.append(f"- Last error: {entry['error']}")
    details = red("\n".join(details))

    if picked("events"):
        files.append({"name": "events.json", "text": json.dumps(red.tree(events), indent=2, default=str) + "\n"})
    files.append({"name": "about.json", "text": json.dumps(red.tree(info), indent=2, default=str) + "\n"})
    if cores_text:
        files.append({"name": "coredumps.txt", "text": cores_text + "\n"})
    counts = dict(red.counts)
    masked = ", ".join(f"{k} {n}" for k, n in counts.items()) or "none"

    sections = [
        f"<!-- Built by the Halocline console {cons['version']}. Read it before you post it. -->", "",
        "## What happened", "", what or "_Not described._", "",
        "## What you expected", "", expected or "_Not described._", "",
        "## Steps to reproduce", "", steps or "_Not given._", "",
        "## Environment", "", *_block(environment), "",
        "## Logs", "", log_note, "", *(_block(body_log) if body_log else []), "",
        "## Diagnostics", "", "<details>", "<summary>Console, engine and machine</summary>", "", details, "",
    ]
    if failure_text:
        sections += ["Failed starts and exits, last 24 hours:", "", *_block(failure_text), ""]
    if cores_text:
        sections += ["Core dumps, last 24 hours:", "", *_block(cores_text), ""]
    sections += [f"Masked: {masked}.", "", "</details>", ""]
    markdown = "\n".join(sections)
    files.insert(0, {"name": "report.md", "text": markdown})

    fields = {"what": what, "expected": expected, "steps": steps, "environment": environment, "logs": log_text}
    url, shortened = _issue_url(title, fields)
    rep = {"id": secrets.token_urlsafe(12), "title": title, "markdown": markdown, "fields": fields, "files": files,
           "url": url, "url_shortened": shortened, "log_note": log_note, "redactions": sum(counts.values()),
           "masked": counts, "generated": now, "model": name}
    with con.reports_lock:
        con.reports[rep["id"]] = rep["files"]
        while len(con.reports) > MAX_REPORTS:
            con.reports.popitem(last=False)
    return rep


def bundle(files: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.writestr(f["name"], f["text"])
    return buf.getvalue()


def bundle_name(now: float | None = None) -> str:
    return time.strftime("halocline-report-%Y%m%d-%H%M.zip", time.localtime(now or time.time()))
