"""What the page's Support view reads: this console and engine, and the report a user files with a problem.

The report follows .github/ISSUE_TEMPLATE/bug.yml field for field, so the page can copy it, save a bundle or open the
issue form pre-filled. Nothing leaves the machine by itself: the page builds the link, the user sends it.

Every text that goes into a report is redacted here: the home directory becomes ~ and key-shaped values are masked.
The parts are capped, so a broken engine cannot turn one report into an unbounded download.
"""
from __future__ import annotations

import io
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

from console import __version__

ROOT = Path(__file__).resolve().parent.parent
REPO = "T-Crypt/halocline"
SITE = "https://t-crypt.github.io/halocline/"
ISSUES = f"https://github.com/{REPO}/issues"
NEW_ISSUE = f"https://github.com/{REPO}/issues/new?template=bug.yml"
SECURITY = f"https://github.com/{REPO}/security/advisories/new"
DOCS = f"https://github.com/{REPO}/blob/main/docs/console.md"
README = f"https://github.com/{REPO}#readme"

MAX_FIELD = 6000
MAX_LOG_LINES = 2000
MAX_LOG_CHARS = 240_000

_HOME = re.compile(r"/home/[A-Za-z0-9._-]+")
_SECRET = re.compile(
    r"(?i)(?:\bsk-[A-Za-z0-9_-]{16,}"
    r"|\bhf_[A-Za-z0-9]{16,}"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"
    r"|\b(?:api[_-]?key|token|secret|password)\s*[=:]\s*[^\s,;]+"
    r"|--(?:api[_-]?key|token|secret)\s+\S+)")
_PROBLEM = re.compile(r"(?i)\b(error|failed|failure|fatal|panic|exception|traceback|abort|segfault|"
                      r"out of memory|oom|cuda error|assert|watchdog|timeout|refused)\b|=== exit [1-9]\d*")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "\n..."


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
    git = root / ".git"
    try:
        if git.is_file():                       # a worktree: "gitdir: /path/to/.git/worktrees/name"
            line = git.read_text().strip()
            if not line.startswith("gitdir:"):
                return {}
            git = Path(line.split(":", 1)[1].strip())
        head = (git / "HEAD").read_text().strip()
    except (OSError, IndexError):
        return {}
    if not head.startswith("ref: "):
        return {"commit": head[:12]}
    ref = head[5:]
    branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else None
    try:
        return {"branch": branch, "commit": (git / ref).read_text().strip()[:12]}
    except OSError:
        pass
    try:                                        # a packed ref
        for line in (git / "packed-refs").read_text().splitlines():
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
                       "args": m.get("args"), "notes": m.get("notes")})
    active = snap.get("active")
    if active:
        engine_version = _model_version(con, active)
    return {
        "console": {"version": __version__, "title": con.fleet.title, "host": socket.gethostname(),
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
        "links": {"docs": DOCS, "readme": README, "site": SITE, "issues": ISSUES, "new_issue": NEW_ISSUE,
                  "security": SECURITY},
    }


def _redact(text: str) -> tuple[str, int]:
    """Mask key-shaped values and this machine's home path. Returns the text and how many places changed."""
    n = 0
    home = str(Path.home())
    if home and home != "/" and home in text:
        n += text.count(home)
        text = text.replace(home, "~")
    text, k = _HOME.subn("~", text)
    n += k
    found = _SECRET.findall(text)
    if found:
        n += len(found)
        text = _SECRET.sub("[redacted]", text)
    return text, n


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


def _disk_tail(con, name: str, limit: int = MAX_LOG_LINES) -> list[str]:
    path = con.fleet.data_dir / "logs" / f"{name}.log"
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


def _environment(info: dict, model: dict | None, engine_version: str | None) -> str:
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
    lines = [
        f"OS: {mach.get('os') or platform.platform()} (kernel {mach.get('kernel') or '-'})",
        f"GPU: {mach.get('gpu') or 'not named'}",
        f"Driver: {mach.get('driver') or '-'}",
        f"CUDA: {mach.get('cuda') or '-'}",
        f"Python: {c.get('python')} · console {c.get('version')} ({c.get('mode')} mode)",
        f"Engine: {engine_version or 'not reported'}",
        f"Model and pack: {(model or {}).get('label') or '-'} ({shaped})",
        f"Commit: {commit or 'not a checkout'}",
    ]
    return "\n".join(lines)


def _issue_url(title: str, fields: dict) -> str:
    """A pre-filled bug form. GitHub fills a field whose id matches the query key; over long, it answers 414."""
    short = {k: _clip(str(fields.get(k) or ""), 1400 if k in ("what", "expected", "steps") else 900)
             for k in ("what", "expected", "steps", "environment", "logs")}

    def build() -> str:
        params = [("template", "bug.yml"), ("title", title)] + [(k, short[k]) for k in short]
        return f"https://github.com/{REPO}/issues/new?" + urlencode(params)

    url = build()
    for _ in range(24):                     # shrink one part at a time; each step can only shorten the URL
        if len(url) <= 7200:
            break
        for key in ("logs", "what", "expected", "steps"):
            if short[key]:
                short[key] = short[key][:len(short[key]) // 2]
                break
        url = build()
    return url


def report(con, form: dict) -> dict:
    """The report for one problem: Markdown for the form, the form's fields, and the files a bundle carries."""
    if not isinstance(form, dict):
        raise TypeError("a report is a JSON object")
    now = time.time()
    name = str(form.get("model") or con.sup.active() or con.fleet.models[0].name)
    model = con.fleet.get(name)
    if model is None:
        raise ValueError(f"no model {name!r} in the fleet")
    info = about(con)
    entry = next((m for m in info["engine"]["models"] if m["name"] == name), None)
    engine_version = (entry or {}).get("version")

    redactions = 0

    def clean(text: str, limit: int = MAX_FIELD) -> str:
        nonlocal redactions
        text, n = _redact(str(text or "").strip())
        redactions += n
        return _clip(text, limit)

    what = clean(form.get("what"))
    expected = clean(form.get("expected"))
    steps = clean(form.get("steps"))
    title = clean(form.get("title"), 160)
    if not title:
        first = next((line.strip() for line in what.splitlines() if line.strip()), "")
        title = "[bug] " + (first or f"{name} on the console")
    elif not title.lower().startswith("[bug]") and not title.startswith("["):
        title = "[bug] " + title

    include_logs = form.get("logs", True) not in (False, 0, "0", "false", "off")
    errors_only = form.get("errors", True) not in (False, 0, "0", "false", "off")
    include_events = form.get("events", True) not in (False, 0, "0", "false", "off")

    rows = _log_rows(con, name, errors_only, MAX_LOG_LINES) if include_logs else []
    log_text = "\n".join(f"{_stamp(r['t'])} {r['src']:<6} {r['lvl'] or 'info':<5} {r['msg']}" for r in rows)
    if include_logs and not log_text:            # no page is open: the disk log still has the process output
        disk = _disk_tail(con, name, 400)
        if errors_only:
            disk = [line for line in disk if _PROBLEM.search(line)]
        log_text = "\n".join(disk[-400:])
    log_text = clean(log_text, MAX_LOG_CHARS) if log_text else ""

    events = con.history.events(now - 24 * 3600, 200) if include_events else []
    cores = _coredumps() if include_logs else None
    cores_text = clean("\n".join(cores)) if cores else ""

    environment = clean(_environment(info, entry, engine_version))
    failed = [e for e in events if e.get("kind") == "failed"]
    failure_lines = _event_lines(failed[:8])
    failure_text = clean("\n".join(failure_lines)) if failure_lines else ""

    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name) or "model"
    disk_lines = _disk_tail(con, name) if include_logs else []
    disk_text, n = _redact("\n".join(disk_lines)) if disk_lines else ("", 0)
    redactions += n
    about_text, n = _redact(json.dumps(info, indent=2, default=str) + "\n")
    redactions += n
    ev_text = ""
    if include_events:
        ev_text, n = _redact(json.dumps(events, indent=2, default=str) + "\n")
        redactions += n
    cores_file, n = _redact("\n".join(cores)) if cores else ("", 0)
    redactions += n

    sections = [
        (f"<!-- Filed from the Halocline console {info['console']['version']} on "
         f"{info['console']['host']}. Review before posting: paths and names appear as on this machine. -->"),
        "",
        "## What happened",
        "",
        what or "_Not described._",
        "",
        "## What you expected",
        "",
        expected or "_Not described._",
        "",
        "## Steps to reproduce",
        "",
        steps or "_Not given._",
        "",
        "## Environment",
        "",
        "```text",
        environment,
        "```",
        "",
        "## Logs",
        "",
        "```text",
        log_text or ("_No matching lines in the last 24 hours._" if include_logs else "_Not included._"),
        "```",
        "",
        "## Diagnostics",
        "",
        "<details>",
        "<summary>Console, engine and machine</summary>",
        "",
        (f"- Console: {info['console']['version']} · {info['console']['mode']} mode · Python "
         f"{info['console']['python']} · started {time.strftime('%Y-%m-%d %H:%M', time.localtime(con.started))}"),
        f"- Engine: Halocline {engine_version or '-'}",
        (f"- Model: {entry['label'] if entry else name} ({name}) · release {entry['release'] if entry else '-'}"
         f"{' · branch ' + entry['branch'] if entry and entry.get('branch') else ''}"),
        (f"- Pack: {entry.get('pack') if entry and entry.get('pack') else '-'} · "
         f"{entry.get('quant') if entry and entry.get('quant') else '-'} · "
         f"{entry.get('params') if entry and entry.get('params') else '-'} · "
         f"context {entry.get('context') if entry and entry.get('context') else '-'} · "
         f"KV {entry.get('kv') if entry and entry.get('kv') else '-'}"),
        f"- Arguments: `{clean(str((entry or {}).get('args') or '-'))}`",
        (f"- Machine: {info['machine'].get('cpu') or '-'} · "
         f"{info['machine'].get('cores') or '-'} cores / {info['machine'].get('threads') or '-'} threads"),
        f"- Data: `{info['console']['data_dir']}`",
        "",
    ]
    if failure_text:
        sections += ["Recent failed starts:", "", "```text", failure_text, "```", ""]
    if cores_text:
        sections += ["Recent core dumps:", "", "```text", cores_text, "```", ""]
    sections += [f"Redactions applied: {redactions}.", "", "</details>", ""]
    markdown = "\n".join(sections)

    files = [{"name": "report.md", "text": markdown}, {"name": "about.json", "text": about_text}]
    if disk_text:
        files.append({"name": f"logs/{safe}.log", "text": disk_text + "\n"})
    if ev_text:
        files.append({"name": "events.json", "text": ev_text})
    if cores_file:
        files.append({"name": "coredumps.txt", "text": cores_file + "\n"})

    fields = {"what": what, "expected": expected, "steps": steps, "environment": environment,
              "logs": log_text}
    return {"title": title, "markdown": markdown, "fields": fields, "files": files,
            "url": _issue_url(title, fields), "redactions": redactions,
            "generated": now, "model": name}


def bundle(files: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.writestr(f["name"], f["text"])
    return buf.getvalue()


def bundle_name(now: float | None = None) -> str:
    return time.strftime("halocline-report-%Y%m%d-%H%M.zip", time.localtime(now or time.time()))
