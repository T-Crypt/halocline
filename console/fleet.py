"""The fleet file: every model the console can run, each with the release that serves it.

A fleet is TOML:

    [console]
    host = "127.0.0.1"          # where the console listens
    port = 9797
    data = "~/.local/state/halocline-console"   # history database and engine logs
    berth = "berth"             # optional: run each engine under `berth run` (a GPU lease)

    [[model]]
    name    = "Qwen-Sparse"     # the id clients ask for; the engine is started with --alias NAME
    label   = "Sparse 80B-A3B"  # shown on the page (default: name)
    release = "~/halocline/releases/aa156951"   # a checkout or release dir holding bin/halocline
    port    = 8092              # the engine's own loopback port
    args    = ["serve", "/models/sparse.halo", "--spec", "8"]
    lease   = "halocline"       # optional: the berth engine name this model leases the card as
    branch  = "main"            # optional, shown on the card
    parallel = [2]              # optional: how many requests at once the page may load it with, besides one

The console adds --host 127.0.0.1 --port PORT --alias NAME to args when they are not already there. Each model can name
its own release, so builds from different branches run side by side, one at a time.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from console.launch import MAX_PARALLEL

DEFAULT_PORT = 9797
HIDDEN = "[hidden]"
ROTATED_KV = ("k8v4", "q4_0")       # the sparse engine's batch windows take only fp16 or int8 (verify: init_slots)
_SECRET_FLAG = re.compile(r"--?(?:[a-z0-9]+[-_])*(?:api[-_]?key|key|token|secret|password)", re.I)
_SECRET_VALUE = re.compile(r"(?:sk-|hf_|gh[pousr]_|github_pat_)\w[\w-]{11,}")


def mask_args(args: list[str]) -> list[str]:
    """`args` with the value of each flag that carries a key replaced, for the page, the history and the logs. A flag
    with a number (--turn-token 151644) names a token id, and stays."""
    out, hide = [], False
    for a in args:
        flag, eq, value = a.partition("=")
        secret = bool(_SECRET_FLAG.fullmatch(flag))
        if hide and not a.startswith("--") and not a.lstrip("-").isdigit():
            a = HIDDEN
        elif secret and eq and not value.lstrip("-").isdigit():
            a = f"{flag}={HIDDEN}"
        hide = secret and not eq
        out.append(_SECRET_VALUE.sub(HIDDEN, a))
    return out


@dataclass
class Model:
    name: str
    release: str
    port: int
    args: list[str]
    label: str = ""
    lease: str | None = None
    branch: str | None = None
    priority: str = "foreground"
    min_turn: str | None = None
    notes: str = ""
    env: dict[str, str] = field(default_factory=dict)
    exe: str | None = None                      # the engine binary; default RELEASE/bin/halocline
    aliases: list[str] = field(default_factory=list)   # other names clients may ask for (renamed to `name` upstream)
    engine: str | None = None                   # gateway mode: the berth engine that serves it (default: lease)
    parallel: list[int] = field(default_factory=list)  # requests at once the page offers besides one, each tried here
    meta: dict = field(default_factory=dict)    # free-form, unread by the console: for tools that render client configs
    card: dict | None = None                    # summary of <pack>.card.json beside the pack (bpw, verified KLD)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def binary(self) -> str:
        return self.exe or str(Path(self.release) / "bin" / "halocline")

    def engine_argv(self) -> list[str]:
        argv = [self.binary(), *self.args]
        if "--host" not in self.args:
            argv += ["--host", "127.0.0.1"]
        if "--port" not in self.args:
            argv += ["--port", str(self.port)]
        if "--alias" not in self.args:
            argv += ["--alias", self.name]
        return argv

    def engine_key(self) -> str | None:
        """The API key this model's engine requires, found the way `halocline serve` finds it (serve/security.py):
        None with --no-api-key, else --api-key, --api-key-file, HALOCLINE_API_KEY (the model's env, then the
        console's), then the default key file once the engine has made it. Read on each call, so a key the engine
        makes on its first start is picked up. The console sends it on every request it passes to the engine."""
        from serve.security import KEY_ENV, default_key_file
        if "--no-api-key" in self.args:
            return None
        if self.flag("--api-key"):
            return self.flag("--api-key").strip()
        path = self.flag("--api-key-file")
        env = self.env.get(KEY_ENV) or os.environ.get(KEY_ENV)
        if not path and env:
            return env.strip() or None
        file = Path(os.path.expanduser(path)) if path else default_key_file()
        try:
            return file.read_text(encoding="utf-8").strip() or None
        except OSError:
            return None

    def flag(self, name: str) -> str | None:
        """The value given to an engine flag in args (the last one wins), or None."""
        v = None
        for i, a in enumerate(self.args):
            if a == name and i + 1 < len(self.args):
                v = self.args[i + 1]
            elif a.startswith(name + "="):
                v = a.split("=", 1)[1]
        return v

    def parallel_view(self) -> dict:
        """How many requests at once the model serves: what a plain load starts (`default`), what the page may choose for
        one load (`options`), and why there is no choice (`why`)."""
        fixed = self.flag("--parallel")
        default = int(fixed) if fixed and fixed.isdigit() else 1
        sp = self.specs()
        if fixed:
            why = "set in its fleet entry"
        elif sp["arch"] == "MoE" and sp["kv"] in ROTATED_KV:
            why = f"its {sp['kv']} KV serves one request at a time"
        elif not self.parallel:
            why = "its fleet entry offers no other value"
        else:
            return {"default": 1, "options": [1, *self.parallel], "why": None}
        return {"default": default, "options": [], "why": why}

    def specs(self) -> dict:
        """The setup every card shows in one order, read from the fleet entry so an unloaded model shows it too: quant
        and parameters from the pack's file name (meta.quant / meta.params win where the name does not say), context,
        KV format, vision, speculative decoding. None where nothing says: `tools` and `gated` (through the KLD and
        greedy-identity gates) are facts only the fleet file's meta table can state for an unloaded model."""
        pack = next((Path(a).name for a in self.args if a.endswith((".halo", ".basalt", ".gguf"))), "")
        meta = self.meta or {}
        quant = meta.get("quant")
        if not quant:
            q = re.search(r"(?:^|[-_.])((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K(?:_[A-Z]+)?|Q\d_\d|BF16|F16|FP8|NVFP4))(?=[-_.]|$)", pack)
            quant = q.group(1) if q else None
        params = meta.get("params")
        if not params:
            p = re.search(r"(\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?)(?=[-_.]|$)", pack)
            params = p.group(1) if p else None
        moe = meta.get("arch") or (("MoE" if re.search(r"-A\d", params or "") else "dense") if params else None)
        long_ctx = "--long-context" in self.args
        ctx = self.flag("--max-context") or meta.get("context") or (262144 if long_ctx else None)
        kv = self.flag("--kv") or ("q4_0" if long_ctx else "fp16")
        mtp_kv = self.flag("--mtp-kv") or ("int8" if long_ctx else None)
        vision = self.flag("--vision")
        vis = bool(meta.get("vision")) if vision is None else vision not in ("off", "none", "0")
        spec = self.flag("--spec")
        dv = self.flag("--draft-vocab")
        dvn = re.search(r"-n(\d+)\.bin$", dv or "")
        return {"quant": quant, "params": params, "arch": moe, "context": int(ctx) if ctx else None, "kv": kv,
                "mtp_kv": mtp_kv, "vision": vis, "vision_mode": vision, "tools": meta.get("tools"),
                "spec": int(spec) if spec and spec.isdigit() else None,
                "draft_vocab": int(dvn.group(1)) if dvn else (True if dv else None),
                "pack": pack, "gated": meta.get("gated")}

    def public(self) -> dict:
        """What the page shows about the model's setup (no environment, which may hold paths a user keeps private)."""
        return {"name": self.name, "label": self.label or self.name, "release": Path(self.release).name,
                "aliases": list(self.aliases),
                "branch": self.branch, "port": self.port, "lease": self.lease, "notes": self.notes,
                "args": shlex.join(mask_args(self.args)), "specs": self.specs(), "parallel": self.parallel_view(),
                "card": self.card}


@dataclass
class Fleet:
    models: list[Model]
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    data: str = "~/.local/state/halocline-console"
    berth: str | None = None
    berth_config: str | None = None
    retention_days: int = 30
    title: str = "Halocline"
    gateway: str | None = None                  # berth gateway URL: berth starts and stops the engines, not the console
    gateway_key_file: str | None = None

    def resolve(self, name: str) -> Model | None:
        """The model a client's name means: its own name or one of its aliases."""
        for m in self.models:
            if name == m.name or name in m.aliases:
                return m
        return None

    def gateway_key(self) -> str | None:
        if not self.gateway_key_file:
            return None
        try:
            return Path(os.path.expanduser(self.gateway_key_file)).read_text().strip() or None
        except OSError:
            return None

    def get(self, name: str) -> Model | None:
        for m in self.models:
            if m.name == name:
                return m
        return None

    @property
    def data_dir(self) -> Path:
        return Path(os.path.expanduser(self.data))

    def choice_file(self, m: Model) -> Path:
        """Berth mode: where the page's choice for the model's next start waits for console/launch.py."""
        return self.data_dir / "parallel" / quote(m.name, safe="")


def read_card(pack: str | None) -> dict | None:
    """The summary fields of a pack's preservation card (<pack>.card.json): its effective bpw lines and the quality
    measured against the BF16 base.  None when the pack has no card, or the card does not parse; never raises."""
    if not pack:
        return None
    path = pack + ".card.json"
    try:
        with open(path, "rb") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("card") != "halo-preservation-card":
        return None
    bpw = doc.get("bpw") if isinstance(doc.get("bpw"), dict) else {}

    def line(name):
        x = bpw.get(name) if isinstance(bpw.get(name), dict) else {}
        return {"bpw": x.get("bpw"), "bytes": x.get("bytes"), "params": x.get("params")}

    comps = {}
    for name, c in (bpw.get("components") or {}).items():
        if isinstance(c, dict):
            comps[name] = {"bpw": c.get("bpw"), "bytes": c.get("bytes")}
    q = doc.get("quality") if isinstance(doc.get("quality"), dict) else {}
    eng = q.get("engine") if isinstance(q.get("engine"), dict) else {}
    ref = q.get("reference") if isinstance(q.get("reference"), dict) else {}
    src = doc.get("source") if isinstance(doc.get("source"), dict) else {}
    ladder = doc.get("ladder") if isinstance(doc.get("ladder"), dict) else {}
    return {
        "name": doc.get("name"), "source": src.get("kind"), "repo": src.get("repo"),
        "body": line("body"), "head": line("head"), "ple": line("ple"),
        "all_but_drafter": line("all_but_drafter"),
        "components": comps,
        "target_bpw": ladder.get("target_bpw"),
        "kld": eng.get("mean_kld"), "kld_se": eng.get("kld_se"), "p99_kld": eng.get("p99_kld"),
        "same_top1": eng.get("same_top1"),
        "reference_kld": ref.get("mean_kld"),
        "measured": bool(eng.get("mean_kld") is not None),
    }


def _expand(p: str, here: Path) -> str:
    p = os.path.expanduser(p)
    return str(p if os.path.isabs(p) else (here / p).resolve())


MODEL_KEYS = {"name", "label", "release", "port", "args", "lease", "branch", "priority", "min_turn", "notes", "env",
              "exe", "aliases", "engine", "parallel", "meta"}
CONSOLE_KEYS = {"host", "port", "data", "berth", "berth_config", "retention_days", "title", "gateway", "gateway_key_file"}


def parse(raw: dict, here: Path) -> Fleet:
    con = raw.get("console", {})
    extra = set(raw) - {"console", "model"}
    if extra:
        raise ValueError(f"unexpected section {sorted(extra)[0]!r}")
    if not isinstance(con, dict):
        raise ValueError("[console] must be a table")
    bad = set(con) - CONSOLE_KEYS
    if bad:
        raise ValueError(f"[console] {sorted(bad)[0]!r}: not a console setting")
    entries = raw.get("model", [])
    if not isinstance(entries, list) or not entries:
        raise ValueError("the fleet needs at least one [[model]]")
    models, names, ports = [], set(), {}
    for i, e in enumerate(entries):
        where = f"model[{i}]"
        bad = set(e) - MODEL_KEYS
        if bad:
            raise ValueError(f"{where}.{sorted(bad)[0]}: not a model setting")
        for k in ("name", "release", "port", "args"):
            if k not in e:
                raise ValueError(f"{where}: {k!r} is required")
        if not isinstance(e["args"], list) or not all(isinstance(a, str) for a in e["args"]):
            raise ValueError(f"{where}.args: a list of strings")
        if not isinstance(e["port"], int) or not 0 < e["port"] < 65536:
            raise ValueError(f"{where}.port: a TCP port")
        aliases = e.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"{where}.aliases: a list of strings")
        for n in (e["name"], *aliases):
            if n in names:
                raise ValueError(f"{where}: {n!r} is named twice")
            names.add(n)
        par = e.get("parallel", [])
        if not isinstance(par, list) or not all(type(n) is int and 2 <= n <= MAX_PARALLEL for n in par):
            raise ValueError(f"{where}.parallel: a list of numbers from 2 to {MAX_PARALLEL}")
        if par and any(a.split("=", 1)[0] in ("--parallel", "--batch", "--slots") for a in e["args"]):
            raise ValueError(f"{where}: parallel and a --parallel in args: choose one")
        if e["port"] in ports:
            raise ValueError(f"{where}: port {e['port']} is also {ports[e['port']]!r}'s")
        ports[e["port"]] = e["name"]
        args = [os.path.expanduser(a) if a.startswith("~/") else a for a in e["args"]]
        m = Model(name=e["name"], release=_expand(e["release"], here), port=e["port"], args=args,
                  label=e.get("label", ""), lease=e.get("lease"), branch=e.get("branch"),
                  priority=e.get("priority", "foreground"), min_turn=e.get("min_turn"), notes=e.get("notes", ""),
                  env={str(k): str(v) for k, v in e.get("env", {}).items()},
                  exe=_expand(e["exe"], here) if e.get("exe") else None, aliases=list(aliases),
                  engine=e.get("engine"), parallel=sorted(set(par)), meta=dict(e.get("meta", {})))
        m.card = read_card(next((a for a in args if a.endswith((".halo", ".basalt"))), None))
        models.append(m)
    f = Fleet(models=models, **{k: con[k] for k in con if k not in ("berth_config", "gateway_key_file")})
    if con.get("gateway_key_file"):
        f.gateway_key_file = os.path.expanduser(con["gateway_key_file"])
    if f.gateway and f.berth:
        raise ValueError("[console] gateway and berth: choose one (the gateway already leases what it starts)")
    if con.get("berth_config"):
        f.berth_config = _expand(con["berth_config"], here)
    if f.port in ports:
        raise ValueError(f"[console] port {f.port} is also {ports[f.port]!r}'s engine port")
    return f


def load(path: str) -> Fleet:
    p = Path(path)
    with open(p, "rb") as fh:
        raw = tomllib.load(fh)
    return parse(raw, p.resolve().parent)
