"""OpenAI, Anthropic and Responses endpoints over engines that map token ids to tokens, one model loaded at a time.

    halocline serve --model FILE.halo [--alias NAME] [--host H] [--port P] [--gpu 0,1] [--api-key KEY] ...
    python -m serve.server --model FILE.halo --engine-bin build/bin/halocline ...
    python -m serve.server --config config.json          (each entry of its "models" is one model)
    python -m serve.server --mock-engine --port 8080

`Engine.generate(prompt_ids, max_new, sampling, cancel)` yields token IDs, Prefill updates and None for heartbeats. ProcessEngine keeps
one `halo --serve` process resident; MockEngine is a scripted stand-in for tests. Prompts that do not fit the
context are rejected with a 400, never truncated.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve import ROOT, service  # noqa: E402
from serve.config import (build_parser, check_engine_flags,  # noqa: E402
                          engine_flags_of, grammar_words, model_line, model_settings, sampling_defaults_from_config,
                          sampling_items, shared_line, slot_share, start_items, with_spec)
from serve.engine import lifeline, process as engine_process  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.image_source import image_sources_of  # noqa: E402
from serve.engine.flags import flag_value  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import (EngineVision, Vision, check_gpu, child_env, engine_args, flag_refused, gpu_card_name,  # noqa: E402
                                 gpu_text, gpus_in_play, model_plan, vision_card, vision_env, vision_item)
from serve.models import dialect_for  # noqa: E402
from serve.handler import Server, serve  # noqa: E402
from serve.security import (KEY_ENV, LOOPBACK_NAMES, allowed_hosts_of, api_key_origin, exposed_without_key,  # noqa: E402
                            lan_addresses, origins_of, resolve_api_key)
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.logbuf import ColorStream, LogBuffer, TeeStream, tail_file  # noqa: E402
from serve.util.console import LEGEND, tagged  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402




def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def warn_tight_ram(arena_mib) -> None:
    """Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib)."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(tagged("warning", f"low RAM: {left:.1f} of {total / 2**30:.0f} GB left after experts"), flush=True)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def open_when_ready(svc, url, now=False, opener=None):
    """Open the page once, after the first weights load; at once when no load is under way (mock, lazy)."""
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    if now:
        opener(url)
        return
    done, previous = [], svc.on_loaded

    def loaded():
        if previous is not None:
            previous()
        if not done:
            done.append(1)
            opener(url)
    svc.on_loaded = loaded


def model_file_problems(settings) -> list[str]:
    """One plain line for each configured model whose file is missing, a directory or unreadable (the same paths the
    engine is given: relative ones are already resolved against the config file)."""
    out = []
    for i, (m, *_rest) in enumerate(settings):
        if not m.model or not m.engine_bin or (m.mock_engine and m.config):
            continue
        if m.config:
            who = f"model '{m.alias}'" if m.alias else f"models[{i}]"
            where = f' (the "model" key in {Path(m.config).name})'
        else:
            who, where = "model", " (--model)"
        if os.path.isdir(m.model):
            why = f"{m.model} is a directory, not a model file"
        elif not os.path.exists(m.model):
            why = f"file not found: {m.model}"
        else:
            try:
                with open(m.model, "rb"):
                    continue
            except OSError as e:
                why = f"can't read {m.model}: {e.strerror or e}"
        out.append(f"{who}: {why}{where}")
    return out


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything; fail()
    for what stops the start."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    try:
        check_gpu(a.gpu)
    except ValueError:
        fail(f"--gpu {gpu_text(a.gpu)}: expected numbers like 0 or 0,1, or auto")
    if not a.mock_engine and not (a.model and a.engine_bin):
        fail("the server needs --model and the engine binary: run it as halo serve --config FILE (or --mock-engine)")
    if (file_engine or cli_engine) and not a.model:
        fail("engine flags need --model")
    pack = bool(a.model) and not (a.mock_engine and a.config)   # the scripted engine of a config file reads no model files
    if pack:
        if not a.engine_bin:
            fail("--model needs --engine-bin BINARY")
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            fail(str(e))
        mode = a.vision
        spec = modelfile.ModelSpec(a.model, alias=a.alias, gpu=a.gpu,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine))
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            fail(f"{a.model}: {e}")
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only these cards,
            # main first
            try:
                plan = model_plan(a.engine_bin, a.model, spec.gpu, list(spec.engine_words))
            except ValueError as e:
                fail(f"{a.model}: {e}")
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    fail(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            for note in plan.get("notes") or []:
                lines.append(f"[server] {note}")
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["spec"] = plan.get("spec")
            if getattr(a, "split_default", False) and plan.get("max_context"):
                # the engine's default context, shared by the slots
                a.shared_context = int(plan["max_context"])
                part = ["--max-context", str(slot_share(a.shared_context, a.parallel))]
                cfg["args"] += part
                cli_engine += part
            cfg["gpu_smi"] = [c.get("smi", -1) for c in plan.get("cards") or []]
            cfg["args"] += ["--gpu", ",".join(str(i) for i in range(len(plan.get("cards") or [])))]
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               (a.shared_context, a.parallel) if getattr(a, "shared_context", None) else None,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    return cfg


def drop_sidecar_vision(cfg: dict) -> None:
    """Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the
    request loads first anyway."""
    if not cfg.get("vision") or cfg["vision"].get("mode") == "dynamic":
        return
    print(tagged("warning", "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"), flush=True)
    del cfg["vision"]


def build_model(a, cfg: dict, logs, known) -> Service:
    """The Service of the checked model, unloaded."""
    from serve.engine import modelfile
    files = cfg.get("tokenizer")
    if files is None:                                   # the mock engine: a directory, or the byte tokenizer without one
        tdir = Path(a.tokenizer)
        files = {n: (tdir / n).read_bytes() for n in modelfile.TOKENIZER_SECTIONS if (tdir / n).exists()}
    if not a.mock_engine and "tekken.json" not in files and "vocab.json" not in files:
        fail(f"tokenizer missing: {a.tokenizer}/tekken.json or {a.tokenizer}/vocab.json")
    tok = ByteTokenizer()
    if "tekken.json" in files:
        import tokenizer as ST
        tok = ST.TekkenTokenizer.from_pack(files)
    elif "vocab.json" in files:
        import tokenizer as ST
        vocab = json.loads(files["vocab.json"].decode("utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = files["merges.txt"].decode("utf-8").split("\n")
        types = json.loads(files["token_type.json"])
        pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
        tok = ST.Tokenizer(tokens, merges, types, pre=pre)
    has_grammar = False
    if not a.mock_engine:
        vision = None
        env = child_env(cfg)
        env["HALO_TELEM_PORT"] = str(a.port)   # /dev/shm/halo-telem-PORT for the console's glass-box page
        sampling_defaults = {**sampling_defaults_from_config(cfg), **a.sampling_launch}
        if a.lazy:
            drop_sidecar_vision(cfg)
        shown = [x for x in cfg["items"] if x not in cfg.get("shared_items", ())]
        shown += sampling_items(sampling_defaults) + [x for x in [vision_item(cfg.get("vision"), cfg)] if x]
        print(model_line(cfg["model_name"], cfg.get("name_width", 0), shown), flush=True)
        for line in cfg["start_lines"]:
            print(line, flush=True)
        if cfg.get("vision"):
            mode = cfg["vision"].get("mode")
            if mode == "dynamic":
                vision = EngineVision(cfg["vision"])
            else:
                vision = Vision(cfg["vision"], log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                                env=vision_env(env, mode), start=True)
        if a.lazy:
            print(tagged("model", "unloaded, the first request loads it"), flush=True)
        if cfg.get("log"):                              # follow the engine's log file
            threading.Thread(target=tail_file, args=(logs, cfg["log"], "eng"), daemon=True).start()
        else:
            ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
        has_grammar = known is not None and "--grammar" in known
        if a.grammar and not has_grammar:
            print(tagged("warning", "grammar is on but this engine has no --grammar; requests go without one"), flush=True)
        gwords = grammar_words(known)
        cdir = flag_value(engine_args(cfg), "--conversation-cache-dir")
        cmib = flag_value(engine_args(cfg), "--conversation-cache-disk-mib") or "0"
        if cdir and cmib != "0" and a.debug:
            print(tagged("disk", f"conversations={cdir} disk-mib={cmib}"), flush=True)
        # always built unloaded: the load itself is the lazy path's, started by the caller instead of by a request
        engine = ProcessEngine(cfg["engine_bin"], engine_args(cfg) + gwords, log=cfg.get("log"), env=env, lazy=True)
        if isinstance(vision, EngineVision):
            vision.attach(engine)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."], batch=a.parallel or 0), None, dict(a.sampling_launch)
    # the model's exported template, else the bundled one
    dialect = dialect_for(cfg.get("arch"))
    template = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
        (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    svc = Service(engine, tok, dialect.template(template),
                  model_name=cfg.get("model_name", "halo"), vision=vision,
                  sampling_defaults=sampling_defaults, fit_max_tokens=a.fit_max_tokens, grammar=a.grammar,
                  grammar_engine=bool(a.mock_engine or has_grammar), dialect=dialect, video_max_tokens=a.video_max_tokens,
                  queue_limit=a.queue_limit)
    svc.logs = logs
    svc.idle_unload_s = a.idle_unload or 0
    svc.idle_sleep_s = a.idle_sleep or 0
    svc.min_free_vram_mib = a.min_free_vram_mib or 0
    svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0
    svc.answer_room = a.answer_room
    svc.reasoning_effort = a.reasoning_effort
    svc.thinking_loop_tokens = a.thinking_loop_tokens
    svc.thinking_loop_lines = a.thinking_loop_lines
    svc.gpu_indices = gpus_in_play(cfg, engine_args(cfg) if not a.mock_engine else [])   # the cards /metrics reads
    svc.gpu_index = svc.gpu_indices[0]
    return svc


def main() -> int:
    ap = build_parser()
    engine_bin = ap.parse_known_args(sys.argv[1:])[0].engine_bin
    try:
        settings = model_settings(ap, sys.argv[1:], (lambda path, group: flag_refused(engine_bin, path, group))
                                  if engine_bin else None)
    except ValueError as e:
        fail(f"--config: {e}")
    if len(settings) > 1:
        fail(f"--config: {len(settings)} models: a server process serves one model; run one process per model "
             "(the Halocline console runs several, docs/console.md)")
    a = settings[0][0]
    service.DEBUG, engine_process.REQUEST_LINES = a.debug, a.request_lines
    logs = LogBuffer()                                  # this process's and the engine's output
    sys.stdout, sys.stderr = (TeeStream(ColorStream.wrap(sys.stdout), logs, "srv"),
                              TeeStream(ColorStream.wrap(sys.stderr), logs, "srv"))
    print(tagged("legend", LEGEND), flush=True)          # first line, so the key precedes every value
    problems = model_file_problems(settings)
    for line in problems:
        print(f"[server] error: {line}", file=sys.stderr)
    if problems:
        return 2
    known = engine_flags_of(a.engine_bin) if a.engine_bin else None
    cfgs = [check_model(m, file_engine, cli_engine, used_argv, known)
            for m, used_argv, file_engine, cli_engine in settings]
    if (a.image_url_host or a.image_dir) and not a.mock_engine and all(m[0].vision == "off" for m in settings):
        fail("--image-url-host and --image-dir need --vision (image input is off)")
    try:
        image_sources = image_sources_of(a.image_url_host, a.image_dir, a.image_remote_only)
    except ValueError as e:
        fail(str(e))
    try:                                                # fail fast if the port is taken
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        fail(f"port {a.port} is in use (--port N)")
    width = max(len(c.get("model_name") or "") for c in cfgs) + 1
    shared = []
    line, shared_sleep = shared_line(shared, [m[0].idle_sleep for m in settings])
    if line:
        print(tagged("engine", line), flush=True)
    for c in cfgs:
        c["shared_items"], c["name_width"] = shared, width
    services = [build_model(m[0], cfg, logs, known) for m, cfg in zip(settings, cfgs)]
    router = Router(services)
    svc = router.front
    svc.image_sources = image_sources
    if image_sources.url_hosts or image_sources.dirs or image_sources.remote_only:
        print(tagged("images", f"from other machines{' and this one' if image_sources.remote_only else ''}: "
                               f"url-hosts={','.join(a.image_url_host) or '-'} "
                               f"dirs={','.join(image_sources.dirs) or '-'}"), flush=True)
    used_argv = settings[0][1]
    if any(x == "--api-key" and i + 1 < len(used_argv) and not used_argv[i + 1].strip() or x.strip() == "--api-key="
           for i, x in enumerate(used_argv)):
        # an empty key would silently disable authentication
        print("[server] error: --api-key is empty (give a key, or leave it out)", file=sys.stderr)
        return 2
    if a.max_payload_mib < 1:
        fail(f"--max-payload-mib {a.max_payload_mib} must be at least 1")
    svc.max_payload = a.max_payload_mib << 20
    try:
        svc.api_key, _, _ = resolve_api_key(a.api_key, a.api_key_file, a.no_api_key)
    except (ValueError, OSError) as e:
        print(f"[server] error: API key: {e} (give a key, or --no-api-key to run without one)", file=sys.stderr)
        return 2
    # the key's source, never its value. A key the user did not ask for (the default file) is in grace for 0.5.x:
    # a request from this machine passes without it, with a warning. One from the network needs the key since 0.5.4.
    source = api_key_origin(a.api_key, a.api_key_file, a.no_api_key)
    svc.key_source = str(a.api_key_file) if a.api_key_file else source
    svc.key_grace = bool(svc.api_key) and not (a.api_key or a.api_key_file or KEY_ENV in os.environ)
    if not svc.api_key:
        print(tagged("api-key", "off (--no-api-key): any program that reaches the port can use the model"), flush=True)
    else:
        print(tagged("api-key", "on; clients send it as Authorization: Bearer <key>"), flush=True)
    if svc.key_grace:
        print(tagged("warning", "a program on this machine still passes without the key through 0.5.x; a request "
                                "from the network needs it. --no-api-key keeps the server open"), flush=True)
    try:
        svc.cors_origins = origins_of(a.cors_origin, "--cors-origin", wildcard=True)
        svc.allowed_hosts = allowed_hosts_of(a.allowed_host)
    except (ValueError, SystemExit) as e:
        fail(str(e).removeprefix("[server] error: "))
    if svc.allowed_hosts:
        print(tagged("warning", "Host check off, any name is accepted (--allowed-host *)") if "*" in svc.allowed_hosts
              else tagged("hosts", ",".join(svc.allowed_hosts)), flush=True)
    if svc.cors_origins:
        print(tagged("cors", ",".join(svc.cors_origins)), flush=True)
        if "*" in svc.cors_origins and (not svc.api_key or svc.key_grace):
            print(tagged("warning", "any web page can use the model (--api-key KEY)"), flush=True)
    httpd = serve(router, host=a.host, port=a.port)
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host

    def announcer(s: Service, m):
        first_load, said_video = [True], [False]

        def announce():
            """After every weights load: the slot table once, then the weights line (no URL)."""
            engine = s.engine
            if first_load[0]:
                first_load[0] = False
                if not a.mock_engine:
                    warn_tight_ram(engine.info.get("arena_mib"))
                if getattr(engine, "batch", 0):
                    print(tagged("slots", f"par={engine.batch} ctx/slot={engine.max_context}"
                                 + (" (slot-full-context)" if m.slot_full_context else "") + ", others queue"), flush=True)
            print(tagged("weights", f"loaded, ctx={engine.max_context} "
                                    f"images={'on' if s.vision else 'off'}"), flush=True)
            # with image input on, whether video works too: the encoder's own word (FFmpeg found or not), once
            video = s.vision.video_state() if s.vision is not None and hasattr(s.vision, "video_state") else None
            if video and not said_video[0]:
                said_video[0] = True
                state, _, why = video.partition(" ")
                print(tagged("video", f"{state}, {why}" if s.dialect.video_pad else "off, this model reads no video"),
                      flush=True)
        return announce

    for s, m in zip(services, (x[0] for x in settings)):
        s.start_idle_unload()
        s.start_idle_sleep(announce=not shared_sleep, name=None)
        s.on_loaded = announcer(s, m)

    # the one place the addresses and the APIs are printed: the server listens before the model loads
    print(tagged("ready", f"http://{here}:{a.port}/v1  openai+anthropic  stats http://{here}:{a.port}/"
                 + ((" api-key=grace" if svc.key_grace else " api-key=on") if svc.api_key else "")), flush=True)
    if a.mock_engine:
        for s in services:
            s.on_loaded()
    if a.host not in LOOPBACK_NAMES:
        # reachable from other devices: print the addresses
        ips = lan_addresses()
        for ip in ips:
            print(tagged("network", f"http://{ip}:{a.port}/v1"), flush=True)
        if not ips:
            print(tagged("network", f"port={a.port}"), flush=True)
        if exposed_without_key(a.host, svc.api_key):
            print(tagged("warning", "no api key, open to the network (leave out --no-api-key)"), flush=True)
        elif svc.key_grace:
            print(tagged("warning", "open to the network until clients send the key: keyless requests pass in this "
                                    "release (--api-key-file FILE makes the key required now)"), flush=True)
    if not a.mock_engine and not a.lazy:
        svc.start_load()                                # the page and the API are up; requests wait for the load
    if a.open:
        open_when_ready(svc, f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/",
                        now=bool(a.mock_engine or a.lazy))
    # SIGTERM takes Ctrl+C's path (QUIT to the engine) so a container stop does not orphan it
    def on_sigterm(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one stop: a later TERM must not cut the engine's QUIT short
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        # a shell that starts the server in the background leaves SIGINT ignored, and Python then raises no
        # KeyboardInterrupt for it: Ctrl+C's path is installed whatever the server inherited
        signal.signal(signal.SIGINT, signal.default_int_handler)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass

    def wait_for_stop():
        """1 when the start-up load failed. Ctrl+C and SIGTERM raise KeyboardInterrupt out of here."""
        while True:
            time.sleep(1)                               # a timed wait keeps Ctrl+C deliverable
            if svc.boot_error is not None:              # the start-up load failed: requests waiting on it get the error
                time.sleep(2)
                return 1

    # The loop runs in its own function, so the try below covers only a call. Python 3.14 runs signal handlers at
    # the loop's backward jump and leaves that jump outside an enclosing try's range: an interrupt raised there
    # skipped this except and the engine's QUIT (#101).
    rc = 0
    try:
        rc = wait_for_stop()
    except KeyboardInterrupt:
        print("[server] stopping (Ctrl+C again to force)", flush=True)
    closers = [router.stop, httpd.shutdown]
    for s in services:
        closers.append(getattr(s.engine, "close", None))
        if s.vision is not None:
            closers.append(lambda v=s.vision: v.close(final=True))   # final: the scratch directory goes too
    for close in filter(None, closers):
        try:
            close()
        except KeyboardInterrupt:                       # second Ctrl+C: do not wait for the engine
            for s in services:
                if getattr(s.engine, "proc", None):
                    s.engine.proc.kill()
        except Exception as exc:                        # an engine that would not end (EngineStuck): the rest still close
            print(f"[server] warning: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    if lifeline.reap():
        print("[server] an engine was still running and was ended", file=sys.stderr, flush=True)
    print("[server] stopped", flush=True)
    return rc


if __name__ == "__main__":
    code = main()
    # a thread still busy with a late request must not keep a server that has stopped alive
    exiter = threading.Timer(10.0, os._exit, [code if isinstance(code, int) else 1])
    exiter.daemon = True
    exiter.start()
    sys.exit(code)
