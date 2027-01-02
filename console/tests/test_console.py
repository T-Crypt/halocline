"""The console end to end with the mock engine: no GPU, no engine binary, no berth.

Each fleet model runs `python -m serve.server --mock-engine` on its own port, so load, swap, unload, the API pass-through,
the history and the external-engine view run the same code paths they run with real releases.
"""
from __future__ import annotations

import io
import os
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import ClassVar
from unittest import mock

from console import fleet as fleet_mod
from console import launch
from console.server import Console, serve

ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeTelemetry:
    """Host readings without NVML, so the suite runs on any machine."""
    static: ClassVar[dict] = {"gpus": [], "cpu_name": "test", "cores": 1, "threads": 1, "driver": None, "cuda": None}

    def snapshot(self):
        return {"now": {"gpus": [{"index": 0, "util": 5, "mem_used": 1 << 30, "mem_total": 24 << 30, "temp": 40,
                                  "power": 50.0}], "cpu": 3.0, "ram_used": 8 << 30, "ram_total": 64 << 30},
                "history": {}, "static": self.static}


def fleet_toml(data: str, port: int, a: int, b: int) -> str:
    def model(name, p):
        return (f'[[model]]\nname = "{name}"\nlabel = "{name} label"\nrelease = "{ROOT}"\nexe = "{sys.executable}"\n'
                f'port = {p}\nargs = ["-m", "serve.server", "--mock-engine"]\n')
    return f'[console]\nport = {port}\ndata = "{data}"\n\n' + model("ModelA", a) + "\n" + model("ModelB", b)


class ConsoleCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.port, cls.pa, cls.pb = free_port(), free_port(), free_port()
        path = Path(cls.tmp.name) / "fleet.toml"
        path.write_text(fleet_toml(cls.tmp.name + "/data", cls.port, cls.pa, cls.pb))
        cls.fleet = fleet_mod.load(str(path))
        cls.con = Console(cls.fleet, telemetry=FakeTelemetry())
        cls.httpd = serve(cls.con, "127.0.0.1", cls.port)
        import threading
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.con.col.stopping.set()
        cls.con.sup.shutdown()
        cls.con.history.db.close()
        cls.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read())

    def post(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body or {}).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def state_of(self, name):
        return next(m["state"] for m in self.get("/api/state")["models"] if m["name"] == name)

    def wait(self, cond, what, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.25)
        self.fail(f"timed out waiting for {what}: {self.get('/api/state')['models']}")

    # ------------------------------------------------------------------ the tests run in name order
    def test_1_page_and_state(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as r:
            page = r.read()
            self.assertIn(b"Halocline", page)
            self.assertIn(b'data-view="support"', page)
        for asset in ("/web/app.js", "/web/charts.js", "/web/app.css", "/web/mark.svg", "/fonts/geist-latin-wght.woff2",
                      "/manifest.webmanifest", "/sw.js", "/web/icons/icon-512.png", "/web/icons/icon-maskable-512.png",
                      "/web/icons/apple-touch-icon.png"):
            with urllib.request.urlopen(self.base + asset, timeout=5) as r:
                self.assertEqual(r.status, 200, asset)
        man = self.get("/manifest.webmanifest")
        self.assertEqual(man["display"], "standalone")
        self.assertTrue(any(i["purpose"] == "maskable" and i["sizes"] == "512x512" for i in man["icons"]))
        st = self.get("/api/state")
        self.assertEqual([m["name"] for m in st["models"]], ["ModelA", "ModelB"])
        self.assertIsNone(st["active"])
        self.assertEqual({m["state"] for m in st["models"]}, {"unloaded"})

    def test_2_static_paths_stay_inside(self):
        for bad in ("/web/../server.py", "/web/..%2Fserver.py", "/fonts/../../console/server.py", "/web/nope.js"):
            with self.assertRaises(urllib.error.HTTPError, msg=bad) as cm:
                urllib.request.urlopen(self.base + bad, timeout=5)
            self.assertEqual(cm.exception.code, 404)
            cm.exception.close()

    def test_3_control_refuses_other_sites(self):
        code, _ = self.post("/api/models/ModelA/load", headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        code, _ = self.post("/api/models/ModelA/load", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(code, 403)
        self.assertEqual(self.state_of("ModelA"), "unloaded")
        code, _ = self.post("/api/models/Nope/load")
        self.assertEqual(code, 404)

    def test_4_load_then_swap_through_the_api(self):
        code, body = self.post("/api/models/ModelA/load", headers={"Origin": self.base})
        self.assertEqual(code, 202, body)
        self.wait(lambda: self.state_of("ModelA") == "ready", "ModelA ready")
        self.assertEqual(self.get("/api/state")["active"], "ModelA")
        self.wait(lambda: self.get("/api/state")["metrics"] is not None, "ModelA metrics")
        # a request naming ModelB swaps: A drains and stops, B loads, the request is answered by B
        code, reply = self.post("/v1/chat/completions", {"model": "ModelB", "max_tokens": 8,
                                                         "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200, reply)
        self.assertEqual(self.state_of("ModelA"), "unloaded")
        self.assertEqual(self.state_of("ModelB"), "ready")
        models = {m["id"]: m["status"]["value"] for m in self.get("/v1/models")["data"]}
        self.assertEqual(models, {"ModelA": "unloaded", "ModelB": "ready"})
        # the collector stores B's request; the history keeps the start, ready and stop events
        self.wait(lambda: any(r["model"] == "ModelB" for r in self.get("/api/requests")), "ModelB request stored")
        kinds = [(e["model"], e["kind"]) for e in self.get("/api/history?range=15m")["events"]]
        for want in (("ModelA", "start"), ("ModelA", "ready"), ("ModelA", "stopped"), ("ModelB", "ready")):
            self.assertIn(want, kinds)
        stats = self.get("/api/history?range=15m")["stats_all"]
        self.assertEqual(stats["ModelB"]["requests"], 1)
        self.assertEqual(stats["ModelA"]["load_count"], 1)
        self.assertEqual(self.get("/api/state")["swaps"], 1)

    def test_5_logs_and_model_view(self):
        logs = self.get("/api/logs?model=ModelB")
        self.assertTrue(logs["engine"] or logs["output"])
        one = self.get("/api/models/ModelB")
        self.assertEqual(one["state"], "ready")
        self.assertIn("/v1/messages", one["facts"]["apis"])                 # read from the engine, not from a list here
        self.assertEqual(one["facts"]["structured"]["method"], "grammar")
        self.assertIn("temperature", one["facts"]["sampling"] | {"temperature": None})
        self.assertIsNone(self.get("/api/models/ModelA")["specs"]["gated"])   # nobody said it passed the gates
        self.assertEqual(one["stats"]["requests"], 1)

    def test_5b_stream_sends_deltas(self):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/api/stream")
        r = c.getresponse()
        msgs = []
        while len(msgs) < 3:
            line = r.fp.readline()
            if line.startswith(b"data: "):
                msgs.append(json.loads(line[6:]))
        c.close()
        self.assertIn("models", msgs[0])
        self.assertNotIn("models", msgs[2])              # unchanged since the first message
        self.assertIn("live", msgs[2])

    def test_6_unload(self):
        code, _ = self.post("/api/models/ModelB/unload")          # berth's drain posts with no Origin
        self.assertEqual(code, 202)
        self.wait(lambda: self.state_of("ModelB") == "unloaded", "ModelB unloaded")
        self.assertIsNone(self.get("/api/state")["active"])

    def test_7_an_engine_started_elsewhere_is_watched_not_controlled(self):
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--host", "127.0.0.1",
                              "--port", str(self.pa), "--alias", "ModelA"], cwd=ROOT,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.wait(lambda: self.state_of("ModelA") == "external", "ModelA external")
            self.assertEqual(self.get("/api/state")["active"], "ModelA")
            self.post("/api/models/ModelA/unload")
            time.sleep(2)
            self.assertIsNone(p.poll(), "the console stopped an engine it did not start")
        finally:
            p.terminate()
            p.wait(10)
        self.wait(lambda: self.state_of("ModelA") == "unloaded", "ModelA gone")

    def test_8_about_and_a_report(self):
        about = self.get("/api/about")
        self.assertTrue(about["console"]["version"])
        self.assertEqual(about["engine"]["name"], "Halocline")
        self.assertTrue(about["links"]["issues"].endswith("/issues"))
        self.assertIn("docs/console.md", about["links"]["docs"])
        self.assertEqual([m["name"] for m in about["engine"]["models"]], ["ModelA", "ModelB"])
        # a seeded line carries a key and a home path: neither may reach the report
        self.con.sup._line("ModelA", "load failed sk-abcdefghijklmnop123456 at /home/someone/x")
        code, rep = self.post("/api/report", {"what": "It failed\n/home/someone/pack", "expected": "It loads",
                                               "steps": "1. Load ModelA", "model": "ModelA"})
        self.assertEqual(code, 200, rep)
        self.assertIn("It failed", rep["markdown"])
        self.assertIn("~/pack", rep["markdown"])
        self.assertIn("[redacted]", rep["markdown"])
        self.assertNotIn("sk-abcdefghijklmnop123456", rep["markdown"])
        self.assertNotIn("/home/someone", rep["markdown"])
        self.assertGreaterEqual(rep["redactions"], 2)
        self.assertTrue(rep["url"].startswith("https://github.com/T-Crypt/halocline/issues/new?"))
        self.assertIn("template=bug.yml", rep["url"])
        self.assertIn("ModelA label", rep["fields"]["environment"])
        md = next(f for f in rep["files"] if f["name"] == "report.md")
        self.assertEqual(md["text"], rep["markdown"])
        # the same form as a bundle: report, about and the events are inside
        req = urllib.request.Request(self.base + "/api/report.zip",
                                     data=json.dumps({"what": "It failed", "model": "ModelA"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
            self.assertEqual(r.headers.get_content_type(), "application/zip")
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            names = z.namelist()
            self.assertIn("report.md", names)
            self.assertIn("about.json", names)
            self.assertIn("events.json", names)
            self.assertIn("It failed", z.read("report.md").decode())
        # the bundle of a built report is that report, whatever happened since
        self.con.sup._line("ModelA", "error: a line after the preview")
        req = urllib.request.Request(self.base + "/api/report.zip", data=json.dumps({"id": rep["id"]}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
            self.assertEqual({n: z.read(n).decode() for n in z.namelist()}, {f["name"]: f["text"] for f in rep["files"]})
        code, old = self.post("/api/report.zip", {"id": "gone"})
        self.assertEqual(code, 410, old)
        code, bad = self.post("/api/report", {"model": "Nope", "what": "x"})
        self.assertEqual(code, 400, bad)

    def test_9_checks_and_endpoints(self):
        about = self.get("/api/about")
        titles = [c["title"] for c in about["checks"]]
        self.assertIn("The console reads no card", titles)                    # the test host has none
        self.assertIn("Every model has its engine binary", titles)
        self.assertIn("This console asks for no API key", titles)
        for method, path, _ in about["endpoints"]:
            if method == "GET":
                with urllib.request.urlopen(self.base + path, timeout=10) as r:
                    self.assertEqual(r.status, 200, path)


class FleetFileCase(unittest.TestCase):
    def parse(self, text):
        import tomllib
        return fleet_mod.parse(tomllib.loads(text), Path("/srv"))

    def test_good(self):
        f = self.parse('[console]\nport = 9000\nberth = "berth"\n[[model]]\nname = "A"\nrelease = "rel"\nport = 8001\n'
                       'args = ["serve", "a.halo"]\nlease = "a"\nmin_turn = "5m"\n')
        m = f.models[0]
        self.assertEqual(m.release, "/srv/rel")
        self.assertEqual(m.engine_argv(), ["/srv/rel/bin/halocline", "serve", "a.halo", "--host", "127.0.0.1",
                                           "--port", "8001", "--alias", "A"])
        from console.supervisor import Supervisor
        sup = Supervisor.__new__(Supervisor)
        sup.fleet = f
        argv = Supervisor.argv(sup, m)
        self.assertEqual(argv[:4], ["berth", "run", "--as", "a"])
        self.assertIn("http://127.0.0.1:9000/api/models/A/unload", argv)
        self.assertEqual(argv[argv.index("--") + 1], "/srv/rel/bin/halocline")

    def test_refused(self):
        base = '[[model]]\nname = "A"\nrelease = "r"\nport = 8001\nargs = []\n'
        for text, word in ((base + base, "named twice"),
                           (base + base.replace('"A"', '"B"'), "port 8001"),
                           ('[[model]]\nname = "A"\nport = 1\nargs = []\n', "release"),
                           (base.replace("args = []", 'args = "x"'), "list of strings"),
                           (base + "colour = 1\n", "not a model setting"),
                           ("[console]\nport = 8001\n" + base, "engine port"),
                           ("[console]\nwat = 1\n" + base, "not a console setting"),
                           ("[console]\n", "at least one")):
            with self.assertRaises(ValueError, msg=text) as cm:
                self.parse(text)
            self.assertIn(word, str(cm.exception))


class FakeBerth:
    """Berth's gateway as the console uses it: switch runs the engine's fixed start command, stop ends it."""

    def __init__(self, starts):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.starts, self.procs, berth = starts, {}, self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["engine"]
                if self.path == "/v1/berth/switch":
                    for other in list(berth.procs):
                        berth.stop(other)
                    berth.procs[name] = subprocess.Popen(berth.starts[name], cwd=ROOT, stdout=subprocess.DEVNULL,
                                                         stderr=subprocess.DEVNULL)
                else:
                    berth.stop(name)
                self.send_response(202)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self, name):
        p = self.procs.pop(name, None)
        if p:
            p.terminate()
            p.wait(20)

    def close(self):
        for name in list(self.procs):
            self.stop(name)
        self.httpd.shutdown()
        self.httpd.server_close()


# an engine that only knows its own slots: the mock engine takes no --parallel (an engine flag needs a model file)
SLOT_ENGINE = """
import argparse, json, signal, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ap = argparse.ArgumentParser()
ap.add_argument("--host"); ap.add_argument("--port", type=int); ap.add_argument("--alias")
ap.add_argument("--parallel", type=int, default=1); ap.add_argument("--slot-full-context", action="store_true")
a = ap.parse_args()
share = 4096 if a.slot_full_context else 4096 // a.parallel
GET = {"/health": {"status": "ok", "loaded": True},
       "/slots": [{"id": i, "n_ctx": share, "is_processing": False} for i in range(a.parallel)]}
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def say(self, doc):
        body = json.dumps(doc).encode()
        self.send_response(200 if doc is not None else 404)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.say(GET.get(self.path))
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"])); self.say({"choices": []})
signal.signal(signal.SIGTERM, lambda *x: sys.exit(0))
ThreadingHTTPServer((a.host, a.port), H).serve_forever()
"""


class ParallelCase(unittest.TestCase):
    """Parallel is chosen on the page for one load: the engine starts again with it, and the next load is one at a time."""

    def start(self, berth: bool, through_launcher: bool = True):
        import threading
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        port, self.pa, self.pb = free_port(), free_port(), free_port()
        fake = FakeBerth({}) if berth else None
        gw = f'gateway = "http://127.0.0.1:{fake.port}"\n' if berth else ""
        engine = Path(tmp.name) / "engine.py"
        engine.write_text(SLOT_ENGINE)
        args = f'"{engine}"'
        path = Path(tmp.name) / "fleet.toml"
        path.write_text(f'[console]\nport = {port}\ndata = "{tmp.name}/data"\n{gw}\n' + "".join(
            f'[[model]]\nname = "{n}"\nrelease = "{ROOT}"\nexe = "{sys.executable}"\nport = {p}\nargs = [{args}]\n{x}\n'
            for n, p, x in (("A", self.pa, "parallel = [3, 2]"), ("B", self.pb, ""))))
        fleet = fleet_mod.load(str(path))
        self.con = Console(fleet, telemetry=FakeTelemetry())
        httpd = serve(self.con, "127.0.0.1", port)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{port}"
        self.addCleanup(self.con.history.db.close)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(self.con.sup.shutdown)
        self.addCleanup(self.con.col.stopping.set)
        if berth:
            for m in fleet.models:
                argv = self.con.sup.argv(m)
                fake.starts[m.name] = argv if through_launcher else m.engine_argv()
            self.addCleanup(fake.close)

    def post(self, path, body=None):
        return ConsoleCase.post(self, path, body)

    def ready(self, name, slots, port):
        end = time.time() + 60
        while time.time() < end:
            if self.con.sup.state[name] == "ready" and not self.con.sup.switch.locked():
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as r:
                    rows = json.loads(r.read())
                if len(rows) == slots:
                    return rows
            time.sleep(0.1)
        self.fail(f"{name} is not ready with {slots}: {self.con.sup.state} {self.con.sup.errors}")

    def check_the_choice_holds_for_one_load(self):
        code, body = self.post("/api/models/A/load")
        self.assertEqual(code, 202, body)
        self.ready("A", 1, self.pa)                              # a plain load serves one at a time
        self.assertEqual(self.post("/api/models/A/load", {"parallel": 2})[0], 202)
        rows = self.ready("A", 2, self.pa)                       # a running model starts again with the choice
        self.assertEqual({r["n_ctx"] for r in rows}, {4096})     # each request keeps the whole context
        self.assertEqual(self.con.sup.swaps, 0)                  # and that is no swap
        self.assertEqual(self.post("/api/models/A/load", {"parallel": 2})[0], 202)
        time.sleep(1)
        starts = [e for e in self.con.history.events(0, 50) if e["kind"] == "start"]
        self.assertEqual(len(starts), 2, "the same value again reloaded the model")
        self.assertEqual(self.post("/api/models/A/load")[0], 202)
        self.ready("A", 2, self.pa)                              # a plain load leaves a running model as it is
        self.assertEqual(self.post("/api/models/B/load")[0], 202)
        self.ready("B", 1, self.pb)
        code, body = self.post("/v1/chat/completions", {"model": "A", "max_tokens": 4,
                                                        "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200, body)
        self.ready("A", 1, self.pa)                              # swapped back by a request: one at a time again
        self.assertFalse(self.con.sup.errors)

    def test_the_console_starts_the_engine(self):
        self.start(berth=False)
        self.check_the_choice_holds_for_one_load()

    def test_berth_starts_the_engine(self):
        self.start(berth=True)
        self.check_the_choice_holds_for_one_load()
        self.assertFalse(self.con.fleet.choice_file(self.con.fleet.get("A")).exists())

    def test_a_berth_start_without_the_launcher_says_so(self):
        self.start(berth=True, through_launcher=False)
        self.post("/api/models/A/load", {"parallel": 2})
        self.ready("A", 1, self.pa)
        self.assertIn("console/launch.py", self.con.sup.errors["A"])
        self.assertFalse(self.con.fleet.choice_file(self.con.fleet.get("A")).exists())     # nor does it wait for later

    def test_a_berth_model_that_does_not_stop_is_not_reloaded(self):
        self.start(berth=True)
        self.post("/api/models/A/load")
        self.ready("A", 1, self.pa)
        with mock.patch.object(self.con.sup, "_unload_gw", return_value={"status": "ready"}):
            res = self.con.sup.load("A", 2)
        self.assertIn("still answering", res["error"])
        self.assertFalse(self.con.fleet.choice_file(self.con.fleet.get("A")).exists())

    def test_refused(self):
        self.start(berth=False)
        for name, n, word in (("A", 4, "offers 1, 2, 3"), ("A", "2", "offers"), ("A", True, "offers"), ("A", 2.0, "offers"),
                              ("B", 2, "offers no other value")):
            code, body = self.post(f"/api/models/{name}/load", {"parallel": n})
            self.assertEqual(code, 400, body)
            self.assertIn(word, body["error"]["message"])
        self.con.sup.state["A"] = "loading"
        self.assertEqual(self.post("/api/models/A/load", {"parallel": 2})[0], 409)
        self.assertEqual(self.con.sup.runs, {})

    def test_the_fleet_file(self):
        def one(extra, args='"serve", "x-35B-A3B.halo", "--kv", "int8"'):
            import tomllib
            text = f'[[model]]\nname = "A"\nrelease = "r"\nport = 8001\nargs = [{args}]\n{extra}\n'
            return fleet_mod.parse(tomllib.loads(text), Path("/srv")).models[0]
        self.assertEqual(one("parallel = [3, 2]").parallel_view(), {"default": 1, "options": [1, 2, 3], "why": None})
        self.assertEqual(one("").parallel_view()["options"], [])
        view = one("parallel = [2]", '"serve", "x-35B-A3B.halo", "--kv", "k8v4"').parallel_view()
        self.assertEqual((view["options"], view["why"]), ([], "its k8v4 KV serves one request at a time"))
        self.assertEqual(one("", '"serve", "a.halo", "--parallel", "2"').parallel_view()["default"], 2)
        for extra, args in (("parallel = 2", ""), ("parallel = [1]", ""), ("parallel = [9]", ""), ("parallel = [true]", ""),
                            ("parallel = [2]", '"--parallel", "2"'), ("parallel = [2]", '"--parallel=2"')):
            with self.assertRaises(ValueError, msg=extra + args):
                one(extra, args)

    def test_the_launcher_takes_a_choice_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "A"

            def run():
                out = subprocess.run([sys.executable, str(ROOT / "console" / "launch.py"), "--choice", str(f), "--",
                                      sys.executable, "-c", "import sys; print(sys.argv[1:])", "serve"],
                                     capture_output=True, text=True, timeout=20, cwd=tmp)
                self.assertEqual(out.returncode, 0, out.stderr)
                return out.stdout.splitlines()[-1]
            plain = "['serve']"
            self.assertEqual(run(), plain)
            f.write_text("2")
            self.assertEqual(run(), "['serve', '--parallel', '2', '--slot-full-context']")
            self.assertEqual(run(), plain)
            for bad in ("1", "9", "-2", "two", "2; rm", ""):
                f.write_text(bad)
                self.assertEqual(run(), plain, bad)
            f.write_text("2")
            old = time.time() - launch.CHOICE_S - 5
            os.utime(f, (old, old))
            self.assertEqual(run(), plain)
            self.assertFalse(f.exists())


class KeyedEngineCase(unittest.TestCase):
    """An engine started with its own key answers 401 to a request without it (#237): the console sends the key on its
    own reads too, so the page has figures and a stop sees the running requests."""

    KEY = "halo-test-key/with+odd=chars"

    @classmethod
    def setUpClass(cls):
        import threading
        cls.tmp = tempfile.TemporaryDirectory()
        cls.port, cls.pe = free_port(), free_port()
        path = Path(cls.tmp.name) / "fleet.toml"
        path.write_text(f'[console]\nport = {cls.port}\ndata = "{cls.tmp.name}/data"\n\n[[model]]\nname = "Keyed"\n'
                        f'release = "{ROOT}"\nexe = "{sys.executable}"\nport = {cls.pe}\n'
                        f'args = ["-m", "serve.server", "--mock-engine", "--api-key", "{cls.KEY}"]\n')
        cls.con = Console(fleet_mod.load(str(path)), api_key="page key;%", telemetry=FakeTelemetry())
        cls.httpd = serve(cls.con, "127.0.0.1", cls.port)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.con.sup.load("Keyed")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.con.col.stopping.set()
        cls.con.sup.shutdown()
        cls.con.history.db.close()
        cls.tmp.cleanup()

    def get(self, path, headers=None):
        req = urllib.request.Request(self.base + path, headers=headers or {"x-api-key": "page key;%"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode()

    def wait(self, cond, what, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.25)
        self.fail(f"timed out waiting for {what}")

    def test_who_passes_without_the_key(self):
        def status(headers, path="/api/about", data=None):
            req = urllib.request.Request(self.base + path, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                e.close()
                return e.code
        host = f"127.0.0.1:{self.port}"
        key = {"x-api-key": "page key;%"}
        proxied = {"X-Forwarded-For": "100.64.0.9", "Host": "box.tailnet.ts.net"}
        page = {"Origin": f"http://{host}", "Sec-Fetch-Site": "same-origin"}
        other = {"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"}
        self.assertEqual(status({}), 401)                   # a key given on purpose: this machine needs it too
        self.con.local_without_key = True
        try:
            for name, headers, want in (("program here", {}, 200), ("the page here", page, 200),
                                        ("stale cookie here", {"Cookie": "hc_key=old"}, 200),
                                        ("placeholder key here", {"Authorization": "Bearer none"}, 200),
                                        ("proxied", proxied, 401), ("proxied with a wrong key", {**proxied, "x-api-key": "none"}, 401), ("proxied with key", {**proxied, **key}, 200),
                                        ("proxied with cookie", {**proxied, "Cookie": "hc_key=page%20key%3B%25"}, 200),
                                        ("rebinding name", {"Host": "evil.example"}, 401), ("another site", other, 401)):
                with self.subTest(name):
                    self.assertEqual(status(headers), want)
            self.assertEqual(status({**other, "Content-Type": "text/plain"}, "/v1/chat/completions", b"{}"), 401)
            self.assertEqual(status(proxied, "/health"), 200)
        finally:
            self.con.local_without_key = False

    def test_metrics_arrive_and_the_page_cookie_is_decoded(self):
        self.wait(lambda: json.loads(self.get("/api/state"))["metrics"] is not None, "metrics of a keyed engine")
        self.assertFalse(json.loads(self.get("/api/state"))["metrics_refused"])
        self.assertTrue(self.get("/api/state", {"Cookie": "hc_key=page%20key%3B%25"}))
        # an engine that refuses the key says so instead of looking idle
        self.con.fleet.models[0].args[-1] = "another-key"
        try:
            self.wait(lambda: json.loads(self.get("/api/state"))["metrics_refused"], "the refusal")
        finally:
            self.con.fleet.models[0].args[-1] = self.KEY


class RedactorCase(unittest.TestCase):
    """What a report must never carry, in the forms the logs, the events and the arguments hold it."""

    def test_private_values_go(self):
        from console.support import Redactor
        red = Redactor(["fleet-key-1"], "deepbox", "/home/alice")
        for text, gone in (
                ("HALOCLINE_API_KEY=abc123xyz", "abc123xyz"), ('"api_key": "mysecret1"', "mysecret1"),
                ('["--api-key", "hunter2x"]', "hunter2x"), ("--api-key=hunter2x", "hunter2x"), ("--api-key hunter2x", "hunter2x"),
                ("https://bob:hunter2@host/x", "hunter2"), ("ghp_" + "a1" * 15, "a1a1"), ("halo-" + "Zx9_" * 11, "Zx9_"),
                ("discord.com/api/webhooks/12/abC-d", "abC-d"), ("sent fleet-key-1 to it", "fleet-key-1"),
                ("/home/alice/packs", "alice"), ("/mnt/home/bob/x", "bob"), ("C:\\Users\\bob\\x", "bob"), ("/data/alice/p", "alice"),
                ("on deepbox now", "deepbox"), ("peer 10.0.0.12)", "10.0.0.12"), ("fd7a:115c:a1e0::e32a:6152", "a1e0"),
                ("[server] raw: 'the model said this'", "said"),
                ("[server] req openai: msgs=2 prompt_tokens=9 last='user':'my private words'", "private")):
            self.assertNotIn(gone, red(text), text)
        self.assertGreater(red.counts["keys"], 5)
        self.assertGreater(red.counts["paths"], 3)

    def test_the_facts_stay(self):
        from console.support import Redactor
        red = Redactor([], "deepbox", "/home/alice")
        for text in ("driver 615.78.08, kernel 7.3.6-17", "http://127.0.0.1:8092/v1", "12:19:38 0000:01:00.0",
                     "--turn-token 151644 eos_token=151645", "start with --no-api-key to keep it open",
                     "Authorization: Bearer <key>", "--api-key-file /etc/k", "acc=65%  tokens: 5"):
            self.assertEqual(red(text), text)
        self.assertEqual(red.tree({"argv": ["--api-key", "x"], "n": 3, "none": None})["n"], 3)
        self.assertFalse(red.counts)


class MaskedArgsCase(unittest.TestCase):
    def test_a_key_in_args_reaches_no_page_history_or_bundle(self):
        import collections
        import threading

        from console import support
        from console.collector import Collector
        from console.history import History
        from console.supervisor import Supervisor
        with tempfile.TemporaryDirectory() as d:
            f = fleet_mod.parse({"console": {"data": d}, "model": [{"name": "A", "release": "/opt/r", "port": 8001, "args":
                                [str(Path(d) / "no.halo"), "--api-key", "very-secret-key", "--turn-token", "151644"]}]}, Path("/"))
            con = Console.__new__(Console)
            con.fleet, con.api_key, con.started, con.reports_lock = f, None, 0.0, threading.Lock()
            con.local_without_key = False
            con.reports = collections.OrderedDict()
            con.history = History(Path(d) / "h.sqlite3")
            self.addCleanup(con.history.db.close)
            con.sup = Supervisor(f, con.history)
            con.sup.stopping.set()
            con.col = Collector.__new__(Collector)
            con.col.tel, con.col.lock, con.col.metrics = FakeTelemetry(), threading.Lock(), {}
            con.col.engine_logs, con.col.host = collections.defaultdict(list), {}
            # an event stored by a console that did not mask, and a log line that repeats the command
            con.history.event("A", "start", {"argv": ["halocline", "--api-key", "very-secret-key"]})
            con.sup._line("A", "[server] error: bad flags: --api-key very-secret-key --spec")
            self.assertNotIn("very-secret-key", json.dumps(con.sup.snapshot()))
            self.assertIn("151644", f.models[0].public()["args"])
            self.assertNotIn("very-secret-key", json.dumps(con.history_view("15m", None)))
            rep = support.report(con, {"what": "```\nfence", "model": "A"})
            self.assertNotIn("very-secret-key", json.dumps(rep))
            for f_ in rep["files"]:
                if f_["name"].endswith(".json"):
                    json.loads(f_["text"])
            self.assertIn("bad flags", rep["fields"]["logs"])
            # nothing held for the model (Berth started it, or no page was open): the engine's own log stands in
            con.sup.output["A"].clear()
            self.assertIn("No log", support.report(con, {"what": "x", "model": "A"})["log_note"])
            own = Path(d) / "engine.log"
            own.write_text("halo load: cuda0 1 2\nhalo serve: error: no room for the KV cache\nhalo: bye\n")
            with mock.patch.object(support, "_engine_log", lambda spec: own):
                rep = support.report(con, {"what": "x", "model": "A"})
            self.assertEqual(rep["fields"]["logs"], "halo serve: error: no room for the KV cache")
            self.assertIn("engine's own log", rep["log_note"])
            self.assertIn("logs/A.engine.log", [f_["name"] for f_ in rep["files"]])

    def test_the_log_keeps_its_end_and_its_fence(self):
        from console.support import _block, _clip_head, _issue_url
        log = "\n".join(f"line {i}" for i in range(5000))
        self.assertTrue(_clip_head(log, 1000).endswith("line 4999"))
        url, short = _issue_url("t", {"what": "w", "logs": log})
        self.assertTrue(short)
        self.assertIn("line+4999", url)
        self.assertLess(len(url), 7300)
        self.assertEqual(_block("a ``` b")[0], "````text")


class LinksCase(unittest.TestCase):
    def test_every_link_is_one_the_repository_names(self):
        from console.support import DOCS, GITHUB, LINKS
        text = "".join((ROOT / f).read_text() for f in ("README.md", "SUPPORT.md", "SECURITY.md", ".github/ISSUE_TEMPLATE/config.yml"))
        for name, url in LINKS.items():
            if url.startswith(DOCS):
                self.assertTrue((ROOT / "docs" / url[len(DOCS) + 1:].split("#")[0]).is_file(), name)
            elif url.startswith(GITHUB + "/issues/new?template="):
                self.assertTrue((ROOT / ".github" / "ISSUE_TEMPLATE" / url.rsplit("=", 1)[1]).is_file(), name)
            elif url.startswith((GITHUB + "/issues", GITHUB + "#", GITHUB + "/blob/main/SUPPORT.md")):
                continue
            else:
                self.assertIn(url, text, name)


class ReferenceCase(unittest.TestCase):
    def test_a_flag_is_explained_in_the_documentations_words(self):
        from console.support import settings
        rows = {r["flag"]: r for r in settings(["serve", "a.halo", "--spec", "8", "--long-context", "--api-key", "x", "--nope", "1"])}
        self.assertEqual(rows["--spec"]["value"], "8")
        self.assertIn("Verify windows", rows["--spec"]["what"])
        self.assertIsNone(rows["--long-context"]["value"])
        self.assertEqual(rows["--api-key"]["value"], "[hidden]")
        self.assertIsNone(rows["--nope"]["what"])


class FailedStartCase(unittest.TestCase):
    def test_the_card_names_the_engines_reason(self):
        from console.history import History
        from console.supervisor import Supervisor
        with tempfile.TemporaryDirectory() as d:
            script = 'echo "halo serve: error: needs 24310 MiB"; echo "[server] error: refused"; exit 78'
            f = fleet_mod.parse({"console": {"data": d}, "model": [{"name": "A", "release": d, "exe": "/bin/sh",
                                "port": free_port(), "args": ["-c", script]}]}, Path("/"))
            history = History(Path(d) / "h.sqlite3")
            self.addCleanup(history.db.close)
            sup = Supervisor(f, history, poll_s=0.1)
            self.addCleanup(sup.stopping.set)
            sup.load("A")
            end = time.time() + 20
            while sup.state["A"] != "failed" and time.time() < end:
                time.sleep(0.1)
            self.assertEqual(sup.errors.get("A"), "exited with code 78: needs 24310 MiB")
            self.assertTrue(sup.runs["A"].proc.stdout.closed)


class PageCase(unittest.TestCase):
    """The page's files against each other: no browser, so only what a wrong name would break."""

    WEB = ROOT / "console" / "web"

    def setUp(self):
        import re
        self.re = re
        self.html = (self.WEB / "index.html").read_text()
        self.js = (self.WEB / "app.js").read_text()
        self.terms = set(re.findall(r"^    (\w+): \[", (ROOT / "serve" / "web" / "terms.js").read_text(), re.M))

    def test_every_term_has_an_explanation(self):
        used = set(self.re.findall(r'data-term="(\w+)"', self.html)) | set(self.re.findall(r'\bT\("(\w+)"', self.js)) \
            | set(self.re.findall(r'\b(?:t|term): "(\w+)"', self.js))
        self.assertGreater(len(used), 30)
        self.assertEqual(used - self.terms, set())

    def test_every_id_the_script_names_is_on_the_page(self):
        ids = set(self.re.findall(r'\bid="([\w-]+)"', self.html))
        self.assertEqual(set(self.re.findall(r'\$\("([\w-]+)"\)', self.js)) - ids, set())
        self.assertEqual(len(self.re.findall(r'\bid="', self.html)), len(ids))

    def test_no_chat_and_nothing_from_another_host(self):
        self.assertNotIn("<iframe", self.html)
        for name in ("index.html", "app.js", "charts.js", "app.css", "sw.js"):
            text = (self.WEB / name).read_text()
            self.assertIsNone(self.re.search(r'(?:src|import|url\()\s*=?\s*["\']?https?://', text), name)
        self.assertNotIn("fetch(\"v1/", self.js)               # the page reads figures; it sends no prompt


class VersionCase(unittest.TestCase):
    def test_the_console_states_the_projects_version(self):
        import re

        from console import __version__
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertEqual(__version__, re.search(r"project\(halocline VERSION (\S+)", cmake)[1])


class HoldersCase(unittest.TestCase):
    def test_release_paths_are_ours(self):
        f = fleet_mod.parse({"model": [{"name": "A", "release": "/opt/rel/abc", "port": 8001, "args": []}]}, Path("/"))
        con = Console.__new__(Console)
        con.fleet = f
        con.sup = type("S", (), {"runs": {}})()
        rows = con.holders([{"pid": 999999, "name": "halocline", "path": "/opt/rel/abc/bin/halocline", "mib": 20000},
                            {"pid": 999998, "name": "node", "path": "/usr/bin/node", "mib": 2000}])
        self.assertEqual([r["ours"] for r in rows], [True, False])
        self.assertNotIn("path", rows[0])


if __name__ == "__main__":
    unittest.main()


class GatewayModeCase(unittest.TestCase):
    """Berth's gateway starts and stops the engines; the console asks it to and passes requests through it."""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        cls.tmp = tempfile.TemporaryDirectory()
        cls.port, cls.pe, cls.gport = free_port(), free_port(), free_port()
        keyfile = Path(cls.tmp.name) / "api.key"
        keyfile.write_text("sekrit\n")
        cls.calls, cls.procs = [], {}
        case = cls

        class Gateway(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                case.calls.append((self.path, body, self.headers.get("Authorization")))
                if self.headers.get("Authorization") != "Bearer sekrit":
                    self.send_response(401); self.end_headers(); return
                if self.path == "/v1/berth/switch":
                    case.procs["e"] = subprocess.Popen(
                        [sys.executable, "-m", "serve.server", "--mock-engine", "--host", "127.0.0.1", "--port",
                         str(case.pe), "--alias", body["model"]], cwd=ROOT, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
                    out = b'{"status":"switched"}'
                elif self.path == "/v1/berth/stop":
                    p = case.procs.pop("e", None)
                    if p:
                        p.terminate(); p.wait(10)
                    out = b'{"status":"stopped"}'
                else:                                 # a chat request: answered as the gateway would, by the engine
                    req = urllib.request.Request(f"http://127.0.0.1:{case.pe}{self.path}", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        out = r.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        cls.gw = ThreadingHTTPServer(("127.0.0.1", cls.gport), Gateway)
        threading.Thread(target=cls.gw.serve_forever, daemon=True).start()
        path = Path(cls.tmp.name) / "fleet.toml"
        path.write_text(f'[console]\nport = {cls.port}\ndata = "{cls.tmp.name}/data"\n'
                        f'gateway = "http://127.0.0.1:{cls.gport}"\ngateway_key_file = "{keyfile}"\n\n'
                        f'[[model]]\nname = "Sparse"\nrelease = "{ROOT}"\nport = {cls.pe}\nargs = []\n'
                        f'lease = "halocline"\naliases = ["router-halocline"]\n')
        cls.con = Console(fleet_mod.load(str(path)), telemetry=FakeTelemetry())
        cls.httpd = serve(cls.con, "127.0.0.1", cls.port)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        for p in cls.procs.values():
            p.terminate(); p.wait(10)
        cls.httpd.shutdown(); cls.gw.shutdown()
        cls.httpd.server_close(); cls.gw.server_close()
        cls.con.col.stopping.set()
        cls.con.sup.shutdown()
        cls.con.history.db.close()
        cls.tmp.cleanup()

    def state(self):
        with urllib.request.urlopen(self.base + "/api/state", timeout=10) as r:
            return json.load(r)["models"][0]

    def wait(self, want, timeout=60):
        end = time.time() + timeout
        while time.time() < end and self.state()["state"] != want:
            time.sleep(0.25)
        self.assertEqual(self.state()["state"], want)

    def test_load_alias_request_and_stop(self):
        req = urllib.request.Request(self.base + "/api/models/Sparse/load", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 202)
        self.wait("ready")
        self.assertEqual(self.calls[0], ("/v1/berth/switch", {"engine": "halocline", "model": "Sparse"}, "Bearer sekrit"))
        # an alias reaches the engine renamed (it answers only to its own name); berth saw only the switch
        req = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "router-halocline", "max_tokens": 4,
                                                      "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer client"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.assertEqual(json.loads(r.read())["model"], "Sparse")
        # and the Anthropic API, which berth's gateway does not route, works the same way
        req = urllib.request.Request(self.base + "/v1/messages", method="POST",
                                     data=json.dumps({"model": "router-halocline", "max_tokens": 4,
                                                      "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.assertEqual(r.status, 200)
        self.assertEqual([c[0] for c in self.calls], ["/v1/berth/switch"])
        with urllib.request.urlopen(self.base + "/v1/models", timeout=10) as r:
            ids = {m["id"] for m in json.load(r)["data"]}
        self.assertEqual(ids, {"Sparse", "router-halocline"})
        req = urllib.request.Request(self.base + "/api/models/Sparse/unload", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10):
            pass
        self.wait("unloaded")
        self.assertEqual(self.calls[-1][:2], ("/v1/berth/stop", {"engine": "halocline"}))

    def test_unloaded_request_asks_berth_first(self):
        n = len(self.calls)
        req = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "Sparse", "max_tokens": 4,
                                                      "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            self.assertEqual(r.status, 200)
        self.assertEqual(self.calls[n][0], "/v1/berth/switch")


class PrefillPointsCase(unittest.TestCase):
    """A prompt read is over between two readings; each finished request's own rate is the prefill point."""

    def test_new_requests_only_once(self):
        from console.collector import Collector
        col = Collector.__new__(Collector)
        import collections
        col.seen = collections.defaultdict(set)
        old = {"id": "r_1", "time": 1.0, "timings": {"prompt_per_second": 900.0, "prompt_n": 50}}
        self.assertEqual(col._new_prefill("M", {"requests": [old]}), [])          # already there at start: marked only
        new = {"id": "r_2", "time": 2.0, "timings": {"prompt_per_second": 4500.0, "prompt_n": 38000}}
        cached = {"id": "r_3", "time": 3.0, "timings": {"prompt_per_second": None, "prompt_n": 0}}
        self.assertEqual(col._new_prefill("M", {"requests": [cached, new, old]}), [4500.0])
        self.assertEqual(col._new_prefill("M", {"requests": [cached, new, old]}), [])
        self.assertEqual(col._new_prefill("N", {"requests": []}), [])
        self.assertEqual(col._new_prefill("N", {"requests": [new]}), [4500.0])


class ReadRateCase(unittest.TestCase):
    def test_collector_uses_engine_rates_not_poll_deltas(self):
        from types import SimpleNamespace
        from console import collector
        model = SimpleNamespace(name='M', port=43210, base='fixture', engine_key=lambda: None)
        sup = SimpleNamespace(active=lambda: 'M', state={'M': 'ready'}, fleet={'M': model})
        with mock.patch.object(collector.Collector, '_loop', lambda self: None):
            col = collector.Collector(sup, telemetry=FakeTelemetry())
        live = {'state': 'reading', 'phase': 'reading the prompt', 'prefill_tok_s_mean': 4000.0}
        history = {'prefill_tok_s_mean': [None]}
        slot = {'id': 0, 'state': 'prefill', 'prefill_done': 10000}
        data = {'fixture/metrics': {'engine': {}, 'live': live, 'history': history}, 'fixture/slots': [slot]}
        with mock.patch.object(collector.telem, 'try_open', return_value=None), \
                mock.patch.object(collector, 'fetch_json', side_effect=lambda url, **kw: (200, data[url])), \
                mock.patch.object(collector, 'get_json', side_effect=lambda url, **kw: data[url]):
            col.tick(1.0)
            live.update(state='generating', phase='answering')
            slot['prefill_done'] += 12000
            col.tick(2.0)
            live['prefill_tok_s_mean'] = None
            col.tick(3.0)
            slot['state'] = 'decoding'
            for i, sample in enumerate((2500.0, 0.0), 4):
                history['prefill_tok_s_mean'].append(sample)
                col.tick(float(i))
        self.assertEqual([r['prefill_tok_s'] for r in col.live], [4000.0, 4000.0, None, 2500.0, 0.0])


class SpecsCase(unittest.TestCase):
    """The card badges come from the fleet entry: the same keys for every model, loaded or not."""

    def model(self, args, meta=None):
        return fleet_mod.Model(name="m", release="/r", port=1, args=args, meta=meta or {})

    def test_from_pack_name_and_flags(self):
        sp = self.model(["serve", "/p/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo", "--max-context", "262144",
                         "--kv", "int8", "--vision", "dynamic", "--spec", "8",
                         "--draft-vocab", "/d/qwen4-35b-a3b-wikitext103-src-n32768.bin"]).specs()
        self.assertEqual((sp["quant"], sp["params"], sp["arch"], sp["context"], sp["kv"], sp["vision"], sp["spec"],
                          sp["draft_vocab"]), ("UD-Q8_K_XL", "35B-A3B", "MoE", 262144, "int8", True, 8, 32768))

    def test_long_context_defaults_and_meta(self):
        sp = self.model(["serve", "/p/OrcaSAQ-2-27B-Uncensored-vision.halo", "--long-context"],
                        {"quant": "SAQ2 mixed", "gated": False}).specs()
        self.assertEqual((sp["quant"], sp["params"], sp["arch"], sp["kv"], sp["mtp_kv"], sp["context"], sp["gated"]),
                         ("SAQ2 mixed", "27B", "dense", "q4_0", "int8", 262144, False))

    def test_unknown_stays_none(self):
        sp = self.model(["serve", "/p/x.halo"]).specs()
        self.assertEqual((sp["quant"], sp["params"], sp["arch"], sp["kv"], sp["vision"]), (None, None, None, "fp16", False))
        self.assertEqual(set(sp), set(self.model(["serve", "/p/Qwen3.8-27B-UD-Q4_K_XL.halo"]).specs()))


class EngineKeyCase(unittest.TestCase):
    """The key the console sends to an engine, found the way `halocline serve` finds it."""

    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.dir)})
        self.env.start()
        os.environ.pop("HALOCLINE_API_KEY", None)

    def tearDown(self):
        self.env.stop()

    def model(self, args, env=None):
        return fleet_mod.Model(name="m", release="/r", port=1, args=["serve", "a.halo", *args], env=env or {})

    def test_sources(self):
        f = self.dir / "k"
        f.write_text("from-file\n")
        self.assertIsNone(self.model(["--no-api-key"]).engine_key())
        self.assertEqual(self.model(["--api-key", "cli"]).engine_key(), "cli")
        self.assertEqual(self.model(["--api-key-file", str(f)]).engine_key(), "from-file")
        self.assertEqual(self.model([], env={"HALOCLINE_API_KEY": "model-env"}).engine_key(), "model-env")
        self.assertIsNone(self.model([]).engine_key())                  # the engine has not made its key yet
        (self.dir / "halo").mkdir()
        (self.dir / "halo" / "api.key").write_text("made-by-engine\n")
        self.assertEqual(self.model([]).engine_key(), "made-by-engine")


class TelemetryDeltaCase(unittest.TestCase):
    """The binary delta frame, seqlock reader and viewer_ns handshake of the /dev/shm telemetry page."""

    def test_short_page_reports_actual_size(self):
        from console.telemetry import TelemetryPage
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "page"
            for payload in (b"", b"short"):
                with self.subTest(size=len(payload)):
                    path.write_bytes(payload)
                    with self.assertRaisesRegex(ValueError, rf"short page \({len(payload)} bytes\)"):
                        TelemetryPage(1, str(path))
                    self.assertEqual(path.read_bytes(), payload)

    def test_viewer_refuses_symlink(self):
        from console.telemetry import TelemetryPage
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "page"
            link = Path(d) / "link"
            self.make_page(path)
            link.symlink_to(path)
            with self.assertRaises(OSError):
                TelemetryPage(1, str(link)).close()

    def make_page(self, path, *, n_layers=4, n_experts=8, seq=2, cells=None, vram=None, flags=0,
                  mtp_layer=0xFFFF, slots_inflight=0, inflight=None):
        import struct
        from console import telemetry as t
        buf = bytearray(t.PAGE_SIZE)
        struct.pack_into("<IHH", buf, 0, t.MAGIC, t.VERSION, flags)
        struct.pack_into("<Q", buf, t.SEQ_OFF, seq)
        stage = b"reading the prompt (batched): layer"
        buf[t.STAGE_OFF:t.STAGE_OFF + len(stage)] = stage
        struct.pack_into("<q", buf, 0x38, 7)
        struct.pack_into("<q", buf, 0x40, 512)
        struct.pack_into("<q", buf, 0x60, 24 << 30)
        struct.pack_into("<q", buf, 0x68, 20 << 30)
        struct.pack_into("<H", buf, 0xF4, n_layers)
        struct.pack_into("<H", buf, 0xF6, n_experts)
        struct.pack_into("<H", buf, 0xFA, 4)
        struct.pack_into("<H", buf, 0xFC, 1)
        struct.pack_into("<H", buf, 0xFE, 12)
        struct.pack_into("<H", buf, 0x100, 16)
        vpl = vram if vram is not None else [1, 2, 3, 4] + [0] * 60
        struct.pack_into("<64H", buf, t.VRAM_PER_LAYER_OFF, *vpl)
        struct.pack_into("<17I", buf, t.DRAFT_COST_OFF, *([0, 1200, 1800] + [0] * 14))
        struct.pack_into("<HHH", buf, t.MTP_LAYER_OFF, mtp_layer, slots_inflight, len(inflight or []))
        if inflight:
            struct.pack_into(f"<{len(inflight)}H", buf, t.INFLIGHT_CELL_OFF, *inflight)
        n = n_layers * n_experts
        buf[t.CELLS_OFF:t.CELLS_OFF + n] = cells if cells is not None else bytes([0x85] * n)
        prior = bytearray((n + 7) // 8)
        prior[0] = 0b10101010
        buf[t.PRIOR_OFF:t.PRIOR_OFF + len(prior)] = prior
        Path(path).write_bytes(bytes(buf))

    def test_xor_delta_round_trip_and_seqlock(self):
        from console import telemetry as t
        import struct
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "halo-telem-1")
            self.make_page(path, cells=bytes([0x85] * 32))
            page = t.TelemetryPage(1, path=path)
            self.assertTrue(page.valid())
            self.assertEqual(page.touch_viewer(123456), 123456)
            with open(path, "rb") as fh:
                self.assertEqual(struct.unpack_from("<Q", fh.read(), t.VIEWER_OFF)[0], 123456)
            r1 = page.read()
            self.assertIsNotNone(r1)
            self.assertEqual((r1["n_layers"], r1["n_experts"], r1["stage_detail"], r1["stage_chunk"]), (4, 8, 7, 512))
            self.assertEqual(r1["vram_per_layer"][:4], [1, 2, 3, 4])
            self.assertEqual(r1["draft_cost_us"][1:3], [1200, 1800])
            self.assertEqual(len(r1["_cells"]), 32)
            f1, p1 = t.build_frame(None, r1)
            self.assertTrue(f1["full"])
            self.assertIsNone(f1["base"])
            self.assertEqual(t.apply_frame(f1, None), p1)
            # only one cell changes: the delta is small and XORs back to the new payload
            cells2 = bytearray([0x85] * 32)
            cells2[5] = 0xC1
            page.close()
            self.make_page(path, cells=bytes(cells2), seq=4)
            page = t.TelemetryPage(1, path=path)
            r2 = page.read()
            f2, p2 = t.build_frame(p1, r2, prev_seq=r1["seq"])
            self.assertFalse(f2["full"])
            self.assertEqual(f2["base"], r1["seq"])
            self.assertNotEqual(p2, p1)
            self.assertEqual(t.apply_frame(f2, p1), p2)
            self.assertLess(len(f2["d"]), len(f1["d"]) + 8)
            # an odd seq (write in flight) never yields a torn read
            page.close()
            self.make_page(path, cells=bytes(cells2), seq=5)
            page = t.TelemetryPage(1, path=path)
            self.assertIsNone(page.read(tries=2))
            page.close()
            page = t.TelemetryPage(1, path=path)
            struct.pack_into("<Q", page._mm, t.SEQ_OFF, 6)
            self.assertIsNotNone(page.read())
            # a write that ends inside the retry window (about 0.1 ms of odd seq) is not a failed read
            import threading
            struct.pack_into("<Q", page._mm, t.SEQ_OFF, 7)
            done = threading.Event()

            def finish():
                struct.pack_into("<Q", page._mm, t.SEQ_OFF, 8)
                done.set()

            threading.Timer(0.001, finish).start()
            self.assertIsNotNone(page.read())
            self.assertTrue(done.wait(1))
            page.close()

    def test_mistral5_header_inflight_and_mtp_layer(self):
        from console import telemetry as t
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "halo-telem-2")
            cells = bytearray(29 * 512)
            cells[3 * 512 + 7] = 0xC0      # VRAM adapted
            cells[28 * 512 + 511] = 0x80   # VRAM prior
            cells[0 * 512 + 1] = 0x41      # pinned RAM
            inflight = [3 * 512 + 7, 28 * 512 + 511]
            vpl = [0] * 64
            vpl[3] = 1
            vpl[28] = 1
            self.make_page(path, n_layers=29, n_experts=512, cells=bytes(cells), vram=vpl, flags=t.FLAG_MISTRAL5,
                           mtp_layer=28, slots_inflight=2, inflight=inflight)
            page = t.TelemetryPage(2, path=path)
            r = page.read()
            self.assertIsNotNone(r)
            self.assertEqual((r["flags"], r["mtp_layer"], r["slots_inflight"], r["inflight_count"]), (1, 28, 2, 2))
            self.assertEqual(r["inflight_cell"], inflight)
            self.assertEqual(len(r["_cells"]), 29 * 512)
            self.assertEqual(r["vram_per_layer"][28], 1)
            f, payload = t.build_frame(None, r)
            self.assertEqual(f["flags"], 1)
            self.assertEqual(f["mtp_layer"], 28)
            self.assertEqual(f["slots_inflight"], 2)
            self.assertEqual(f["inflight_cell"], inflight)
            self.assertEqual(t.apply_frame(f, None), payload)
            # inflight_count above the header capacity is clipped to 252 entries
            page.close()
            self.make_page(path, n_layers=4, n_experts=8, flags=1, mtp_layer=0xFFFF, slots_inflight=300,
                           inflight=[1, 2, 3])
            page = t.TelemetryPage(2, path=path)
            r2 = page.read()
            self.assertEqual(r2["slots_inflight"], 300)
            f2, _ = t.build_frame(None, r2)
            self.assertEqual(f2["inflight_cell"], [1, 2, 3])
            page.close()

    def test_bad_magic_is_rejected(self):
        from console import telemetry as t
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "p")
            Path(path).write_bytes(b"\0" * t.PAGE_SIZE)
            page = t.TelemetryPage(1, path=path)
            self.assertFalse(page.valid())
            self.assertIsNone(page.read())
            page.close()

    def test_collector_only_touches_page_with_a_viewer(self):
        import struct, threading
        from types import SimpleNamespace
        from unittest import mock
        from console import telemetry as t
        from console.collector import Collector
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "page")
            self.make_page(path)
            col = Collector.__new__(Collector)
            col.lock = threading.Lock()
            col.viewers, col.telem_port, col.telem_page = 0, None, None
            col.telem_prev, col.telem_prev_seq, col.telem_frame = None, None, None
            col.telem_reading, col.telem_reset = None, False
            col.sup = SimpleNamespace(state={"M": "ready"}, fleet=SimpleNamespace())
            m = SimpleNamespace(name="M", port=43210)
            with mock.patch.object(t, "try_open", side_effect=lambda port: t.TelemetryPage(port, path=path)):
                col._telemetry_tick(m, 1.0)
                self.assertIsNone(col.telem_frame)
                with open(path, "rb") as fh:
                    self.assertEqual(struct.unpack_from("<Q", fh.read(), t.VIEWER_OFF)[0], 0)
                col.viewers = 1
                col._telemetry_tick(m, 2.0)
                self.assertEqual(col.telem_frame["page"], "ok")
                self.assertTrue(col.telem_frame["full"])
                first = col.telem_frame
                with open(path, "rb") as fh:
                    self.assertGreater(struct.unpack_from("<Q", fh.read(), t.VIEWER_OFF)[0], 0)
                col._telemetry_tick(m, 3.0)
                self.assertFalse(col.telem_frame["full"])
                self.assertEqual(col.telem_frame["base"], first["seq"])
                self.assertEqual(col.telem_frame["n"], 32)
                # a viewer that joins while the page is unchanged still gets a full frame, never someone else's delta
                col.viewer_left()
                self.assertEqual((col.viewers, col.telem_frame), (0, None))
                col.viewer_joined()
                self.assertEqual(col.viewers, 1)
                self.assertTrue(col.telem_reset)
                self.assertIsNone(col.telem_frame)
                col._telemetry_tick(m, 4.0)
                self.assertFalse(col.telem_reset)
                self.assertTrue(col.telem_frame["full"])
                col.viewer_left()
                self.assertIsNone(col.telem_frame)
                if col.telem_page:
                    col.telem_page.close()

    def test_collector_survives_a_torn_read_and_keeps_the_basis(self):
        import struct, threading
        from types import SimpleNamespace
        from unittest import mock
        from console import telemetry as t
        from console.collector import Collector
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "page")
            self.make_page(path)
            col = Collector.__new__(Collector)
            col.lock = threading.Lock()
            col.viewers, col.telem_port, col.telem_page = 1, None, None
            col.telem_prev, col.telem_prev_seq, col.telem_frame = None, None, None
            col.telem_reading, col.telem_reset = None, False
            col.sup = SimpleNamespace(state={"M": "ready"}, fleet=SimpleNamespace())
            m = SimpleNamespace(name="M", port=43212)
            with mock.patch.object(t, "try_open", side_effect=lambda port: t.TelemetryPage(port, path=path)):
                col._telemetry_tick(m, 1.0)
                first = col.telem_frame
                self.assertTrue(first["full"])
                # a torn read (odd seq) keeps the last good frame on screen and resets the delta basis
                struct.pack_into("<Q", col.telem_page._mm, t.SEQ_OFF, 3)
                col._telemetry_tick(m, 2.0)
                self.assertIs(col.telem_frame, first)
                self.assertIsNone(col.telem_prev)
                # the next good read is full, so a viewer that never lost its payload still decodes it
                struct.pack_into("<Q", col.telem_page._mm, t.SEQ_OFF, 4)
                col._telemetry_tick(m, 3.0)
                second = col.telem_frame
                self.assertTrue(second["full"])
                self.assertEqual(second["seq"], 4)
                # a following read is a delta against the previous frame, with its seq as the base
                struct.pack_into("<Q", col.telem_page._mm, t.SEQ_OFF, 6)
                col._telemetry_tick(m, 4.0)
                self.assertFalse(col.telem_frame["full"])
                self.assertEqual(col.telem_frame["base"], 4)
                # a second viewer joining gets a full frame at once, without clearing the first viewer
                col.viewer_joined()
                self.assertEqual(col.viewers, 2)
                self.assertFalse(col.telem_reset)
                self.assertTrue(col.telem_frame["full"])
                self.assertEqual(col.telem_frame["seq"], 6)
                col.viewer_left()
                col.viewer_left()
                if col.telem_page:
                    col.telem_page.close()

    def test_stream_telem_rebuilds_a_full_frame_for_a_skipped_base(self):
        from console.server import stream_telem

        class Col:
            def __init__(self):
                self.calls = 0

            def telem_full(self):
                self.calls += 1
                return {"page": "ok", "full": True, "seq": 9}

        col = Col()
        delta = {"page": "ok", "full": False, "seq": 9, "base": 8}
        self.assertEqual(stream_telem(delta, 8, col), delta)          # basis held: the delta goes out
        self.assertEqual(col.calls, 0)
        full = stream_telem(delta, 7, col)                            # skipped frame: one full frame instead
        self.assertTrue(full["full"])
        self.assertEqual(col.calls, 1)
        self.assertIsNone(stream_telem(None, 7, col))                 # no page stays null
        self.assertTrue(stream_telem({"page": "ok", "full": True, "seq": 3}, None, col)["full"])


class PaletteCase(unittest.TestCase):
    """The 4 tiers x 64 heat palette in charts.js: 256 opaque entries, each ramp monotonic from deep to bright."""

    def test_palette_ramps(self):
        import re
        text = (Path(__file__).resolve().parents[1] / "web" / "charts.js").read_text()
        body = re.search(r"const PALETTE_RAMPS = \[(.*?)\];", text, re.S)
        self.assertIsNotNone(body)
        ramps = [[[int(x) for x in pair] for pair in re.findall(r"\[(\d+),\s*(\d+),\s*(\d+)\]", chunk)]
                 for chunk in re.findall(r"\[(\[\s*\d+.*?\])\]", body.group(0), re.S)]
        self.assertEqual(len(ramps), 4, body.group(0)[:300])
        for ramp in ramps:
            self.assertEqual(len(ramp), 2)
        entries = []
        for lo, hi in ramps:
            last = -1
            for q in range(64):
                f = q / 63
                rgb = [round(lo[i] + (hi[i] - lo[i]) * f) for i in range(3)]
                lum = sum(rgb)
                self.assertGreaterEqual(lum, last)
                last = lum
                entries.append(rgb)
        self.assertEqual(len(entries), 256)
        for r, g, b in entries:
            self.assertTrue(all(0 <= c <= 255 for c in (r, g, b)))
        # the deep end is darker than the bright end in every tier, and the tiers differ
        self.assertEqual(len({tuple(e) for e in entries}), 256)

    def test_charts_uses_cpu_imagedata_only(self):
        text = (Path(__file__).resolve().parents[1] / "web" / "charts.js").read_text()
        self.assertIn('getContext("2d"', text)
        self.assertNotRegex(text, r'getContext\(["\'](webgl|webgpu)')
        self.assertIn("putImageData", text)
        self.assertIn("DecompressionStream", text)


class CardIngestCase(unittest.TestCase):
    """<pack>.card.json summary: effective bpw and the verified engine KLD, or None when absent or invalid."""

    def card_doc(self, **kw):
        doc = {"card": "halo-preservation-card", "version": 1, "name": "Qwen4-A3B-UD-Q6_K_XL",
               "source": {"kind": "unsloth", "repo": "unsloth/Qwen4-35B-A3B-GGUF"},
               "ladder": None,
               "bpw": {"body": {"params": 10, "bytes": 8, "bpw": 6.4},
                       "head": {"bpw": 16, "bytes": 2}, "ple": {"bpw": 1.1, "bytes": 3},
                       "all_but_drafter": {"params": 10, "bytes": 13, "bpw": 10.4},
                       "components": {"experts": {"bytes": 6, "bpw": 6.0, "params": 8}}},
               "quality": {"engine": {"mean_kld": 0.0269, "kld_se": 0.0004, "p99_kld": 0.12, "same_top1": 93.1},
                           "reference": {"mean_kld": 0.0261}}}
        doc.update(kw)
        return doc

    def test_ingest_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "Qwen4-35B-A3B-UD-Q6_K_XL.halo"
            pack.write_bytes(b"not read")
            self.assertIsNone(fleet_mod.read_card(str(pack)))
            self.assertIsNone(fleet_mod.read_card(None))
            (Path(str(pack) + ".card.json")).write_text(json.dumps(self.card_doc()))
            card = fleet_mod.read_card(str(pack))
            self.assertEqual(card["body"]["bpw"], 6.4)
            self.assertEqual(card["kld"], 0.0269)
            self.assertEqual(card["same_top1"], 93.1)
            self.assertTrue(card["measured"])
            self.assertEqual(card["components"]["experts"]["bytes"], 6)
            (Path(str(pack) + ".card.json")).write_text("{bad json")
            self.assertIsNone(fleet_mod.read_card(str(pack)))
            (Path(str(pack) + ".card.json")).write_text(json.dumps({"card": "other"}))
            self.assertIsNone(fleet_mod.read_card(str(pack)))

    def test_model_public_carries_card(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "A3B-UD-Q6_K_XL.halo"
            pack.write_bytes(b"x")
            (Path(str(pack) + ".card.json")).write_text(json.dumps(self.card_doc()))
            f = fleet_mod.parse({"model": [{"name": "A", "release": d, "port": 8001,
                                            "args": ["serve", str(pack)]}]}, Path(d))
            pub = f.models[0].public()
            self.assertEqual(pub["card"]["body"]["bpw"], 6.4)
            self.assertNotIn("tensors", pub["card"])


class BerthPillCase(unittest.TestCase):
    """Berth lease pill parsing: CLI status JSON and the gateway board."""

    def test_cli_status_pill_fields(self):
        from console import berth
        doc = {"leases": [
            {"engine": "other", "state": "active", "priority": "foreground", "used": 1},
            {"engine": "halocline", "group": "llama-swap", "state": "active", "priority": "foreground",
             "pinned": False, "turn_s": 184.5, "age_seconds": 42, "used": 23 << 30, "needs": 24 << 30},
        ], "waiting": [{"engine": "halocline", "state": "waiting", "position": 1, "estimate_start_s": 30}]}
        pill = berth.parse_status(doc, "halocline")
        self.assertEqual(pill["state"], "active")
        self.assertEqual(pill["priority"], "foreground")
        self.assertEqual(pill["turn_s"], 184.5)
        self.assertEqual(pill["used_bytes"], 23 << 30)
        self.assertEqual(pill["source"], "cli")
        self.assertIsNone(berth.parse_status(doc, "unknown"))
        waiting = berth.parse_status({"waiting": [{"engine": "e", "state": "waiting", "position": 2}]}, "e")
        self.assertEqual((waiting["state"], waiting["position"]), ("waiting", 2))

    def test_board_error_closes_the_response(self):
        from types import SimpleNamespace
        from console import berth
        fleet = SimpleNamespace(gateway="http://127.0.0.1", models=[SimpleNamespace(name="Sparse", lease="halo")])
        with urllib.error.HTTPError(fleet.gateway, 501, "unsupported", {}, io.BytesIO()) as error:
            with mock.patch.object(urllib.request, "urlopen", side_effect=error):
                self.assertEqual(berth.read_pills(fleet), {})
            self.assertTrue(error.closed)

    def test_board_holder_and_read_pills(self):
        from console import berth
        board = {"cards": [{"card": "gpu0", "holders": [
            {"name": "llama-swap (halocline)", "state": "draining", "pinned": True}]}],
            "engines": [{"name": "halocline", "state": "draining"}]}
        pill = berth.parse_board(board, "halocline")
        self.assertEqual((pill["state"], pill["pinned"], pill["source"]), ("draining", True, "board"))
        self.assertEqual(berth.parse_board(board, "nope"), None)

        from types import SimpleNamespace
        fleet = SimpleNamespace(models=[SimpleNamespace(name="Sparse", lease="halocline", engine=None)],
                                gateway=None, berth="berth", gateway_key=lambda: None)
        with mock.patch.object(berth, "_cli_status", return_value={"leases": [{"engine": "halocline", "state": "active",
                                                                             "priority": "interactive", "turn_s": 60}]}):
            pills = berth.read_pills(fleet)
        self.assertEqual(pills["Sparse"]["state"], "active")
        self.assertEqual(pills["Sparse"]["priority"], "interactive")
        self.assertEqual(pills["Sparse"]["source"], "cli")
        with mock.patch.object(berth, "_cli_status", return_value=None):
            self.assertEqual(berth.read_pills(fleet), {})


class ConceptsCase(unittest.TestCase):
    """The fused concept modes: deck, Kernel X-Ray and Fleet & Gates; page wiring and honest static records."""

    WEB = ROOT / "console" / "web"

    def setUp(self):
        self.html = (self.WEB / "index.html").read_text()
        self.deck = (self.WEB / "deck.js").read_text()
        self.charts = (self.WEB / "charts.js").read_text()
        self.css = (self.WEB / "app.css").read_text()

    def test_deck_ids_exist_on_the_page(self):
        import re
        ids = set(re.findall(r'\bid="([\w-]+)"', self.html))
        used = set(re.findall(r'\$\("([\w-]+)"\)', self.deck))
        dynamic = {"roof-pcie-fill"}          # built by renderRoofline inside the panel
        self.assertEqual(used - ids - dynamic, set())
        for name in dynamic:
            self.assertIn(f'id="{name}"', self.deck)

    def test_every_telemetry_header_field_used_is_exported(self):
        import re
        from console import telemetry as t
        fields = set(re.findall(r'\bh\.(\w+)', self.deck))
        extra = {"vram_per_layer", "draft_cost_us", "seq", "inflight_cell"}
        self.assertTrue(fields)
        self.assertEqual(fields - set(t.FIELDS) - extra, set())

    def test_three_modes_present(self):
        self.assertIn('id="deck-mode"', self.html)
        self.assertIn('data-mode="xray"', self.html)
        self.assertIn('id="deck-pane-xray"', self.html)
        self.assertIn('id="deck-pane-deck"', self.html)
        self.assertIn('id="iso-canvas"', self.html)
        self.assertIn('id="iso-svg"', self.html)
        self.assertIn('id="gates-pareto"', self.html)
        self.assertIn('id="gates-berth"', self.html)
        self.assertIn('id="roofline"', self.html)
        for view in ("deck", "fleet", "gates", "history", "logs"):
            self.assertIn(f'data-view="{view}"', self.html)

    def test_architectures_and_static_records(self):
        for key in ("qwen4exp", "qwen35", "mistral5", "GDP", "sparse MQA", "latent shortcut MoE", "PLE"):
            self.assertIn(key, self.deck)
        self.assertIn("107 identical, 0 differ, 0 gone, 41 new", self.deck)
        self.assertIn("2,783 identical, 0 differ, 0 gone, 2,212 new", self.deck)
        self.assertIn("6,144 rows", self.deck)
        self.assertIn("125 (12.5%", self.deck)
        self.assertIn("prompt_batch.hpp", self.deck)
        self.assertIn("Planned for a later release, not exported in 0.6.1", self.deck)
        self.assertIn("Committed gate record, not live", self.deck)
        self.assertIn("Muse-Glimmer-1.5", self.deck)

    def test_no_gpu_apis_and_no_remote_urls(self):
        import re
        for text, name in ((self.deck, "deck.js"), (self.charts, "charts.js"), (self.css, "app.css")):
            self.assertNotRegex(text, r'getContext\(["\'](webgl|webgpu)')
            self.assertIsNone(re.search(r'(?:src|import|url\()\s*=?\s*["\']?["\']?https?://', text), name)
        self.assertNotIn("backdrop-filter", self.css)
        self.assertIn("--water-swap", self.css)
        self.assertIn("isoColumn", self.charts)
        self.assertIn("translateX", self.deck)

    def test_water_column_states_and_delta_recovery(self):
        app = (self.WEB / "app.js").read_text()
        self.assertIn("This engine writes no telemetry page", self.deck)
        self.assertIn("Only the qwen4exp and mistral5 engines write the glass-box page", self.deck)
        self.assertIn("TIER_M5", self.deck)
        self.assertIn("inflight_cell", self.deck)
        self.assertIn("In flight slots", self.deck)
        self.assertIn("Not exported by this engine", self.deck)
        self.assertIn('id="wc-empty-title"', self.html)
        self.assertIn('id="wc-empty-note"', self.html)
        self.assertIn("frame.base != null && frame.base !== D.lastSeq", self.deck)
        self.assertIn("reframeStream", app)


class TweenCase(unittest.TestCase):
    """The shared tween engine: retarget mid-flight, dash rule, one loop that stops when settled, reduced motion."""

    WEB = ROOT / "console" / "web"

    def test_page_wiring_and_motion_rules(self):
        import re
        html = (self.WEB / "index.html").read_text()
        css = (self.WEB / "app.css").read_text()
        tween = (self.WEB / "tween.js").read_text()
        deck = (self.WEB / "deck.js").read_text()
        app = (self.WEB / "app.js").read_text()
        sw = (self.WEB / "sw.js").read_text()
        self.assertLess(html.index("web/tween.js"), html.index("web/charts.js"))
        self.assertLess(html.index("web/charts.js"), html.index("web/deck.js"))
        self.assertIn('"web/tween.js"', sw)
        self.assertIn("prefers-reduced-motion: reduce", tween)
        self.assertIn("visibilitychange", tween)
        self.assertIn("HTween.engine", deck)
        self.assertIn("TextBinder", deck)
        self.assertIn("frame.full === false && !D.prevPayload", deck)
        self.assertIn("HTween.engine", app)
        self.assertNotRegex(css, r"transition\s*:\s*all")
        self.assertNotRegex(css, r"transition[^;]*\b(width|height|top|left)\b")
        self.assertNotRegex(tween + deck, r'getContext\(["\'](webgl|webgpu)')
        self.assertNotRegex(tween, r'https?://')
        self.assertIn("scaleX", css)
        self.assertIn("transform:scaleX", deck + html)

    def test_tween_logic_runs_under_node(self):
        import json
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        script = r'''
const T = require("./console/web/tween.js");
const out = {};
const a = (c, m) => { if (!c) throw new Error(m); };
a(T.DUR >= 600 && T.DUR <= 900, "DUR in 600..900");
a(T.easeOutCubic(0) === 0 && T.easeOutCubic(1) === 1, "ease endpoints");
a(T.easeOutCubic(0.5) > 0.5 && T.easeOutCubic(0.5) < 1, "ease cubic-out");
// dash rule: a dash is not a number
const c = new T.Channel(null);
c.retarget(50, 1000, 720, false);
a(c.value === 50 && !c.active(), "dash to number shows at once, no tween from zero");
c.retarget(null, 1100, 720, false);
a(c.value === null && !c.active(), "number to dash is immediate");
// retarget mid-flight from the displayed value
c.retarget(50, 1500, 720, false);
c.retarget(100, 2000, 720, false);
a(c.active(), "number to number tweens");
c.step(2360);
const mid = c.value;
a(mid > 50 && mid < 100, "midway value between from and to: " + mid);
c.retarget(300, 2360, 720, false);
a(Math.abs(c.from - mid) < 1e-9, "retarget starts from the displayed value");
a(c.step(2360 + 360) && c.value > mid && c.value < 300, "second leg continues forward");
c.step(2360 + 720);
a(c.value === 300 && !c.active(), "settles exactly on the target");
// the same snapshot arriving again must not restart a tween in flight
c.retarget(100, 4000, 720, false);
c.step(4000 + 300);
const before = c.value;
c.retarget(100, 4000 + 300, 720, false);
a(c.t0 === 4000, "same target keeps the running tween");
c.step(4000 + 720);
a(c.value === 100 && !c.active(), "same target settles on time");
// arrays
const arr = new T.Channel(null);
arr.retarget([1, 2], 0, 720, false);
arr.retarget([3, 4], 1000, 720, false);
arr.step(1000 + 360);
a(Array.isArray(arr.value) && arr.value.length === 2 && arr.value[0] > 1 && arr.value[0] < 3, "array tween");
arr.step(1000 + 720);
a(arr.value[0] === 3 && arr.value[1] === 4, "array settles");
// reduced motion applies the target at once
const r = new T.Channel(null);
r.retarget(1, 0, 720, false);
r.retarget(9, 100, 720, true);
a(r.value === 9 && !r.active(), "reduced motion snaps");
// engine loop: one rAF chain, 30 fps paint cap, stops when settled, pauses hidden
let now = 0, hidden = false, next = 0;
const queue = new Map();
const frames = [];
const eng = new T.Engine({
  fps: 30, hidden: () => hidden, now: () => now,
  requestFrame: (fn) => { const id = ++next; queue.set(id, fn); return id; },
  cancelFrame: (id) => { queue.delete(id); },
});
let paints = 0;
eng.addPaint(() => { paints++; });
const ch = eng.channel(null);
eng.retarget(ch, 100, 720);
a(!eng.running, "first value shows at once without a loop");
eng.retarget(ch, 200, 720);
a(eng.running && queue.size === 1, "a tween starts the loop");
const pump = (ms) => {
  for (let t = 16.7; t <= ms; t += 16.7) {
    now += 16.7;
    const run = [...queue.values()];
    queue.clear();
    for (const fn of run) fn(now);
    frames.push(now);
  }
};
pump(400);
a(eng.running, "still running mid-tween");
pump(500);
a(!eng.running && queue.size === 0, "loop stops when settled");
a(ch.value === 200 && ch.t0 === -1, "settled on target");
a(paints >= 10 && paints <= 34, "paints capped near 30 fps: " + paints);
const settledFrames = eng.frames;
pump(200);
a(eng.frames === settledFrames && queue.size === 0, "idle: no loop");
// visibility pause
eng.retarget(ch, 300, 720);
a(eng.running, "next tween restarts the loop");
hidden = true;
now += 16.7; const q = [...queue.values()]; queue.clear(); for (const fn of q) fn(now);
a(!eng.running && queue.size === 0, "hidden tab pauses the loop");
hidden = false;
eng.retarget(ch, 400, 720);
pump(800);
a(ch.value === 400 && !eng.running, "resumes and settles after visible");
out.dur = T.DUR;
out.paints = paints;
out.stats = eng.stats();
// formatting dash rule
const tb = new T.TextBinder(eng);
tb.set("k", null); a(tb.text("k", "n1") === "-", "dash format");
tb.set("k", 12.34); a(tb.text("k", "n1") === "12.3", "formatted number");
console.log(JSON.stringify(out));
'''
        r = subprocess.run([node, "-e", script], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(600 <= data["dur"] <= 900)
        self.assertGreater(data["paints"], 5)
        self.assertFalse(data["stats"]["reduced"])
