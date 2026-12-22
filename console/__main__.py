"""python -m console --fleet FLEET.toml: the Halocline console, one page for every model in the fleet."""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

DRAIN_S = 600          # how long a stop waits for passed-through requests to finish


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="halocline-console", description=__doc__)
    ap.add_argument("--fleet", required=True, metavar="FILE", help="the fleet file (TOML): see console/fleet.py")
    ap.add_argument("--host", help="listen address (default: the fleet's, else 127.0.0.1)")
    ap.add_argument("--port", type=int, help="listen port (default: the fleet's, else 9797)")
    ap.add_argument("--api-key-env", metavar="VAR", help="environment variable holding a key that every request must carry. "
                    "Without it: $HALOCLINE_API_KEY, then the engines' key file, ~/.config/halo/api.key (made on the first "
                    "start), which only requests from the network need")
    ap.add_argument("--no-api-key", action="store_true",
                    help="ask for no key: whoever reaches the address can load models and send requests")
    ap.add_argument("--check", action="store_true", help="read the fleet, print each model's command and exit")
    a = ap.parse_args(argv)

    from console import fleet as fleet_mod
    try:
        fleet = fleet_mod.load(a.fleet)
    except (OSError, ValueError) as e:
        print(f"halocline-console: {a.fleet}: {e}", file=sys.stderr)
        return 2
    if a.host:
        fleet.host = a.host
    if a.port:
        fleet.port = a.port

    from console.supervisor import Supervisor
    if a.check:
        probe = Supervisor.__new__(Supervisor)
        probe.fleet = fleet
        for m in fleet.models:
            ok = "ok" if os.path.exists(m.binary()) else "MISSING BINARY"
            print(f"{m.name} [{ok}] :{m.port}\n  {' '.join(Supervisor.argv(probe, m))}")
        return 0

    from serve.security import KEY_ENV, api_key_origin, resolve_api_key
    if a.api_key_env and a.no_api_key:
        print("halocline-console: --no-api-key and --api-key-env were both given", file=sys.stderr)
        return 2
    key = (os.environ.get(a.api_key_env) or "").strip() if a.api_key_env else ""
    if a.api_key_env and not key:
        print(f"halocline-console: ${a.api_key_env} is empty", file=sys.stderr)
        return 2
    if not a.api_key_env:
        try:
            key, _, _ = resolve_api_key(no_api_key=a.no_api_key)
        except (OSError, ValueError) as e:
            print(f"halocline-console: API key: {e} (or start with --no-api-key)", file=sys.stderr)
            return 2
    # as in the engine: with the default key file, programs and browsers on this machine pass without the key
    local = bool(key) and not a.api_key_env and KEY_ENV not in os.environ
    if not key:
        print("halocline-console: API key: off (--no-api-key): whoever reaches the address can load models and send requests",
              file=sys.stderr)
    else:
        source = f"${a.api_key_env}" if a.api_key_env else api_key_origin()      # its name, never the key
        print(f"halocline-console: API key: {source}; " + ("requests from the network need it" if local else
              "every request needs it"), flush=True)

    from console.server import Console, serve
    con = Console(fleet, api_key=key or None, local_without_key=local)
    httpd = serve(con, fleet.host, fleet.port)
    print(f"halocline-console: {len(fleet.models)} models, http://{fleet.host}:{fleet.port}/", flush=True)

    def stop(*_):
        # stop taking requests, then let the ones being answered finish (a deploy must not cut a long prompt off)
        def drain():
            httpd.shutdown()
            end = time.time() + DRAIN_S
            while con.inflight and time.time() < end:
                time.sleep(0.5)
            done.set()
        threading.Thread(target=drain, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    done = threading.Event()
    try:
        httpd.serve_forever(poll_interval=0.5)
        done.wait(DRAIN_S + 5)
    finally:
        if con.inflight:
            print(f"halocline-console: stopping with {con.inflight} request(s) still answering", file=sys.stderr)
        con.sup.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
