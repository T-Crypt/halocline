"""One `halocline --serve` child driven over its stdin protocol (serve/engine/process.py documents the lines): GEN with
token ids, the T lines collected, DONE parsed. The gates use this instead of the HTTP server so the prompt is exact
token ids, the sampling keys are explicit, and nothing in the server's chat path sits between the arms."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, engine_bin: str, args: list[str], log_path: Path):
        self.log = open(log_path, "a")
        self.log.write(f"longctx: {engine_bin} --serve {' '.join(args)}\n")
        self.log.flush()
        self.proc = subprocess.Popen([engine_bin, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, bufsize=1)
        self.info = []
        for line in self.proc.stdout:
            if line.startswith("INFO "):
                self.info.append(line.strip())
            if line.startswith("READY"):
                self.context = int(line.split()[1])
                break
        else:
            raise EngineError(f"the engine exited before READY; see {log_path}")

    def gen(self, ids: list[int], max_new: int, **keys) -> dict:
        """One request: {'tokens': [...], 'finish': str, 'prompt_ms', 'decode_ms', 'reused'}. `keys` are the request's
        k=v sampling keys (temperature, top_p, top_k, min_p, seed, ...)."""
        kv = "".join(f" {k}={v}" for k, v in keys.items() if v is not None)
        self.proc.stdin.write(f"GEN {int(max_new)}{kv} {','.join(str(int(t)) for t in ids)}\n")
        self.proc.stdin.flush()
        out = []
        t0 = time.time()
        for line in self.proc.stdout:
            if line.startswith("T "):
                out.append(int(line[2:]))
            elif line.startswith("ERR"):
                raise EngineError(line.strip())
            elif line.startswith("DONE"):
                f = line.split()
                return {"tokens": out, "finish": f[5], "prompt_ms": float(f[3]), "decode_ms": float(f[4]),
                        "reused": int(f[8]), "wall_s": time.time() - t0}
        raise EngineError("the engine exited mid-request")

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
        self.log.close()
