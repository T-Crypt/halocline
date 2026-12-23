"""The start command of a model whose parallel requests are chosen on the console's page, when Berth starts it.

    python3 console/launch.py --choice FILE -- /path/to/bin/halocline serve PACK ...

Berth starts an engine with one fixed command. This program stands in front of that command: it reads the choice the
console left in FILE, deletes it, and becomes the engine (exec, so the process and its lease stay one). The choice holds for
that one start. With no file, an old one or one it cannot read, the engine starts with its own arguments, which is one
request at a time. Standard library only, and no import from the console, so it runs from any folder.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

MAX_PARALLEL = 8            # serve's own limit for --parallel
CHOICE_S = 900              # a choice older than this belongs to a start that never came


def with_parallel(argv: list[str], n: int | None) -> list[str]:
    """`argv` serving `n` requests at once, each with the model's whole context."""
    return [*argv, "--parallel", str(n), "--slot-full-context"] if n and n > 1 else list(argv)


def take(path: Path) -> int | None:
    """The choice in `path`, which is gone afterwards; None when there is none that counts."""
    try:
        age = time.time() - path.stat().st_mtime
        text = path.read_text(encoding="ascii")
        path.unlink()                       # before it is used: a choice that cannot be deleted would come back
        n = int(text)
    except (OSError, ValueError):
        return None
    return n if 1 <= n <= MAX_PARALLEL and age <= CHOICE_S else None


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] != "--choice" or argv[2] != "--":
        print("usage: launch.py --choice FILE -- ENGINE [ARGS...]", file=sys.stderr)
        return 2
    n = take(Path(os.path.expanduser(argv[1])))
    engine = with_parallel(argv[3:], n)
    if n and n > 1:
        print(f"console: starting with --parallel {n}, chosen on the console's page", flush=True)
    try:
        os.execvp(engine[0], engine)
    except OSError as e:
        print(f"launch.py: {engine[0]}: {e}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
