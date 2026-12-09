"""RULER-style synthetic retrieval at a fixed token depth (Hsieh et al., arXiv:2404.06654).

Five of RULER's retrieval and tracing tasks, rebuilt from the paper's description with a fixed seed so every arm reads
the same token ids:
  niah_single     one needle "One of the special magic numbers for KEY is: VALUE." at a set depth fraction
  niah_multikey   the needle plus 3 distractor needles with other keys; only KEY's value counts
  niah_multivalue 4 needles with the same KEY and different values; all 4 must come back
  niah_multiquery 4 needles with 4 keys, all 4 asked for
  vt              variable tracking: VAR X1 = VALUE, then 4 hops VAR Xi = VAR Xi-1 spread through the haystack; every
                  name bound to VALUE must come back
The haystack is RULER's noise text ("The grass is green. ..."), repeated, or any text file (`--haystack FILE`, e.g. the
depth bases' wikitext cut). Contexts are built in token ids from per-piece encodings, so the prompt length is exact
and identical across arms; the depth fraction of a needle is measured in tokens of the haystack.

Lost in the Middle (Liu et al., arXiv:2307.03172) found retrieval depends on where the fact sits, so niah_single runs
at every fraction of `positions` and the gate reports the worst one, not only the mean.
"""
from __future__ import annotations

import bisect
import random
from dataclasses import dataclass, field

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
TASKS = ("niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt")
WORDS = ("amber", "basil", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel",
         "lumen", "maple", "nectar", "onyx", "pepper", "quartz", "raven", "sable", "tundra", "umber", "violet",
         "willow", "xenon", "yarrow", "zephyr")


@dataclass
class Case:
    task: str
    depth: int                 # target prompt length in tokens
    position: float            # needle depth fraction (niah_single); the first needle's for the others
    index: int
    ids: list = field(default_factory=list)
    expected: list = field(default_factory=list)
    prefix: str = ""           # the answer prefix, already in `ids`


def _key(rng) -> str:
    return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(100, 1000)}"


def _value(rng) -> str:
    return str(rng.randrange(1_000_000, 10_000_000))


def _needles(task: str, rng):
    """(needle sentences, question, answer prefix, expected values)."""
    if task in ("niah_single", "niah_multikey"):
        key, val = _key(rng), _value(rng)
        sents = [f"One of the special magic numbers for {key} is: {val}."]
        if task == "niah_multikey":
            sents += [f"One of the special magic numbers for {_key(rng)} is: {_value(rng)}." for _ in range(3)]
        q = f"What is the special magic number for {key} mentioned in the provided text?"
        return sents, q, f"The special magic number for {key} mentioned in the provided text is", [val]
    if task == "niah_multivalue":
        key = _key(rng)
        vals = [_value(rng) for _ in range(4)]
        sents = [f"One of the special magic numbers for {key} is: {v}." for v in vals]
        q = f"What are all the special magic numbers for {key} mentioned in the provided text?"
        return sents, q, f"The special magic numbers for {key} mentioned in the provided text are", vals
    if task == "niah_multiquery":
        keys, vals = [_key(rng) for _ in range(4)], [_value(rng) for _ in range(4)]
        sents = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)]
        q = f"What are all the special magic numbers for {', '.join(keys[:-1])}, and {keys[-1]} mentioned in the provided text?"
        return sents, q, f"The special magic numbers for {', '.join(keys[:-1])}, and {keys[-1]} mentioned in the provided text are", vals
    if task == "vt":
        val = _value(rng)
        names = [f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randrange(100, 1000)}"
                 for _ in range(5)]
        sents = [f"VAR {names[0]} = {val}."] + [f"VAR {names[i]} = VAR {names[i - 1]}." for i in range(1, 5)]
        q = f"Find all variables that are assigned the value {val} in the text above."
        return sents, q, f"Answer: According to the chain(s) of variable assignment in the text above, {len(names)} variables are assigned the value {val}, they are:", names
    raise ValueError(f"unknown task {task}")


class Builder:
    """Builds cases from a tokenizer with encode(text, parse_special) and a haystack text; caches piece encodings."""

    def __init__(self, tok, haystack: str = NOISE, think_off: bool = True):
        self.tok = tok
        self.think_off = think_off
        self._cache: dict[str, list[int]] = {}
        # the haystack as a token stream cut at sentence ends, so needles go between sentences
        pieces = [s.strip() + " " for s in haystack.replace("\n", " ").split(". ") if s.strip()]
        self.hay = [self.enc(p if p.endswith(". ") or p.endswith(".") else p.rstrip() + ". ") for p in pieces]

    def enc(self, text: str, special: bool = False) -> list[int]:
        k = ("S" if special else "P") + text
        if k not in self._cache:
            self._cache[k] = self.tok.encode(text, parse_special=special)
        return self._cache[k]

    def build(self, task: str, depth: int, position: float, index: int, seed: int = 0) -> Case:
        rng = random.Random(f"{seed}:{task}:{depth}:{position}:{index}")
        sents, question, prefix, expected = _needles(task, rng)
        head = self.enc("<|im_start|>user\nSome special magic numbers and variables are hidden inside the following "
                        "text. Make sure to memorize them. I will quiz you about them afterwards.\n", special=True)
        tail = self.enc(f"\nWhat are the answers?\n{question}<|im_end|>\n<|im_start|>assistant\n"
                        + ("<think>\n\n</think>\n\n" if self.think_off else "") + prefix, special=True)
        needles = [self.enc(" " + s + " ") for s in sents]
        room = depth - len(head) - len(tail) - sum(len(n) for n in needles)
        if room < 64:
            raise ValueError(f"depth {depth} leaves no room for a haystack")
        hay, i, total = [], 0, 0
        while total < room:
            hay.append(self.hay[i % len(self.hay)])
            total += len(hay[-1])
            i += 1
        # trim the last piece's tokens so the prompt is exactly `depth` tokens
        over = total - room
        if over:
            hay[-1] = hay[-1][: len(hay[-1]) - over]
        cum = [0]
        for h in hay:
            cum.append(cum[-1] + len(h))
        # needle insertion points, as sentence indices: niah_single and the first needle at `position`, the rest seeded
        fracs = [position] + [rng.random() for _ in needles[1:]]
        if task == "vt":   # a chain must be read in order: spread the hops after the first one
            fracs = sorted([position] + [position + (1 - position) * rng.random() for _ in needles[1:]])
        at = [min(len(hay) - 1, bisect.bisect_left(cum, f * cum[-1])) for f in fracs]
        body: list[int] = []
        order = sorted(range(len(needles)), key=lambda k: (at[k], k))
        nxt = 0
        for j, h in enumerate(hay):
            while nxt < len(order) and at[order[nxt]] == j:
                body += needles[order[nxt]]
                nxt += 1
            body += h
        ids = head + body + tail
        return Case(task, depth, position, index, ids, expected, prefix)
