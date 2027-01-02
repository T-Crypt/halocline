"""A prompt sent to the engine as text: the engine tokenizes it (GENT) instead of the server.

`PromptText` stands where the id list used to: `len()` is the token count once the engine has said `PT` (before that
an estimate, good for a status line only), `ids()` tokenizes in Python for the paths that need the ids (a second
reply segment, engines that take ids), and `+` gives the id list those paths extend.
"""
from __future__ import annotations

from typing import NamedTuple

from serve.engine.errors import QueueFull, split_err


CTX_SLACK = 8               # the engine rejects prompt + max_new + 8 > context


def room_left(n_prompt_tokens: int, n_ctx: int) -> int:
    """The largest answer cap the context still leaves a prompt of `n_prompt_tokens` (0: the prompt itself has to go)."""
    return max(0, n_ctx - CTX_SLACK - n_prompt_tokens)


class ExceedsContext(ValueError):
    """A request the context cannot hold with the answer it asked for.

    Its counts ride in the 400 body, as llama.cpp's server's `exceed_context_size` carries its own two:
    `n_prompt_tokens` what the prompt costs, `n_ctx` the window, and `output_max` the largest `max_tokens` that fits -
    the figure `/v1/chat/completions/count_tokens` already publishes under that name, so a client that counted first
    reads the same field back. Whoever counted the prompt fills them in: the server on the ids path, the engine on a
    line it counted itself. The counts are only published when that overflow was counted against this request's own
    window: an engine line about a smaller window than the request's (a slot's context) is the same refusal with no
    retry figure of ours to give, so it keeps its class, its 400 and its own words, and states no counts."""

    def __init__(self, message: str, n_prompt_tokens: int | None = None, n_ctx: int | None = None):
        super().__init__(message)
        self.n_prompt_tokens, self.n_ctx = n_prompt_tokens, n_ctx

    def fields(self) -> dict:
        """The three counts a client can retry at, or nothing at all when the overflow was not counted against this
        request's window (see the class docstring)."""
        if self.n_prompt_tokens is None or self.n_ctx is None:
            return {}
        return {"n_prompt_tokens": self.n_prompt_tokens, "n_ctx": self.n_ctx,
                "output_max": room_left(self.n_prompt_tokens, self.n_ctx)}


def room_error(n: int, ctx: int) -> ExceedsContext:
    return ExceedsContext("request exceeds the context window: "
                          f"prompt ({n} tokens) leaves no room to answer in the context "
                          f"({ctx}); requests are never truncated", n, ctx)


def overflow_error(n: int, max_new: int, ctx: int) -> ExceedsContext:
    room = room_left(n, ctx)
    advice = (f'Send a smaller max_tokens (at most {room} here), or start the server with '
              '--fit-max-tokens (or set "fit-max-tokens": true in the "engine" section of '
              'the --config file) to shorten it to the room left.'
              if room else 'Shorten the prompt to leave room for an answer.')
    return ExceedsContext("request exceeds the context window: "
                          f"prompt ({n} tokens) + max tokens ({max_new}) exceeds the context "
                          f"({ctx}); requests are never truncated. {advice}", n, ctx)


class Prefill(NamedTuple):
    """One request's progress. Position includes the cached prefix, rate excludes it."""
    position: int
    total: int
    reused: int
    ms: float
    rate: float | None
    complete: bool = False

    @property
    def tokens(self) -> int:
        return self.position - self.reused


class PromptBudget:
    """One service pass. Counts exclude prior passes' output from the remaining allowance."""
    clip = False
    request_max: int | None = None  # remaining request, not just this pass
    answer: int | None = None       # remaining request after native settlement
    physical: int | None = None     # native prompt size, including any prior passes


class PromptIds(list, PromptBudget):
    """An ID prompt or continuation with the same policy as a text prompt."""


class PromptText(PromptBudget):
    def __init__(self, tokenizer, text: str, plain=(), tail: str = "", clip: bool = False):
        self.tok = tokenizer
        self.text = text            # what the engine tokenizes: the rendered prompt, then `tail`
        self.body = text[:len(text) - len(tail)] if tail else text
        self.tail = tail            # the forced opening of a call, encoded on its own like the engine does
        self.plain = list(plain)    # character spans of `body` where special-token text stays text
        self.clip = clip            # max_new is a cap: cut to the room the context leaves
        self.n: int | None = None   # prompt tokens, from the engine's PT line
        self.max_new: int | None = None   # the answer cap the engine settled on
        self._ids: list[int] | None = None

    def ids(self) -> list[int]:
        if self._ids is None:
            ids = self.tok.encode(self.body, parse_special=True, plain=self.plain) if self.plain \
                else self.tok.encode(self.body, parse_special=True)
            if self.tail:
                ids = ids + self.tok.encode(self.tail, parse_special=True)
            self._ids = ids
            if self.n is None:
                self.n = len(ids)
        return self._ids

    def __len__(self) -> int:
        if self.n is not None:
            return self.n
        return max(1, len(self.text) // 4)     # not yet counted: a display estimate

    def __add__(self, other):
        return self.ids() + (other if isinstance(other, list) else list(other))

    def byte_spans(self) -> list[tuple[int, int]]:
        """The plain spans as byte offsets into the UTF-8 text."""
        spans = []
        pos = offset = 0
        for a, b in self.plain:
            if not pos <= a <= b <= len(self.body):
                # Overlapping or out-of-order spans still use Python's original slice bounds.
                spans.append((len(self.body[:a].encode()), len(self.body[:b].encode())))
                continue
            start = offset + len(self.body[pos:a].encode())
            offset = start + len(self.body[a:b].encode())
            spans.append((start, offset))
            pos = b
        return spans

    def set_counted(self, n: int, max_new: int, physical: int | None = None, answer: int | None = None) -> None:
        self.n, self.max_new = n, max_new
        self.physical = n if physical is None else physical
        self.answer = max_new if answer is None else answer

    def validate(self, n: int, max_new: int, ctx: int) -> int:
        """Reject a canonical overflow before admission. Only PT settles a cached spelling."""
        room = room_left(n, ctx)
        if room < 1 or (not self.clip and max_new > room):
            self.n = n
            raise room_error(n, ctx) if self.clip else overflow_error(n, max_new, ctx)
        return min(max_new, room)

    def settle(self, n: int, max_new: int, ctx: int) -> int:
        """Resolve a canonical prompt for an engine that takes IDs."""
        answer = self.validate(n, self.request_max or max_new, ctx)
        cap = min(max_new, answer)
        self.set_counted(n, cap, answer=answer)
        return cap

    def resolve(self, max_new: int, ctx: int) -> tuple[list[int], int]:
        """(ids, max_new) for an engine that takes ids: the answer cap the engine would have settled on."""
        ids = self.ids()
        return ids, self.settle(len(ids), max_new, ctx)

    def explain(self, err: str) -> ExceedsContext | None:
        """The `ExceedsContext` to raise for the engine's ERR text, or None to raise the engine's own words as they are.

        A coded context error carries the engine's counts, which are this prompt's real count and so are recorded here
        too. Anything else is the engine's business, and `request_err` picks the class."""
        code, f, message = split_err(err)
        if code == "context_overflow" and {"prompt", "max_new", "context"} <= f.keys():
            self.n = f["prompt"]
            if "slot" in f:
                # The engine's numbers name which slot was full, not how large to ask: a slot's context is not this
                # request's window, so the words stay the engine's and no counts of ours go out.
                return ExceedsContext(message)
            return overflow_error(f["prompt"], f["max_new"], f["context"])
        if code == "context_no_room" and {"prompt", "context"} <= f.keys():
            self.n = f["prompt"]
            return room_error(f["prompt"], f["context"])
        return None


def tokens_known(prompt) -> bool:
    """False for a text prompt the engine has not counted yet."""
    return not isinstance(prompt, PromptText) or prompt.n is not None


def primed(events, prompt):
    """`events` (a generator) advanced until the engine has counted a text prompt, so an error the count finds (a prompt
    over the context) is raised before a stream's headers go out, as it was when the server counted the tokens. The
    items read on the way are replayed first. A prompt that is not text needs no wait."""
    if not isinstance(prompt, PromptText) or tokens_known(prompt):
        return events
    held, later = [], None
    try:
        while not tokens_known(prompt):
            held.append(next(events))
    except StopIteration:
        pass
    except (ValueError, QueueFull):
        events.close()
        raise
    except BaseException as e:      # a dead engine and the like reach the stream as they always did
        later = e

    def replay():
        try:
            yield from held
            if later is not None:
                raise later
            yield from events
        finally:
            events.close()
    return replay()
