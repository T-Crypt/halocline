"""OpenAI-compatible raw completions at `POST /v1/completions`, with `echo` and `logprobs`.

A raw prompt is read without a chat template, a parser or a thinking budget. Generated tokens come from the normal
generation path (`Service.run`). With `echo: true` and an integer `logprobs`, the prompt tokens' logprobs come from
the existing teacher-forced score path (`Service.score` with one prompt token and the rest as the continuation):
token 0 has no context, so its logprob and top_logprobs are null, as OpenAI returns them. Streaming and `n > 1` are
refused with a 400 naming the field."""
from __future__ import annotations

import time
import uuid

from serve.api import logprobs as logprobs_api
from serve.api import score as score_api
from serve.prompt import CTX_SLACK, ExceedsContext, overflow_error

DEFAULT_MAX_TOKENS = 16
MAX_ECHO_LOGPROBS = score_api.MAX_TOP_K          # score_top's limit in the engine, 256
MAX_GEN_LOGPROBS = logprobs_api.MAX_TOP          # logprobs=K's limit in the engine, 20
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                   "frequency_penalty", "penalty_last_n", "seed", "relaxed_drafting")
FIELDS = {"model", "prompt", "max_tokens", *SAMPLING_FIELDS, "stop", "logprobs", "echo", "n", "best_of", "stream"}


def check(req) -> None:
    """Validate the request shape; ValueError carries a 400 message naming the field."""
    if not isinstance(req, dict):
        raise ValueError("completions request must be a JSON object")
    for name in sorted(set(req) - FIELDS):
        raise ValueError(f"{name}: not supported on /v1/completions")
    if "prompt" not in req:
        raise ValueError("prompt: required")
    stream = req.get("stream")
    if stream is not None:
        if not isinstance(stream, bool):
            raise ValueError("stream: true or false")
        if stream:
            raise ValueError("stream: streaming is not supported on /v1/completions; omit stream or send false")
    for name in ("n", "best_of"):
        value = req.get(name, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value != 1:
            raise ValueError(f"{name}: only 1 is supported")
    echo = req.get("echo")
    if echo is not None and not isinstance(echo, bool):
        raise ValueError("echo: true or false")
    max_new = max_tokens(req)
    top_k = logprobs_count(req)
    if top_k is not None and max_new > 0 and top_k > MAX_GEN_LOGPROBS:
        raise ValueError(f"logprobs: at most {MAX_GEN_LOGPROBS} when tokens are generated (the engine's limit); "
                         f"up to {MAX_ECHO_LOGPROBS} with max_tokens 0")


def max_tokens(req) -> int:
    """The generation cap: an integer >= 0; omitted is OpenAI's default of 16; 0 generates nothing."""
    value = req.get("max_tokens")
    if value is None:
        return DEFAULT_MAX_TOKENS
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("max_tokens: an integer >= 0")
    return value


def logprobs_count(req) -> int | None:
    """The requested alternatives: None when absent, else an integer from 0 to 256."""
    value = req.get("logprobs")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_ECHO_LOGPROBS:
        raise ValueError(f"logprobs: an integer from 0 to {MAX_ECHO_LOGPROBS}")
    return value


def _is_token_list(x) -> bool:
    return isinstance(x, list) and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in x)


def _text_prompt(svc, text: str) -> tuple[list[int], str]:
    if not text:
        raise ValueError("prompt: empty string")
    ids = list(svc.tok.encode(text, parse_special=True))
    if not ids:
        raise ValueError("prompt: encoded to no tokens")
    return ids, text


def _id_prompt(svc, ids: list[int]) -> tuple[list[int], str]:
    if not ids:
        raise ValueError("prompt: empty token-id array")
    try:
        text = svc.tok.decode(ids)
    except (IndexError, KeyError):
        raise ValueError("prompt: a token id outside the model's vocabulary") from None
    return list(ids), text


def prompts(svc, req) -> list[tuple[list[int], str]]:
    """[(ids, text)] for `prompt`: string, string array, token-ID array, or array of token-ID arrays."""
    p = req["prompt"]
    if isinstance(p, str):
        return [_text_prompt(svc, p)]
    if not isinstance(p, list) or not p:
        raise ValueError("prompt: a string, an array of strings, an array of token ids, or an array of token-id arrays")
    if all(isinstance(x, str) for x in p):
        return [_text_prompt(svc, x) for x in p]
    if all(_is_token_list(x) for x in p):
        return [_id_prompt(svc, x) for x in p]
    if _is_token_list(p):
        return [_id_prompt(svc, p)]
    raise ValueError("prompt: a string, an array of strings, an array of token ids, or an array of token-id arrays")


def check_context(svc, prompt_n: int, max_new: int) -> None:
    """Refuse a prompt or prompt + max_tokens the context cannot hold, with the counts a client can retry at."""
    ctx = getattr(svc.engine, "max_context", 0) or 0
    if ctx <= 0:
        return
    if prompt_n + CTX_SLACK > ctx:
        raise ExceedsContext(f"completions request exceeds the context window: prompt ({prompt_n} tokens) exceeds "
                             f"the context ({ctx})", prompt_n, ctx)
    if max_new > 0 and prompt_n + max_new + CTX_SLACK > ctx:
        raise overflow_error(prompt_n, max_new, ctx)


def _token_text(tok, tid: int) -> str:
    raw = tok.token_bytes(tid) if hasattr(tok, "token_bytes") else tok.decode([tid]).encode("utf-8")
    return raw.decode("utf-8", errors="replace")


def prompt_logprobs(svc, ids: list[int], top_k: int, cancel=None) -> list[tuple[str, float | None, dict | None]]:
    """[(token text, logprob or None, top dict or None)] for every prompt token, in order.

    Token 0 has no preceding context: (text, None, None). Tokens 1.. are scored by the teacher-forced score path
    with token 0 as the one-token prompt prefix."""
    out = [(_token_text(svc.tok, ids[0]), None, None)]
    if len(ids) == 1:
        return out
    positions = svc.score(ids, 1, top_k, cancel)
    got = {int(p["pos"]): p for p in positions if p is not None}
    for i in range(1, len(ids)):
        p = got.get(i - 1)
        if p is None or int(p["token_id"]) != ids[i]:
            raise ValueError(f"completions: the engine did not score prompt token {i} at position {i - 1}")
        top = {_token_text(svc.tok, int(j)): float(lp) for j, lp in p["top"]}
        out.append((_token_text(svc.tok, ids[i]), float(p["logprob"]), top))
    return out


def generate(svc, ids: list[int], max_new: int, req: dict, cancel, session=None):
    """Run the normal generation path; return (text, [(token, logprob, top dict)], finish_reason, completion_tokens)."""
    parts: list[str] = []
    entries: list[tuple[str, float, dict]] = []
    finish, completion_n = "length", 0
    for kind, x in svc.run(ids, False, [], max_new, req, cancel, force=None, session=session, live=None):
        if kind == "ping":
            continue
        if kind == "logprobs":
            channel, entry, _ = x
            if channel == "content" and entry is not None:
                top = {a["token"]: a["logprob"] for a in entry.get("top_logprobs") or []}
                entries.append((entry["token"], entry["logprob"], top))
        elif kind == "event":
            if x.kind == "content" and x.text:
                parts.append(x.text)
        elif kind == "done":
            completion_n = x["completion_tokens"]
            finish = "stop" if x["finish"] in ("cancel", "stop") else x["finish"]
    return "".join(parts), entries, finish, completion_n


def respond(svc, req: dict, cancel=None, session=None) -> dict:
    """Build the non-streaming `text_completion` response for a checked request."""
    max_new = max_tokens(req)
    echo = bool(req.get("echo"))
    top_k = logprobs_count(req)
    prompt_list = prompts(svc, req)
    for ids, _ in prompt_list:
        check_context(svc, len(ids), max_new)
    if top_k is not None and max_new > 0:
        req[logprobs_api.REQUEST_KEY] = top_k
    cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
    prompt_total = completion_total = 0
    choices = []
    for index, (ids, prompt_text) in enumerate(prompt_list):
        prompt_total += len(ids)
        prompt_entries = prompt_logprobs(svc, ids, top_k, cancel) if echo and top_k is not None else []
        text = prompt_text if echo else ""
        if max_new > 0:
            gen_text, gen_entries, finish, completion_n = generate(svc, ids, max_new, req, cancel, session)
            text += gen_text
        else:
            gen_entries, finish, completion_n = [], "length", 0
        completion_total += completion_n
        choice = {"text": text, "index": index, "finish_reason": finish}
        if top_k is not None:
            tokens, lps, tops, offsets = [], [], [], []
            off = 0
            for tok, lp, top in (*prompt_entries, *gen_entries):
                tokens.append(tok)
                lps.append(lp)
                tops.append(top)
                offsets.append(off)
                off += len(tok)
            choice["logprobs"] = {"tokens": tokens, "token_logprobs": lps, "top_logprobs": tops,
                                  "text_offset": offsets}
        choices.append(choice)
    return {"id": cid, "object": "text_completion", "created": created, "model": svc.model, "choices": choices,
            "usage": {"prompt_tokens": prompt_total, "completion_tokens": completion_total,
                      "total_tokens": prompt_total + completion_total}}
