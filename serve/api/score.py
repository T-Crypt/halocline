"""Teacher-forced `/v1/score`: validate the request, build token ids and format the response.

The engine receives the full prompt + continuation as ids and runs `GEN <continuation> score=<prompt> score_top=<k>`:
the prompt is read normally and each continuation token is teacher-forced through the decode windows. The engine
sends one `S <pos> <target> <logprob> [<id>:<logprob> ...]` line per continuation token; the server adds token text
and the response shape.
"""
from __future__ import annotations

from serve.frontend import media_of, openai_to_messages
from serve.prompt import CTX_SLACK, ExceedsContext

MAX_TOP_K = 256
FIELDS = {"model", "apply_chat_template", "prompt", "messages", "enable_thinking", "reasoning_effort",
          "preserve_thinking", "chat_template_kwargs", "tools", "continuation", "top_k"}
TEMPLATE_FIELDS = ("messages", "tools", "enable_thinking", "reasoning_effort", "preserve_thinking",
                   "chat_template_kwargs")


def check(req) -> None:
    """Validate the request shape; ValueError carries a 400 message."""
    if not isinstance(req, dict):
        raise ValueError("score request must be a JSON object")
    unknown = sorted(set(req) - FIELDS)
    if unknown:
        raise ValueError(f"unknown field: {unknown[0]}")
    apply = req.get("apply_chat_template")
    if not isinstance(apply, bool):
        raise ValueError("apply_chat_template is required and must be true or false")
    prompt, messages = req.get("prompt"), req.get("messages")
    if (prompt is None) == (messages is None):
        raise ValueError("exactly one of prompt and messages is required")
    if prompt is not None and not isinstance(prompt, str):
        raise ValueError("prompt: a string")
    if messages is not None:
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("messages: a list of objects")
    if not apply:
        for f in TEMPLATE_FIELDS:
            if req.get(f) is not None:
                raise ValueError(f"{f}: needs apply_chat_template true")
    cont = req.get("continuation")
    if not isinstance(cont, str) or not cont:
        raise ValueError("continuation: a non-empty string")
    top = req.get("top_k", 0)
    if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= MAX_TOP_K:
        raise ValueError(f"top_k: an integer from 0 to {MAX_TOP_K}")
    if req.get("enable_thinking") is not None and not isinstance(req["enable_thinking"], bool):
        raise ValueError("enable_thinking: true or false")
    if req.get("preserve_thinking") is not None and not isinstance(req["preserve_thinking"], bool):
        raise ValueError("preserve_thinking: true or false")
    if req.get("chat_template_kwargs") is not None and not isinstance(req["chat_template_kwargs"], dict):
        raise ValueError("chat_template_kwargs: an object")


def prepare(svc, req: dict) -> tuple[list[int], int, int, bool | None]:
    """(ids, prompt token count, continuation token count, enable_thinking) for a checked request."""
    apply = req["apply_chat_template"]
    cont_ids = list(svc.tok.encode(req["continuation"], parse_special=True))
    if not cont_ids:
        raise ValueError("continuation: encoded to no tokens")
    if apply:
        sub = {"messages": req["messages"] if req.get("messages") is not None else
               [{"role": "user", "content": req["prompt"]}]}
        if req.get("tools") is not None:
            sub["tools"] = req["tools"]
        if req.get("reasoning_effort") is not None:
            sub["reasoning_effort"] = req["reasoning_effort"]
        kw_in = dict(req.get("chat_template_kwargs") or {})
        if req.get("preserve_thinking") is not None:
            kw_in["preserve_reasoning"] = req["preserve_thinking"]
        if kw_in:
            sub["chat_template_kwargs"] = kw_in
        messages, tools, kw = openai_to_messages(sub)
        if media_of(messages):
            raise ValueError("score: text only (messages contain media)")
        if req.get("enable_thinking") is False:
            kw = {"enable_thinking": False}
        elif req.get("enable_thinking") is True:
            kw.setdefault("enable_thinking", True)
        prompt_ids = list(svc.encode_prompt(messages, tools, kw))
        thinking = bool(svc.thinking_kwargs(kw).get("enable_thinking", True))
    else:
        prompt_ids = list(svc.tok.encode(req["prompt"], parse_special=True))
        thinking = None
    if not prompt_ids:
        raise ValueError("prompt: encoded to no tokens")
    total = prompt_ids + cont_ids
    ctx = getattr(svc.engine, "max_context", 0) or 0
    if ctx > 0 and len(total) + CTX_SLACK > ctx:
        raise ExceedsContext(
            f"score request exceeds the context window: prompt ({len(prompt_ids)} tokens) + continuation "
            f"({len(cont_ids)} tokens) exceeds the context ({ctx})", len(total), ctx)
    return total, len(prompt_ids), len(cont_ids), thinking


def parse_engine_line(fields: list[str]) -> dict | None:
    """`<pos> <target> <logprob> [<id>:<logprob> ...]` (after `S `), or None when malformed."""
    try:
        top = []
        for f in fields[3:]:
            i, _, v = f.partition(":")
            top.append((int(i), float(v)))
        return {"pos": int(fields[0]), "token_id": int(fields[1]), "logprob": float(fields[2]), "top": top}
    except (IndexError, ValueError):
        return None


def _text(tok, tid: int) -> str:
    if hasattr(tok, "token_bytes"):
        raw = tok.token_bytes(tid)
    else:
        raw = tok.decode([tid]).encode("utf-8")
    return raw.decode("utf-8", errors="replace")


def response(svc, positions, prompt_n: int, cont_n: int, cont_ids: list[int], top_k: int,
             applied: bool, thinking: bool | None) -> dict:
    """The `/v1/score` response, or ValueError when the engine's positions do not match the continuation."""
    start = prompt_n - 1
    got = {}
    for p in positions:
        pos = int(p["pos"])
        if pos in got:
            raise ValueError("score: the engine returned a duplicate position")
        got[pos] = p
    if len(got) != cont_n:
        raise ValueError(f"score: the engine returned {len(got)} positions for {cont_n} continuation tokens")
    out = []
    for i, tid in enumerate(cont_ids):
        p = got.get(start + i)
        if p is None or int(p["token_id"]) != tid:
            raise ValueError(f"score: the engine did not score continuation token {i} at position {start + i}")
        top = [{"token_id": int(j), "token": _text(svc.tok, int(j)), "logprob": float(lp)}
               for j, lp in p["top"]]
        out.append({"token_id": tid, "token": _text(svc.tok, tid), "logprob": float(p["logprob"]),
                    "top_logprobs": top})
    return {"object": "score", "model": svc.model, "chat_template_applied": applied,
            "enable_thinking": thinking, "top_k": top_k, "max_top_k": MAX_TOP_K,
            "positions": out, "usage": {"prompt_tokens": prompt_n, "continuation_tokens": cont_n}}
