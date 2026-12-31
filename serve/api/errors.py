"""The OpenAI error body shared by Chat Completions, Responses and the other OpenAI-shaped routes."""
from __future__ import annotations


def error_body(message, kind="invalid_request_error", param=None, code=None, extra=None) -> dict:
    """The OpenAI form of a request error: {"error": {"message", "type", "param", "code"}}. `extra` carries any counts
    the caller holds that a client can act on, as a context overflow's token counts."""
    return {"error": {"message": message, "type": kind, "param": param, "code": code, **(extra or {})}}
