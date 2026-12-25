"""OpenAI chat completion chunks, and their non-streaming collection."""
from __future__ import annotations

import json
import time
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.service import Service


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None, live=None,
                  batched: bool = False):
    cid, created = live.id if live else "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model

    want_lp = req.get(LOGPROBS_KEY) is not None
    # tokens' logprobs not yet sent with a chunk: the answer's (OpenAI's `content`), and Halocline's own
    # `reasoning_content` and `tool_calls` (per call index), each riding the next chunk
    lps: list[dict] = []
    lps_reasoning: list[dict] = []
    lps_tools: dict[int, list[dict]] = {}

    def chunk(delta, finish=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        if want_lp and (lps or lps_reasoning or lps_tools or delta.get("content") or finish):
            choice["logprobs"] = logprobs_part(lps, lps_reasoning, lps_tools)
            lps.clear()
            lps_reasoning.clear()
            lps_tools.clear()
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [choice]}

    def groups():
        yield [chunk({"role": "assistant", "content": ""})]
        calls = 0
        streamed: dict[str, int] = {}
        finished: set[str] = set()
        for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                               stream_tools=svc.dialect.stream_openai_tool_args):
            out = []
            if kind == "ping":
                out.append(None)
            elif kind == "logprobs":
                channel, entry, index = x
                if channel == "content":
                    lps.append(entry)
                elif channel == "reasoning":
                    lps_reasoning.append(entry)
                else:
                    lps_tools.setdefault(index, []).append(entry)
            elif kind == "event":
                ev: Event = x
                if ev.kind == "reasoning" and ev.text:
                    out.append(chunk({"reasoning_content": ev.text}))
                elif ev.kind == "content" and ev.text:
                    out.append(chunk({"content": ev.text}))
                elif ev.kind == "tool_start":
                    streamed[ev.call.id] = calls
                    calls += 1
                    out.append(chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id,
                                                      "type": "function",
                                                      "function": {"name": ev.call.name, "arguments": ""}}]}))
                elif ev.kind == "tool_args":
                    out.append(chunk({"tool_calls": [{"index": streamed[ev.call.id],
                                                      "function": {"arguments": ev.text}}]}))
                elif ev.kind == "tool_call" and ev.call.id in streamed:
                    finished.add(ev.call.id)
                elif ev.kind == "tool_call":
                    out.append(chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                                      "function": {"name": ev.call.name,
                                                                   "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]}))
                    calls += 1
            else:
                if lps or lps_reasoning or lps_tools:  # tokens whose text a stop string or the end held back
                    out.append(chunk({}))
                whole = calls and streamed.keys() <= finished
                finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
                last = chunk({}, finish)
                last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": x["completion_tokens"],
                                 "total_tokens": len(ids) + x["completion_tokens"],
                                 # prompt tokens served from the conversation cache
                                 "prompt_tokens_details": {"cached_tokens": min(x.get("reused") or 0, len(ids))},
                                 "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens", 0)}}
                if x.get("thinking_closed"):
                    last["usage"]["thinking_closed"] = x["thinking_closed"]     # the server wrote the thinking's close
                if x.get("timings"):
                    last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
                out.append(last)
            if out:
                yield out

    groups = groups()
    if batched:
        yield from groups
    else:
        for group in groups:
            yield from group


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last = [], [], {}, None
    lps = None                                     # the tokens' logprobs, when the request asked
    lps_reasoning, lps_tools = [], {}
    tool_names, tool_args = {}, {}
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if "logprobs" in c["choices"][0]:
            part = c["choices"][0]["logprobs"]
            if lps is None:
                lps = []
            lps.extend(part["content"])
            lps_reasoning.extend(part.get("reasoning_content") or [])
            for t in part.get("tool_calls") or []:
                lps_tools.setdefault(t["index"], []).extend(t["content"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            i = tc.get("index", len(by_index))
            cur = by_index.setdefault(i, {"id": None, "type": "function",
                                          "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            tool_names.setdefault(i, []).append(fn.get("name") or "")
            tool_args.setdefault(i, []).append(fn.get("arguments") or "")
        last = c
    calls = []
    for i in sorted(by_index):
        cur = by_index[i]
        cur["function"]["name"] = "".join(tool_names[i])
        cur["function"]["arguments"] = "".join(tool_args[i])
        calls.append(cur)
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside
    reasoning_text = "".join(reasoning)
    msg = {"role": "assistant", "content": "".join(content) or None}
    if reasoning_text:
        msg["reasoning_content"] = reasoning_text
    if calls:
        msg["tool_calls"] = calls
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"],
                        **({"logprobs": logprobs_part(lps, lps_reasoning, lps_tools)} if lps is not None else {})}],
           "usage": last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out
