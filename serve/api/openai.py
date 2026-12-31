"""OpenAI chat completion chunks, and their non-streaming collection."""
from __future__ import annotations

import json
import time
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.service import Service


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None, live=None):
    cid, created = live.id if live else "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model

    want_lp = req.get(LOGPROBS_KEY) is not None
    # OpenAI's stream_options.include_usage: every chunk carries `usage: null`, then a final chunk with no choices
    # and the total usage comes before [DONE]. Off or absent keeps today's shape: usage on the finish chunk.
    opts = req.get("stream_options") if isinstance(req.get("stream_options"), dict) else {}
    include_usage = bool(req.get("stream")) and bool(opts.get("include_usage"))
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
        out = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [choice]}
        if include_usage:
            out["usage"] = None
        return out

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live):
        if kind == "ping":
            yield None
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
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                yield chunk({"content": ev.text})
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            # a call whose final tool_call never came was cut off: not "tool_calls"
            if lps or lps_reasoning or lps_tools:  # tokens whose text a stop string or the end held back
                yield chunk({})
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            usage = {"prompt_tokens": len(ids), "completion_tokens": x["completion_tokens"],
                     "total_tokens": len(ids) + x["completion_tokens"],
                     # prompt tokens served from the conversation cache
                     "prompt_tokens_details": {"cached_tokens": min(x.get("reused") or 0, len(ids))},
                     "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens", 0)}}
            if x.get("thinking_closed"):
                usage["thinking_closed"] = x["thinking_closed"]     # the server wrote the thinking's close
            if not include_usage:
                last["usage"] = usage
                if x.get("timings"):
                    last["timings"] = x["timings"]      # llama.cpp's field: the speed its clients show
                yield last
                continue
            yield last
            final = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [], "usage": usage}
            if x.get("timings"):
                final["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield final


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content: list[str] = []
    reasoning: list[str] = []
    append_content = content.append
    append_reasoning = reasoning.append
    by_index: dict = {}
    last = None
    lps = None                                     # the tokens' logprobs, when the request asked
    lps_reasoning: list[dict] = []
    lps_tools: dict[int, list[dict]] = {}
    usage_only = None                              # stream_options.include_usage's final choices: [] chunk
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if not c["choices"]:
            usage_only = c
            continue
        ch = c["choices"][0]
        if "logprobs" in ch:
            part = ch["logprobs"]
            if lps is None:
                lps = []
            lps.extend(part["content"])
            rc = part.get("reasoning_content")
            if rc:
                lps_reasoning.extend(rc)
            tc_lps = part.get("tool_calls")
            if tc_lps:
                for t in tc_lps:
                    lps_tools.setdefault(t["index"], []).extend(t["content"])
        d = ch["delta"]
        text = d.get("content")
        if text:
            append_content(text)
        rtext = d.get("reasoning_content")
        if rtext:
            append_reasoning(rtext)
        tcs = d.get("tool_calls")
        if tcs:                                    # streamed calls arrive in pieces: merge them by index
            for tc in tcs:
                idx = tc.get("index", len(by_index))
                entry = by_index.get(idx)
                if entry is None:
                    entry = [None, [], []]
                    by_index[idx] = entry
                tc_id = tc.get("id")
                if tc_id:
                    entry[0] = tc_id
                fn = tc.get("function")
                if fn:
                    name = fn.get("name")
                    if name:
                        entry[1].append(name)
                    args = fn.get("arguments")
                    if args:
                        entry[2].append(args)
        last = c
    calls = []
    for i in sorted(by_index):
        cid, names, args = by_index[i]
        calls.append({"id": cid, "type": "function",
                      "function": {"name": "".join(names), "arguments": "".join(args)}})
    finish = last["choices"][0].get("finish_reason") if last is not None else "stop"
    if finish != "tool_calls" and calls:
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside
    msg = {"role": "assistant", "content": "".join(content) or None}
    reasoning_text = "".join(reasoning)
    if reasoning_text:
        msg["reasoning_content"] = reasoning_text
    if calls:
        msg["tool_calls"] = calls
    if last is None:
        return {"id": "", "object": "chat.completion", "created": 0, "model": "",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    tail = usage_only or last
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": finish,
                        **({"logprobs": logprobs_part(lps, lps_reasoning, lps_tools)} if lps is not None else {})}],
           "usage": tail["usage"]}
    if tail.get("timings"):
        out["timings"] = tail["timings"]
    return out
