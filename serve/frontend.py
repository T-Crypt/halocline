"""Text-only layer between API clients and the engine (no model, no GPU).

  * Normalizes OpenAI and Anthropic requests into the chat template's message form.
  * Renders the model's Jinja chat template as Hugging Face does.
  * Parses streamed output into reasoning, content and `<tool_call><function=NAME><parameter=P>...` tool calls,
    never emitting a partial tag.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.api.documents import expand_documents, has_document


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the messages; a ValueError so the client gets a 400 with its message."""


# Hugging Face marks the assistant span of a chat template with `{% generation %}` / `{% endgeneration %}`. The tags
# render nothing, but Jinja rejects them as unknown. They carry the same whitespace control as any block tag.
GENERATION_TAG = re.compile(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}")


def strip_generation_tags(source: str) -> str:
    """Drop Hugging Face's generation markers, applying the whitespace control each tag carries.

    Deleting a marker before Jinja sees the template would leave behind the whitespace its `-` asks to trim, so the
    trim is done here: `rstrip` for a left marker, skipping leading whitespace for a right one.
    """
    parts = []
    pos = 0
    for m in GENERATION_TAG.finditer(source):
        before = source[pos:m.start()]
        if m.group(1):
            before = before.rstrip()
        parts.append(before)
        pos = m.end()
        if m.group(2):
            while pos < len(source) and source[pos].isspace():
                pos += 1
    parts.append(source[pos:])
    return "".join(parts)


class ChatTemplate:
    """The model's chat template, rendered with the Jinja settings of transformers' apply_chat_template."""

    @classmethod
    def from_file(cls, path: str | Path) -> "ChatTemplate":
        return cls(Path(path).read_text(encoding="utf-8"))

    def __init__(self, source: str):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(strip_generation_tags(source))

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")
VIDEO_OPTIONS = ("fps", "max_frames")         # a video part's own sampling, as vLLM takes them

# client spellings of a thinking level -> low, medium, high, max or none; a dialect says what its template takes for each
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}


def effort_kwargs(value) -> dict:
    """A client's reasoning effort as template kwargs; unknown values are a 400."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key.isdigit() and 1 <= int(key) <= 100:   # the dialect takes a number or refuses it
        return {"reasoning_effort": int(key)}
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or max")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """A thinking budget in tokens (Anthropic's budget_tokens, llama.cpp's reasoning_budget) -> a level: up to 2048
    low, up to 8192 medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n <= 2048 else "medium" if n <= 8192 else "high"}


def llama_budget(value) -> dict:
    """llama.cpp's reasoning_budget as template kwargs: 0 is thinking off, -1 (any negative) is unbounded, which
    asks for the model's highest effort, N > 0 is a token budget, and names a level as Anthropic's budget does.
    The token cap itself is the service's (Service.reasoning_budget)."""
    if value is None:
        return {}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {value!r}")
    if value == 0:
        return {"enable_thinking": False}
    return {"reasoning_effort": "max"} if value < 0 else budget_effort(value)


def preserve_kwargs(value) -> dict:
    """llama.cpp's chat_template_kwargs.preserve_reasoning: keep earlier turns' thinking in the prompt."""
    if value is None:
        return {}
    if not isinstance(value, bool):
        raise ValueError(f"preserve_reasoning: expected true or false, not {value!r}")
    return {"preserve_reasoning": value}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as a data: URL, http(s) URL or local path (OpenAI, Responses and Anthropic shapes)."""
    if part.get("type") == "image":
        src = part.get("source") if isinstance(part.get("source"), dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as a data: URL, http(s) URL or local path: OpenAI's video_url (a string or {"url"}),
    llama.cpp's input_video ({"url"} or {"data", "format"}), the Responses API's input_video with a video_url string,
    and the Anthropic-style video block (a "source" of type base64 or url, as an image block's)."""
    if part.get("type") == "video" and part.get("source") is not None:
        src = part.get("source")
        if isinstance(src, str):
            return src
        src = src if isinstance(src, dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if url is None and isinstance(part.get("input_video"), dict):
        iv = part["input_video"]
        if iv.get("data"):
            return f"data:video/{iv.get('format') or 'mp4'};base64,{iv['data']}"
        url = iv.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    return url if isinstance(url, str) else ""


def _video_item(part: dict) -> dict:
    """The template's video item: its source and the sampling the part asks for (on the part or in video_url)."""
    item = {"type": "video", "source": _video_source(part)}
    holders = [part] + [part[k] for k in ("video_url", "input_video") if isinstance(part.get(k), dict)]
    for key in VIDEO_OPTIONS:
        for h in holders:
            if h.get(key) is not None:
                item[key] = h[key]
                break
    return item


def _parts_of(content):
    """The one form of message and tool result content in every API: a string without images or videos, else its list
    of text, image and video items. Documents become their text and page images first."""
    if isinstance(content, dict):
        content = [content]
    if has_document(content):
        content = expand_documents(content)
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append(_video_item(part))
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the conversation in prompt order."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages) -> list[dict]:
    """The image and video items of the conversation in prompt order, each with the role of its message."""
    return [dict(item, role=m.get("role")) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


# Literal think and vision tags in message text must stay plain text, but the tokenizer would turn them into
# special tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# vision markers are special only where the template writes them for an image item
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the real
# marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the model wrote.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
CONTROL_MARK0 = 0xF0E10      # control-token marks start here


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


class _TagPlan:
    """A literal set's compiled single-pass mark and unmark patterns."""

    __slots__ = ("marks", "mark_re", "unmarks", "unmark_re", "_own")

    def __init__(self, items: tuple[tuple[str, str], ...]):
        self.marks = dict(items)
        order = sorted(self.marks, key=len, reverse=True)
        self.mark_re = re.compile("|".join(map(re.escape, order))) if order else None
        self.unmarks = {mark: tag for tag, mark in items}
        self.unmark_re = re.compile("|".join(map(re.escape, self.unmarks))) if self.unmarks else None
        self._own: _TagPlan | None = None

    def mark(self, text: str) -> str:
        return self.mark_re.sub(self._replace, text) if self.mark_re is not None else text

    def _replace(self, match: re.Match) -> str:
        return self.marks[match.group(0)]

    def has(self, text: str) -> bool:
        return self.mark_re is not None and self.mark_re.search(text) is not None

    def own(self) -> "_TagPlan":
        if self._own is None:
            items = tuple((tag, mark) for tag, mark in self.marks.items() if tag not in TOOL_LITERAL_TAGS)
            self._own = self if len(items) == len(self.marks) else _TagPlan(items)
        return self._own


_TAG_PLANS: "OrderedDict[tuple[tuple[str, str], ...], _TagPlan]" = OrderedDict()
_TAG_PLAN_IDS: "OrderedDict[int, tuple[dict[str, str], _TagPlan]]" = OrderedDict()
_TAG_PLANS_LOCK = threading.Lock()
_TAG_PLANS_MAX = 16


def _tag_plan(tags: dict[str, str]) -> _TagPlan:
    key = id(tags)
    with _TAG_PLANS_LOCK:
        cached = _TAG_PLAN_IDS.get(key)
        if cached is not None and cached[0] is tags:
            _TAG_PLAN_IDS.move_to_end(key)
            return cached[1]
        items = tuple(tags.items())
        plan = _TAG_PLANS.get(items)
        if plan is None:
            plan = _TagPlan(items)
            _TAG_PLANS[items] = plan
            if len(_TAG_PLANS) > _TAG_PLANS_MAX:
                _TAG_PLANS.popitem(last=False)
        else:
            _TAG_PLANS.move_to_end(items)
        _TAG_PLAN_IDS[key] = (tags, plan)
        if len(_TAG_PLAN_IDS) > _TAG_PLANS_MAX:
            _TAG_PLAN_IDS.popitem(last=False)
        return plan


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    return _tag_plan(tags).mark(text)


def _mark_deep_plan(v, plan: _TagPlan):
    if isinstance(v, str):
        return plan.mark(v)
    if isinstance(v, dict):
        return {k: x if _is_source(v, k) else _mark_deep_plan(x, plan) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep_plan(x, plan) for x in v]
    return v


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    return _mark_deep_plan(v, _tag_plan(tags))


def _is_source(item: dict, key: str) -> bool:
    """An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is
    neither scanned nor marked."""
    return key == "source" and item.get("type") in ("image", "video")


def _has_tag_plan(v, plan: _TagPlan) -> bool:
    if isinstance(v, str):
        return plan.has(v)
    if isinstance(v, dict):
        return any(_has_tag_plan(x, plan) for k, x in v.items() if not _is_source(v, k))
    if isinstance(v, list):
        return any(_has_tag_plan(x, plan) for x in v)
    return False


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    return _has_tag_plan(v, _tag_plan(tags))


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, plan: _TagPlan):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by
    exactly that pair; only the text inside is marked. None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrapped(text: str) -> bool:
        body = text.strip()
        return len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = plan.mark(text[:i - len(o)]) + o if first else ""
        tail = c + plan.mark(text[j + len(c):]) if last else ""
        return head + plan.mark(text[i:j]) + tail

    if isinstance(content, str):
        return wrap(content, True, True) if wrapped(content) else None
    if not (isinstance(content, list) and content and all(
            isinstance(x, dict) and (isinstance(x.get("text"), str) or x.get("type") == "image") for x in content)):
        return None
    texts = [x.get("text", "") for x in content]
    if not wrapped("".join(texts)) or not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split inside a part: mark it all
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] + [_mark_deep_plan(x, plan) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """(messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come
    back when there are none. An assistant message opening with a whole <think>...</think> block keeps it."""
    plan = _tag_plan(tags)
    if not _has_tag_plan(messages, plan) and not _has_tag_plan(tools, plan):
        return messages, tools, False
    out = []
    own = None
    for m in messages:
        m = dict(m)
        content = m.get("content")
        if m.get("role") == "assistant":
            if own is None:
                own = plan.own()
            mine = own
        else:
            mine = plan
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep_plan(v, mine)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, plan)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + own.mark(content[i:j]) + "</think>" +
                            own.mark(content[j + len("</think>"):]))
        out.append(m)
    return out, _mark_deep_plan(tools, plan), True


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text."""
    plan = _tag_plan(tags)
    if plan.unmark_re is None:
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in plan.unmark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = plan.unmarks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """Turn system messages after the first into user messages in place; the template allows system only first,
    and merging would change the prompt start and lose the cache."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """A list of objects from `value` (a double-encoded JSON string is decoded); None is empty, anything else a
    ValueError naming `name`."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[tuple, None]" = OrderedDict()   # orders of tool names seen, least recently used first
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """Put `tools` in the order their names were first seen, so a client that lists the same tools in another order
    keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole
    conversation). The closest remembered order that shares at least half the names decides: its tools keep its
    order and tools it lacks follow in the order sent, which moves the prefix back the least. A tool set with no such
    relative, a single tool, or duplicate names is left as sent. Based on Strata 1a62f6d."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    have = set(names)
    if len(have) != len(names):
        return tools
    with _TOOL_ORDERS_LOCK:
        best, shared = None, 0
        for order in reversed(_TOOL_ORDERS):         # most recent first, so ties go to the newest
            n = len(have.intersection(order))
            if n > shared:
                best, shared = order, n
        if best is None or shared * 2 < len(names):
            result = tuple(names)
        else:
            known = set(best)
            result = tuple([n for n in best if n in have] + [n for n in names if n not in known])
        _TOOL_ORDERS.pop(result, None)
        _TOOL_ORDERS[result] = None
        while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
            _TOOL_ORDERS.popitem(last=False)
    if list(result) == names:
        return tools
    pos = {n: k for k, n in enumerate(result)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None);
    anything else is a ValueError, no value is no tools. A tool's schema ("parameters" / "input_schema") is an object
    when it is there: a string or a list would otherwise fail on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def _order_chat_tool_results(messages: list[dict]) -> None:
    """Restore a complete, unambiguous run of tool results to its assistant's call order."""
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            call.pop("_call_id", None)


def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content"))}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template needs a mapping
                    args = json.loads(args) if args.strip() else {}
                calls.append({"function": {"name": fn.get("name"), "arguments": args or {}}, "_call_id": c.get("id")})
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    # Thinking, strongest first: off from any field (enable_thinking false, an effort of none, reasoning_budget 0),
    # then chat_template_kwargs.reasoning_effort, "reasoning_effort" or Responses-style "reasoning": {"effort": ...},
    # and last the level a reasoning_budget implies (-1: the highest, N: as Anthropic's budget_tokens)
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    template_kw = req.get("chat_template_kwargs") or {}
    kwargs = {**llama_budget(req.get("reasoning_budget")),
              **effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort"))}
    if "reasoning_effort" in template_kw:
        kwargs.update(effort_kwargs(template_kw["reasoning_effort"]))
    if "enable_thinking" in template_kw and not template_kw["enable_thinking"]:
        kwargs["enable_thinking"] = False
    if kwargs.get("enable_thinking") is False:
        kwargs = {"enable_thinking": False}
    kwargs.update(preserve_kwargs(template_kw.get("preserve_reasoning")))
    return _late_system_to_user(messages), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Pin Claude Code's per-request billing stamp to f's. The header at the start of its system prompt carries a
    `cch=` value that changes on every request and a `cc_version` 4th part that changes on every session; left alone
    they change the prompt ahead of the cached prefix. Only a header at the very start of the system text is
    touched, and only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def anthropic_to_messages(req: dict, think_unasked: bool = True) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, tools, kwargs). `think_unasked`: a request that asks nothing about
    thinking gets the template default; False renders it without thinking."""
    messages = []
    system = req.get("system")
    if system:
        system = _parts_of(system)
        messages.append({"role": "system", "content": pin_billing_stamp(system) if isinstance(system, str) else system})
    for m in _object_list(req.get("messages"), "messages"):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        parts, reasoning, calls = [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind in ("text", "input_text", None) or kind in IMAGE_PARTS or kind in VIDEO_PARTS or kind == "document":
                parts.append(block)
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": block.get("input") or {}}})
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _parts_of(block.get("content"))})
        if parts or calls or reasoning:
            out = {"role": m["role"], "content": _parts_of(parts)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not (req.get("reasoning_budget_tokens") or req.get("thinking_budget_tokens")) and not think_unasked:
        # opt-in thinking: short helper calls that ask for none would otherwise spend their tokens thinking
        kwargs["enable_thinking"] = False
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_END = "</function>"
PARAM_START = "<parameter="
FUNC_START = "<function="
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")
_JSON_ASCII = json.JSONEncoder().encode
_JSON_UNICODE = json.JSONEncoder(ensure_ascii=False).encode


def _param_end_at(text: str, start: int, final: bool = False, name: str | None = None) -> int:
    """`param_end` on `text[start:]`, with the offset it returns relative to `start`."""
    at = text.find(PARAM_END, start)
    n = len(text)
    fallback = -1
    while at >= 0:
        p = at + len(PARAM_END)
        while p < n and text[p].isspace():
            p += 1
        candidate = -1
        if text.startswith(PARAM_START, p):
            gt = text.find(">", p)
            if gt < 0:
                candidate = at if final else -2
            elif name is None or text[p + len(PARAM_START):gt].strip() != name:
                candidate = at
        elif text.startswith(FUNC_END, p):
            candidate = at
        else:
            rest = n - p
            if rest == 0 or (rest < len(PARAM_START) and PARAM_START.startswith(text[p:])) or \
                    (rest < len(FUNC_END) and FUNC_END.startswith(text[p:])):
                candidate = at if final else -2
        if candidate != -1:
            if text.find("<function=", start, at) < 0 or \
                    len(_QUOTED_OPEN.findall(text, start, at)) <= text.count(FUNC_END, start, at):
                return candidate - start if candidate >= 0 else candidate
            if fallback < 0:
                fallback = at
        at = text.find(PARAM_END, at + 1)
    # An unclosed quoted function must not hide the enclosing call at end of output.
    if fallback >= 0:
        return fallback - start if final else -2
    return -1


def param_end(text: str, final: bool = False, name: str | None = None) -> int:
    """Find a structural parameter close, keeping quoted calls and a reopened parameter inside its value.
    -1: none yet; -2: candidate awaiting more output. `final` falls back to the plain structural close."""
    return _param_end_at(text, 0, final=final, name=name)


def call_end(text: str, final: bool = False) -> int:
    """Where a call body ends: the `</tool_call>` after its own `</function>` (found via param_end); -1: incomplete.
    A body not in the call format ends at the first `</tool_call>`."""
    n = len(text)
    pos = 0
    while pos < n and text[pos].isspace():
        pos += 1
    if not text.startswith(FUNC_START, pos):
        if pos == n or (n - pos < len(FUNC_START) and FUNC_START.startswith(text[pos:])):
            return -1
        return text.find(CALL_END)
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        while pos < n and text[pos].isspace():
            pos += 1
        if text.startswith(PARAM_START, pos):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = _param_end_at(text, gt + 1, final=final, name=text[pos + len(PARAM_START):gt].strip())
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif text.startswith(FUNC_END, pos):
            q = pos + len(FUNC_END)
            while q < n and text[q].isspace():
                q += 1
            if text.startswith(CALL_END, q):
                return q
            if q == n or (n - q < len(CALL_END) and CALL_END.startswith(text[q:])):
                return -1
            return text.find(CALL_END, pos)
        else:
            rest = n - pos
            if rest == 0 or (rest < len(PARAM_START) and PARAM_START.startswith(text[pos:])) or \
                    (rest < len(FUNC_END) and FUNC_END.startswith(text[pos:])):
                return -1
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in any API's shape -> ("auto" | "none" | "required" | "named", name).
    OpenAI: "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat
    {"type": "function", "name": N} (Responses, with an optional "namespace"); Anthropic: {"type": "auto" | "any" |
    "none"} and {"type": "tool", "name": N}.  A value it does not know is a ValueError."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice, None
    elif isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool", "custom"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                space = tool_choice.get("namespace")
                return "named", f"{space}.{name}" if isinstance(space, str) and space else name
            raise ValueError("tool_choice: a named choice needs the tool's name")
    raise ValueError(f"tool_choice: unsupported value {json.dumps(tool_choice)[:120]}; use auto, none, required "
                     "(Anthropic: any) or a named tool")


def forced_call(tool_choice, tools: list[dict] | None, opening=None) -> tuple[list[dict] | None, str | None]:
    """`tool_choice` -> (the tools to offer, the text that opens the call the reply must make or None).
    "none" offers no tools.  There is no grammar: the server writes the opening itself, so the model can only go on
    with a call.  "required" / Anthropic "any": any tool (the only one is named); a named tool: that one.  A forced
    choice with no tools, or naming a tool the request lacks, is a ValueError."""
    kind, name = tool_choice_of(tool_choice)
    if kind == "none":
        return None, None
    if kind in ("auto", "none"):
        return tools, None
    names = [t.get("name") for t in tools or []]
    if kind == "required":
        if not names:
            raise ValueError("tool_choice: required needs at least one tool in the request")
        if len(names) == 1:
            name = names[0]
    elif name not in names:
        raise ValueError(f"tool_choice: the request has no tool named {name!r}")
    if opening is not None:
        return tools, opening(name)
    return tools, CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")


def _text_kinds(schema) -> tuple[bool, bool]:
    """(text, null) for a parameter schema: whether the grammar lets the model write it as raw text (type "string",
    a type list naming "string", or an anyOf/oneOf/one-branch allOf of plain strings and null), and whether null is
    one of its types."""
    if not isinstance(schema, dict):
        return False, False
    t = schema.get("type")
    if isinstance(t, str):
        return t == "string", t == "null"
    if isinstance(t, list):
        return "string" in t, "null" in t
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return False, False
    union = [schema[k] for k in ("anyOf", "oneOf", "allOf") if isinstance(schema.get(k), list)]
    if len(union) != 1 or not union[0] or ("allOf" in schema and len(union[0]) != 1):
        return False, False
    text = null = False
    for b in union[0]:
        bt = b.get("type") if isinstance(b, dict) else None
        types = bt if isinstance(bt, list) else [bt]
        if (not types or any(x not in ("string", "null") for x in types)
                or any(k in b for k in ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"))):
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return text, null


def _decode_param(value: str, schema) -> object:
    """A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None only
    where null is a type), else JSON-decoded when it parses (text when it does not)."""
    text, null = _text_kinds(schema)
    if text:
        return None if null and value.strip() == "null" else value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _deref(root: dict, schema):
    """Follows local $ref links ("#/a/b") to the schema they name; None if one does not resolve."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str):
            return schema
        if not ref.startswith("#/"):
            return None
        cur = root
        for part in ref[2:].split("/"):
            if isinstance(cur, dict):
                cur = cur.get(part)
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return None
        schema = cur
    return schema


def _union_variants(root: dict, schema, out: list, depth: int = 0) -> None:
    """The object variants of a oneOf/anyOf union, nested unions flattened."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 8:
        return
    unions = [schema[k] for k in ("oneOf", "anyOf") if isinstance(schema.get(k), list)]
    for alts in unions:
        for alt in alts:
            _union_variants(root, alt, out, depth + 1)
    if not unions and isinstance(schema.get("properties"), dict):
        out.append(schema)


def _tool_properties(tool: dict | None) -> dict:
    """A tool's parameter schemas by name. Parameters sent as a union ({"properties": {}, "oneOf": [...]}) take the
    properties of every variant, string enums united, as the tool-call grammar does."""
    params = (tool or {}).get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    if props or not isinstance(params, dict):
        return props or {}
    variants = []
    for k in ("oneOf", "anyOf"):
        for alt in params.get(k) if isinstance(params.get(k), list) else []:
            _union_variants(params, alt, variants)
    merged = {}
    for v in variants:
        for name, prop in v["properties"].items():
            value = _deref(params, prop)
            value = value if value is not None else {}
            cur = merged.get(name)
            if cur is None:
                merged[name] = value
            elif cur == value:
                continue
            elif all(isinstance(s, dict) and isinstance(s.get("enum"), list)
                     and all(isinstance(e, str) for e in s["enum"]) for s in (cur, value)):
                merged[name] = dict(cur, enum=cur["enum"] + [e for e in value["enum"] if e not in cur["enum"]])
            elif isinstance(cur, dict) and list(cur) == ["anyOf"]:
                merged[name] = {"anyOf": cur["anyOf"] + ([value] if value not in cur["anyOf"] else [])}
            else:
                merged[name] = {"anyOf": [cur, value]}
    return merged


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>...</function>` -> ToolCall. Values are JSON-decoded when the schema says non-string
    (without a schema: when they parse as JSON objects, arrays, numbers or booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")]
    rest = body[body.index(">") + 1:]
    props = _tool_properties(schema)
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        end = param_end(rest, final=True, name=pname.strip())
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _decode_param(value, props.get(pname))
    return ToolCall(name=name, arguments=args)


class OutputParser:
    """Incremental parser of model text: feed deltas, get events; a split tag is held until complete."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        self.rtail = ""              # last reasoning character sent
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: also report a call while it is written ("tool_start", "tool_args" pieces) before "tool_call"
        self.stream_tools = stream_tools
        self.fence, self.line, self.ticks = "", "", 0     # code fence, current line and backticks of the answer so far
        self._reset_scan()

    def _track(self, text: str) -> str:
        """Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, and the
        backticks of the current paragraph. Returns the text."""
        if "\n" not in text:
            self.line += text
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                self.line += part
        return text

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def _reset_scan(self):
        self.sp = 0                  # consumed part of self.buf (the call body)
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.spname = ""
        self.svstart = 0

    def _scan(self, final: bool = False) -> list[Event]:
        """Advance the streaming view of the call body."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b]
                self.scall = ToolCall(name=name, arguments={})
                self.sdeclared = _tool_properties(self.schemas.get(name))
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + _JSON_ASCII(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.spname = pname
                    text, null = _text_kinds(self.sdeclared.get(pname))
                    if text and not null:
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving: wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the leading newline is not part of the value
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                end = _param_end_at(self.buf, self.svstart, final=final, name=self.spname) \
                    if self.buf.find(PARAM_END, self.sp) >= 0 else -1
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(_JSON_ASCII(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    continue
                # an undecided </parameter> is held from its start
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(_JSON_ASCII(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = _param_end_at(self.buf, self.sp, final=final, name=self.spname)
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                args(_JSON_UNICODE(_decode_param(value, self.sdeclared.get(self.spname))))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close the JSON of a streamed call that ended without a clean </function>."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += _JSON_ASCII(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _reasoning(self, text: str) -> Event:
        """A reasoning event for text going out; remembers its last character for the quote check."""
        self.rtail = text[-1:] or self.rtail
        return Event("reasoning", text)

    def _quoted_think_end(self, i: int) -> bool | None:
        """Whether the `</think>` at self.buf[i] is the model quoting the tag while it thinks: written right after a
        quote or backtick and followed by anything but a line break. None while the character after it has not
        arrived."""
        before = self.buf[i - 1] if i else self.rtail
        if before not in ('"', "'", "`"):
            return False
        after = self.buf[i + len(THINK_END):]
        if not after:
            return None
        return after[0] not in "\r\n"

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        if not text:
            return 0
        best, last, n = 0, text[-1], len(text)
        for tag in tags:
            for k in range(min(len(tag) - 1, n), best, -1):
                if tag[k - 1] == last and text.endswith(tag[:k]):
                    best = k
                    break
        return best

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.buf:
            self.buf += delta
        else:
            self.buf = delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(self._reasoning(self.buf[:i]))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # a quoted tag is reasoning text
                    out.append(self._reasoning(self.buf[:i + len(THINK_END)]))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0     # the answer's own text starts here
            elif self.state == "content":
                if self.lead:                                   # newlines after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START)
                if i < 0:
                    # hold a partial tag and the newlines before it: a following tool call drops them
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # an opener inside a code fence or inline code is a quoted example: text, decided by the text before it
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
            else:
                i = call_end(self.buf, final=final)
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        out += self._scan(final=final)
                        out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan(final=final)
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(CALL_END):]
                name = body.strip()[len("<function="):].split(">", 1)[0]
                call = parse_tool_call(body, self.schemas.get(name))
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self) -> list[Event]:
        """End of generation: flush what is held (an unterminated call becomes content; an announced one is left
        unfinished with no "tool_call")."""
        out = self.feed("", final=True)
        if self.state == "call" and self.stream_tools and self.scall is not None:
            if self.ss == "done":               # only </tool_call> is missing
                out.append(Event("tool_call", call=self.scall))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:     # the output ends on a held tag: the thinking's end
            self.buf, self.state = "", "content"
        if self.buf:
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else CALL_START + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
