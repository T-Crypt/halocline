"""The Qwen dialect, every Qwen model's (the MoE Flash-Next and the dense hybrids): the model's Jinja chat template and
`<tool_call><function=...>` calls."""
from __future__ import annotations

import json

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END

# the control tokens the model's reference parser splits a reply on, by id; the parser reads them as their marks
MARKED = ("<think>", "</think>", "<tool_call>", "</tool_call>")
MARK = {tag: frontend.LITERAL_TAGS[tag] for tag in MARKED}
TAG_OF = {mark: tag for tag, mark in MARK.items()}


def _as_text(v):
    """`v` (a string, or the JSON of one, or a call's arguments) with each mark back as its tag's text."""
    if isinstance(v, str):
        for mark, tag in TAG_OF.items():
            if mark in v:
                v = v.replace(mark, tag)
            escaped = json.dumps(mark)[1:-1]
            if escaped in v:
                v = v.replace(escaped, tag)
        return v
    if isinstance(v, dict):
        return {_as_text(k): _as_text(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_as_text(x) for x in v]
    return v


def _event_text(e: frontend.Event) -> frontend.Event:
    """The event as the client reads it: a control token the reply holds as text (a `<tool_call>` inside the thinking, a
    call that does not parse) is its tag's text."""
    if e.call is not None:
        e.call.name, e.call.arguments = _as_text(e.call.name), _as_text(e.call.arguments)
    if e.text:
        e.text = _as_text(e.text)
    return e


class QwenParser(frontend.OutputParser):
    """The reply as the model's reference parser reads it, by control token: reasoning ends at the `</think>` token, the
    answer and the text before a call are taken as written, and a call opens at the `<tool_call>` token and ends at the
    next `</tool_call>` token. The same characters written as ordinary text are text (a bare `<function=` too). Fed the
    Detokenizer's marks for those tokens (Qwen.marked_controls)."""
    call_in_reasoning = True
    by_id = True
    think_close, call_open, call_close = MARK["</think>"], MARK["<tool_call>"], MARK["</tool_call>"]

    def feed(self, delta: str, *, final: bool = False) -> list[frontend.Event]:
        return [_event_text(e) for e in super().feed(delta, final=final)]

    def finish(self, capped: bool = False) -> list[frontend.Event]:
        return [_event_text(e) for e in super().finish(capped=capped)]


class Qwen(Dialect):
    name = "qwen"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"
    video_pad = "<|video_pad|>"
    video_marker = "<|vision_start|><|video_pad|><|vision_end|>"
    marked_controls = MARKED
    # chat_template.jinja: tools and several calls per turn, the efforts xhigh/medium/low, a leading system turn,
    # and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return QwenParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        # Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t seconds>", then the
        # group's pads between its own start and end
        return "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")
