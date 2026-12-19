"""The Nemotron-Cascade dialect: ChatML (`<|im_start|>`/`<|im_end|>`), `<think>`/`</think>` reasoning, and the same
`<tool_call><function=...>` XML calls as Qwen. The template is the pack's `chat_template.jinja`."""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import MARKED, Qwen, QwenParser
from serve.util.text import IM_END


class Nemotron(Qwen):
    name = "nemotron"
    stop_texts = (IM_END, "</s>")
    reasoning_close = "\n</think>\n\n"
    effort_turn = ""
    video_pad = ""
    video_marker = ""
    marked_controls = MARKED
    # The template takes enable_thinking and truncate_history_thinking, not the efforts Qwen takes.
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs: dict) -> dict:
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out

    def template(self, source: str):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return QwenParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")
