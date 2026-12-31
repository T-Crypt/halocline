"""Mistral 5 dialect: the v15 template rendering against mistral-common expected outputs, capabilities and helpers."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.frontend import TemplateRequestError, mark_think_literals, openai_to_messages, unmark_think_literals  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.models.mistral5 import Mistral5, V15_TEMPLATE  # noqa: E402
from serve.models.qwen import Qwen  # noqa: E402

SESSION = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1", "tool_calls": [
        {"id": "123456789", "function": {"name": "F1", "arguments": {}}},
        {"id": "999999999", "function": {"name": "F2", "arguments": {}}},
    ]},
    {"role": "tool", "content": "R1", "tool_call_id": "123456789"},
    {"role": "tool", "content": "R2", "tool_call_id": "999999999"},
    {"role": "assistant", "content": "A2"},
    {"role": "user", "content": "U2"},
]
MATH_TOOL = [{"type": "function", "function": {
    "name": "math_interpreter", "description": "Get the value of an arithmetic expression.",
    "parameters": {"type": "object", "properties": {
        "expression": {"type": "string", "description": "Math expression."}}}}}]
SCHEMA = {"type": "object", "properties": {"temperature": {"type": "number"}}}
IMAGE_RUN = re.compile(r"(?:\[IMG\]|\[IMG_BREAK\])+\[IMG_END\]")


def expected_session(effort: str) -> str:
    # chat-v15-default-{high,low,max} and chat-v15-policy-high-both expected.json
    return (f'<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]'
            f'[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]'
            f'[INST]U1[/INST]A1[TOOL_CALLS]F1[ARGS]{{}}[TOOL_CALLS]F2[ARGS]{{}}</s>'
            f'[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]'
            f'A2</s>[INST]U2[/INST]')


def expected_tool_session(effort: str) -> str:
    # chat-v15-policy-high-both expected.json
    tools = ('<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS]'
             '[{"type": "function", "function": {"name": "math_interpreter", '
             '"description": "Get the value of an arithmetic expression.", '
             '"parameters": {"type": "object", "properties": {"expression": '
             '{"type": "string", "description": "Math expression."}}}}}]'
             '[/AVAILABLE_TOOLS]')
    return tools + expected_session(effort)[len('<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]'):]


class DialectRegistration(unittest.TestCase):
    def test_mistral5_is_registered_without_changing_qwen(self):
        self.assertIsInstance(dialect_for("mistral5"), Mistral5)
        self.assertIsInstance(dialect_for(None), Qwen)
        self.assertIsInstance(dialect_for("qwen35"), Qwen)
        with self.assertRaises(ValueError):
            dialect_for("mistral4")

    def test_fields(self):
        d = Mistral5()
        self.assertEqual(d.name, "mistral5")
        self.assertEqual(d.stop_texts, ("</s>",))
        self.assertEqual(d.reasoning_close, "[/THINK]")
        self.assertEqual(d.image_pad, "[IMG]")
        self.assertEqual(d.image_start, "")
        self.assertEqual(d.video_pad, "")
        self.assertEqual(d.video_marker, "")
        self.assertEqual(d.forced_opening("read"), "[TOOL_CALLS]read[ARGS]")
        self.assertEqual(d.forced_opening(None), "[TOOL_CALLS]")
        self.assertEqual(d.video_text([1.0], 2), "")
        self.assertEqual(set(d.caps), {"supports_tool_calls", "supports_parallel_tool_calls",
                                       "supports_reasoning_effort", "supports_system_role",
                                       "supports_preserve_reasoning"})
        self.assertTrue(all(isinstance(v, bool) for v in d.caps.values()))

    def test_literal_tags_hold_mistral_markers(self):
        tags = Mistral5().literal_tags([])
        for tag in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]",
                    "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[TOOL_RESULTS]"):
            self.assertIn(tag, tags, tag)
        self.assertEqual(len(set(tags.values())), len(tags))
        text = "quote [TOOL_CALLS] and [IMG_BREAK] literally"
        marked, _, changed = mark_think_literals([{"role": "user", "content": text}], None, tags)
        self.assertTrue(changed)
        self.assertNotIn("[", marked[0]["content"])
        restored, plain = unmark_think_literals(marked[0]["content"], tags)
        self.assertEqual(restored, text)
        self.assertEqual([text[a:b] for a, b in plain], ["[TOOL_CALLS]", "[IMG_BREAK]"])


class Template(unittest.TestCase):
    def setUp(self):
        self.d = Mistral5()
        self.t = self.d.template("pack template is ignored")

    def test_source_is_the_v15_template(self):
        self.assertEqual(self.t.source, V15_TEMPLATE)
        for needle in ("[SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[TOOL_CALLS]",
                       "[TOOL_RESULTS]", "[IMG]", "[THINK]", "[/THINK]"):
            self.assertIn(needle, self.t.source)

    def test_released_default_high_prefixed_final(self):
        # chat-v15-released-default-high-p15j expected.json
        want = '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]b'
        messages = [{"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b", "prefix": True}]
        self.assertEqual(self.t.render(messages), want)
        self.assertEqual(self.t.render(messages, reasoning_effort="high"), want)
        self.assertEqual(self.t.render(messages, reasoning_effort=None), want)

    def test_system_tools_thinking_and_efforts(self):
        for effort in ("high", "low", "max"):
            with self.subTest(effort=effort):
                self.assertEqual(self.t.render(SESSION, reasoning_effort=effort), expected_session(effort))
        self.assertEqual(self.t.render(SESSION, tools=MATH_TOOL, reasoning_effort="high"),
                         expected_tool_session("high"))

    def test_frontend_levels_map_to_the_template_values(self):
        for level, word in (("low", "low"), ("medium", "high"), ("high", "high"), ("max", "max"),
                            ("none", "low")):
            with self.subTest(level=level):
                self.assertEqual(self.t.render([{"role": "user", "content": "a"}], reasoning_effort=level),
                                 f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{word}"}}[/MODEL_SETTINGS]'
                                 f'[INST]a[/INST]')
        for bad in ("bogus",):
            with self.assertRaises(TemplateRequestError):
                self.t.render([{"role": "user", "content": "a"}], reasoning_effort=bad)
        with self.assertRaises(TemplateRequestError):
            # 40 is a frontend budget spelling, not a template level
            self.t.render([{"role": "user", "content": "a"}], reasoning_effort="40")

    def test_effort_level_and_template_kwargs(self):
        d = self.d
        for level, word in (("low", "low"), ("medium", "high"), ("high", "high"), ("max", "max"),
                            ("none", "low")):
            self.assertEqual(d.effort_level(level), word)
        with self.assertRaises(ValueError):
            d.effort_level(40)
        self.assertEqual(d.template_kwargs({"preserve_reasoning": True}), {"preserve_thinking": True})
        self.assertEqual(d.template_kwargs({"enable_thinking": False}),
                         {"enable_thinking": False, "reasoning_effort": "low"})
        self.assertEqual(d.template_kwargs({"enable_thinking": False, "reasoning_effort": "max"}),
                         {"enable_thinking": False, "reasoning_effort": "max"})

    def test_reasoning_effort_none_and_json_settings(self):
        # chat-v15-released-json-schema-{low,high}-p15j and chat-v15-released-json-object-p15j
        messages = [{"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b", "prefix": True}]
        rf = {"type": "json_schema", "json_schema": {"name": "weather", "schema": SCHEMA}}
        for effort in ("low", "high"):
            want = (f'<s>[MODEL_SETTINGS]{{"json_schema": {{"type": "object", "properties": '
                    f'{{"temperature": {{"type": "number"}}}}}}, "reasoning_effort": "{effort}"}}'
                    f'[/MODEL_SETTINGS][INST]a[/INST]b')
            self.assertEqual(self.t.render(messages, reasoning_effort=effort, response_format=rf), want)
        want = ('<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, '
                '"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]b')
        self.assertEqual(self.t.render(messages, reasoning_effort="high",
                                       response_format={"type": "json_object"}), want)

    def test_thinking_and_tool_results_and_images(self):
        messages = [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "answer", "reasoning_content": "why"}]
        self.assertEqual(self.t.render(messages),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
                         '[INST]hi[/INST][THINK]why[/THINK]answer</s>')
        messages = [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "why", "closed": False},
                        {"type": "text", "text": "answer"}]}]
        self.assertEqual(self.t.render(messages),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
                         '[INST]hi[/INST][THINK]whyanswer</s>')
        # chat-v15-tool-image-url expected.json with the image run collapsed to the template's [IMG]
        image_result = [{"type": "text", "text": "result"}, {"type": "image", "source": "data:image/png;base64,AA=="}]
        want = ('<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "fn", "description": "test", '
                '"parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}'
                '[/MODEL_SETTINGS][INST]Use the tool[/INST][TOOL_CALLS]fn[ARGS]{}</s>'
                '[TOOL_RESULTS][IMG]result[/TOOL_RESULTS]')
        out = self.t.render([
            {"role": "user", "content": "Use the tool"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "123", "function": {"name": "fn", "arguments": {}}}]},
            {"role": "tool", "content": image_result, "tool_call_id": "123"},
        ], tools=[{"type": "function", "function": {"name": "fn", "description": "test", "parameters": {}}}],
            reasoning_effort="high")
        self.assertEqual(out, want)
        # chat-v15-released-user-image-p15j, collapsed
        want = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
                '[INST][IMG]Describe this image.[/INST]')
        out = self.t.render([{"role": "user", "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image", "source": "data:image/png;base64,AA=="}]}], reasoning_effort="high")
        self.assertEqual(out, want)
        # the expected fixtures keep [IMG_BREAK]/[IMG_END] only where the tokenizer expands the image
        fixture = '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][IMG][IMG_END]Describe this image.[/INST]'
        self.assertEqual(IMAGE_RUN.sub("[IMG]", fixture), want)

    def test_preserve_thinking_false_drops_earlier_turns_thinking(self):
        messages = [{"role": "user", "content": "first"},
                    {"role": "assistant", "content": "one", "reasoning_content": "THOUGHT-ONE"},
                    {"role": "user", "content": "second"}]
        self.assertIn("THOUGHT-ONE", self.t.render(messages, preserve_thinking=True))
        self.assertNotIn("THOUGHT-ONE", self.t.render(messages, preserve_thinking=False))
        self.assertNotIn("THOUGHT-ONE", self.t.render(messages, preserve_reasoning=False))

    def test_enable_thinking_false_renders_low_with_an_empty_thinking_block(self):
        self.assertEqual(self.t.render([{"role": "user", "content": "a"}], enable_thinking=False),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                         '[INST]a[/INST][THINK][/THINK]')

    def test_non_thinking_history_matches_the_empty_thinking_block(self):
        messages = [{"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"}]
        self.assertEqual(self.t.render(messages, enable_thinking=False),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                         '[INST]u1[/INST][THINK][/THINK]a1</s>[INST]u2[/INST][THINK][/THINK]')
        messages[1]["reasoning_content"] = "why"
        self.assertEqual(self.t.render(messages, enable_thinking=False),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                         '[INST]u1[/INST][THINK]why[/THINK]a1</s>[INST]u2[/INST][THINK][/THINK]')

    def test_non_thinking_covers_tool_history_and_assistant_prefix(self):
        messages = [{"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "123", "type": "function", "function": {"name": "fn", "arguments": {}}}]},
                    {"role": "tool", "tool_call_id": "123", "content": "42"}]
        self.assertEqual(self.t.render(messages, enable_thinking=False),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                         '[INST]go[/INST][THINK][/THINK][TOOL_CALLS]fn[ARGS]{}'
                         '</s>[TOOL_RESULTS]42[/TOOL_RESULTS][THINK][/THINK]')
        prefix = [{"role": "user", "content": "a"},
                  {"role": "assistant", "content": "b", "prefix": True}]
        want = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                '[INST]a[/INST][THINK][/THINK]b')
        self.assertEqual(self.t.render(prefix, enable_thinking=False), want)
        self.assertEqual(self.t.render(prefix, enable_thinking=False, add_generation_prompt=False), want)

    def test_non_thinking_without_the_generation_prompt_has_no_trailing_block(self):
        self.assertEqual(self.t.render([{"role": "user", "content": "a"}], enable_thinking=False,
                                       add_generation_prompt=False),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]a[/INST]')

    def test_normalized_openai_messages_restore_tool_ids_and_wrapped_tools(self):
        req = {"messages": [
            {"role": "system", "content": "S"}, {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1", "tool_calls": [
                {"id": "123456789", "type": "function", "function": {"name": "F1", "arguments": "{}"}},
                {"id": "999999999", "type": "function", "function": {"name": "F2", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "123456789", "content": "R1"},
            {"role": "tool", "tool_call_id": "999999999", "content": "R2"},
            {"role": "assistant", "content": "A2"}, {"role": "user", "content": "U2"}],
            "tools": MATH_TOOL,
            "reasoning_effort": "high"}
        messages, tools, kwargs = openai_to_messages(req)
        out = self.t.render(messages, tools=tools, **kwargs)
        self.assertEqual(out, expected_tool_session("high"))
        # reversed results without ids after normalization still follow call order
        req["messages"][3], req["messages"][4] = req["messages"][4], req["messages"][3]
        messages, tools, kwargs = openai_to_messages(req)
        self.assertEqual(self.t.render(messages, tools=tools, **kwargs), expected_tool_session("high"))


class NonThinkingService(unittest.TestCase):
    def test_reasoning_effort_none_sends_special_empty_thinking_tokens(self):
        import threading

        from serve.engine.mock import MockEngine
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        class Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"]

        tok = Tok()
        svc = Service(MockEngine(tok, "Title</s>", max_context=4096), tok, Mistral5().template(None),
                      dialect=Mistral5())
        messages, tools, kwargs = openai_to_messages({
            "messages": [{"role": "user", "content": "name it"}], "reasoning_effort": "none"})
        self.assertEqual(kwargs, {"enable_thinking": False})
        ids, thinking, max_new = svc.prepare(messages, tools, kwargs, max_new=32)
        self.assertFalse(thinking)
        self.assertEqual(max_new, 32)
        self.assertEqual(ids[-2:], [tok.encode("[THINK]", parse_special=True)[0],
                                    tok.encode("[/THINK]", parse_special=True)[0]])
        self.assertTrue(tok.decode(ids).endswith("[INST]name it[/INST][THINK][/THINK]"))
        events = list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        self.assertEqual("".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content"),
                         "Title")
        self.assertFalse(any(ev.kind == "reasoning" for kind, ev in events if kind == "event"))


class Mistral5ImageExpansion(unittest.TestCase):
    def test_in_engine_vision_and_image_grid(self):
        from serve.engine.vision import ImageTokens
        from serve.service import Service
        d = Mistral5()
        self.assertTrue(d.in_engine_vision)

        class Tok:
            def encode(self, text, parse_special=True):
                return [{"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13}.get(text, 99)]

        svc = Service.__new__(Service)
        svc.tok, svc.dialect = Tok(), d
        # one template [IMG] marker -> 3x2 grid: three pads + break, three pads + end
        out = Service._expand_images(svc, [5, 10, 6], [ImageTokens(6, 3, 2)])
        self.assertEqual(out, [5, 10, 10, 10, 12, 10, 10, 10, 13, 6])
        # plain integer count keeps the contiguous pad expansion for old paths
        out = Service._expand_images(svc, [5, 10, 6], [4])
        self.assertEqual(out, [5, 10, 10, 10, 10, 6])
        with self.assertRaises(ValueError):
            Service._expand_images(svc, [5, 10, 6], [ImageTokens(6, 3, 2), ImageTokens(6, 3, 2)])

    def test_shared_expansion_keeps_qwen_contiguous(self):
        from serve.service import Service
        q = Qwen()

        class Tok:
            def encode(self, text, parse_special=True):
                return [{"<|vision_start|>": 151652, "<|image_pad|>": 151655}.get(text, 99)]

        svc = Service.__new__(Service)
        svc.tok, svc.dialect = Tok(), q
        # Qwen uses <|vision_start|> before the pad and only a total count: one contiguous pad run
        out = Service._expand_images(svc, [7, 151652, 151655, 8], [3])
        self.assertEqual(out, [7, 151652, 151655, 151655, 151655, 8])
        self.assertFalse(getattr(q, "in_engine_vision", False))

if __name__ == "__main__":
    unittest.main()
