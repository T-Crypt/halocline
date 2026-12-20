"""Parity and large-stream tests for the stream collectors and the Responses assembler."""
from __future__ import annotations

import json
import unittest
from unittest import mock

from serve.api import logprobs
from serve.api.anthropic import anthropic_collect
from serve.api.openai import openai_collect
from serve.api.responses import Assembler
from serve.frontend import Event, ToolCall


def _canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=False)


def _lp(token: str, value: float = -0.25) -> dict:
    return {"token": token, "logprob": value, "bytes": list(token.encode("utf-8")), "top_logprobs": []}


def _msg_start(mid: str = "msg_1") -> tuple:
    return ("message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": "m", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 4, "output_tokens": 0}}})


class AnthropicCollectTests(unittest.TestCase):
    def test_large_stream_joins_text_thinking_tool_json_and_logprobs_once(self):
        thinking_n, text_n, json_n = 3_000, 3_000, 4_000
        events = [
            ("message_start", {"type": "message_start", "message": {
                "id": "msg_big", "type": "message", "role": "assistant", "model": "m", "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "thinking", "thinking": "pre:", "signature": "sig"}}),
        ]
        for _ in range(thinking_n):
            events.append(("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                   "delta": {"type": "thinking_delta", "thinking": "t"},
                                                   "logprobs": [_lp("t")]}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 0}))
        events.append(("content_block_start", {"type": "content_block_start", "index": 1,
                                               "content_block": {"type": "text", "text": ""}}))
        for _ in range(text_n):
            events.append(("content_block_delta", {"type": "content_block_delta", "index": 1,
                                                   "delta": {"type": "text_delta", "text": "c"},
                                                   "logprobs": [_lp("c")]}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 1}))
        events.append(("content_block_start", {
            "type": "content_block_start", "index": 2,
            "content_block": {"type": "tool_use", "id": "tool_0", "name": "write", "input": {}}}))
        json_pieces = ['{"s":"'] + ["a"] * (json_n - 2) + ['"}']
        for piece in json_pieces:
            events.append(("content_block_delta", {"type": "content_block_delta", "index": 2,
                                                   "delta": {"type": "input_json_delta", "partial_json": piece},
                                                   "logprobs": [_lp("j")]}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 2}))
        events.append(("message_delta", {"type": "message_delta",
                                         "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                                         "usage": {"output_tokens": 10000},
                                         "logprobs": {"content": [_lp("endc")],
                                                      "reasoning_content": [_lp("endr")],
                                                      "tool_calls": [{"index": 0, "content": [_lp("endt")]}]}}))
        self.assertEqual(thinking_n + text_n + json_n, 10_000)
        msg = anthropic_collect(iter(events))
        expected = {
            "id": "msg_big", "type": "message", "role": "assistant", "model": "m",
            "content": [
                {"type": "thinking", "thinking": "pre:" + "t" * thinking_n, "signature": "sig"},
                {"type": "text", "text": "c" * text_n},
                {"type": "tool_use", "id": "tool_0", "name": "write", "input": {"s": "a" * (json_n - 2)}},
            ],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 10000},
            "logprobs": {
                "content": [_lp("c")] * text_n + [_lp("endc")],
                "reasoning_content": [_lp("t")] * thinking_n + [_lp("endr")],
                "tool_calls": [{"index": 0, "content": [_lp("j")] * json_n + [_lp("endt")]}],
            },
        }
        self.assertEqual(_canonical(msg), _canonical(expected))

    def test_partial_json_empty_invalid_and_cut_off_blocks(self):
        events = [
            _msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "noop", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": ""}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("content_block_start", {"type": "content_block_start", "index": 1,
                                     "content_block": {"type": "tool_use", "id": "t1", "name": "bad", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"broken'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            ("content_block_start", {"type": "content_block_start", "index": 2,
                                     "content_block": {"type": "tool_use", "id": "t2", "name": "ok", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"k":'}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                     "delta": {"type": "input_json_delta", "partial_json": '"v"}'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 5}}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(msg["content"], [
            {"type": "tool_use", "id": "t0", "name": "noop", "input": {}},
            {"type": "tool_use", "id": "t2", "name": "ok", "input": {"k": "v"}},
        ])
        self.assertEqual((msg["stop_reason"], msg["usage"]["output_tokens"]), ("end_turn", 5))

        # A call whose JSON never closed before the stream ended has no input to give.
        unclosed = [
            _msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "f", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"a": 1}'}}),
        ]
        self.assertEqual(anthropic_collect(unclosed)["content"], [])

    def test_unclosed_text_and_thinking_keep_initial_values(self):
        events = [
            _msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "thinking", "thinking": "pre:", "signature": "sig1"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": "a"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": "b"}}),
            ("content_block_start", {"type": "content_block_start", "index": 1,
                                     "content_block": {"type": "text", "text": "hello "}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                     "delta": {"type": "text_delta", "text": "world"}}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(msg["content"], [
            {"type": "thinking", "thinking": "pre:ab", "signature": "sig1"},
            {"type": "text", "text": "hello world"},
        ])

    def test_message_delta_without_start_and_empty_logprobs(self):
        events = [
            None,
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "f", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": "{}"},
                                     "logprobs": []}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                               "usage": {"output_tokens": 1}}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(msg, {
            "id": "", "type": "message", "role": "assistant", "model": "",
            "content": [{"type": "tool_use", "id": "t0", "name": "f", "input": {}}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 1},
            "logprobs": {"content": [], "tool_calls": [{"index": 0, "content": []}]},
        })


class OpenAICollectTests(unittest.TestCase):
    @staticmethod
    def _chunk(delta: dict, finish: str | None = None, *, logprobs_part_obj=None, usage=..., timings=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        if logprobs_part_obj is not None:
            choice["logprobs"] = logprobs_part_obj
        out = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 123, "model": "m",
               "choices": [choice]}
        if usage is not ...:
            out["usage"] = usage
        if timings is not None:
            out["timings"] = timings
        return out

    def test_large_stream_content_reasoning_and_arguments(self):
        text_n, reasoning_n, arg_n = 4_000, 4_000, 2_000
        chunks = [None, self._chunk({"role": "assistant", "content": ""})]
        for _ in range(reasoning_n):
            chunks.append(self._chunk({"reasoning_content": "r"},
                                      logprobs_part_obj={"content": [], "reasoning_content": [_lp("r")]}))
        for _ in range(text_n):
            chunks.append(self._chunk({"content": "c"}, logprobs_part_obj={"content": [_lp("c")]}))
        chunks.append(self._chunk({"tool_calls": [{"index": 1, "id": "call_1", "type": "function",
                                                   "function": {"name": "second", "arguments": ""}}]}))
        chunks.append(self._chunk({"tool_calls": [{"index": 0, "id": "call_0", "type": "function",
                                                   "function": {"name": "first", "arguments": '{"k":"'}}]}))
        for _ in range(arg_n - 2):
            chunks.append(self._chunk({"tool_calls": [{"index": 0, "function": {"arguments": "a"}}]},
                                      logprobs_part_obj={"content": [],
                                                         "tool_calls": [{"index": 0, "content": [_lp("a")]}]}))
        chunks.append(self._chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}))
        chunks.append(self._chunk({}, "tool_calls",
                                  usage={"prompt_tokens": 5, "completion_tokens": 10000, "total_tokens": 10005},
                                  timings={"predicted_n": 10000}))
        self.assertEqual(reasoning_n + text_n + arg_n, 10_000)
        out = openai_collect(iter(chunks))
        expected = {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 123, "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": "c" * text_n, "reasoning_content": "r" * reasoning_n,
                    "tool_calls": [
                        {"id": "call_0", "type": "function",
                         "function": {"name": "first", "arguments": '{"k":"' + "a" * (arg_n - 2) + '"}'}},
                        {"id": "call_1", "type": "function",
                         "function": {"name": "second", "arguments": ""}},
                    ],
                },
                "finish_reason": "tool_calls",
                "logprobs": {
                    "content": [_lp("c")] * text_n,
                    "reasoning_content": [_lp("r")] * reasoning_n,
                    "tool_calls": [{"index": 0, "content": [_lp("a")] * (arg_n - 2)}],
                },
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10000, "total_tokens": 10005},
            "timings": {"predicted_n": 10000},
        }
        self.assertEqual(_canonical(out), _canonical(expected))

    def test_out_of_order_split_calls_and_cut_off_filter(self):
        chunks = [
            None,
            self._chunk({"role": "assistant", "content": ""}),
            self._chunk({"reasoning_content": "plan "},
                        logprobs_part_obj={"content": [], "reasoning_content": [_lp("plan")]}),
            self._chunk({"reasoning_content": "now"}),
            self._chunk({"content": "hi "}, logprobs_part_obj={"content": [_lp("hi")]}),
            self._chunk({"content": "there"}),
            self._chunk({"tool_calls": [{"index": 1, "id": "call_1", "type": "function",
                                         "function": {"name": "sec", "arguments": '{"b":'}}]},
                        logprobs_part_obj={"content": [], "tool_calls": [{"index": 1, "content": [_lp("1a")]}]}),
            self._chunk({"tool_calls": [{"index": 0, "id": "call_0", "type": "function",
                                         "function": {"name": "first", "arguments": '{"a": 1'}}]}),
            self._chunk({"tool_calls": [{"index": 1, "id": "", "function": {"name": "ond", "arguments": " 2}"}},
                                        {"index": 0, "function": {"arguments": "}"}}]},
                        logprobs_part_obj={"content": [], "tool_calls": [{"index": 1, "content": [_lp("1b")]}]}),
            self._chunk({}, "tool_calls",
                        usage={"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
                        timings={"predicted_n": 9}),
        ]
        out = openai_collect(iter(chunks))
        expected = {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 123, "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": "hi there", "reasoning_content": "plan now",
                    "tool_calls": [
                        {"id": "call_0", "type": "function",
                         "function": {"name": "first", "arguments": '{"a": 1}'}},
                        {"id": "call_1", "type": "function",
                         "function": {"name": "second", "arguments": '{"b": 2}'}},
                    ],
                },
                "finish_reason": "tool_calls",
                "logprobs": {
                    "content": [_lp("hi")], "reasoning_content": [_lp("plan")],
                    "tool_calls": [{"index": 1, "content": [_lp("1a"), _lp("1b")]}],
                },
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
            "timings": {"predicted_n": 9},
        }
        self.assertEqual(_canonical(out), _canonical(expected))

        # Without a tool_calls finish, calls whose arguments do not parse are left out.
        cut = [
            self._chunk({"role": "assistant", "content": ""}),
            self._chunk({"tool_calls": [{"index": 0, "id": "c0", "function": {"name": "ok", "arguments": '{"x": 1}'}}]}),
            self._chunk({"tool_calls": [{"index": 1, "id": "c1", "function": {"name": "cut",
                                                                              "arguments": '{"y":'}}]}),
            self._chunk({}, "stop", usage=None),
        ]
        out = openai_collect(cut)
        self.assertEqual(out, {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 123, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c0", "type": "function", "function": {"name": "ok", "arguments": '{"x": 1}'}}]},
                "finish_reason": "stop",
            }],
            "usage": None,
        })

    def test_empty_and_heartbeat_streams(self):
        expected = {
            "id": "", "object": "chat.completion", "created": 0, "model": "",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        self.assertEqual(_canonical(openai_collect([])), _canonical(expected))
        self.assertEqual(_canonical(openai_collect([None, None])), _canonical(expected))


class ResponsesAssemblerTests(unittest.TestCase):
    def test_large_deltas_buffer_text_and_logprobs_per_item(self):
        n = 5_000
        with mock.patch("serve.api.responses.new_id", side_effect=["rs_1", "msg_1"]), \
                mock.patch("serve.api.responses.time.time", return_value=1000):
            asm = Assembler({"top_logprobs": 2}, "m", 3, {}, False, rid="resp_1")
            events = asm.start()
            for _ in range(n):
                events += asm.feed(Event("reasoning", "r"))
            for _ in range(n):
                asm.logprob("content", _lp("c"))
                events += asm.feed(Event("content", "c"))
            events += asm.finish({"finish": "stop", "completion_tokens": 2 * n})
        deltas_r = [e for e in events if e["type"] == "response.reasoning_text.delta"]
        deltas_c = [e for e in events if e["type"] == "response.output_text.delta"]
        self.assertEqual((len(deltas_r), len(deltas_c)), (n, n))
        self.assertEqual([e["logprobs"] for e in deltas_c[:2]], [[_lp("c")], [_lp("c")]])
        self.assertEqual(deltas_r[0]["delta"], "r")
        done = events[-1]
        self.assertEqual(done["type"], "response.completed")
        response = done["response"]
        output = response["output"]
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0]["content"][0]["text"], "r" * n)
        self.assertEqual(output[1]["content"][0]["text"], "c" * n)
        self.assertEqual(output[1]["content"][0]["logprobs"], [_lp("c")] * n)
        self.assertEqual(response["usage"]["output_tokens"], 2 * n)
        self.assertEqual(response["usage"]["total_tokens"], 3 + 2 * n)
        self.assertEqual((response["status"], response["completed_at"]), ("completed", 1000))

    def test_snapshot_materializes_open_item_without_losing_or_repeating_text(self):
        with mock.patch("serve.api.responses.new_id", side_effect=lambda p: f"{p}_1"):
            asm = Assembler({}, "m", 3, {}, False, rid="resp_1")
            asm.feed(Event("content", "he"))
            asm.feed(Event("content", "llo"))
            snap = asm.snapshot()
            self.assertEqual(snap["output"][0]["content"][0]["text"], "hello")
            asm.feed(Event("content", "!"))
            events = asm.finish({"finish": "stop", "completion_tokens": 6})
            final = events[-1]["response"]
            self.assertEqual(final["output"][0]["content"][0]["text"], "hello!")
            done = [e for e in events if e["type"] == "response.output_item.done"][0]
            self.assertEqual(done["item"]["content"][0]["text"], "hello!")

    def test_custom_tool_and_cut_off_function_call(self):
        names = {"apply_patch": (None, "apply_patch", "custom"), "run": (None, "run", "function")}
        call = ToolCall("apply_patch", {"input": "*** Begin Patch"}, id="call_c")
        with mock.patch("serve.api.responses.new_id", side_effect=["ctc_1", "fc_1"]):
            asm = Assembler({logprobs.REQUEST_KEY: 0}, "m", 3, names, False, rid="resp_1")
            events = asm.start()
            asm.logprob("tool", _lp("c1"), 0)
            events += asm.feed(Event("tool_start", call=call))
            events += asm.feed(Event("tool_args", "ignored", call=call))
            events += asm.feed(Event("tool_call", call=call))
            cut = ToolCall("run", {}, id="call_r")
            asm.logprob("tool", _lp("r1"), 1)
            events += asm.feed(Event("tool_start", call=cut))
            events += asm.feed(Event("tool_args", '{"k":', call=cut))
            asm.logprob("tool", _lp("r2"), 1)
            events += asm.feed(Event("tool_args", "1}", call=cut))
            events += asm.finish({"finish": "length", "completion_tokens": 5})
        final = events[-1]["response"]
        self.assertEqual(final["status"], "incomplete")
        custom, fn = final["output"]
        self.assertEqual(custom["type"], "custom_tool_call")
        self.assertEqual((custom["call_id"], custom["name"], custom["input"], custom["status"]),
                         ("call_c", "apply_patch", "*** Begin Patch", "completed"))
        self.assertEqual(fn["type"], "function_call")
        self.assertEqual((fn["call_id"], fn["arguments"], fn["status"]),
                         ("call_r", '{"k":1}', "incomplete"))
        self.assertEqual([x["token"] for x in fn["logprobs"]], ["r1", "r2"])
        custom_delta = [e for e in events if e["type"] == "response.custom_tool_call_input.delta"]
        self.assertEqual([e["delta"] for e in custom_delta], ["*** Begin Patch"])
        fn_deltas = [e for e in events if e["type"] == "response.function_call_arguments.delta"]
        self.assertEqual([(e["delta"], [x["token"] for x in e.get("logprobs", [])]) for e in fn_deltas],
                         [('{"k":', ["r1"]), ("1}", ["r2"])])


if __name__ == "__main__":
    unittest.main()
