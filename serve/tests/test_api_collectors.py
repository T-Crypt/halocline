"""API collectors: many small chunks accumulate in lists and join once, with identical outputs."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.anthropic import anthropic_collect  # noqa: E402
from serve.api.logprobs import logprobs_part  # noqa: E402
from serve.api.openai import openai_collect  # noqa: E402
from serve.api.responses import Assembler  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402


def lp(token):
    return {"token": token, "logprob": -0.5, "bytes": list(token.encode()), "top_logprobs": []}


class OpenAICollectManyChunks(unittest.TestCase):
    def test_many_small_chunks_exact_output(self):
        a0 = json.dumps({"path": "dir/" + "x" * 300, "nested": {"ok": True}})
        a1 = json.dumps({"n": 12345, "list": [1, 2, 3]})
        states = [
            {"id": "call0", "names": ["f", "n"], "occ": 0, "pieces": [a0[i:i + 11] for i in range(0, len(a0), 11)],
             "pos": 0, "got": []},
            {"id": "call1", "names": ["g", "n"], "occ": 0, "pieces": [a1[i:i + 5] for i in range(0, len(a1), 5)],
             "pos": 0, "got": []},
        ]
        chunks, content, reasoning = [], [], []
        lp_content, lp_reasoning, lp_tools = [], [], {}
        for i in range(200):
            delta = {}
            c = f"c{i},"
            content.append(c)
            delta["content"] = c
            if i % 2 == 0:
                r = f"r{i};"
                reasoning.append(r)
                delta["reasoning_content"] = r
            if i % 3 == 0:
                idx = (i // 3) % 2
                st = states[idx]
                tc = {"index": idx, "function": {}}
                if st["occ"] < len(st["names"]):
                    tc["function"]["name"] = st["names"][st["occ"]]
                if st["occ"] == 0:
                    tc["id"] = st["id"]
                st["occ"] += 1
                if st["pos"] < len(st["pieces"]):
                    piece = st["pieces"][st["pos"]]
                    st["pos"] += 1
                else:
                    piece = ""
                st["got"].append(piece)
                tc["function"]["arguments"] = piece
                delta["tool_calls"] = [tc]
            chunk = {"id": "c", "object": "chat.completion.chunk", "created": 7, "model": "m",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            if i % 5 == 0:
                part = {"content": []}
                if i % 10 == 0:
                    entry = lp(f"lc{i}")
                    part["content"].append(entry)
                    lp_content.append(entry)
                    if i % 20 == 0:
                        entry2 = lp(f"lc{i}b")
                        part["content"].append(entry2)
                        lp_content.append(entry2)
                if i % 7 == 0:
                    entry = lp(f"lr{i}")
                    part["reasoning_content"] = [entry]
                    lp_reasoning.append(entry)
                if i % 9 == 0:
                    entry = lp(f"lt{i}")
                    t = {"index": i % 2, "content": [entry]}
                    part["tool_calls"] = [t]
                    lp_tools.setdefault(t["index"], []).extend(t["content"])
                chunk["choices"][0]["logprobs"] = part
            chunks.append(chunk)
            if i % 11 == 0:
                chunks.append(None)
        chunks.append({"id": "c", "object": "chat.completion.chunk", "created": 7, "model": "m",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                       "timings": {"tps": 1.5}})
        self.assertEqual(states[0]["pos"], len(states[0]["pieces"]))
        self.assertEqual(states[1]["pos"], len(states[1]["pieces"]))
        got = openai_collect(iter(chunks))
        expected = {
            "id": "c", "object": "chat.completion", "created": 7, "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning),
                    "tool_calls": [
                        {"id": "call0", "type": "function",
                         "function": {"name": "fn", "arguments": a0}},
                        {"id": "call1", "type": "function",
                         "function": {"name": "gn", "arguments": a1}},
                    ]},
                "finish_reason": "tool_calls",
                "logprobs": logprobs_part(lp_content, lp_reasoning, lp_tools)}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            "timings": {"tps": 1.5}}
        self.assertEqual(got, expected)

    def test_many_tool_call_argument_pieces_stop_filtering(self):
        valid = json.dumps({"a": 1, "text": "x" * 200})
        invalid = '{"a": ' + "1" * 100
        chunks = []
        for i, ch in enumerate(valid):
            tc = {"index": 0, "function": {"arguments": ch}}
            if i == 0:
                tc["id"] = "v"
                tc["function"]["name"] = "o"
            elif i == 1:
                tc["function"]["name"] = "k"
            chunks.append({"id": "c", "created": 1, "model": "m",
                           "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": None}]})
        for i, ch in enumerate(invalid):
            tc = {"index": 1, "function": {"arguments": ch}}
            if i == 0:
                tc["id"] = "bad"
                tc["function"]["name"] = "bad"
            chunks.append(None if i == 5 else {"id": "c", "created": 1, "model": "m",
                                               "choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                                            "finish_reason": None}]})
        chunks.append({"id": "c", "created": 1, "model": "m",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {}})
        msg = openai_collect(iter(chunks))["choices"][0]["message"]
        self.assertEqual(msg["content"], None)
        self.assertEqual(msg["tool_calls"], [
            {"id": "v", "type": "function", "function": {"name": "ok", "arguments": valid}}])

    def test_empty_logprobs_part_still_marks_the_choice(self):
        chunks = [{"id": "c", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": None,
                                "logprobs": logprobs_part([], [], {})}]},
                  {"id": "c", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {}}]
        out = openai_collect(iter(chunks))
        self.assertEqual(out["choices"][0]["logprobs"], {"content": []})


class AnthropicCollectManyChunks(unittest.TestCase):
    def test_many_small_chunks_exact_output(self):
        thinking = [f"t{i}." for i in range(150)]
        text = [f"c{i}." for i in range(150)]
        args_obj = {"path": "dir/" + "x" * 400, "text": 'a}b] "c" \\\n'}
        args_text = json.dumps(args_obj)
        args_pieces = [args_text[i:i + 4] for i in range(0, len(args_text), 4)]
        bad_pieces = ['{"x": "'] + ["a"] * 40
        msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
               "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0}}
        events = [None, ("message_start", {"type": "message_start", "message": msg})]
        events.append(("content_block_start", {"type": "content_block_start", "index": 0,
                                               "content_block": {"type": "thinking", "thinking": "",
                                                                 "signature": ""}}))
        events += [("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "thinking_delta", "thinking": p}})
                   for p in thinking]
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 0}))
        events.append(("content_block_start", {"type": "content_block_start", "index": 1,
                                               "content_block": {"type": "text", "text": ""}}))
        events += [("content_block_delta", {"type": "content_block_delta", "index": 1,
                                            "delta": {"type": "text_delta", "text": p}})
                   for p in text]
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 1}))
        events.append(("content_block_start", {"type": "content_block_start", "index": 2,
                                               "content_block": {"type": "tool_use", "id": "t1", "name": "f",
                                                                 "input": {}}}))
        events += [("content_block_delta", {"type": "content_block_delta", "index": 2,
                                            "delta": {"type": "input_json_delta", "partial_json": p}})
                   for p in args_pieces]
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 2}))
        events.append(("content_block_start", {"type": "content_block_start", "index": 3,
                                               "content_block": {"type": "tool_use", "id": "t2", "name": "g",
                                                                 "input": {}}}))
        events += [("content_block_delta", {"type": "content_block_delta", "index": 3,
                                            "delta": {"type": "input_json_delta", "partial_json": p}})
                   for p in bad_pieces]
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 3}))
        events.append(("content_block_start", {"type": "content_block_start", "index": 4,
                                               "content_block": {"type": "tool_use", "id": "t3", "name": "h",
                                                                 "input": {}}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": 4}))
        events += [("message_delta", {"type": "message_delta",
                                      "delta": {"stop_reason": "tool_use", "stop_sequence": "END"},
                                      "usage": {"input_tokens": 3, "cache_read_input_tokens": 1,
                                                "output_tokens": 42}}),
                   ("message_stop", {"type": "message_stop"})]
        got = anthropic_collect(iter(events))
        expected = {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [
                {"type": "thinking", "thinking": "".join(thinking), "signature": ""},
                {"type": "text", "text": "".join(text)},
                {"type": "tool_use", "id": "t1", "name": "f", "input": args_obj},
                {"type": "tool_use", "id": "t3", "name": "h", "input": {}}],
            "stop_reason": "tool_use", "stop_sequence": "END",
            "usage": {"input_tokens": 3, "output_tokens": 42, "cache_read_input_tokens": 1}}
        self.assertEqual(got, expected)

    def test_unclosed_blocks_join_at_finish(self):
        thinking = ["a", "b", "c"]
        partial = ['{"x": ', '"', "abc", '"', "}"]
        msg = {"id": "msg_2", "type": "message", "role": "assistant", "model": "m", "content": [],
               "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}
        events = [("message_start", {"type": "message_start", "message": msg}),
                  ("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "thinking", "thinking": "",
                                                             "signature": ""}})]
        events += [("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "thinking_delta", "thinking": p}})
                   for p in thinking]
        events += [("content_block_start", {"type": "content_block_start", "index": 1,
                                            "content_block": {"type": "tool_use", "id": "t1", "name": "f",
                                                              "input": {}}}),
                   *[("content_block_delta", {"type": "content_block_delta", "index": 1,
                                              "delta": {"type": "input_json_delta", "partial_json": p}})
                     for p in partial]]
        got = anthropic_collect(iter(events))
        expected = {
            "id": "msg_2", "type": "message", "role": "assistant", "model": "m",
            "content": [
                {"type": "thinking", "thinking": "abc", "signature": ""},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {}, "_json": "".join(partial)}],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0}}
        self.assertEqual(got, expected)


class ResponsesAssemblerManyChunks(unittest.TestCase):
    def test_many_small_chunks_deltas_polling_and_done(self):
        asm = Assembler({}, "m", 5, {}, False)
        events = list(asm.start())

        def poll(item_index, item_type, expected):
            event = asm.in_progress()
            events.append(event)
            self.assertEqual(event["type"], "response.in_progress")
            item = event["response"]["output"][item_index]
            self.assertEqual((item["type"], item["status"]), (item_type, "in_progress"))
            if item_type == "function_call":
                self.assertEqual(item["arguments"], expected)
            else:
                self.assertEqual(item["content"][0]["text"], expected)

        reasoning_pieces = [f"r{i}" for i in range(120)]
        for i, piece in enumerate(reasoning_pieces, 1):
            events += asm.feed(Event("reasoning", piece))
            if i in (1, 29, 60):
                poll(0, "reasoning", "".join(reasoning_pieces[:i]))

        content_pieces = [f"c{i}" for i in range(120)]
        for i, piece in enumerate(content_pieces, 1):
            events += asm.feed(Event("content", piece))
            if i in (10, 55):
                poll(1, "message", "".join(content_pieces[:i]))

        args = json.dumps({"path": "dir/" + "x" * 1000, "nested": {"k": "v"}, "msg": 'q"]}\n\\'})
        arg_pieces = [args[i:i + 9] for i in range(0, len(args), 9)]
        call = ToolCall("f", {"ignored": True})
        events += asm.feed(Event("tool_start", call=call))
        for i, piece in enumerate(arg_pieces, 1):
            events += asm.feed(Event("tool_args", piece, call=call))
            if i in (1, 23):
                poll(2, "function_call", "".join(arg_pieces[:i]))
        events += asm.feed(Event("tool_call", call=call))
        events += asm.finish({"finish": "stop", "completion_tokens": 10, "reasoning_tokens": 2})

        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual([e["delta"] for e in events if e["type"] == "response.reasoning_text.delta"],
                         reasoning_pieces)
        self.assertEqual([e["delta"] for e in events if e["type"] == "response.output_text.delta"],
                         content_pieces)
        self.assertEqual([e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta"],
                         arg_pieces)
        added = [e["item"] for e in events if e["type"] == "response.output_item.added"]
        self.assertEqual([a["type"] for a in added], ["reasoning", "message", "function_call"])
        self.assertEqual(added[0]["content"][0]["text"], "")
        self.assertEqual(added[2]["arguments"], "")
        self.assertEqual([e["text"] for e in events if e["type"] == "response.reasoning_text.done"],
                         ["".join(reasoning_pieces)])
        self.assertEqual([e["text"] for e in events if e["type"] == "response.output_text.done"],
                         ["".join(content_pieces)])
        self.assertEqual([e["part"]["text"] for e in events if e["type"] == "response.content_part.done"],
                         ["".join(content_pieces)])
        self.assertEqual([e["arguments"] for e in events
                          if e["type"] == "response.function_call_arguments.done"], [args])
        completed = events[-1]
        self.assertEqual(completed["type"], "response.completed")
        final = completed["response"]
        self.assertEqual(final["status"], "completed")
        self.assertEqual([o["type"] for o in final["output"]], ["reasoning", "message", "function_call"])
        rs, msg, fc = final["output"]
        self.assertEqual(rs["content"][0]["text"], "".join(reasoning_pieces))
        self.assertEqual(msg["content"][0]["text"], "".join(content_pieces))
        self.assertEqual((fc["arguments"], fc["call_id"], fc["status"]), (args, call.id, "completed"))
        self.assertEqual([e["item"] for e in events if e["type"] == "response.output_item.done"],
                         final["output"])

    def test_failed_flushes_open_items(self):
        asm = Assembler({}, "m", 1, {}, False)
        asm.start()
        pieces = [f"a{i}" for i in range(40)]
        for piece in pieces:
            asm.feed(Event("reasoning", piece))
        ev = asm.failed("boom", "server_error")
        self.assertEqual(ev["type"], "response.failed")
        self.assertEqual(ev["response"]["status"], "failed")
        self.assertEqual(ev["response"]["error"], {"code": "server_error", "message": "boom"})
        item = ev["response"]["output"][0]
        self.assertEqual((item["status"], item["content"][0]["text"]), ("incomplete", "".join(pieces)))

        asm2 = Assembler({}, "m", 1, {}, False)
        asm2.start()
        call = ToolCall("f", {})
        asm2.feed(Event("tool_start", call=call))
        for piece in ("{", '"a"', ":", "1", "}"):
            asm2.feed(Event("tool_args", piece, call=call))
        ev2 = asm2.failed("boom")
        item2 = ev2["response"]["output"][0]
        self.assertEqual((item2["status"], item2["arguments"]), ("incomplete", '{"a":1}'))


if __name__ == "__main__":
    unittest.main()
