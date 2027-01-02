"""Inspect live tool calls through /slots without publishing their argument text."""
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.tests.test_mistral5_parser import service
from serve.service import Service
from serve.util.text import ByteTokenizer

TOOLS = [{"name": "edit", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]


class SlotTools(unittest.TestCase):
    def slots(self, svc):
        server = serve(svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def read():
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/slots", timeout=5) as response:
                return json.load(response)
        return read

    def test_buffered_arguments_count_characters_and_clear_only_the_active_slot(self):
        args = '{"path":"privé'
        partial = '[TOOL_CALLS]edit[ARGS]' + args
        svc = service(partial + '"}')
        svc.engine.script.insert(len(svc.tok.encode(partial, parse_special=True)), None)
        svc.engine.script.insert(1, None)
        slots = self.slots(svc)
        events = svc.run([1], True, TOOLS, 100, {}, threading.Event())
        self.addCleanup(events.close)
        self.assertEqual(next(events), ("ping", None))
        first = slots()[0]
        self.assertEqual((first["parser_state"], first["tool"], first["tool_argument_chars"]), ("call", None, 0))
        self.assertEqual(svc.metrics()["live"]["phase"], "writing a tool call")
        self.assertEqual(next(events), ("ping", None))
        active, idle = slots()
        self.assertEqual((active["state"], active.get("parser_state"), active.get("tool"), active.get("tool_argument_chars")),
                         ("decoding", "call", "edit", len(args)))
        self.assertNotIn("priv", json.dumps(active))
        self.assertEqual(svc.metrics()["live"]["phase"], "writing a tool call: edit")
        self.assertEqual((idle["parser_state"], idle["tool"], idle["tool_argument_chars"]), (None, None, 0))
        calls = [ev.call for kind, ev in events if kind == "event" and ev.kind == "tool_call"]
        self.assertEqual([(call.name, call.arguments) for call in calls], [("edit", {"path": "privé"})])
        done, other = slots()
        self.assertEqual(other, idle)
        self.assertEqual((done["state"], done["parser_state"], done["tool"], done["tool_argument_chars"]),
                         ("idle", None, None, 0))

    def test_streamed_arguments_reset_between_calls_and_on_disconnect(self):
        tok = ByteTokenizer()
        first = "<tool_call>\n<function=edit>\n<parameter=path>\nlongprivatepath\n</parameter>\n</function>\n</tool_call>"
        second = "<tool_call>\n<function=edit>\n<parameter=path>\nshort\n</parameter>\n</function>\n</tool_call>"
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(MockEngine(tok, first + "\n" + second), tok, template)
        slots = self.slots(svc)
        events = svc.run([1], False, TOOLS, 512, {}, threading.Event())
        self.addCleanup(events.close)
        counts = []
        for kind, ev in events:
            if kind == "event" and ev.kind == "tool_start":
                row = slots()[0]
                self.assertEqual((row.get("parser_state"), row.get("tool")), ("call", "edit"))
                counts.append(row["tool_argument_chars"])
                if len(counts) == 2:
                    break
            if kind == "event" and ev.kind == "tool_call":
                row = slots()[0]
                self.assertEqual((row["parser_state"], row["tool"], row["tool_argument_chars"]), ("content", None, 0))
        self.assertEqual(counts, [1, 1])
        events.close()
        row = slots()[0]
        self.assertEqual((row["state"], row["parser_state"], row["tool"], row["tool_argument_chars"]), ("idle", None, None, 0))
