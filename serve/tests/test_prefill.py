"""Drive the engine protocol and observe request state between progress, decode and completion."""
import json
import io
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest import mock

from serve.api.openai import openai_chunks, openai_collect
from serve.engine import process
from serve.engine.errors import EngineError
from serve.frontend import ChatTemplate
from serve.prompt import PromptIds
from serve.service import Service
from serve.tests.test_metrics import FakeGpu
from serve.util.telemetry import Telemetry
from serve.util.text import ByteTokenizer


TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / 'chat_template.jinja')


class PrefillRequests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()

    def service(self, engine):
        return Service(engine, self.tok, TEMPLATE)

    def engine(self, slots=0):
        info = f'INFO batch_slots={slots} batch_prefill=1 solo_any_slot=1 slot_cache=1\nREADY 32768 stop\n'
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(info), poll=lambda: None)
        with mock.patch.object(process.lifeline, 'popen', return_value=proc), \
                mock.patch.object(process.ProcessEngine, '_pump', lambda self: None):
            return process.ProcessEngine('fake', [])

    def batch(self, slot_lines=()):
        eng = self.engine(2)
        eng.slot_busy[0] = True
        send = eng._send

        def respond(command):
            send(command)
            if command.startswith('BGEN '):
                for line in slot_lines:
                    eng.slot_q[1].put(line)
        eng._send = respond
        return eng

    def test_cached_read_with_thinking_budget_reaches_the_answer_pass(self):
        eng = self.batch()
        eng.slot_busy[0] = False
        svc = self.service(eng)
        extra = len(self.tok.encode(svc.dialect.reasoning_close, parse_special=True))
        for handle, size, reused, cap, remaining, text, finish in [
                (1, 128, 64, 3, 64, 'abc', 'length'),
                (2, 131 + extra, 130, 61 - extra, 61 - extra, 'OK<|im_end|>', 'stop')]:
            eng.prompt_q.put(f'PROMPT {handle} {size}')
            tokens = self.tok.encode(text, parse_special=True)
            for line in [f'PMATCH {handle} {reused}:{reused} 0:0', f'PT {size} {cap} {size} {remaining}',
                         f'RESUME {reused}', f'PP {size-1} {size} 100 {(size-1-reused)*10}', f'REUSED {reused}',
                         *(f'T {t}' for t in tokens), f'DONE {len(tokens)} {size} 100 3 {finish} 0 0 {reused}']:
                eng.lines.put(line)
        chunks = openai_chunks(svc, {'reasoning_budget_tokens': 3}, [97] * 128, True, None, 64, threading.Event())
        reply = openai_collect(chunks)
        self.assertEqual(reply['choices'][0]['message']['content'], 'OK')
        self.assertEqual(reply['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(reply['usage']['thinking_closed']['by'], 'budget')
        self.assertEqual(list(svc.rate), [])
        self.assertEqual(svc.history[-1]['finish'], 'stop')

    def test_solo_read_starts_without_the_previous_position(self):
        eng = self.engine()
        for line in [
            'PP 999 1000 500 1998', 'T 120', 'DONE 1 1000 510 2 length 0 0 0',
            'PT 30 1 30 1', 'PP 29 30 100 290', 'T 121', 'DONE 1 30 105 2 length 0 0 0']:
            eng.lines.put(line)
        svc = self.service(eng)
        list(svc.run([97] * 1000, False, None, 1, {}, threading.Event()))
        svc.telemetry_extra()
        gen = svc.run(PromptIds([98] * 30), False, None, 1, {}, threading.Event())
        self.addCleanup(gen.close)
        self.assertEqual(next(gen)[0], 'ping')
        self.assertIsNone(svc.slot_table()[0][0]['prefill_done'])
        self.assertIsNone(svc.metrics()['live']['prefill_tok_s_mean'])
        self.assertIsNone(svc.telemetry_extra()['prefill_tok_s_mean'])
        self.assertEqual(list(gen)[-1][0], 'done')

    def test_reused_thread_waits_without_a_rate(self):
        eng = self.batch()
        eng.slot_busy[0] = False
        svc = self.service(eng)
        for handle in (1, 2):
            eng.prompt_q.put(f'PROMPT {handle} 1001')
        for line in ['PMATCH 1 500:500 0:0', 'PT 1001 2 1001 2', 'RESUME 500', 'PP 1000 1001 250 2000',
                     'T 120', 'T 121', 'DONE 2 1001 251 20 length 0 0 500']:
            eng.lines.put(line)
        list(svc.run([97] * 1001, False, None, 2, {}, threading.Event()))
        svc.telemetry_extra()
        gen = svc.run([98] * 1001, False, None, 2, {}, threading.Event())
        self.addCleanup(gen.close)
        with eng.ctl, mock.patch.object(process, 'time', wraps=process.time) as clock:
            clock.monotonic.side_effect = [0.0, 10.2, 10.2]
            self.assertEqual(next(gen)[0], 'ping')
        live = svc.metrics()['live']
        self.assertEqual((live['queued'], live['slots']['active']), (1, 0))
        self.assertIsNone(live['prefill_tok_s_mean'])
        self.assertEqual(svc.telemetry_extra()['prefill_tok_s_mean'], 0.0)

    def test_invalid_timing_during_drain_releases_control(self):
        eng = self.batch()
        eng.slot_busy[0] = False
        svc = self.service(eng)
        eng.prompt_q.put('PROMPT 1 4096')
        for line in ['PMATCH 1 64:64 0:0', 'PT 4096 2 4096 2', 'RESUME 64', 'PP 4095 4096 100 nan',
                     'DONE 0 4096 nan 0 cancel 0 0 64']:
            eng.lines.put(line)
        with self.assertRaises(EngineError):
            list(svc.run([1] * 4096, False, None, 2, {}, threading.Event()))
        self.assertFalse(eng.ctl.locked())
        self.assertFalse(any(eng.slot_busy))
        self.assertTrue(eng.lines.empty())
        json.dumps(svc.metrics(), allow_nan=False)

    def scheduled(self, *progress, cancel=None):
        end = ['BDONE 1 0 cancel 0 0 0'] if cancel is not None else ['BT 1 120', 'BDONE 1 1 length 10 0 0']
        eng = self.batch([*progress, *end])
        svc = self.service(eng)
        eng.prompt_q.put('PROMPT 1 8193')
        for line in ['PMATCH 1 0:0 0:0', 'PT 8193 1 8193 1', 'RESUME 512', 'BADM 1 2 8193 512']:
            eng.lines.put(line)
        gen = svc.run(PromptIds([97] * 8193), False, None, 1, {}, cancel or threading.Event())
        self.addCleanup(gen.close)
        self.assertEqual(next(gen)[0], 'ping')
        return svc, gen

    def test_final_read_is_sampled_once_even_if_decode_waits(self):
        svc, gen = self.scheduled('BR 1 1536 250', 'BR 1 8192 2000')
        self.assertEqual(next(gen)[0], 'ping')
        self.assertEqual(svc.metrics()['live']['prefill_tok_s_mean'], 4096)
        self.assertEqual(next(gen)[0], 'ping')
        self.assertIsNone(svc.metrics()['live']['prefill_tok_s_mean'])
        self.assertEqual(svc.telemetry_extra()['prefill_tok_s_mean'], 3840)
        self.assertEqual(svc.telemetry_extra()['prefill_tok_s_mean'], 0)
        self.assertEqual(list(gen)[-1][0], 'done')
        self.assertEqual(svc.telemetry_extra()['prefill_tok_s_mean'], 0)

    def test_single_block_between_samples(self):
        svc, gen = self.scheduled('BR 1 8192 500')
        with mock.patch.object(Telemetry, '_loop', lambda self: None):
            tel = svc.telemetry = Telemetry(extra=svc.telemetry_extra, gpu_factory=FakeGpu)
        self.addCleanup(tel.stop)
        tel.record(tel.sample())
        self.assertEqual(list(gen)[-1][0], 'done')
        self.assertIsNone(svc.metrics()['live']['prefill_tok_s_mean'])
        tel.record(tel.sample())
        tel.record(tel.sample())
        self.assertEqual(svc.metrics()['history']['prefill_tok_s_mean'], [None, 15360, 0])

    def test_critical_ram_after_prefill_ends_the_request(self):
        svc, gen = self.scheduled('BR 1 8192 500', 'BDONE 1 0 ram 0 0 0')
        with self.assertRaisesRegex(EngineError, 'stopped the request because RAM is critical'):
            list(gen)
        self.assertFalse(svc.engine.slot_busy[1])

    def test_partial_cancellation_counts_only_read_rows(self):
        cancel = threading.Event()
        svc, gen = self.scheduled('BR 1 1536 250', cancel=cancel)
        self.assertEqual(next(gen)[0], 'ping')
        cancel.set()
        self.assertEqual(list(gen)[-1][1]['finish'], 'cancel')
        row = svc.metrics()['requests'][0]
        self.assertEqual((row['prompt_tokens'], row['reused'], row['prompt_ms']), (1536, 512, 250))
        self.assertEqual(row['timings']['prompt_per_second'], 4096)
        self.assertIsNone(svc.metrics()['live']['prefill_tok_s_mean'])

    def test_bad_or_missing_final_read_cannot_become_a_record(self):
        for line in ('BR 1 8192 bad', 'BR 1 8192 nan', 'BR 1 8192 inf', 'BR 1 8192 1', 'BR 1 8193 500',
                     'BR 1 512 300', 'BR 1 8192', None):
            with self.subTest(line=line):
                svc, gen = self.scheduled('BR 1 1536 250', *([line] if line else []))
                with self.assertRaises(EngineError):
                    list(gen)
                m = svc.metrics()
                self.assertEqual(m['requests'][0]['finish'], 'error')
                self.assertIsNone(m['requests'][0]['prompt_ms'])
                self.assertNotIn('prefill', m['best'])
                self.assertFalse(svc.engine.slot_busy[1])
                json.dumps(m, allow_nan=False)

    def test_waiting_and_decoding_peers_do_not_contribute(self):
        svc, gen = self.scheduled('BR 1 1536 250', 'BR 1 8192 2000')
        self.assertEqual(next(gen)[0], 'ping')
        current, _ = next(iter(svc.live_reqs.values()))
        peer = dict(current, thread=-1, slot=0)
        svc.engine.slot_thread[0] = -1
        svc.live_reqs[id(peer)] = (peer, [])
        try:
            self.assertEqual(svc.metrics()['live']['prefill_tok_s_mean'], 8192)
            self.assertEqual(next(gen)[0], 'ping')
            self.assertEqual(svc.slot_table()[0][1]['state'], 'waiting')
            self.assertEqual(svc.metrics()['live']['prefill_tok_s_mean'], 4096)
            self.assertEqual(svc.telemetry_extra()['prefill_tok_s_mean'], 4096)
            peer.update(first_token=peer['started'], generated=1)
            self.assertIsNone(svc.metrics()['live']['prefill_tok_s_mean'])
            self.assertEqual(svc.telemetry_extra()['prefill_tok_s_mean'], 0)
        finally:
            del svc.live_reqs[id(peer)]
        self.assertEqual(list(gen)[-1][0], 'done')
