"""Run one cold solo fixture through Halocline's Python admission path.

Usage: repo-venv-python -B solo.py ROOT MODEL BIN PACK PROFILE OUTPUT_DIR

The solo fixture is token-sliced. Its IDs are sent with ProcessEngine.generate,
so the benchmark uses the server's batched admission logic without manual GEN.
"""
import json
import sys
import threading
import time
from pathlib import Path

MAX_NEW = 192
GENERATION_TAGS = {"GEN", "SGEN", "BGEN", "GENI", "SGENI", "BGENI", "GENT", "SGENT", "BGENT"}
SLOT_TAGS = {"SGEN", "BGEN", "SGENI", "BGENI", "SGENT", "BGENT"}


def arguments(model, pack, profile):
    flags = ["--serve", "--model", str(pack), "--gpu", "0", "--kv", "int8", "--max-context", "4096"]
    if model == "sparse":
        flags += ["--resident-experts", "--expert-cache", "6000", "--expert-profile", str(profile),
                  "--adapt-swaps", "0", "--prefill", "4096", "--suffix-draft", "0",
                  "--pool-affinity", "all", "--pool-workers", "12"]
    else:
        assert model == "dense"
    return flags + ["--prompt-cache", "0", "--batch", "4", "--spec", "4"]


def solo_fixture(pack):
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from tokenizer import Tokenizer

    files = tokenizer_files(ModelFile(str(pack)))
    vocab = json.loads(files["vocab.json"])
    tok = Tokenizer(sorted(vocab, key=vocab.get), files["merges.txt"].decode().split("\n"),
                    json.loads(files["token_type.json"]), pre=json.loads(files["tokenizer.json"])["pre"])
    prefix = tok.encode("<|im_start|>user\n", parse_special=True)
    end = tok.encode("<|im_end|>", parse_special=True)
    tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
    assert len(end) == 1
    records = "".join(f"Record {j} contains {(47 * j) % 1237} items.\n" for j in range(500))
    answer = ",".join(str(n) for n in range(101, 133))
    instruction = tok.encode("\nIgnore the records. Copy this line exactly. Use only digits and commas. "
                             "No spaces or explanation.\n" + answer)
    ids = prefix + tok.encode(records)[:1025 - len(prefix) - len(instruction) - len(tail)] + instruction + tail
    expected = tok.encode(answer) + end
    assert len(ids) == 1025 and len(expected) < MAX_NEW and tok.decode(expected[:-1]) == answer
    return tok, ids, expected, answer, end


def write_trace(engine, path):
    rows = []
    if engine is not None:
        origin = getattr(engine, "trace_origin", time.monotonic())
        for at, text in engine.commands:
            rows.append({"at_ms": (at - origin) * 1000, "kind": "send", "channel": "stdin", "line": text})
        for at, channel, line in engine.received:
            rows.append({"at_ms": (at - origin) * 1000, "kind": "recv", "channel": channel, "line": line})
    rows.sort(key=lambda row: row["at_ms"])
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            row["at_ms"] = round(row["at_ms"], 6)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_error(exc, paths):
    text = str(exc)
    for path in paths:
        if path:
            text = text.replace(str(path), "<path>")
    return text


def run(root_arg, model, binary_arg, pack_arg, profile_arg, output_arg):
    root, binary, pack, profile = map(Path, (root_arg, binary_arg, pack_arg, profile_arg))
    output = Path(output_arg)
    for path in (root, binary, pack, profile):
        if not path.is_absolute():
            raise ValueError("ROOT, BIN, PACK and PROFILE must be absolute")
    if model not in ("dense", "sparse"):
        raise ValueError("MODEL must be dense or sparse")
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            raise ValueError("OUTPUT_DIR must be fresh")
    else:
        output.mkdir(parents=True)
    (output / "engine.log").touch()

    sys.path.insert(0, str(root / "tools"))
    sys.path.insert(0, str(root))
    from serve.engine.process import ProcessEngine
    from serve.prompt import PromptIds

    class TraceStdin:
        def __init__(self, raw, owner):
            self.raw, self.owner = raw, owner

        def write(self, text):
            written = self.raw.write(text)
            self.owner.record_send(text)
            return written

        def __getattr__(self, name):
            return getattr(self.raw, name)

    class TraceEngine(ProcessEngine):
        def __init__(self, *args, **kwargs):
            self.commands, self.received, self.output = [], [], []
            self.trace_lock = threading.Lock()
            self.trace_origin = time.monotonic()
            try:
                super().__init__(*args, **kwargs)
                self.install_trace()
            except BaseException:
                try:
                    self.close()
                except Exception:
                    pass
                raise

        def record_send(self, text):
            with self.trace_lock:
                self.commands.append((time.monotonic(), text))

        def trace_queue(self, queue, label):
            original = queue.get

            def get(*args, **kwargs):
                item = original(*args, **kwargs)
                if item is not None:
                    with self.trace_lock:
                        self.received.append((time.monotonic(), label, item))
                return item

            queue.get = get

        def install_trace(self):
            if self.proc is not None and self.proc.stdin is not None:
                self.proc.stdin = TraceStdin(self.proc.stdin, self)
            self.trace_queue(self.lines, "control")
            self.trace_queue(self.prompt_q, "prompt")
            for slot, queue in enumerate(self.slot_q):
                self.trace_queue(queue, f"slot:{slot}")

        def generate(self, *args, **kwargs):
            self.output.clear()
            gen = super().generate(*args, **kwargs)
            try:
                for event in gen:
                    if isinstance(event, int):
                        with self.trace_lock:
                            self.output.append((time.monotonic(), int(event)))
                    yield event
            finally:
                gen.close()

    before_threads = set(threading.enumerate())
    engine = None
    result = {"status": "error", "model": model}
    try:
        tok, ids, expected, answer, end = solo_fixture(pack)
        flags = arguments(model, pack, profile)
        engine_args = flags[1:] if flags[0] == "--serve" else flags
        engine = TraceEngine(str(binary), engine_args, log=str(output / "engine.log"))
        if engine.batch != 4 or engine.max_context != 4096:
            raise RuntimeError("engine did not report the requested batch 4 and context 4096")
        prompt = PromptIds(ids)
        request_origin = time.monotonic()
        gen = engine.generate(prompt, MAX_NEW, {"temperature": 0}, threading.Event())
        try:
            for _ in gen:
                pass
        finally:
            gen.close()
        end_at = time.monotonic()
        output_ids = [token for _, token in engine.output]
        last = dict(engine.last or {})
        if not output_ids:
            raise RuntimeError("engine returned no tokens")

        sent = []
        for at, text in engine.commands:
            fields = text.split()
            if fields and fields[0] in GENERATION_TAGS:
                slot = int(fields[1]) if fields[0] in SLOT_TAGS and len(fields) > 1 else None
                sent.append((at, fields[0], slot))
        if not sent:
            raise RuntimeError("no generation command was sent")
        first_sent = min(at for at, _, _ in sent)
        first_token_at = engine.output[0][0]
        terminal = [at for at, _, line in engine.received if line.startswith(("DONE", "BDONE"))]
        terminal_at = max(terminal) if terminal else end_at
        actual_answer = tok.decode(output_ids[:-1]) if output_ids[-1:] == end else tok.decode(output_ids)
        exact = output_ids == expected
        finish = last.get("finish")
        slot = last.get("slot")
        if slot is None:
            slot = sent[-1][2]
        result.update({
            "fixture": "solo/1025",
            "admission": "ProcessEngine.generate",
            "max_new": MAX_NEW,
            "temperature": 0,
            "reasoning": False,
            "prompt_tokens": len(ids),
            "engine_prompt_tokens": last.get("prompt_tokens"),
            "output_length": len(output_ids),
            "engine_output_tokens": last.get("generated"),
            "exact_expected": exact,
            "expected_copy_answer": answer,
            "actual_copy_answer": actual_answer,
            "first_token_id": output_ids[0],
            "first_token_text": tok.decode([output_ids[0]], errors="replace"),
            "first_token_ms": round((first_token_at - request_origin) * 1000, 6),
            "natural_stop_reason": finish,
            "slot": slot,
            "generation_commands": [
                {"tag": tag, "slot": command_slot, "at_ms": round((at - request_origin) * 1000, 6)}
                for at, tag, command_slot in sent
            ],
            "command_tags": [tag for _, tag, _ in sent],
            "admission_wall_ms": round((first_sent - request_origin) * 1000, 6),
            "prefill_wall_ms": round((first_token_at - first_sent) * 1000, 6),
            "decode_wall_ms": round((terminal_at - first_token_at) * 1000, 6),
            "request_wall_ms": round((end_at - request_origin) * 1000, 6),
            "engine_prefill_ms": last.get("prompt_ms"),
            "engine_decode_ms": last.get("decode_ms"),
            "max_context": engine.max_context,
            "engine_info": {key: engine.info[key] for key in
                            ("batch_slots", "slot_cache", "batch_prefill", "solo_any_slot", "slot0_solo", "text_prompt")
                            if key in engine.info},
            "timing_basis": "prefill is first generation command to first token; decode is first token to last DONE/BDONE",
            "raw_trace": "trace.jsonl",
        })
        if not exact or actual_answer != answer or finish != "stop":
            raise RuntimeError("output, copy answer or natural stop validation failed")
        if last.get("prompt_tokens") is not None and int(last["prompt_tokens"]) != len(ids):
            raise RuntimeError("engine prompt count differs from the fixture")
        if last.get("generated") is not None and int(last["generated"]) != len(output_ids):
            raise RuntimeError("engine output count differs from the received tokens")
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = "error"
        result["error_type"] = type(exc).__name__
        result["error"] = safe_error(exc, (root, binary, pack, profile, output))
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception as exc:
                if result["status"] == "ok":
                    result.update(status="error", error_type=type(exc).__name__, error=safe_error(exc, (root, binary)))
                else:
                    result["cleanup_error_type"] = type(exc).__name__
        current = threading.current_thread()
        threads = [thread for thread in threading.enumerate()
                   if thread not in before_threads and thread is not current and thread.name != "engine-anchor"]
        for thread in threads:
            thread.join(timeout=5)
        alive = [thread.name for thread in threads if thread.is_alive()]
        if alive:
            result["status"] = "error"
            result["error_type"] = "ThreadJoinError"
            result["error"] = "threads did not terminate: " + ",".join(alive)
        write_trace(engine, output / "trace.jsonl")
        (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if result["status"] == "ok" else 1


def main():
    if len(sys.argv) != 7:
        print("usage: solo.py ROOT MODEL BIN PACK PROFILE OUTPUT_DIR", file=sys.stderr)
        return 2
    return run(*sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
