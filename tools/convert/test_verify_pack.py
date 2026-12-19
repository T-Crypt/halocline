"""Tests for tools/convert/verify_pack.py on a tiny synthetic .halo pack."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import verify_pack as V  # noqa: E402
from model_file import ENTRY, HEADER, HEADER_BYTES, ModelFile, ModelWriter, TENSOR_ALIGN  # noqa: E402

TOKENS = ["a", "b", "c", "d"]


def tiny_pack(path: Path, vocab=None, drop_key=None, bad_size=False, drop_expert_keys=False, extra_tensor=None,
              token_type_count=None, tokenizer_vocab_size=None):
    w = ModelWriter(str(path))
    vocab = vocab if vocab is not None else TOKENS
    w.add_bytes("tokenizer/vocab.json", json.dumps({t: i for i, t in enumerate(vocab)}).encode())
    w.add_bytes("tokenizer/merges.txt", b"a b\n")
    type_count = len(vocab) if token_type_count is None else token_type_count
    json_vocab = len(vocab) if tokenizer_vocab_size is None else tokenizer_vocab_size
    w.add_bytes("tokenizer/token_type.json", json.dumps([1] * type_count).encode())
    w.add_bytes("tokenizer/tokenizer.json", json.dumps({"model": "gpt2", "vocab_size": json_vocab}).encode())
    blob = b"\0" * 16
    w.add_bytes("gguf", blob + b"\0" * (TENSOR_ALIGN - len(blob)) + blob)
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 1,
        "qwen4exp.embedding_length": 4,
        "qwen4exp.expert_count": 0,
        "qwen4exp.expert_used_count": 0,
        "qwen4exp.attention.head_count": 1,
        "qwen4exp.attention.head_count_kv": 1,
        "tokenizer.ggml.tokens": TOKENS,
        "tokenizer.ggml.merges": ["a b"],
    }
    if drop_key:
        del kv[drop_key]
    if drop_expert_keys:
        del kv["qwen4exp.expert_count"], kv["qwen4exp.expert_used_count"]
    tensors = {
        "blk.0.ffn_gate.weight": {"type": "F32", "type_id": 0, "shape": [2, 2], "bytes": 16, "offset": 0},
        "blk.0.ffn_up.weight": {"type": "F32", "type_id": 0, "shape": [2, 2],
                                "bytes": 12 if bad_size else 16, "offset": TENSOR_ALIGN},
    }
    if extra_tensor:
        tensors.update(extra_tensor)
    meta = {
        "format": "halo", "version": 2, "name": "Tiny",
        "converter": {"tool": "tools/convert/convert.py"},
        "gguf_kv": kv,
        "tensors": tensors,
    }
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
    w.close()


def patch_meta(path: Path, change) -> None:
    """Edit meta JSON in place, padding to the old section size and updating its directory SHA-256."""
    with open(path, "r+b") as f:
        head = bytearray(f.read(HEADER_BYTES))
        _, _, n = HEADER.unpack_from(head, 0)[:3]
        index = offset = size = None
        for i in range(n):
            name, off, sz, _digest, _res = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
            if name.rstrip(b"\0") == b"meta":
                index, offset, size = i, off, sz
                break
        assert index is not None
        f.seek(offset)
        old = f.read(size)
        meta = json.loads(old)
        change(meta)
        new = json.dumps(meta, separators=(",", ":")).encode()
        assert len(new) <= len(old)
        new += b" " * (len(old) - len(new))
        f.seek(offset)
        f.write(new)
        name, off, sz, _digest, res = ENTRY.unpack_from(head, HEADER.size + index * ENTRY.size)
        ENTRY.pack_into(head, HEADER.size + index * ENTRY.size, name, off, sz, hashlib.sha256(new).digest(), res)
        f.seek(0)
        f.write(head)


class VerifyPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def failures(self, path):
        return V.verify(str(path))

    def test_a_finished_pack_passes(self):
        path = self.dir / "ok.halo"
        tiny_pack(path)
        self.assertEqual(self.failures(path), [])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = V.main([str(path)])
        self.assertEqual(code, 0)
        self.assertIn("verify_pack: OK", out.getvalue())

    def test_a_bad_tensor_offset_is_caught_by_name(self):
        path = self.dir / "offset.halo"
        tiny_pack(path)
        patch_meta(path, lambda m: m["tensors"]["blk.0.ffn_up.weight"].update(offset=8192))
        bad = self.failures(path)
        self.assertTrue(any("blk.0.ffn_up.weight" in x and "past" in x for x in bad), bad)

    def test_a_dense_pack_without_expert_keys_passes(self):
        path = self.dir / "dense.halo"
        tiny_pack(path, drop_expert_keys=True)
        self.assertEqual(self.failures(path), [])

    def test_only_one_expert_key_is_caught_by_name(self):
        path = self.dir / "one-expert.halo"
        tiny_pack(path, drop_key="qwen4exp.expert_used_count")
        bad = self.failures(path)
        self.assertTrue(any("qwen4exp.expert_used_count" in x and "missing" in x for x in bad), bad)

    def test_a_quantized_2d_row_not_whole_blocks_is_caught_by_name(self):
        path = self.dir / "row.halo"
        tiny_pack(path, extra_tensor={
            "blk.0.attn_q.weight": {"type": "Q6_K", "type_id": 14, "shape": [320, 4], "bytes": 1050, "offset": 0},
        })
        bad = self.failures(path)
        self.assertTrue(any("blk.0.attn_q.weight" in x and "row length" in x for x in bad), bad)

    def test_a_bad_tensor_size_is_caught_by_name(self):
        path = self.dir / "size.halo"
        tiny_pack(path, bad_size=True)
        bad = self.failures(path)
        self.assertTrue(any("blk.0.ffn_up.weight" in x and "bytes" in x for x in bad), bad)

    def test_a_missing_required_key_is_caught_by_name(self):
        path = self.dir / "key.halo"
        tiny_pack(path, drop_key="qwen4exp.embedding_length")
        bad = self.failures(path)
        self.assertTrue(any("qwen4exp.embedding_length" in x and "missing" in x for x in bad), bad)

    def test_a_bad_section_checksum_is_caught(self):
        path = self.dir / "hash.halo"
        tiny_pack(path)
        m = ModelFile(str(path))
        off, _ = m.section("gguf")
        with open(path, "r+b") as f:
            f.seek(off)
            b = f.read(1)
            f.seek(off)
            f.write(bytes([b[0] ^ 1]))
        bad = self.failures(path)
        self.assertTrue(any("section gguf" in x and "SHA-256" in x for x in bad), bad)

    def test_a_misaligned_section_offset_is_caught(self):
        path = self.dir / "section.halo"
        tiny_pack(path)
        with open(path, "r+b") as f:
            head = bytearray(f.read(HEADER_BYTES))
            _, _, n = HEADER.unpack_from(head, 0)[:3]
            for i in range(n):
                name, off, size, digest, res = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
                if name.rstrip(b"\0") == b"gguf":
                    ENTRY.pack_into(head, HEADER.size + i * ENTRY.size, name, off + 1, size, digest, res)
                    break
            f.seek(0)
            f.write(head)
        bad = self.failures(path)
        self.assertTrue(any("section gguf" in x and "aligned" in x for x in bad), bad)

    def test_a_tokenizer_count_mismatch_is_caught(self):
        path = self.dir / "vocab.halo"
        tiny_pack(path, vocab=["a", "b", "c"])
        bad = self.failures(path)
        self.assertTrue(any("tokenizer/vocab.json" in x for x in bad), bad)

    def test_a_tokenizer_type_count_mismatch_is_caught(self):
        path = self.dir / "types.halo"
        tiny_pack(path, token_type_count=3)
        bad = self.failures(path)
        self.assertTrue(any("tokenizer/token_type.json" in x for x in bad), bad)

    def test_a_tokenizer_json_vocab_mismatch_is_caught(self):
        path = self.dir / "tokjson.halo"
        tiny_pack(path, tokenizer_vocab_size=3)
        bad = self.failures(path)
        self.assertTrue(any("tokenizer/tokenizer.json" in x for x in bad), bad)

    def test_cli_prints_one_line_per_failure_and_exits_nonzero(self):
        path = self.dir / "cli.halo"
        tiny_pack(path, bad_size=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = V.main([str(path)])
        self.assertEqual(code, 1)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), len(self.failures(path)))
        self.assertTrue(all(line.startswith("FAIL ") for line in lines), lines)


if __name__ == "__main__":
    unittest.main()
