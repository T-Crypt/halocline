#!/usr/bin/env python3
"""Structural checks on a finished .halo pack, with no GPU and no source files.

Reads the header and `meta` through the existing pack reader (`tools/model_file.py`) and checks:
  * every section's bounds and 2 MiB alignment, and its directory SHA-256;
  * every tensor in `meta.tensors` fits inside its section, is aligned in `gguf`, and has the byte size its
    type and shape imply;
  * the metadata keys `src/models/qwen4exp/meta.hpp` requires are present (and the qwen35 keys);
  * the tokenizer sections are present and their token counts match `tokenizer.ggml.tokens`.

One line per failure, exit 0 on success and 1 on any failure.  Reuses ModelFile and the GGUF block tables.

    python3 tools/convert/verify_pack.py PACK.halo
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402
from model_file import (HEADER_BYTES, MAX_SECTIONS, SECTION_ALIGN, TENSOR_ALIGN, ModelFile)  # noqa: E402

TOKENIZER_SECTIONS = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                      "tokenizer/tokenizer.json")
QWEN4EXP_REQUIRED = ("qwen4exp.block_count", "qwen4exp.embedding_length",
                     "qwen4exp.attention.head_count", "qwen4exp.attention.head_count_kv")
QWEN4EXP_EXPERT_KEYS = ("qwen4exp.expert_count", "qwen4exp.expert_used_count")
QWEN35_REQUIRED = ("qwen35.block_count", "qwen35.embedding_length", "qwen35.feed_forward_length",
                   "qwen35.attention.head_count", "qwen35.attention.head_count_kv", "qwen35.attention.key_length",
                   "qwen35.rope.dimension_count", "qwen35.ssm.state_size", "qwen35.ssm.group_count",
                   "qwen35.ssm.time_step_rank", "qwen35.ssm.conv_kernel", "qwen35.full_attention_interval")


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _sections(m: ModelFile, failures: list[str]) -> None:
    if m.n_sections > MAX_SECTIONS:
        failures.append(f"header: {m.n_sections} sections, the directory holds at most {MAX_SECTIONS}")
    if len(m.sections) != m.n_sections:
        failures.append(f"header: {m.n_sections} section entries but {len(m.sections)} unique names")
    for name, (off, size, _digest) in m.sections.items():
        if off % SECTION_ALIGN:
            failures.append(f"section {name}: offset {off:,} is not {SECTION_ALIGN >> 20} MiB aligned")
        if off < HEADER_BYTES:
            failures.append(f"section {name}: offset {off:,} is inside the {HEADER_BYTES >> 10} KiB header")
        if off > m.file_bytes:
            failures.append(f"section {name}: offset {off:,} is past the declared file size {m.file_bytes:,}")
        elif size > m.file_bytes - off:
            failures.append(f"section {name}: {size:,} bytes run past the declared file size {m.file_bytes:,}")
        if not m.verify(name):
            failures.append(f"section {name}: SHA-256 mismatch")


def _metadata(m: ModelFile, meta: dict, failures: list[str]) -> dict:
    kv = meta.get("gguf_kv")
    if not isinstance(kv, dict):
        failures.append("meta.gguf_kv: missing or not an object")
        return {}
    arch = kv.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        failures.append("meta.gguf_kv.general.architecture: missing required metadata key")
    elif arch == "qwen4exp":
        for key in QWEN4EXP_REQUIRED:
            if key not in kv:
                failures.append(f"meta.gguf_kv.{key}: missing required metadata key")
            elif not _is_num(kv[key]):
                failures.append(f"meta.gguf_kv.{key}: not a number")
        present = [k for k in QWEN4EXP_EXPERT_KEYS if k in kv]
        if len(present) == 1:
            other = next(k for k in QWEN4EXP_EXPERT_KEYS if k not in kv)
            failures.append(f"meta.gguf_kv.{other}: missing partner of {present[0]}")
        elif len(present) == 2:
            count, used = kv["qwen4exp.expert_count"], kv["qwen4exp.expert_used_count"]
            if not _is_num(count):
                failures.append("meta.gguf_kv.qwen4exp.expert_count: not a number")
            if not _is_num(used):
                failures.append("meta.gguf_kv.qwen4exp.expert_used_count: not a number")
            if _is_num(count) and _is_num(used) and count > 0 and not (1 <= used <= count):
                failures.append(f"meta.gguf_kv.qwen4exp.expert_used_count: {used} is not between 1 and "
                                f"expert_count {count}")
    elif arch == "qwen35":
        for key in QWEN35_REQUIRED:
            if key not in kv:
                failures.append(f"meta.gguf_kv.{key}: missing required metadata key")
            elif not _is_num(kv[key]):
                failures.append(f"meta.gguf_kv.{key}: not a number")
            elif kv[key] == 0:
                failures.append(f"meta.gguf_kv.{key}: zero, meta.hpp requires a positive value")
    else:
        failures.append(f"meta.gguf_kv.general.architecture: unknown architecture {arch!r}")
    return kv


def _tensors(m: ModelFile, meta: dict, failures: list[str]) -> None:
    tensors = meta.get("tensors")
    if not isinstance(tensors, dict):
        failures.append("meta.tensors: missing or not an object")
        return
    for name in sorted(tensors):
        e = tensors[name]
        if not isinstance(e, dict):
            failures.append(f"tensor {name}: entry is not an object")
            continue
        section = e.get("section", "gguf")
        if not isinstance(section, str) or section not in m.sections:
            failures.append(f"tensor {name}: section {section!r} is missing")
            continue
        _, sec_size = m.section(section)
        off, nbytes, shape = e.get("offset"), e.get("bytes"), e.get("shape")
        tid, tname = e.get("type_id"), e.get("type")
        ok_off = _is_int(off) and off >= 0
        ok_bytes = _is_int(nbytes) and nbytes >= 0
        ok_shape = isinstance(shape, list) and all(_is_int(d) and d >= 0 for d in shape)
        if not ok_off:
            failures.append(f"tensor {name}: malformed or negative offset {off!r}")
        if not ok_bytes:
            failures.append(f"tensor {name}: malformed or negative bytes {nbytes!r}")
        if not ok_shape:
            failures.append(f"tensor {name}: malformed shape {shape!r}")
        if ok_off and section == "gguf" and off % TENSOR_ALIGN:
            failures.append(f"tensor {name}: offset {off:,} in gguf is not {TENSOR_ALIGN} aligned")
        if ok_off and ok_bytes and (off > sec_size or nbytes > sec_size - off):
            failures.append(f"tensor {name}: bytes {off:,}+{nbytes:,} run past section {section} ({sec_size:,} bytes)")
        expected_name = GGML_TYPES.get(tid) if _is_int(tid) else None
        if not _is_int(tid) or expected_name is None:
            failures.append(f"tensor {name}: unknown type_id {tid!r}")
        elif not isinstance(tname, str) or tname != expected_name:
            failures.append(f"tensor {name}: type {tname!r} does not match type_id {tid} ({expected_name})")
        geom = BLOCK_GEOMETRY.get(expected_name or tname) if isinstance(tname, str) or expected_name else None
        if ok_shape and geom is not None:
            elements = math.prod(shape)
            block_elems, block_bytes = geom
            if len(shape) == 2 and shape[0] % block_elems:
                failures.append(f"tensor {name}: shape {shape} row length {shape[0]} is not whole "
                                f"{expected_name or tname} blocks of {block_elems}")
            elif elements % block_elems:
                failures.append(f"tensor {name}: shape {shape} is not whole {expected_name or tname} blocks")
            elif ok_bytes:
                want = elements // block_elems * block_bytes
                if nbytes != want:
                    failures.append(f"tensor {name}: bytes {nbytes:,} do not match {expected_name or tname} "
                                    f"shape {shape} ({want:,} bytes)")
        elif ok_shape and geom is None:
            failures.append(f"tensor {name}: type {expected_name or tname!r} has no block geometry")


def _tokenizer(m: ModelFile, kv: dict, failures: list[str]) -> None:
    for sec in TOKENIZER_SECTIONS:
        if sec not in m.sections:
            failures.append(f"{sec}: missing tokenizer section")
    if isinstance(kv, dict) and kv.get("tokenizer.chat_template") and "tokenizer/chat_template.jinja" not in m.sections:
        failures.append("tokenizer/chat_template.jinja: missing tokenizer section (the metadata carries a template)")
    tokens = kv.get("tokenizer.ggml.tokens") if isinstance(kv, dict) else None
    n_vocab = len(tokens) if isinstance(tokens, list) else None
    if n_vocab is None:
        failures.append("meta.gguf_kv.tokenizer.ggml.tokens: missing or not a list")
    if "tokenizer/vocab.json" in m.sections:
        try:
            vocab = json.loads(m.read("tokenizer/vocab.json"))
            if not isinstance(vocab, (dict, list)):
                raise ValueError("not an object or list")
            if n_vocab is not None and len(vocab) != n_vocab:
                failures.append(f"tokenizer/vocab.json: {len(vocab):,} tokens, vocabulary size is {n_vocab:,}")
        except (ValueError, UnicodeDecodeError) as exc:
            failures.append(f"tokenizer/vocab.json: {exc}")
    if "tokenizer/token_type.json" in m.sections:
        try:
            types = json.loads(m.read("tokenizer/token_type.json"))
            if not isinstance(types, list):
                raise ValueError("not a list")
            if n_vocab is not None and len(types) != n_vocab:
                failures.append(f"tokenizer/token_type.json: {len(types):,} entries, vocabulary size is {n_vocab:,}")
        except (ValueError, UnicodeDecodeError) as exc:
            failures.append(f"tokenizer/token_type.json: {exc}")
    if "tokenizer/tokenizer.json" in m.sections:
        try:
            cfg = json.loads(m.read("tokenizer/tokenizer.json"))
            if not isinstance(cfg, dict):
                raise ValueError("not an object")
            vs = cfg.get("vocab_size")
            if not _is_int(vs):
                failures.append("tokenizer/tokenizer.json: missing vocab_size")
            elif n_vocab is not None and vs != n_vocab:
                failures.append(f"tokenizer/tokenizer.json: vocab_size {vs:,}, vocabulary size is {n_vocab:,}")
        except (ValueError, UnicodeDecodeError) as exc:
            failures.append(f"tokenizer/tokenizer.json: {exc}")


def verify(path: str) -> list[str]:
    failures: list[str] = []
    try:
        m = ModelFile(str(path))
    except (OSError, ValueError, struct.error) as exc:
        return [f"header: {exc}"]
    _sections(m, failures)
    meta = None
    if "meta" not in m.sections:
        failures.append("section meta: missing")
    else:
        try:
            meta = json.loads(m.read("meta"))
            if not isinstance(meta, dict):
                failures.append("meta: not a JSON object")
                meta = None
        except (ValueError, UnicodeDecodeError) as exc:
            failures.append(f"meta: {exc}")
            meta = None
    kv = _metadata(m, meta, failures) if meta is not None else {}
    if meta is not None:
        _tensors(m, meta, failures)
    _tokenizer(m, kv, failures)
    return failures


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="verify_pack.py", description=__doc__.splitlines()[0])
    ap.add_argument("pack", help="the .halo file to check")
    a = ap.parse_args(argv)
    if not os.path.isfile(a.pack):
        print(f"FAIL {a.pack}: not a file")
        return 2
    failures = verify(a.pack)
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    m = ModelFile(a.pack)
    meta = json.loads(m.read("meta"))
    print(f"verify_pack: OK ({len(m.sections)} sections, {len(meta.get('tensors', {}))} tensors, "
          f"{len(meta.get('gguf_kv', {}).get('tokenizer.ggml.tokens', []))} tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
