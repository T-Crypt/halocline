"""The console's half of the engine's glass-box telemetry page.

The engine (Phase 2) packs host-side expert state into one fixed 32 KiB page at /dev/shm/halo-telem-PORT, guarded
by a seqlock: an odd `seq` means a write is in flight.  The console never asks the engine for this data; it reads
host memory the engine already holds and sends only what changed.  Everything here is stdlib.

Page layout (mirrors include/halo/core/telemetry_shm.hpp):

    0x000..0x3ff  header: magic, version, flags, seq, viewer_ns, stage, counters, VRAM/RAM figures,
                  vram_per_layer[64]; 0x200 mtp_layer, 0x202 slots_inflight, 0x204 inflight_count,
                  0x208 inflight_cell[252] (Mistral 5 layout, flags bit 0)
    0x400..0x73ff cells[28672]   one byte per (layer, expert): bits 7..6 tier, bits 5..0 quantized heat
    0x7400..0x7fff prior_bits[3072] one bit per (layer, expert): resident in VRAM at READY

The collector writes `time.monotonic_ns()` into `viewer_ns` only while a page viewer is connected.  The engine
reads that word first and returns on one relaxed load when it is stale (> 2 s): no work at all with no viewer.
"""
from __future__ import annotations

import base64
import mmap
import os
import struct
import time
import zlib

MAGIC = 0x48414C4F
VERSION = 1
PAGE_SIZE = 32768
HEADER_SIZE = 1024
CELLS_OFF = 1024
CELLS_MAX = 28672
PRIOR_OFF = CELLS_OFF + CELLS_MAX          # 29696
PRIOR_BYTES = 3072                          # 24576 bits: the largest geometry (48 x 512; Mistral 5 is 29 x 512)
PRIOR_MAX_BITS = PRIOR_BYTES * 8
MTP_LAYER_OFF = 0x200
SLOTS_INFLIGHT_OFF = 0x202
INFLIGHT_COUNT_OFF = 0x204
INFLIGHT_CELL_OFF = 0x208
INFLIGHT_MAX = 252
FLAG_MISTRAL5 = 1
SEQ_OFF = 8
VIEWER_OFF = 16
STAGE_OFF = 24
STAGE_LEN = 32
VRAM_PER_LAYER_OFF = 0x180
VRAM_PER_LAYER_MAX = 64
DRAFT_COST_OFF = 0x110
DRAFT_COST_MAX = 17


def page_path(port: int) -> str:
    return f"/dev/shm/halo-telem-{int(port)}"


def _u16(buf: bytes, off: int) -> int:
    return struct.unpack_from("<H", buf, off)[0]


def _u32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _i64(buf: bytes, off: int) -> int:
    return struct.unpack_from("<q", buf, off)[0]


def _u64(buf: bytes, off: int) -> int:
    return struct.unpack_from("<Q", buf, off)[0]


# scalar fields in the frame: name -> (kind, header offset)
FIELDS = {
    "stage": ("str", STAGE_OFF),
    "stage_detail": ("i64", 0x38), "stage_chunk": ("i64", 0x40),
    "stage_ticks": ("u64", 0x48), "stage_beats": ("u64", 0x50), "stage_age_ms": ("i64", 0x58),
    "vram_total": ("i64", 0x60), "vram_used": ("i64", 0x68),
    "arena_reserved": ("i64", 0x70), "arena_mapped": ("i64", 0x78), "arena_full": ("i64", 0x80),
    "arena_head": ("i64", 0x88), "arena_elastic": ("i64", 0x90), "arena_tail": ("i64", 0x98),
    "loaned": ("i64", 0xA0), "kv_cells": ("i64", 0xA8), "kv_ceiling": ("i64", 0xB0),
    "ram_pinned": ("i64", 0xB8), "ssd_spill_bytes": ("i64", 0xC0), "ssd_spill_experts": ("i64", 0xC8),
    "guard_reserve": ("i64", 0xD0),
    "xq_swapped": ("i64", 0xD8), "xq_noplace": ("i64", 0xE0),
    "xq_saturated": ("u32", 0xE8), "xq_stage": ("u32", 0xEC), "xq_now": ("u32", 0xF0),
    "n_layers": ("u16", 0xF4), "n_experts": ("u16", 0xF6), "n_routed": ("u16", 0xF8),
    "qsa_interval": ("u16", 0xFA), "qsa_layers": ("u16", 0xFC),
    "slots_live": ("u16", 0xFE), "slots_full": ("u16", 0x100),
    "spec_S": ("u16", 0x102), "spec_S_mtp": ("u16", 0x104), "suffix_draft": ("u16", 0x106),
    "draft_policy": ("u16", 0x108), "mtp_max_t": ("u16", 0x10A),
    "flags": ("u16", 0x06), "mtp_layer": ("u16", MTP_LAYER_OFF),
    "slots_inflight": ("u16", SLOTS_INFLIGHT_OFF), "inflight_count": ("u16", INFLIGHT_COUNT_OFF),
}


def parse_header(buf: bytes) -> dict:
    """Scalars of a 1 KiB header snapshot plus vram_per_layer and draft_cost_us."""
    out = {"magic": _u32(buf, 0), "version": _u16(buf, 4), "flags": _u16(buf, 6),
           "seq": _u64(buf, SEQ_OFF), "viewer_ns": _u64(buf, VIEWER_OFF)}
    stage = buf[STAGE_OFF:STAGE_OFF + STAGE_LEN].split(b"\0", 1)[0]
    out["stage"] = stage.decode("utf-8", "replace")
    for name, (kind, off) in FIELDS.items():
        if name == "stage":
            continue
        if kind == "i64":
            out[name] = _i64(buf, off)
        elif kind == "u64":
            out[name] = _u64(buf, off)
        elif kind == "u32":
            out[name] = _u32(buf, off)
        else:
            out[name] = _u16(buf, off)
    out["vram_per_layer"] = list(struct.unpack_from(f"<{VRAM_PER_LAYER_MAX}H", buf, VRAM_PER_LAYER_OFF))
    out["draft_cost_us"] = list(struct.unpack_from(f"<{DRAFT_COST_MAX}I", buf, DRAFT_COST_OFF))
    n_inflight = min(int(out["inflight_count"]), INFLIGHT_MAX)
    out["inflight_cell"] = list(struct.unpack_from(f"<{INFLIGHT_MAX}H", buf, INFLIGHT_CELL_OFF)[:n_inflight])
    return out


class TelemetryPage:
    """One engine's /dev/shm page mapped read/write.  `valid()` checks its magic and version."""

    def __init__(self, port: int, path: str | None = None):
        self.port = int(port)
        self.path = path or page_path(self.port)
        fd = os.open(self.path, os.O_RDWR | os.O_NOFOLLOW)
        try:
            size = os.fstat(fd).st_size
            if size < PAGE_SIZE:
                raise ValueError(f"{self.path}: short page ({size} bytes)")
            self._mm = mmap.mmap(fd, PAGE_SIZE)
        finally:
            os.close(fd)

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except (OSError, ValueError):
                pass
            self._mm = None

    def awake(self) -> bool:
        return self._mm is not None

    def touch_viewer(self, now_ns: int | None = None) -> int:
        """Write the collector's monotonic clock into viewer_ns (a single aligned 8-byte store)."""
        ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        if self._mm is not None:
            struct.pack_into("<Q", self._mm, VIEWER_OFF, ns)
        return ns

    def valid(self) -> bool:
        if self._mm is None:
            return False
        return _u32(self._mm, 0) == MAGIC and _u16(self._mm, 4) == VERSION

    def read(self, tries: int = 8, backoff: float = 0.0005) -> dict | None:
        """Seqlock read: copy the header and the meaningful cell/prior/VRAM slices, and retry if a write started.
        A writer holds the page odd for its whole pack (about 0.1 ms), so each retry waits `backoff` seconds;
        eight tight reads (about 60 us) can land inside one pack and fail. None when the page is invalid or stayed
        inconsistent."""
        if not self.valid():
            return None
        for attempt in range(tries):
            s1 = _u64(self._mm, SEQ_OFF)
            if s1 & 1:
                if attempt + 1 < tries:
                    time.sleep(backoff)
                continue
            hdr = self._mm[0:HEADER_SIZE]
            h = parse_header(hdr)
            n = min(int(h["n_layers"]) * int(h["n_experts"]), CELLS_MAX)
            n_prior = min(n, PRIOR_MAX_BITS) if n > 0 else 0
            cells = self._mm[CELLS_OFF:CELLS_OFF + n] if n > 0 else b""
            prior = self._mm[PRIOR_OFF:PRIOR_OFF + (n_prior + 7) // 8] if n_prior > 0 else b""
            s2 = _u64(self._mm, SEQ_OFF)
            if s1 == s2:
                h["_cells"] = cells
                h["_prior"] = prior
                return h
            if attempt + 1 < tries:
                time.sleep(backoff)
        return None


def payload_of(reading: dict) -> bytes:
    """The dense part of a frame: cells, prior bits, then vram_per_layer little-endian u16."""
    n_layers = min(int(reading.get("n_layers", 0)), VRAM_PER_LAYER_MAX)
    vpl = [int(v) & 0xFFFF for v in (reading.get("vram_per_layer") or [])[:VRAM_PER_LAYER_MAX]]
    vpl += [0] * (VRAM_PER_LAYER_MAX - len(vpl))
    return reading.get("_cells", b"") + reading.get("_prior", b"") + struct.pack(
        f"<{VRAM_PER_LAYER_MAX}H", *vpl)[:max(0, n_layers) * 2]


def xor_bytes(a: bytes, b: bytes) -> bytes:
    if not a:
        return bytes(b)
    if not b:
        return bytes(a)
    n = min(len(a), len(b))
    out = bytes(x ^ y for x, y in zip(a[:n], b[:n]))
    return out + (a[n:] if len(a) > n else b[n:])


def build_frame(prev: bytes | None, reading: dict, prev_seq: int | None = None) -> tuple[dict, bytes]:
    """One SSE telemetry frame: XOR against the previous payload, zlib level 1, base64.  Returns (frame, payload).
    A delta carries `base`, the seq of the payload it XORs against, so a viewer can refuse a delta whose basis it
    does not hold (a skipped frame) instead of decoding a corrupted page."""
    payload = payload_of(reading)
    full = prev is None or len(prev) != len(payload)
    x = payload if full else xor_bytes(prev, payload)
    packed = base64.b64encode(zlib.compress(x, 1)).decode("ascii")
    frame = {"page": "ok", "full": full, "seq": reading.get("seq"), "base": None if full else prev_seq,
             "n": len(reading.get("_cells", b"")),
             "n_layers": reading.get("n_layers"), "n_experts": reading.get("n_experts"), "plen": len(payload),
             "d": packed}
    for name in FIELDS:
        if name in ("n_layers", "n_experts"):
            continue
        frame[name] = reading.get(name)
    frame["vram_per_layer"] = reading.get("vram_per_layer", [])[:max(0, min(int(reading.get("n_layers") or 0),
                                                                           VRAM_PER_LAYER_MAX))]
    frame["draft_cost_us"] = reading.get("draft_cost_us", [])[:DRAFT_COST_MAX]
    frame["inflight_cell"] = list(reading.get("inflight_cell", []))[:INFLIGHT_MAX]
    return frame, payload


def apply_frame(frame: dict, prev: bytes | None) -> bytes:
    """Client-side counterpart of build_frame (used by tests and a non-browser reader)."""
    raw = zlib.decompress(base64.b64decode(frame["d"]))
    if frame.get("full") or prev is None or len(prev) != len(raw):
        return raw
    return xor_bytes(prev, raw)


def try_open(port: int) -> TelemetryPage | None:
    try:
        page = TelemetryPage(port)
        if page.valid():
            return page
        page.close()
    except (OSError, ValueError):
        pass
    return None
