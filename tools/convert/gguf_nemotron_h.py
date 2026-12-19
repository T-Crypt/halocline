"""A nemotron_h_moe pack (NVIDIA Nemotron-Cascade-3 30B-A3B, or any NemotronH-MoE with its tensor layout) from a
llama.cpp GGUF, for tools/convert/convert.py --gguf. Lossless: every tensor's bytes are copied as the GGUF stores them,
in its type, with no dequantization and no requantization.

What changes is names and metadata only:

  gguf        every tensor of the GGUF, bytes as stored, 32-byte aligned, its GGUF name unchanged
  meta        `gguf_kv` is the GGUF's metadata as is; `tensors` gives each tensor's type, shape, bytes, offset and the
              SHA-256 of its source bytes
  tokenizer/* from the GGUF (tools/tokenizer.py; the tekken pre-tokenizer and the model's chat template)

The GGUF must be one file (merge split GGUFs with llama-gguf-split --merge first). The engine reads the Cascade shape
(52 layers: 23 Mamba, 6 attention, 23 MoE; hidden 2688; 128 experts top-6 plus one shared) and refuses another; this
converter accepts any `nemotron_h_moe` layer pattern the engine's tensor names describe and checks the names and
metadata arrays.

`verify(pack, gguf)` re-reads both files and compares every tensor's SHA-256, every `tokenizer/` section with what the
converter writes from the GGUF, and the metadata the converter copies.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]   # run as a script under -I: its own directory is not on the path
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter  # noqa: E402

ARCH = "nemotron_h_moe"
A = ARCH + "."
HASH_CHUNK = 64 << 20

GLOBAL = {"token_embd.weight", "output_norm.weight", "output.weight"}
COMMON = {"attn_norm.weight"}
MAMBA = {"ssm_in.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_d", "ssm_norm.weight", "ssm_out.weight"}
MAMBA_OPTIONAL = {"ssm_conv1d.bias"}
ATTN = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"}
MOE = {"ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_up_exps.weight", "ffn_down_exps.weight",
       "ffn_up_shexp.weight", "ffn_down_shexp.weight"}


class Plan:
    """The pack's tensors in source order: `rows` = [(GGUF name, source path, absolute offset, bytes, TensorInfo)]."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        g = GGUFFile(path)
        self.kv = {k: _json_safe(v) for k, v in g.metadata.items()}
        if self.kv.get("general.architecture") != ARCH:
            raise S.ConvertError(f"{path.name}: architecture is {self.kv.get('general.architecture')!r}, not {ARCH!r}")
        self.n_layers = int(self.kv.get(A + "block_count") or 0)
        if self.n_layers <= 0:
            raise S.ConvertError(f"{path.name}: missing {A}block_count")
        kv_arr = self.kv.get(A + "attention.head_count_kv")
        ff_arr = self.kv.get(A + "feed_forward_length")
        if not isinstance(kv_arr, list) or len(kv_arr) != self.n_layers or not isinstance(ff_arr, list) or len(ff_arr) != self.n_layers:
            raise S.ConvertError(f"{path.name}: {A}attention.head_count_kv / feed_forward_length are not {self.n_layers}-entry arrays")
        self.kinds = []
        for il in range(self.n_layers):
            kv, ff = int(kv_arr[il] or 0), int(ff_arr[il] or 0)
            if ff != 0:
                self.kinds.append("moe")
            elif kv != 0:
                self.kinds.append("attn")
            else:
                self.kinds.append("mamba")
        if not isinstance(self.kv.get("tokenizer.chat_template"), str) or not self.kv["tokenizer.chat_template"]:
            raise S.ConvertError(f"{path.name}: no tokenizer.chat_template; convert with the model's chat_template.jinja")
        self.rows, problems, seen = [], [], set()
        for t in g.tensors:
            base = self._base_name(t.name)
            if base is None or not self._allowed(t.name):
                problems.append(f"{t.name}: not a tensor of a {ARCH} pack")
                continue
            size = t.expected_bytes()
            if size is None:
                problems.append(f"{t.name}: {t.type_name} {list(t.shape)} is not whole blocks")
                continue
            seen.add(t.name)
            self.rows.append((t.name, path, g.data_start + t.offset, size, t))
        for il in range(self.n_layers):
            p = f"blk.{il}."
            req = COMMON | (MAMBA if self.kinds[il] == "mamba" else ATTN if self.kinds[il] == "attn" else MOE)
            for base in sorted(req):
                if p + base not in seen:
                    problems.append(f"{p}{base}: missing")
        for name in sorted(GLOBAL):
            if name not in seen:
                problems.append(f"{name}: missing")
        if problems:
            more = f"\n... and {len(problems) - 8} more" if len(problems) > 8 else ""
            raise S.ConvertError("\n".join(problems[:8]) + more)
        self.rows.sort(key=lambda r: r[2])   # one sequential read of the source

    def _base_name(self, name: str) -> str | None:
        if name in GLOBAL:
            return name
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        return m.group(2) if m else None

    def _allowed(self, name: str) -> bool:
        if name in GLOBAL:
            return True
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if not m:
            return False
        il, base = int(m.group(1)), m.group(2)
        if il < 0 or il >= self.n_layers:
            return False
        kind = self.kinds[il]
        if base in COMMON:
            return True
        if kind == "mamba":
            return base in MAMBA or base in MAMBA_OPTIONAL
        if kind == "attn":
            return base in ATTN
        return base in MOE


def _json_safe(v):
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", "replace")
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def sha256_range(path, off: int, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(off)
        left = size
        while left > 0:
            b = f.read(min(HASH_CHUNK, left))
            if not b:
                raise IOError(f"{path}: short read at {off + size - left}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def build(a, Job, fingerprint, die, export_tokenizer) -> None:
    """`export_tokenizer(gguf, dir)` writes the tokenizer files under dir/tokenizer and returns them (convert.py's)."""
    src = pathlib.Path(a.gguf[0])
    if len(a.gguf) != 1:
        die("a nemotron_h_moe GGUF is one file; merge split GGUFs first (llama-gguf-split --merge)")
    out = pathlib.Path(a.out)
    partial = pathlib.Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        plan = Plan(src)
    except S.ConvertError as e:
        die(str(e))
    stem = src.stem
    quant = "UD-" + stem.split("-UD-")[-1] if "-UD-" in stem else stem.rsplit("-", 1)[-1]
    name = a.name or f"{plan.kv.get('general.basename') or plan.kv.get('general.name') or ARCH} {quant}"
    print(f"{src.name}: {plan.n_layers} layers, {len(plan.rows)} tensors, "
          f"{sum(r[3] for r in plan.rows) / (1 << 30):.3f} GiB, copied as stored", flush=True)
    if getattr(a, "dry_run", False):
        for n, _, off, size, t in plan.rows[:6] + plan.rows[-6:]:
            print(f"  {n:<40} {t.type_name:<8} {size:>12}  (source offset {off})")
        print(f"dry run: {out} not written")
        return
    print("hashing the source tensors ...", flush=True)
    t0 = time.time()
    digests = {n: sha256_range(p, off, size) for n, p, off, size, _ in plan.rows}
    print(f"  {len(digests)} tensors in {time.time() - t0:.1f} s", flush=True)
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("writing sections:", flush=True)
            for p in export_tokenizer(src, pathlib.Path(tmp)):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", [(str(p), off, size) for _, p, off, size, _ in plan.rows], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {n: {"type": t_.type_name, "type_id": t_.type_id, "shape": [int(d) for d in t_.shape],
                        "bytes": size, "offset": off_, "source_sha256": digests[n]}
                    for (n, _, _, size, t_), off_ in zip(plan.rows, offs)}
            lic = str(plan.kv.get("general.license") or plan.kv.get("general.license.name") or "")
            lid = {"apache-2.0": "Apache License 2.0"}.get(lic, lic)
            license_rec = {"name": lid}
            if plan.kv.get("general.quantized_by"):
                license_rec["quantized_by"] = plan.kv["general.quantized_by"]
            if plan.kv.get("general.license.link"):
                license_rec["link"] = plan.kv["general.license.link"]
            meta = {
                "format": "halo", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py", "path": "gguf_nemotron_h"},
                "sources": [{"path": src.name, "size": src.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src)}],
                "gguf_kv": plan.kv,
                "tensors": tens,
                "license": license_rec,
                "gguf": {"lossless": "every tensor's bytes as the source GGUF stores them; source_sha256 per tensor",
                         "block_count": f"{plan.n_layers} layers (23 Mamba, 6 attention, 23 MoE for Cascade 30B-A3B)"},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def _export_tokenizer(gguf: pathlib.Path, out_dir: pathlib.Path):
    from convert import export_tokenizer
    return export_tokenizer(gguf, out_dir)


def _verify_tensors(mf, meta: dict, plan: Plan, pack: pathlib.Path, gguf: pathlib.Path) -> list[str]:
    base, _ = mf.section("gguf")
    want = {n: (p, off, size, t) for n, p, off, size, t in plan.rows}
    got = meta["tensors"]
    bad = [f"{n}: in the GGUF, not in the pack" for n in sorted(set(want) - set(got))]
    bad += [f"{n}: in the pack, not in the GGUF" for n in sorted(set(got) - set(want))]
    for n in sorted(set(want) & set(got)):
        p, off, size, t = want[n]
        e = got[n]
        if (e["type_id"], e["shape"], e["bytes"]) != (t.type_id, [int(d) for d in t.shape], size):
            bad.append(f"{n}: type/shape/bytes {e['type_id']}/{e['shape']}/{e['bytes']} vs the GGUF's "
                       f"{t.type_id}/{[int(d) for d in t.shape]}/{size}")
            continue
        src_h = sha256_range(p, off, size)
        pack_h = sha256_range(pack, base + e["offset"], e["bytes"])
        if not (src_h == pack_h == e.get("source_sha256")):
            bad.append(f"{n}: SHA-256 source {src_h[:16]} pack {pack_h[:16]} meta {str(e.get('source_sha256'))[:16]}")
    return bad


def _verify_meta(meta: dict, plan: Plan, gguf: pathlib.Path) -> list[str]:
    bad = []
    kv = meta.get("gguf_kv") or {}
    if kv != plan.kv:
        diff = sorted(k for k in set(kv) | set(plan.kv) if kv.get(k) != plan.kv.get(k))
        bad.append(f"meta gguf_kv: {len(diff)} keys differ from the GGUF's metadata ({', '.join(diff[:6])}"
                   f"{', ...' if len(diff) > 6 else ''})")
    sources = meta.get("sources") or [{}]
    src = sources[0]
    if (src.get("path"), src.get("size")) != (gguf.name, gguf.stat().st_size):
        bad.append(f"meta sources[0]: {src.get('path')!r} {src.get('size')}, the GGUF is {gguf.name!r} "
                   f"{gguf.stat().st_size:,} bytes")
    return bad


def _verify_tokenizer(mf, gguf: pathlib.Path, export) -> list[str]:
    have = {n: mf.read(n) for n in mf.names() if n.startswith("tokenizer/")}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            files = export(gguf, pathlib.Path(tmp))
        except ValueError as e:
            return [f"tokenizer/: the GGUF's tokenizer cannot be exported ({e})"]
        want = {f"tokenizer/{p.name}": p.read_bytes() for p in files}
    bad = [f"{n}: the converter writes it, the pack has no such section" for n in sorted(set(want) - set(have))]
    bad += [f"{n}: in the pack, not what the converter writes from the GGUF (extra file)"
            for n in sorted(set(have) - set(want))]
    for n in sorted(set(want) & set(have)):
        if want[n] != have[n]:
            bad.append(f"{n}: {len(have[n]):,} bytes in the pack, {len(want[n]):,} from the GGUF "
                       f"(SHA-256 {hashlib.sha256(have[n]).hexdigest()[:16]} vs "
                       f"{hashlib.sha256(want[n]).hexdigest()[:16]})")
    return bad


def verify(pack: pathlib.Path, gguf: pathlib.Path, tokenizer_files=None) -> list[str]:
    mf = ModelFile(str(pack))
    meta = json.loads(mf.read("meta"))
    plan = Plan(gguf)
    bad = _verify_tensors(mf, meta, plan, pack, gguf)
    bad += _verify_meta(meta, plan, gguf)
    bad += _verify_tokenizer(mf, gguf, tokenizer_files or _export_tokenizer)
    return bad


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Check a nemotron_h_moe pack against the GGUF it was converted from.")
    ap.add_argument("cmd", choices=("verify",))
    ap.add_argument("pack")
    ap.add_argument("gguf")
    a = ap.parse_args()
    pack, gguf = pathlib.Path(a.pack), pathlib.Path(a.gguf)
    bad = verify(pack, gguf)
    for b in bad[:20]:
        print("MISMATCH", b)
    if len(bad) > 20:
        print(f"... and {len(bad) - 20} more mismatches")
    mf = ModelFile(str(pack))
    meta = json.loads(mf.read("meta"))
    n_tok = sum(1 for n in mf.names() if n.startswith("tokenizer/"))
    print(f"verify: {len(meta['tensors'])} tensors, {n_tok} tokenizer files, {len(bad)} mismatches -> "
          f"{'LOSSLESS' if not bad else 'FAIL'}")
    sys.exit(1 if bad else 0)
