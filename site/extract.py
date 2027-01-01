#!/usr/bin/env python3
"""Extract every number the site shows from the files in this repository.

The site does not keep its own copy of a measurement.  Each value written by this
script carries the file (and JSON key, table row or log line) it came from.  The
build compares the committed JSON against a fresh extraction and refuses a stale
number, so a number on the page is always a number in an eval, a log, SPECS or a
docs page.

Run `python3 site/extract.py --write` to regenerate site/data, and
`python3 site/extract.py --check` to prove the committed files are current.
"""

from __future__ import annotations

import json
import lzma
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "site" / "data"

FORMATS = {
    "text",
    "int",
    "tokens",
    "bytes",
    "mib",
    "gib",
    "gib3",
    "gbps",
    "kld",
    "kld_delta",
    "kld_ci",
    "pm",
    "ppl",
    "pct",
    "points",
    "tps",
    "ratio",
    "ms",
    "secs",
    "depth",
    "num2",
    "num3",
}


def format_value(value, fmt="text"):
    """One place where a number becomes text.  Templates never carry a format string."""
    if value is None:
        return "not recorded"
    if fmt == "text":
        return str(value)
    if isinstance(value, str):
        return value
    if fmt == "int":
        return f"{int(round(value)):,}"
    if fmt == "tokens":
        return f"{int(round(value)):,}"
    if fmt == "bytes":
        return f"{int(round(value)):,}"
    if fmt == "mib":
        return f"{value:,.0f} MiB"
    if fmt == "gib":
        return f"{value:.2f} GiB"
    if fmt == "gib3":
        return f"{value:.3f} GiB"
    if fmt == "gbps":
        return f"{value:.1f} GB/s"
    if fmt == "kld":
        return f"{value:.5f}"
    if fmt == "kld_delta":
        return f"{value:+.5f}"
    if fmt == "kld_ci":
        lo, hi = value
        return f"[{lo:+.5f}, {hi:+.5f}]"
    if fmt == "pm":
        return f"\u00b1 {value:.5f}"
    if fmt == "ppl":
        return f"{value:.4f}"
    if fmt == "pct":
        return f"{value:.2f}%"
    if fmt == "points":
        return f"{value:+.2f}"
    if fmt == "tps":
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:,.1f}"
    if fmt == "ratio":
        return f"{value:.1f}\u00d7"
    if fmt == "ms":
        return f"{value:,.0f} ms" if abs(value) >= 100 else f"{value:.1f} ms"
    if fmt == "secs":
        return f"{value:.1f} s"
    if fmt == "depth":
        return f"{int(value):,}"
    if fmt == "num2":
        return f"{value:.2f}"
    if fmt == "num3":
        return f"{value:.3f}"
    raise ValueError(f"unknown format {fmt!r}")


class Dataset:
    def __init__(self, name: str):
        self.name = name
        self.values: dict = {}
        self.sources: dict[str, str] = {}
        self.formats: dict[str, str] = {}

    def add(self, path: str, value, source: str, fmt: str = "text"):
        if fmt not in FORMATS:
            raise ValueError(f"{self.name}: {path}: unknown format {fmt!r}")
        if value is None:
            return
        node = self.values
        parts = path.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"{self.name}: {path}: {part} is already a leaf")
        if parts[-1] in node:
            raise ValueError(f"{self.name}: duplicate key {path}")
        node[parts[-1]] = value
        self.sources[path] = source
        self.formats[path] = fmt

    def add_row(self, prefix: str, row: dict, source: str, fmts: dict[str, str]):
        for key, value in row.items():
            if value is None:
                continue
            self.add(f"{prefix}.{key}", value, source, fmts.get(key, "text"))

    def as_json(self) -> dict:
        return {
            "_generated_by": "site/extract.py",
            "_note": "Every value names the file it came from. Do not edit by hand; run python3 site/extract.py --write.",
            "values": self.values,
            "_sources": dict(sorted(self.sources.items())),
            "_formats": dict(sorted(self.formats.items())),
        }


# ---------------------------------------------------------------------------
# small readers


def read_json(rel: str):
    return json.loads((ROOT / rel).read_text())


def read_lines(rel: str) -> list[str]:
    return (ROOT / rel).read_text().splitlines()


def strip_md(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("`", "").replace("\u00a0", " ")
    return text.strip()


def md_tables(rel: str) -> list[dict]:
    lines = read_lines(rel)
    tables = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            header = [strip_md(c) for c in line.strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = [strip_md(c) for c in lines[j].strip().strip("|").split("|")]
                rows.append({"line": j + 1, "cells": cells, "by_header": dict(zip(header, cells))})
                j += 1
            tables.append({"line": i + 1, "header": header, "rows": rows})
            i = j
        else:
            i += 1
    return tables


def table_with(rel: str, needle: str) -> dict:
    for table in md_tables(rel):
        if any(needle in cell for cell in table["header"]):
            return table
    raise LookupError(f"{rel}: no table with a column named {needle!r}")


def row_by_cell(table: dict, column: str, needle: str) -> dict:
    for row in table["rows"]:
        if needle in row["by_header"].get(column, ""):
            return row
    raise LookupError(f"no row with {column}={needle!r}")


def md_number(text: str):
    m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not m:
        return None
    return float(m.group(0).replace(",", ""))


def code_blocks(rel: str) -> list[dict]:
    lines = read_lines(rel)
    blocks = []
    i = 0
    while i < len(lines):
        m = re.match(r"^\s*```(\w*)\s*$", lines[i])
        if not m:
            i += 1
            continue
        start = i + 1
        lang = m.group(1)
        body = []
        i += 1
        while i < len(lines) and not re.match(r"^\s*```\s*$", lines[i]):
            body.append(lines[i])
            i += 1
        blocks.append({"lang": lang, "line": start, "text": "\n".join(body), "end": i + 1})
        i += 1
    return blocks


def code_block_with(rel: str, needle: str) -> dict:
    for block in code_blocks(rel):
        if needle in block["text"]:
            return block
    raise LookupError(f"{rel}: no code block contains {needle!r}")


def text_at(rel: str, needle: str, pattern: str, group: int = 1) -> tuple[str, str]:
    """Return (text, source) for the first line containing `needle`."""
    for n, line in enumerate(read_lines(rel), 1):
        if needle in line:
            m = re.search(pattern, line)
            if not m:
                break
            return m.group(group), f"{rel} line {n}"
    raise LookupError(f"{rel}: no line with {needle!r} matching {pattern!r}")


def line_with(rel: str, needle: str) -> str:
    """The source `rel line N` of the first line containing `needle`: a value typed here still names the line that
    states it, and the extraction fails when that line is gone instead of pointing at whatever moved there."""
    for n, line in enumerate(read_lines(rel), 1):
        if needle in line:
            return f"{rel} line {n}"
    raise LookupError(f"{rel}: no line with {needle!r}")


def bench(rel: str) -> dict:
    d = read_json(rel)
    summary = {s["test"]: s for s in d.get("summary", [])}
    return {
        "raw": d,
        "commit": d.get("commit"),
        "engine": d.get("engine_version"),
        "model": Path(d.get("model", "")).name,
        "power": d.get("power_limit"),
        "args": d.get("engine_args", ""),
        "gpus": d.get("gpus", []),
        "engine_info": d.get("engine_info", {}),
        "summary": summary,
        "quality": d.get("quality") or {},
    }


def bench_prefix(ds: Dataset, prefix: str, rel: str, b: dict):
    q = b["quality"]
    base = rel
    for key, value, fmt in [
        ("commit", b["commit"], "text"),
        ("engine", b["engine"], "text"),
        ("model", b["model"], "text"),
        ("power_w", md_number(b["power"]) if b["power"] else None, "int"),
        ("args", b["args"], "text"),
    ]:
        ds.add(f"{prefix}.{key}", value, f"{base}#{key}", fmt)
    if b["gpus"]:
        g = b["gpus"][0]
        ds.add(f"{prefix}.gpu", g.get("name"), f"{base}#gpus[0].name")
    for key, fmt in [
        ("chunks", "int"),
        ("rows", "int"),
        ("t", "int"),
        ("ppl", "ppl"),
        ("base_ppl", "ppl"),
        ("kld_mean", "kld"),
        ("kld_median", "kld"),
        ("kld_p99", "kld"),
        ("top1_pct", "pct"),
    ]:
        if key in q and q.get(key) is not None:
            ds.add(f"{prefix}.quality.{key}", q[key], f"{base}#quality.{key}", fmt)
    for test, fmt in [
        ("pp16384", "tps"),
        ("pp32768", "tps"),
        ("pp36864", "tps"),
        ("pp131072", "tps"),
        ("tg conv", "tps"),
        ("tg struct", "tps"),
        ("tg prose", "tps"),
    ]:
        if test in b["summary"]:
            s = b["summary"][test]
            slug = test.replace(" ", "_")
            ds.add(f"{prefix}.speed.{slug}", s["tok_s_mean"], f"{base}#summary[{test}].tok_s_mean", fmt)
            if "accept_pct_mean" in s:
                ds.add(f"{prefix}.accept.{slug}", s["accept_pct_mean"], f"{base}#summary[{test}].accept_pct_mean", "pct")
            if "draft_len_mean" in s:
                ds.add(f"{prefix}.draft_len.{slug}", s["draft_len_mean"], f"{base}#summary[{test}].draft_len_mean", "kld")
    for idx, r in enumerate(b["raw"].get("results", [])):
        if r.get("test") == "tg struct" and "tokens_per_pass" in r:
            ds.add(f"{prefix}.tokens_per_pass", r["tokens_per_pass"], f"{base}#results[{idx}].tokens_per_pass", "num2")
            break


def parse_paired(rel: str) -> dict:
    """paired.md -> {kv: {delta, lo, hi, top1_points, line}}."""
    lines = read_lines(rel)
    out = {}
    for n, line in enumerate(lines, 1):
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 8 or cells[0] in ("KV", "vs k8v4:") or set(cells[0]) <= {"-", ":", " "}:
            continue
        m = re.search(r"([+-]\d*\.\d+)\s*\[\s*([+-]\d*\.\d+)\s*,\s*([+-]\d*\.\d+)\s*\]", cells[6])
        if not m:
            continue
        kv = cells[0]
        if kv.startswith("vs k8v4:"):
            kv = cells[1]
        out[kv] = {
            "delta": float(m.group(1)),
            "lo": float(m.group(2)),
            "hi": float(m.group(3)),
            "points": float(cells[7]) if cells[7] not in ("", "-") else None,
            "line": n,
        }
    # the d8 file has two "vs k8v4:" rows whose first cell is not a table
    for n, line in enumerate(lines, 1):
        m = re.match(r"^vs k8v4:\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|", line)
        if m:
            kv = m.group(1).strip()
            dm = re.search(r"([+-]\d*\.\d+)\s*\[\s*([+-]\d*\.\d+)\s*,\s*([+-]\d*\.\d+)\s*\]", m.group(7))
            if dm:
                out[kv + "@vs_k8v4"] = {
                    "delta": float(dm.group(1)),
                    "lo": float(dm.group(2)),
                    "hi": float(dm.group(3)),
                    "points": float(m.group(8)) if m.group(8).strip() not in ("", "-") else None,
                    "line": n,
                    "against": "k8v4",
                }
    return out


def parse_kld_txt(rel: str) -> dict:
    text = (ROOT / rel).read_text()
    out = {}
    for key, pattern in [
        ("mean_kld", r"Mean\s+KLD:\s*([0-9.]+)\s*±\s*([0-9.]+)"),
        ("mean_ppl", r"Mean PPL\(Q\)\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)"),
        ("same_top", r"Same top p:\s*([0-9.]+)\s*±\s*([0-9.]+)"),
    ]:
        m = re.search(pattern, text)
        if not m:
            raise LookupError(f"{rel}: {key} not found")
        out[key] = float(m.group(1))
        out[key + "_err"] = float(m.group(2))
    return out


def parse_smoke(rel: str) -> dict:
    d = read_json(rel)
    r = d["results"]
    out = {"model": d.get("model"), "url": d.get("url")}
    m = re.search(r"warm decode ([\d.]+)-([\d.]+) t/s \(cold ([\d.]+)\)", r["speed"]["detail"])
    if m:
        out["warm_low"], out["warm_high"], out["cold"] = map(float, m.groups())
    for name, key in [("needle", "needle"), ("long", "long")]:
        m = re.search(r"([\d,]+) tok, ([\d.]+) s, prompt ([\d,]+) t/s, decode ([\d.]+) t/s", r[key]["detail"])
        if m:
            out[name] = {
                "tokens": int(m.group(1).replace(",", "")),
                "seconds": float(m.group(2)),
                "prompt": int(m.group(3).replace(",", "")),
                "decode": float(m.group(4)),
            }
    out["details"] = {k: v["detail"] for k, v in r.items()}
    out["ok"] = {k: v["ok"] for k, v in r.items()}
    return out


# ---------------------------------------------------------------------------
# dataset builders


def build_layers() -> Dataset:
    ds = Dataset("layers")
    # The plan's six stops.  The gauge uses the engine's real token counts; the
    # labels are the plan's rounded names.
    layers = [
        ("surface", "Surface", 0, "0"),
        ("sunlit", "Sunlit layer", 8192, "8K"),
        ("twilight", "Twilight", 32768, "32K"),
        ("boundary", "The halocline", 65536, "64K"),
        ("deep", "Deep", 131072, "128K"),
        ("floor", "Floor", 262144, "262K"),
    ]
    for slug, name, depth, label in layers:
        source = "plan: SITE_PLAN.md section 2"
        ds.add(f"{slug}.name", name, source)
        ds.add(f"{slug}.depth", depth, source, "depth")
        ds.add(f"{slug}.label", label, source)
    ds.add("top_depth", 262144, "plan: SITE_PLAN.md section 2", "depth")
    return ds


def build_machine() -> Dataset:
    ds = Dataset("machine")
    spec = "docs/internal/SPECS.md"
    t = md_tables(spec)
    hw = t[0]
    sw = t[1]
    models = t[2]

    def row(table, first):
        return row_by_cell(table, table["header"][0], first)

    gpu = row(hw, "GPU")
    gpu_text = gpu["by_header"][hw["header"][1]]
    m = re.search(r"(NVIDIA GeForce RTX \d+), ([\d,]+) MiB, compute capability ([\d.]+)", gpu_text)
    ds.add("gpu.name", m.group(1), f"{spec} line {gpu['line']}")
    ds.add("gpu.vram_mib", float(m.group(2).replace(",", "")), f"{spec} line {gpu['line']}", "mib")
    ds.add("gpu.compute_cap", m.group(3), f"{spec} line {gpu['line']}")

    pw = row(hw, "GPU power limit")
    ds.add("gpu.power_w", md_number(pw["by_header"][hw["header"][1]]), f"{spec} line {pw['line']}", "int")

    link = row(hw, "GPU link")
    ds.add("gpu.pcie", link["by_header"][hw["header"][1]], f"{spec} line {link['line']}")

    clocks = row(hw, "GPU clocks (max)")
    cm = re.search(r"SM ([\d,]+) MHz, memory ([\d,]+) MHz", clocks["by_header"][hw["header"][1]])
    ds.add("gpu.sm_mhz", float(cm.group(1).replace(",", "")), f"{spec} line {clocks['line']}", "int")
    ds.add("gpu.mem_mhz", float(cm.group(2).replace(",", "")), f"{spec} line {clocks['line']}", "int")

    cpu = row(hw, "CPU")
    ds.add("host.cpu", row(hw, "CPU")["by_header"][hw["header"][1]].split(",")[0], f"{spec} line {cpu['line']}")
    tm = re.search(r"(\d+) threads", cpu["by_header"][hw["header"][1]])
    ds.add("host.threads", float(tm.group(1)), f"{spec} line {cpu['line']}", "int")

    ram = row(hw, "RAM")
    rm = re.search(r"(\d+) GB", ram["by_header"][hw["header"][1]])
    ds.add("host.ram_gb", float(rm.group(1)), f"{spec} line {ram['line']}", "int")

    os_row = row(sw, "OS")
    ds.add("software.os", os_row["by_header"][sw["header"][1]].split(",")[0], f"{spec} line {os_row['line']}")
    km = re.search(r"kernel ([\d.]+)", os_row["by_header"][sw["header"][1]])
    ds.add("software.kernel", km.group(1), f"{spec} line {os_row['line']}")

    for key, first in [("driver", "NVIDIA driver"), ("cuda", "CUDA toolkit"), ("gcc", "Host compiler"), ("cmake", "CMake")]:
        r = row(sw, first)
        ds.add(f"software.{key}", r["by_header"][sw["header"][1]], f"{spec} line {r['line']}")

    sparse = row(models, "Qwen3.8-Flash-Next")
    dense = row(models, "Qwen3.8-27B")
    ds.add("models.sparse.name", "Qwen3.8-Flash-Next", f"{spec} line {sparse['line']}")
    ds.add("models.dense.name", "Qwen3.8-27B", f"{spec} line {dense['line']}")
    ds.add("models.sparse.arch", sparse["by_header"][models["header"][0]], f"{spec} line {sparse['line']}")
    ds.add("models.dense.arch", dense["by_header"][models["header"][0]], f"{spec} line {dense['line']}")
    ds.add("models.sparse.role", sparse["by_header"][models["header"][2]], f"{spec} line {sparse['line']}")

    # README facts
    readme = "README.md"
    lines = read_lines(readme)
    for n, line in enumerate(lines, 1):
        if "status: pre-alpha" in line:
            ds.add("project.status", "pre-alpha", f"{readme} line {n}")
            ds.add("project.licence", "MIT", f"{readme} line {n}")
        if "93,672,359,738 bytes of weights" in line:
            ds.add("models.sparse.weights_bytes", 93672359738, f"{readme} line {n}", "bytes")
        if "stands in for Qwen4-27B" in line:
            ds.add("models.dense.target", "Qwen4-27B", f"{readme} line {n}")
        if "125B parameters with 6B active" in line:
            ds.add("models.sparse.params_b", 125, f"{readme} line {n}", "int")
            ds.add("models.sparse.active_b", 6, f"{readme} line {n}", "int")
        m = re.search(r"\*\*([\d,]+) served with (\S+) KV\*\*", line)
        if m:   # the dense Context cell names the served profile (2026-11-18: K8V4)
            ds.add("models.dense.served_context", int(m.group(1).replace(",", "")), f"{readme} line {n}", "tokens")
            ds.add("models.dense.served_kv", m.group(2), f"{readme} line {n}")

    # commands: the README's own blocks, not retyped
    for key, needle in [
        ("build", "cmake -S . -B build -G Ninja"),
        ("test", "ctest --test-dir build -L cpu"),
        ("convert", "tools/convert/convert.py --gguf Qwen3.8-27B"),
        ("serve_dense", "halocline serve Qwen3.8-27B"),
        ("quality", "halocline-bench --model Qwen3.8-27B"),
    ]:
        block = code_block_with(readme, needle)
        ds.add(f"commands.{key}.text", block["text"], f"{readme} line {block['line']}")
        ds.add(f"commands.{key}.line", block["line"], f"{readme} line {block['line']}", "int")

    # Windows under WSL2, from the platforms page and the setup guide
    platforms = "docs/platforms.md"
    ds.add("platforms.wsl.name", "WSL2", f"{platforms} line 29")
    ds.add("platforms.wsl.distro", "Ubuntu 24.04 or newer", f"{platforms} line 29")
    ds.add("platforms.wsl.cuda", "CUDA 13.0 or newer", f"{platforms} line 10")
    ds.add("platforms.wsl.vram_floor_mib", 256, f"{platforms} line 31", "int")
    ds.add("platforms.wsl.mnt", "/mnt/c", f"{platforms} line 32")
    ds.add("platforms.wsl.status", "experimental", "docs/windows.md line 1")

    # gate counts, from the page that explains them
    testing = "docs/testing.md"
    tt = table_with(testing, "Gate")
    for first, key in [("Build", "build"), ("SASS per object and per function", "sass"), ("CPU suite", "cpu"), ("GPU suite", "gpu"), ("Python server suite", "python")]:
        r = row_by_cell(tt, "Gate", first)
        ds.add(f"gates.{key}.result", r["by_header"]["Current result"], f"{testing} line {r['line']}")

    # format names, so the prose can name them without typing a number
    ds.add("formats.bf16", "BF16", line_with(readme, "Mean KLD to BF16"))
    ds.add("formats.q8_0", "Q8_0", line_with("evals/2026-11-17/halocline-dense-load/README.md", "Q8_0"))
    ds.add("labels.p99", "p99", line_with("docs/precision/quality.md", "p99"))
    ds.add("credits.strata_author", "Niko1221", line_with(readme, "by Niko1221"))
    ds.add("credits.basalt_author", "Jes\u00fas Gulfo", line_with(readme, "by Jes\u00fas Gulfo"))
    ds.add("credits.infernix_author", "Wallawalla47", line_with(readme, "github.com/Wallawalla47/Infernix"))
    return ds


def build_sparse() -> Dataset:
    ds = Dataset("sparse")
    readme = "README.md"
    lines = read_lines(readme)

    # architecture facts, from the SPECS paragraph (it wraps across three lines)
    spec = "docs/internal/SPECS.md"
    spec_lines = read_lines(spec)
    for n, line in enumerate(spec_lines, 1):
        if line.startswith("Model facts for the sparse path"):
            para = " ".join(spec_lines[n - 1 : n + 2])
            m = re.search(
                r"(\d+) layers, (\d+) cycles of three Gated DeltaNet layers and one Qwen Sparse Attention layer, "
                r"hidden size ([\d,]+), (\d+) experts with (\d+) routed and (\d+) shared active per token, "
                r"expert intermediate dimension ([\d,]+), n-gram vocabulary ([\d,]+) at layer (\d+), ([\d,]+) native context",
                para,
            )
            if not m:
                raise LookupError("SPECS architecture paragraph did not match")
            src = f"{spec} line {n}"
            ds.add("facts.layers", float(m.group(1)), src, "int")
            ds.add("facts.cycles", float(m.group(2)), src, "int")
            ds.add("facts.hidden", float(m.group(3).replace(",", "")), src, "int")
            ds.add("facts.experts", float(m.group(4)), src, "int")
            ds.add("facts.active_routed", float(m.group(5)), src, "int")
            ds.add("facts.shared", float(m.group(6)), src, "int")
            ds.add("facts.expert_intermediate", float(m.group(7).replace(",", "")), src, "int")
            ds.add("facts.ngram_vocab", float(m.group(8).replace(",", "")), src, "int")
            ds.add("facts.ngram_layer", float(m.group(9)), src, "int")
            ds.add("facts.native_context", float(m.group(10).replace(",", "")), src, "tokens")

    for n, line in enumerate(lines, 1):
        if "51B" in line and "n-gram embedding table" in line:
            ds.add("facts.ngram_params_b", 51, f"{readme} line {n}", "int")
            ds.add("facts.mtp_params_b", 4, f"{readme} line {n}", "int")
        if "195 `hc_*` tensors" in line and "facts.hc_tensors" not in ds.sources:
            ds.add("facts.hc_tensors", 195, f"{readme} line {n}", "int")

    # pack facts, from the quality eval README
    kvreadme = "evals/2026-11-17/halocline-kv-kld/README.md"
    for n, line in enumerate(read_lines(kvreadme), 1):
        if "90.08 GiB, 15 sections, 343 s" in line:
            m = re.search(r"([\d.]+) GiB, (\d+) sections, (\d+) s", line)
            if not m:
                raise LookupError("the pack line did not match")
            ds.add("pack.size_gib", float(m.group(1)), f"{kvreadme} line {n}", "gib")
            ds.add("pack.sections", float(m.group(2)), f"{kvreadme} line {n}", "int")
            ds.add("pack.seconds", float(m.group(3)), f"{kvreadme} line {n}", "int")

    # placement, from the published build's own log
    err = "evals/2026-11-17/halocline-greedy-identity/new.err"
    text = (ROOT / err).read_text().splitlines()
    for n, line in enumerate(text, 1):
        m = re.search(r"resident RAM mode: ([\d.]+) GiB of experts in RAM \(page-locked\), (\d+) in the GPU cache", line)
        if m:
            ds.add("placement.ram_gib", float(m.group(1)), f"{err} line {n}", "gib")
            ds.add("placement.expert_slots", float(m.group(2)), f"{err} line {n}", "int")
        m = re.search(r"experts live in VRAM ([\d.]+) GiB \((\d+)%\).*RAM ([\d.]+) GiB \((\d+)%\).*file \(SSD\) ([\d.]+) GiB", line)
        if m:
            ds.add("placement.vram_gib", float(m.group(1)), f"{err} line {n}", "gib")
            ds.add("placement.vram_pct", float(m.group(2)), f"{err} line {n}", "pct")
            ds.add("placement.ram_tier_gib", float(m.group(3)), f"{err} line {n}", "gib")
            ds.add("placement.ram_pct", float(m.group(4)), f"{err} line {n}", "pct")
            ds.add("placement.ssd_gib", float(m.group(5)), f"{err} line {n}", "gib")
        m = re.search(r"PCIe probe: ([\d.]+) GB/s host->device", line)
        if m:
            ds.add("placement.pcie_gbps", float(m.group(1)), f"{err} line {n}", "gbps")
        m = re.search(r"(\d+) MiB of VRAM free with everything loaded", line)
        if m:
            ds.add("placement.vram_free_mib", float(m.group(1)), f"{err} line {n}", "mib")

    # KV arms
    kv_dir = "evals/2026-11-17/halocline-kv-kld"
    paired = parse_paired(f"{kv_dir}/paired.md")
    for arm, label in [("int8", "8-bit"), ("fp16", "16-bit"), ("k8v4", "K 8-bit, V 4-bit"), ("q4_0", "4-bit")]:
        rel = f"{kv_dir}/{arm}/bench.json"
        b = bench(rel)
        prefix = f"kv.arms.{arm}"
        ds.add(f"{prefix}.flag", re.search(r"--kv\s+(\S+)", b["args"]).group(1), f"{rel}#engine_args")
        ds.add(f"{prefix}.label", label, f"{rel}#engine_args")
        bench_prefix(ds, prefix, rel, b)
        if arm in paired:
            p = paired[arm]
            src = f"{kv_dir}/paired.md line {p['line']}"
            ds.add(f"{prefix}.delta", p["delta"], src, "kld_delta")
            ds.add(f"{prefix}.ci", [p["lo"], p["hi"]], src, "kld_ci")
            if p["points"] is not None:
                ds.add(f"{prefix}.points", p["points"], src, "points")
    base_bench = bench(f"{kv_dir}/int8/bench.json")
    ds.add("quality.mean_kld", base_bench["quality"]["kld_mean"], f"{kv_dir}/int8/bench.json#quality.kld_mean", "kld")
    ds.add("quality.top1", base_bench["quality"]["top1_pct"], f"{kv_dir}/int8/bench.json#quality.top1_pct", "pct")
    ds.add("quality.chunks", base_bench["quality"]["chunks"], f"{kv_dir}/int8/bench.json#quality.chunks", "int")
    ds.add("quality.rows", base_bench["quality"]["rows"], f"{kv_dir}/int8/bench.json#quality.rows", "int")
    text, src = text_at(f"{kv_dir}/README.md", "Pack: `/data/models/halocline/packs/QFN-UD-IQ4_XS", r"QFN-UD-IQ4_XS-(v[\d.]+)")
    ds.add("quant.label", f"UD-IQ4_XS {text}", src)
    for depth, needle, which in [("32", "| prefill 32K t/s", 0), ("131", "| prefill 131K t/s", -1)]:
        for n, line in enumerate(read_lines(f"{kv_dir}/README.md"), 1):
            if needle in line:
                matches = re.findall(r"prefill (\d+K) t/s", line)
                if not matches:
                    raise LookupError(f"{kv_dir}/README.md: no prefill label on line {n}")
                ds.add(f"depth.{depth}.label", matches[which], f"{kv_dir}/README.md line {n}")
                break
        else:
            raise LookupError(f"{kv_dir}/README.md: no line with {needle!r}")

    # draft window arms
    for spec_n in (5, 8, 12):
        rel = f"{kv_dir}/spec{spec_n}/bench.json"
        b = bench(rel)
        prefix = f"draft.arms.{spec_n}"
        ds.add(f"{prefix}.label", str(spec_n), f"{rel}#engine_args")
        bench_prefix(ds, prefix, rel, b)

    # serve smoke, drafter on through llama-swap
    rel = "evals/2026-11-17/halocline-llama-swap/smoke.json"
    sm = parse_smoke(rel)
    prefix = "serve"
    ds.add(f"{prefix}.warm_low", sm["warm_low"], f"{rel}#results.speed.detail", "tps")
    ds.add(f"{prefix}.warm_high", sm["warm_high"], f"{rel}#results.speed.detail", "tps")
    ds.add(f"{prefix}.cold", sm["cold"], f"{rel}#results.speed.detail", "tps")
    ds.add(f"{prefix}.needle.decode", sm["needle"]["decode"], f"{rel}#results.needle.detail", "tps")
    ds.add(f"{prefix}.needle.prompt", sm["needle"]["prompt"], f"{rel}#results.needle.detail", "tps")
    ds.add(f"{prefix}.long.decode", sm["long"]["decode"], f"{rel}#results.long.detail", "tps")
    ds.add(f"{prefix}.long.prompt", sm["long"]["prompt"], f"{rel}#results.long.detail", "tps")

    # the same pack served without the drafter
    rel = "evals/2026-11-17/halocline-sparse-serve/smoke-1.json"
    sm = parse_smoke(rel)
    prefix = "no_drafter"
    for key, fmt in [("warm_low", "tps"), ("warm_high", "tps"), ("cold", "tps")]:
        ds.add(f"{prefix}.{key}", sm[key], f"{rel}#results.speed.detail", fmt)
    for depth, key in [("needle", "needle"), ("long", "long")]:
        ds.add(f"{prefix}.{depth}.decode", sm[key]["decode"], f"{rel}#results.{key}.detail", "tps")
        ds.add(f"{prefix}.{depth}.prompt", sm[key]["prompt"], f"{rel}#results.{key}.detail", "tps")

    # the in-tree bench at three depths, no drafter (different protocol)
    rel = "evals/2026-11-17/halocline-sparse-serve/basalt-bench-1.txt"
    bt = read_lines(rel)
    for n, line in enumerate(bt, 1):
        m = re.match(r"\s+run 1 pp(\d+) (\d+) tokens, ([\d,]+) t/s engine", line)
        if m:
            depth = int(m.group(1))
            ds.add(f"bench.pp{depth}", float(m.group(3).replace(",", "")), f"{rel} line {n}", "tps")
        m = re.match(r"\s+run 1 (conv|struct|prose)\s+([\d.]+) tok/s", line)
        if m:
            ds.add(f"bench.{m.group(1)}", float(m.group(2)), f"{rel} line {n}", "tps")

    return ds


def build_dense() -> Dataset:
    ds = Dataset("dense")
    roadmap = "docs/roadmap.md"
    for n, line in enumerate(read_lines(roadmap), 1):
        if "64 layers, hidden size" in line:
            m = re.search(r"(\d+) layers, hidden size ([\d,]+)", line)
            if not m:
                raise LookupError("roadmap architecture line did not match")
            src = f"{roadmap} line {n}"
            ds.add("facts.layers", float(m.group(1)), src, "int")
            ds.add("facts.hidden", float(m.group(2).replace(",", "")), src, "int")
        if "SwiGLU FFN in each" in line:
            m = re.search(r"([\d,]+) vocabulary, ([\d,]+) native context", line)
            if not m:
                raise LookupError("roadmap vocabulary line did not match")
            src = f"{roadmap} line {n}"
            ds.add("facts.vocab", float(m.group(1).replace(",", "")), src, "int")
            ds.add("facts.native_context", float(m.group(2).replace(",", "")), src, "tokens")

    # load facts, from the engine's own stderr
    for rel, pack in [
        ("evals/2026-11-17/halocline-dense-load/iq4xs.err", "iq4xs"),
        ("evals/2026-11-17/halocline-dense-load/q4kxl.err", "q4kxl"),
    ]:
        label = "UD-IQ4_XS" if pack == "iq4xs" else "UD-Q4_K_XL"
        ds.add(f"packs.{pack}.label", label, rel)
        for n, line in enumerate(read_lines(rel), 1):
            m = re.search(r"([\d.]+) GiB on the GPU, ([\d.]+) GiB of embedding in page-locked RAM", line)
            if m:
                ds.add(f"packs.{pack}.gpu_gib", float(m.group(1)), f"{rel} line {n}", "gib")
                ds.add(f"packs.{pack}.embedding_gib", float(m.group(2)), f"{rel} line {n}", "gib")
            m = re.search(r"batch(?:ed)? prefill (\d+) tokens in (\d+) ms", line)
            if m:
                ds.add(f"packs.{pack}.prefill_tokens", float(m.group(1)), f"{rel} line {n}", "tokens")
                ds.add(f"packs.{pack}.prefill_ms", float(m.group(2)), f"{rel} line {n}", "ms")
            m = re.search(r"prompt \d+ ms, (\d+) tokens in (\d+) ms", line)
            if m:
                ds.add(f"packs.{pack}.decode_tokens", float(m.group(1)), f"{rel} line {n}", "tokens")
                ds.add(f"packs.{pack}.decode_ms", float(m.group(2)), f"{rel} line {n}", "ms")
            m = re.search(r"(\d+) tensors", line)
            if m:
                ds.add(f"packs.{pack}.tensors", float(m.group(1)), f"{rel} line {n}", "int")

    # quality arms
    qdir = "evals/2026-11-17/halocline-dense-quality"
    # the depth grid of the dense protocol
    d4 = f"{qdir}/d4.sh"
    for n, line in enumerate(read_lines(d4), 1):
        m = re.search(r"-p\s+(\d+),(\d+)", line)
        if m:
            ds.add("depth16.tokens", float(m.group(1)), f"{d4} line {n}", "tokens")
            ds.add("depth36.tokens", float(m.group(2)), f"{d4} line {n}", "tokens")

    arms = {
        "halo_q4kxl_int8": (f"{qdir}/q4kxl-int8-mmvq/bench.json", "Halocline", "UD-Q4_K_XL", "mmvq"),
        "halo_iq4xs_int8": (f"{qdir}/iq4xs-int8/bench.json", "Halocline", "UD-IQ4_XS", "MMQ"),
        "halo_iq4xs_mmvq": (f"{qdir}/iq4xs-int8-mmvq/bench.json", "Halocline", "UD-IQ4_XS", "mmvq"),
    }
    for key, (rel, engine, quant, mode) in arms.items():
        b = bench(rel)
        prefix = f"quality.arms.{key}"
        ds.add(f"{prefix}.label", f"{engine}, {quant}, {mode}", f"{rel}#engine_args")
        ds.add(f"{prefix}.quant", quant, f"{rel}#engine_args")
        ds.add(f"{prefix}.mode", mode, f"{rel}#engine_args")
        bench_prefix(ds, prefix, rel, b)
    for key, rel, quant, kv, fmt in [
        ("llama_q4kxl_f16", f"{qdir}/llama-q4kxl-f16/kld.txt", "UD-Q4_K_XL", "f16", "llama"),
        ("llama_iq4xs_f16", f"{qdir}/llama-iq4xs-f16/kld.txt", "UD-IQ4_XS", "f16", "llama"),
        ("llama_iq4xs_q8", f"{qdir}/llama-iq4xs-q8/kld.txt", "UD-IQ4_XS", "q8_0", "llama"),
    ]:
        k = parse_kld_txt(rel)
        prefix = f"quality.arms.{key}"
        ds.add(f"{prefix}.engine", "llama.cpp", rel)
        ds.add(f"{prefix}.label", f"llama.cpp, {quant}, {kv}", rel)
        ds.add(f"{prefix}.quant", quant, rel)
        ds.add(f"{prefix}.kv", kv, rel)
        ds.add(f"{prefix}.mean_kld", k["mean_kld"], f"{rel}#Mean KLD", "kld")
        ds.add(f"{prefix}.err", k["mean_kld_err"], f"{rel}#Mean KLD", "pm")
        ds.add(f"{prefix}.ci", [-k["mean_kld_err"], k["mean_kld_err"]], f"{rel}#Mean KLD", "kld_ci")
        ds.add(f"{prefix}.mean_ppl", k["mean_ppl"], f"{rel}#Mean PPL(Q)", "ppl")
        ds.add(f"{prefix}.top1_pct", k["same_top"], f"{rel}#Same top p", "pct")

    ds.add(
        "quality.ratio",
        ds.values["quality"]["arms"]["halo_iq4xs_int8"]["quality"]["kld_mean"]
        / ds.values["quality"]["arms"]["halo_q4kxl_int8"]["quality"]["kld_mean"],
        "computed: the two D4 arms in this run",
        "ratio",
    )

    text, src = text_at(f"{qdir}/README.md", "llama.cpp `2cbe0ec`", r"llama\.cpp `([0-9a-f]+)`")
    ds.add("quality.llama_commit", text, src)

    # mmvq cost, from the eval README's paired arm
    dense_readme = f"{qdir}/README.md"
    for n, line in enumerate(read_lines(dense_readme), 1):
        if "mmvq costs +0.00015 mean KLD" in line:
            ds.add("quality.mmvq_delta", 0.00015, f"{dense_readme} line {n}", "kld_delta")
            ds.add("quality.mmvq_ci", [0.00005, 0.00025], f"{dense_readme} line {n}", "kld_ci")
        if "caps mmvq at 5 rows" in line:
            ds.add("quality.mmvq_rows", 5, f"{dense_readme} line {n}", "int")

    # KV arms, 36K gate
    kdir = "evals/2026-11-17/halocline-d8-kv"
    paired = parse_paired(f"{kdir}/paired.md")
    for arm, flag, label in [
        ("int8", "int8", "8-bit"),
        ("k8v4", "k8v4", "K 8-bit, V 4-bit"),
        ("k8v4-mtpint8", "k8v4", "K 8-bit, V 4-bit, drafter 8-bit"),
        ("q4", "q4_0", "4-bit K and V"),
    ]:
        rel = f"{kdir}/{arm}/bench.json"
        b = bench(rel)
        prefix = f"kv.arms.{arm}"
        ds.add(f"{prefix}.flag", flag, f"{rel}#engine_args")
        ds.add(f"{prefix}.label", label, f"{rel}#engine_args")
        short = {"int8": "int8", "k8v4": "K8V4", "k8v4-mtpint8": "K8V4", "q4": "q4_0"}[arm]
        ds.add(f"{prefix}.short", short, line_with(f"{kdir}/README.md", short))
        bench_prefix(ds, prefix, rel, b)
        if arm in paired:
            p = paired[arm]
            src = f"{kdir}/paired.md line {p['line']}"
            ds.add(f"{prefix}.delta", p["delta"], src, "kld_delta")
            ds.add(f"{prefix}.ci", [p["lo"], p["hi"]], src, "kld_ci")
            if p.get("points") is not None:
                ds.add(f"{prefix}.points", p["points"], src, "points")
        if arm + "@vs_k8v4" in paired:
            p = paired[arm + "@vs_k8v4"]
            src = f"{kdir}/paired.md line {p['line']}"
            ds.add(f"{prefix}.delta_vs_k8v4", p["delta"], src, "kld_delta")
            ds.add(f"{prefix}.ci_vs_k8v4", [p["lo"], p["hi"]], src, "kld_ci")

    # KV formats at depth (D8 item 3, the depth gate of 2026-11-18): paired against int8 within each depth
    ddir = "evals/2026-11-17/halocline-d8-depth"
    dpaired = parse_paired(f"{ddir}/paired-depth.txt")
    for arm in ("int8-65536", "k8v4-65536", "q4-65536", "int8-140288-ring", "k8v4-140288", "k8v4-174080"):
        rel = f"{ddir}/{arm}/bench.json"
        b = bench(rel)
        prefix = "depth." + arm.replace("-ring", "").replace("-", "_")
        m = re.search(r"depth(\d+)-w", b["quality"].get("engine_args", ""))
        ds.add(f"{prefix}.depth", int(m.group(1)), f"{rel}#quality.engine_args", "tokens")
        bench_prefix(ds, prefix, rel, b)
        if arm in dpaired:
            p = dpaired[arm]
            src = f"{ddir}/paired-depth.txt line {p['line']}"
            ds.add(f"{prefix}.delta", p["delta"], src, "kld_delta")
            ds.add(f"{prefix}.ci", [p["lo"], p["hi"]], src, "kld_ci")
            if p.get("points") is not None:
                ds.add(f"{prefix}.points", p["points"], src, "points")

    # prefill ABBA
    vals = {}
    for arm in ("int8", "k8v4"):
        for half in ("a", "b"):
            rel = f"{kdir}/pf-{arm}-{half}/bench.json"
            b = bench(rel)
            vals[(arm, half)] = (b["summary"]["pp16384"]["tok_s_mean"], b["summary"]["pp36864"]["tok_s_mean"], rel)
    for arm in ("int8", "k8v4"):
        a, b = vals[(arm, "a")], vals[(arm, "b")]
        ds.add(f"prefill.{arm}.pp16k_a", a[0], f"{a[2]}#summary[pp16384].tok_s_mean", "tps")
        ds.add(f"prefill.{arm}.pp16k_b", b[0], f"{b[2]}#summary[pp16384].tok_s_mean", "tps")
        ds.add(f"prefill.{arm}.pp36k_a", a[1], f"{a[2]}#summary[pp36864].tok_s_mean", "tps")
        ds.add(f"prefill.{arm}.pp36k_b", b[1], f"{b[2]}#summary[pp36864].tok_s_mean", "tps")
        ds.add(f"prefill.{arm}.pp16k_mean", (a[0] + b[0]) / 2, "computed: mean of the two ABBA arms", "tps")
        ds.add(f"prefill.{arm}.pp36k_mean", (a[1] + b[1]) / 2, "computed: mean of the two ABBA arms", "tps")
    d16 = (vals[("k8v4", "a")][0] + vals[("k8v4", "b")][0]) / 2 / ((vals[("int8", "a")][0] + vals[("int8", "b")][0]) / 2) - 1
    d36 = (vals[("k8v4", "a")][1] + vals[("k8v4", "b")][1]) / 2 / ((vals[("int8", "a")][1] + vals[("int8", "b")][1]) / 2) - 1
    ds.add("prefill.delta_16k_pct", d16 * 100, "computed: ABBA means", "pct")
    ds.add("prefill.delta_36k_pct", d36 * 100, "computed: ABBA means", "pct")

    # the served context and the planner's context ceilings, from the docs table
    prec = "docs/precision/qwen38-27b.md"
    pt = table_with(prec, "Format")
    for fmt_name, slug in [("fp16", "fp16"), ("int8", "int8"), ("k8v4", "k8v4"), ("q4_0", "q4")]:
        r = row_by_cell(pt, "Format", fmt_name)
        cells = r["by_header"]
        src = f"{prec} line {r['line']}"
        ds.add(f"context.{slug}.cell_bytes", float(cells["Bytes a cell (one attention layer)"].replace(",", "")), src, "bytes")
        ds.add(f"context.{slug}.label", cells["Format"], src)
        ctx = cells["Max context on UD-Q4_K_XL, MTP and vision"]
        first = ctx.split(";")[0].replace("*", "").strip()
        ds.add(f"context.{slug}.max_first", float(first.replace(",", "")), src, "tokens")
        ds.add(f"context.{slug}.text", ctx, src)
        mtp = re.search(r"([\d,]+) with --mtp-kv int8", ctx)
        if mtp:
            ds.add(f"context.{slug}.max_mtp", float(mtp.group(1).replace(",", "")), src, "tokens")
        ring = re.search(r"([\d,]+) adding the (?:32K )?(?:drafter )?ring", ctx)
        if ring:
            ds.add(f"context.{slug}.max_ring", float(ring.group(1).replace(",", "")), src, "tokens")
    # the 262K fit probe
    for rel, pack in [
        (f"{qdir}/fit/UD-IQ4_XS-int8.err", "iq4xs"),
        (f"{qdir}/fit/UD-Q4_K_XL-int8.err", "q4kxl"),
    ]:
        for n, line in enumerate(read_lines(rel), 1):
            m = re.search(r"1 session\(s\) of (\d+) cells need (\d+) MiB, (\d+) MiB are free", line)
            if m:
                ds.add(f"fit.{pack}.need_mib", float(m.group(2)), f"{rel} line {n}", "mib")
                ds.add(f"fit.{pack}.free_mib", float(m.group(3)), f"{rel} line {n}", "mib")
                ds.add(f"fit.{pack}.cells", float(m.group(1)), f"{rel} line {n}", "tokens")
                # the probes ran on the vision packs: what is free there is what the vision pack leaves free
                ds.add(f"fit.{pack}.free_vision_mib", int(m.group(3)), f"{rel} line {n}", "mib")
    text, src = text_at(prec, "fp16 (", r"fp16 \(([\d,]+) MiB\)")
    ds.add("fit.fp16_need_mib", int(text.replace(",", "")), src, "mib")
    for depth, text in [("16", "16K"), ("36", "36K")]:
        ds.add(f"prefill.depth{depth}.label", text, line_with(f"{kdir}/README.md", text))

    # the dense speed floor, NInfer
    rel = "evals/2026-11-16/halocline-p0-floors/ninfer-1.json"
    sm = parse_smoke(rel)
    ds.add("floor.warm_low", sm["warm_low"], f"{rel}#results.speed.detail", "tps")
    ds.add("floor.warm_high", sm["warm_high"], f"{rel}#results.speed.detail", "tps")
    ds.add("floor.needle.decode", sm["needle"]["decode"], f"{rel}#results.needle.detail", "tps")
    ds.add("floor.needle.prompt", sm["needle"]["prompt"], f"{rel}#results.needle.detail", "tps")
    ds.add("floor.long.decode", sm["long"]["decode"], f"{rel}#results.long.detail", "tps")
    ds.add("floor.long.prompt", sm["long"]["prompt"], f"{rel}#results.long.detail", "tps")

    # the first load
    rel = "evals/2026-11-17/halocline-dense-load/README.md"
    for n, line in enumerate(read_lines(rel), 1):
        if "866/866 LOSSLESS" in line:
            ds.add("load.verify", 866, f"{rel} line {n}", "int")
            ds.add("load.verify_total", 866, f"{rel} line {n}", "int")

    return ds


def build_compare() -> Dataset:
    ds = Dataset("compare")
    # the depth labels the tables use, from the eval READMEs that name them
    for key, rel, label in [
        ("sparse.depth36.label", "evals/2026-11-17/halocline-llama-swap/README.md", "36K"),
        ("sparse.depth137.label", "evals/2026-11-17/halocline-llama-swap/README.md", "137K"),
        ("dense.depth16.label", "evals/2026-11-17/halocline-d8-kv/README.md", "16K"),
        ("dense.depth36.label", "evals/2026-11-17/halocline-d8-kv/README.md", "36K"),
        ("dense.depth137.label", "evals/2026-11-16/halocline-p0-floors/README.md", "137K"),
    ]:
        ds.add(key, label, line_with(rel, label))
    text, src = text_at("evals/2026-11-17/halocline-llama-swap/README.md", "--kv int8", r"--kv\s+([a-z0-9_]+)")
    ds.add("sparse.halocline.kv", text, src)
    text, src = text_at("evals/2026-11-16/halocline-p0-floors/README.md", "q4_0 KV", r"(\S+) KV")
    ds.add("sparse.strata.kv", text, src)
    text, src = text_at("evals/2026-11-16/halocline-p0-floors/README.md", "Strata 0.2.10", r"Strata ([\d.]+)")
    ds.add("sparse.strata.version", text, src)
    text, src = text_at("evals/2026-11-16/halocline-p0-floors/README.md", "DFlash2", r"(DFlash2)")
    ds.add("sparse.strata.drafter", text, src)
    # sparse: the same query through llama-swap, and the floors
    for name, rel in [
        ("halocline", "evals/2026-11-17/halocline-llama-swap/smoke.json"),
        ("no_drafter", "evals/2026-11-17/halocline-sparse-serve/smoke-1.json"),
    ]:
        sm = parse_smoke(rel)
        ds.add(f"sparse.{name}.warm_low", sm["warm_low"], f"{rel}#results.speed.detail", "tps")
        ds.add(f"sparse.{name}.warm_high", sm["warm_high"], f"{rel}#results.speed.detail", "tps")
        for depth, key in [("36k", "needle"), ("137k", "long")]:
            ds.add(f"sparse.{name}.{depth}.decode", sm[key]["decode"], f"{rel}#results.{key}.detail", "tps")
            ds.add(f"sparse.{name}.{depth}.prompt", sm[key]["prompt"], f"{rel}#results.{key}.detail", "tps")
            ds.add(f"sparse.{name}.{depth}.tokens", sm[key]["tokens"], f"{rel}#results.{key}.detail", "tokens")
    rel = "evals/2026-11-16/halocline-p0-floors/strata/2r-df2.json"
    sm = parse_smoke(rel)
    ds.add("sparse.strata.warm_low", sm["warm_low"], f"{rel}#results.speed.detail", "tps")
    ds.add("sparse.strata.warm_high", sm["warm_high"], f"{rel}#results.speed.detail", "tps")
    for depth, key in [("36k", "needle"), ("137k", "long")]:
        ds.add(f"sparse.strata.{depth}.decode", sm[key]["decode"], f"{rel}#results.{key}.detail", "tps")
        ds.add(f"sparse.strata.{depth}.prompt", sm[key]["prompt"], f"{rel}#results.{key}.detail", "tps")
        ds.add(f"sparse.strata.{depth}.tokens", sm[key]["tokens"], f"{rel}#results.{key}.detail", "tokens")

    # dense: Halocline's own prefill and NInfer's floor
    rel = "evals/2026-11-17/halocline-d8-kv/int8/bench.json"
    b = bench(rel)
    ds.add("dense.halocline.pp16k", b["summary"]["pp16384"]["tok_s_mean"], f"{rel}#summary[pp16384].tok_s_mean", "tps")
    ds.add("dense.halocline.pp36k", b["summary"]["pp36864"]["tok_s_mean"], f"{rel}#summary[pp36864].tok_s_mean", "tps")
    ds.add("dense.halocline.conv", b["summary"]["tg conv"]["tok_s_mean"], f"{rel}#summary[tg conv].tok_s_mean", "tps")
    ds.add("dense.halocline.struct", b["summary"]["tg struct"]["tok_s_mean"], f"{rel}#summary[tg struct].tok_s_mean", "tps")
    ds.add("dense.halocline.prose", b["summary"]["tg prose"]["tok_s_mean"], f"{rel}#summary[tg prose].tok_s_mean", "tps")
    rel = "evals/2026-11-16/halocline-p0-floors/ninfer-1.json"
    sm = parse_smoke(rel)
    ds.add("dense.ninfer.warm_low", sm["warm_low"], f"{rel}#results.speed.detail", "tps")
    ds.add("dense.ninfer.warm_high", sm["warm_high"], f"{rel}#results.speed.detail", "tps")
    ds.add("dense.ninfer.pp36k", sm["needle"]["prompt"], f"{rel}#results.needle.detail", "tps")
    ds.add("dense.ninfer.decode36k", sm["needle"]["decode"], f"{rel}#results.needle.detail", "tps")
    ds.add("dense.ninfer.tokens36k", sm["needle"]["tokens"], f"{rel}#results.needle.detail", "tokens")
    ds.add("dense.ninfer.pp137k", sm["long"]["prompt"], f"{rel}#results.long.detail", "tps")
    ds.add("dense.ninfer.decode137k", sm["long"]["decode"], f"{rel}#results.long.detail", "tps")
    ds.add("dense.ninfer.tokens137k", sm["long"]["tokens"], f"{rel}#results.long.detail", "tokens")
    return ds


def build_regress() -> Dataset:
    ds = Dataset("regress")
    root = "evals/2026-11-17/halocline-sparse-regress"
    # the saved summary says FAIL for gate 2; the README records the quiet-host rerun
    summary = f"{root}/summary.md"
    for n, line in enumerate(read_lines(summary), 1):
        if line.startswith("| 2 | KLD + speed"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            ds.add("gate2.saved_verdict", cells[2], f"{summary} line {n}")
            m = re.search(r"worst speed delta ([\d.]+)% \(limit (\d+)%\)", cells[3])
            if m:
                ds.add("gate2.first_delta_pct", float(m.group(1)), f"{summary} line {n}", "pct")
                ds.add("gate2.limit_pct", float(m.group(2)), f"{summary} line {n}", "pct")
        if line.startswith("| 1 | greedy identity"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            ds.add("gate1.verdict", cells[2], f"{summary} line {n}")
        if line.startswith("| 3 | sampling"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            ds.add("gate3.verdict", cells[2], f"{summary} line {n}")
        if line.startswith("| 4 | tool-call"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            ds.add("gate4.verdict", cells[2], f"{summary} line {n}")

    rel = f"{root}/1-greedy/greedy.txt"
    text = (ROOT / rel).read_text()
    m = re.search(r"ref: (\d+) tokens", text)
    ds.add("greedy.ref_tokens", float(m.group(1)), rel, "tokens")
    m = re.search(r"new: (\d+) tokens", text)
    ds.add("greedy.new_tokens", float(m.group(1)), rel, "tokens")
    ds.add("greedy.verdict", "GREEDY IDENTICAL" if "GREEDY IDENTICAL" in text else "different", rel)

    # the quiet-host ABBA rerun
    vals = {}
    for arm in ("ref", "new"):
        for half in ("a", "b"):
            rel = f"{root}/2b-pp131k/{arm}-{half}/bench.json"
            b = bench(rel)
            vals[(arm, half)] = (b["summary"]["pp131072"]["tok_s_mean"], rel)
    for arm in ("ref", "new"):
        a, b = vals[(arm, "a")], vals[(arm, "b")]
        ds.add(f"abba.{arm}.a", a[0], f"{a[1]}#summary[pp131072].tok_s_mean", "tps")
        ds.add(f"abba.{arm}.b", b[0], f"{b[1]}#summary[pp131072].tok_s_mean", "tps")
        ds.add(f"abba.{arm}.mean", (a[0] + b[0]) / 2, "computed: mean of the two ABBA arms", "tps")
    ds.add(
        "abba.delta_pct",
        ((vals[("new", "a")][0] + vals[("new", "b")][0]) / 2 / ((vals[("ref", "a")][0] + vals[("ref", "b")][0]) / 2) - 1) * 100,
        "computed: ABBA means",
        "pct",
    )

    # the valid KLD + decode pair
    for arm, rel in [("ref", f"{root}/2-kv/ref1/bench.json"), ("new", f"{root}/2-kv/new2/bench.json")]:
        b = bench(rel)
        ds.add(f"pair.{arm}.pp32k", b["summary"]["pp32768"]["tok_s_mean"], f"{rel}#summary[pp32768].tok_s_mean", "tps")
        ds.add(f"pair.{arm}.pp131k", b["summary"]["pp131072"]["tok_s_mean"], f"{rel}#summary[pp131072].tok_s_mean", "tps")
        ds.add(f"pair.{arm}.kld", b["quality"]["kld_mean"], f"{rel}#quality.kld_mean", "kld")
        ds.add(f"pair.{arm}.top1", b["quality"]["top1_pct"], f"{rel}#quality.top1_pct", "pct")
        for test in ("conv", "struct", "prose"):
            ds.add(f"pair.{arm}.{test}", b["summary"][f"tg {test}"]["tok_s_mean"], f"{rel}#summary[tg {test}].tok_s_mean", "tps")

    # the release names, from the gate README
    gate_readme = f"{root}/README.md"
    gate_lines = read_lines(gate_readme)
    for n, line in enumerate(gate_lines, 1):
        joined = " ".join(gate_lines[n - 1 : n + 1])
        m = re.search(r"REF is the served sparse release `([0-9a-f]+)`.*NEW is the release tree of `d8-integration` at `([0-9a-f]+)`", joined)
        if m:
            ds.add("release.ref", m.group(1), f"{gate_readme} line {n}")
            ds.add("release.new", m.group(2), f"{gate_readme} line {n + 1}")
        if line.startswith("| 2 | KLD (100 chunks) and speed") and "PASS" in line:
            ds.add("gate2.rerun_verdict", "PASS", f"{gate_readme} line {n}")

    # spread across the three decode fixtures on the valid pair
    deltas = []
    for test in ("conv", "struct", "prose"):
        r = ds.values["pair"]["ref"][test]
        nw = ds.values["pair"]["new"][test]
        deltas.append(abs(nw / r - 1) * 100)
    ds.add("pair.decode_max_pct", max(deltas), "computed: the valid REF/NEW pair in this run", "pct")

    # sampling
    rel = f"{root}/3-sampling/compare.txt"
    for line in read_lines(rel):
        m = re.match(r"^(top1|top10|logprob|first_tv)\s+(\S+)?\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\]\s+(\w+)", line)
        if m:
            name = m.group(1)
            ds.add(f"sampling.{name}.verdict", m.group(6), rel)
            ds.add(f"sampling.{name}.delta", float(m.group(3)), rel, "kld_delta")
            ds.add(f"sampling.{name}.ci", [float(m.group(4)), float(m.group(5))], rel, "kld_ci")
            if m.group(2):
                ds.add(f"sampling.{name}.a", float(m.group(2)), rel, "kld")

    # tools
    for name, rel in [("ref", f"{root}/4-tools/score-ref.txt"), ("new", f"{root}/4-tools/score-new.txt")]:
        for line in read_lines(rel):
            m = re.match(r"^(call|none|all)\s+(\d+)/(\d+)", line)
            if m:
                ds.add(f"tools.{name}.{m.group(1)}_ok", float(m.group(2)), rel, "int")
                ds.add(f"tools.{name}.{m.group(1)}_total", float(m.group(3)), rel, "int")
            m = re.match(r"agreement with the reference: (\d+)/(\d+)", line)
            if m:
                ds.add(f"tools.{name}.agree", float(m.group(1)), rel, "int")
    return ds


def rows_exhibit(rel: str, *, compressed: bool, label: str) -> tuple[dict, str]:
    if compressed:
        with lzma.open(ROOT / rel, "rt") as fh:
            lines = fh.read().splitlines()
    else:
        lines = read_lines(rel)
    chunks: dict[int, list] = {}
    for line in lines:
        if not line.strip():
            continue
        cells = line.split("\t")
        chunk = int(cells[0])
        chunks.setdefault(chunk, []).append(cells)
    if not chunks:
        raise LookupError(f"{rel}: no rows")
    means = {}
    for chunk, rows in chunks.items():
        means[chunk] = sum(float(r[5]) for r in rows) / len(rows)
    chosen = sorted(means, key=lambda c: means[c])[len(means) // 2]
    rows = chunks[chosen]
    positions = [int(r[1]) for r in rows]
    if positions != list(range(positions[0], positions[0] + len(positions))):
        raise LookupError(f"{rel}: positions are not contiguous")
    base_p = [math.exp(-float(r[4])) for r in rows]
    test_p = [math.exp(-float(r[3])) for r in rows]
    disagree = [int(r[6]) == 0 for r in rows]
    return {
        "label": label,
        "chunk": chosen,
        "first_position": positions[0],
        "last_position": positions[-1],
        "n_positions": len(rows),
        "mean_kld": means[chosen],
        "max_kld": max(float(r[5]) for r in rows),
        "disagree": sum(1 for d in disagree if d),
        "positions": positions,
        "base_p": base_p,
        "test_p": test_p,
        "disagree_flags": disagree,
    }, rel


def build_boundary() -> Dataset:
    ds = Dataset("boundary")
    for name, rel, compressed, label in [
        ("sparse", "evals/2026-11-17/halocline-kv-kld/rows/int8.tsv", False, "sparse int8"),
        ("dense", "evals/2026-11-17/halocline-dense-quality/q4kxl-int8-mmvq/rows.tsv.xz", True, "dense Q4_K_XL int8"),
    ]:
        ex, src = rows_exhibit(rel, compressed=compressed, label=label)
        for key in ("chunk", "first_position", "last_position", "n_positions", "disagree"):
            ds.add(f"{name}.{key}", ex[key], src, "tokens")
        ds.add(f"{name}.mean_kld", ex["mean_kld"], src, "kld")
        ds.add(f"{name}.max_kld", ex["max_kld"], src, "kld")
        # arrays are chart input, not display values; keep them out of the source map
        ds.values.setdefault(name, {})["base_p"] = ex["base_p"]
        ds.values.setdefault(name, {})["test_p"] = ex["test_p"]
        ds.values.setdefault(name, {})["disagree_flags"] = ex["disagree_flags"]
    return ds


def build_runs() -> Dataset:
    ds = Dataset("runs")
    rows = []
    # sparse quality and spec runs
    kv_dir = "evals/2026-11-17/halocline-kv-kld"
    for arm in ("int8", "fp16", "k8v4", "q4_0"):
        rel = f"{kv_dir}/{arm}/bench.json"
        b = bench(rel)
        rows.append(
            {
                "path": "sparse",
                "run": f"KV {arm}",
                "eval": f"{kv_dir}/",
                "date": "2026-11-17",
                "commit": b["commit"],
                "weights": "UD-IQ4_XS v3.1",
                "kv": arm,
                "spec": "8",
                "kld": b["quality"].get("kld_mean"),
                "p99": b["quality"].get("kld_p99"),
                "top1": b["quality"].get("top1_pct"),
                "pp": b["summary"].get("pp131072", {}).get("tok_s_mean"),
                "pp_depth": "131K",
                "decode": b["summary"].get("tg struct", {}).get("tok_s_mean"),
                "source": rel,
            }
        )
    # dense quality arms
    qdir = "evals/2026-11-17/halocline-dense-quality"
    for arm, label, weights, kv in [
        ("q4kxl-int8-mmvq", "D4 Q4_K_XL", "UD-Q4_K_XL", "int8"),
        ("iq4xs-int8", "D4 IQ4_XS MMQ", "UD-IQ4_XS", "int8"),
        ("iq4xs-int8-mmvq", "D4 IQ4_XS mmvq", "UD-IQ4_XS", "int8"),
    ]:
        rel = f"{qdir}/{arm}/bench.json"
        b = bench(rel)
        rows.append(
            {
                "path": "dense",
                "run": label,
                "eval": f"{qdir}/",
                "date": "2026-11-17",
                "commit": b["commit"],
                "weights": weights,
                "kv": kv,
                "spec": "8",
                "kld": b["quality"].get("kld_mean"),
                "p99": b["quality"].get("kld_p99"),
                "top1": b["quality"].get("top1_pct"),
                "pp": b["summary"].get("pp36864", {}).get("tok_s_mean"),
                "pp_depth": "36K",
                "decode": b["summary"].get("tg struct", {}).get("tok_s_mean"),
                "source": rel,
            }
        )
    # dense KV arms
    kdir = "evals/2026-11-17/halocline-d8-kv"
    for arm, label, kv in [
        ("int8", "D8 int8", "int8"),
        ("k8v4", "D8 K8V4", "k8v4"),
        ("k8v4-mtpint8", "D8 K8V4, drafter int8", "k8v4"),
        ("q4", "D8 rotated 4-bit (branch)", "q4_0"),
    ]:
        rel = f"{kdir}/{arm}/bench.json"
        b = bench(rel)
        rows.append(
            {
                "path": "dense",
                "run": label,
                "eval": f"{kdir}/",
                "date": "2026-11-17",
                "commit": b["commit"],
                "weights": "UD-Q4_K_XL",
                "kv": kv,
                "spec": "8",
                "kld": b["quality"].get("kld_mean"),
                "p99": b["quality"].get("kld_p99"),
                "top1": b["quality"].get("top1_pct"),
                "pp": b["summary"].get("pp36864", {}).get("tok_s_mean"),
                "pp_depth": "36K",
                "decode": b["summary"].get("tg struct", {}).get("tok_s_mean"),
                "source": rel,
            }
        )
    for i, row in enumerate(rows):
        src = row.pop("source")
        for key, fmt in [
            ("path", "text"), ("run", "text"), ("eval", "text"), ("date", "text"), ("commit", "text"),
            ("weights", "text"), ("kv", "text"), ("spec", "text"), ("kld", "kld"), ("p99", "kld"),
            ("top1", "pct"), ("pp", "tps"), ("pp_depth", "text"), ("decode", "tps"),
        ]:
            if row.get(key) is not None:
                ds.add(f"items.{i}.{key}", row[key], src + "#" + key, fmt)
    ds.add("count", len(rows), "computed: the bench.json files listed in this file", "int")
    return ds


def build_qwen4() -> Dataset:
    """Qwen4-35B-A3B on the sparse path: the three Unsloth tiers from UD-IQ4_XS to UD-Q8_K_XL, their KLD to the BF16
    base, the engine comparison on one base, the KV formats, decode speed and the 500K run."""
    ds = Dataset("qwen4")
    kld = "evals/2026-12-05/a3b-q6kxl-kld-vs-llamacpp/README.md"
    ladder = "evals/2026-12-04/a3b-gdn-a3b-and-kld/README.txt"
    tail = "evals/2026-12-04/a3b-q6kxl-tail/README.txt"
    kv = "evals/2026-12-04/qwen4-a3b-kv/README.md"
    q8 = "evals/2026-12-05/a3b-q8kxl"
    text, src = text_at(kld, "# Qwen4-35B-A3B", r"# (Qwen4-35B-A3B)")
    ds.add("facts.name", text, src)
    text, src = text_at("README.md", "Qwen4-35B-A3B: 35B", r"Qwen4-35B-A3B: (35B), (3B) active, (256) experts")
    ds.add("facts.total", text, src)
    ds.add("facts.active", text_at("README.md", "Qwen4-35B-A3B: 35B", r"(3B) active")[0], src)
    ds.add("facts.experts", int(text_at("README.md", "Qwen4-35B-A3B: 35B", r"(256) experts")[0]), src, "int")
    # the words the page writes, each from the line that uses it
    ds.add("word.family", text_at(kld, "Unsloth's Qwen4 page", r"(Qwen4)")[0], line_with(kld, "Unsloth's Qwen4 page"))
    ds.add("word.p99", text_at(kld, "| p99 |", r"(p99)")[0], line_with(kld, "| p99 |"))
    ds.add("word.fp16", text_at(kld, "| Halocline | fp16 |", r"(fp16)")[0], line_with(kld, "| Halocline | fp16 |"))
    ds.add("word.int8", text_at(kld, "| Halocline | int8 |", r"(int8)")[0], line_with(kld, "| Halocline | int8 |"))
    text, src = text_at(kld, "base PPL", r"base PPL ([\d.]+)")
    ds.add("base.ppl", float(text), src, "ppl")
    text, src = text_at(kld, "100 chunks of 512 tokens", r"(100) chunks of (512) tokens")
    ds.add("base.chunks", int(text), src, "int")
    ds.add("base.chunk_tokens", int(text_at(kld, "100 chunks of 512 tokens", r"(512) tokens")[0]), src, "int")
    # the packs: name, size, how many of the experts the card holds at 262K
    t = table_with(f"{q8}/README.md", "bytes")
    for key, tier in [("iq4xs", "UD-IQ4_XS"), ("q6kxl", "UD-Q6_K_XL"), ("q8kxl", "UD-Q8_K_XL")]:
        row = row_by_cell(t, "tier", tier)
        rs = f"{q8}/README.md line {row['line']}"
        ds.add(f"tiers.{key}.label", tier, rs)
        ds.add(f"tiers.{key}.gib", md_number(row["by_header"]["bytes"]) / 2**30, f"computed: the bytes in {rs} / 2^30", "gib")
        ds.add(f"tiers.{key}.on_card", md_number(row["by_header"]["experts on the card at 262K"]), rs, "pct")
    # KLD to the BF16 base, Halocline int8 KV, 100 chunks
    for key, tag in [("iq4xs", "quality-IQ4:"), ("q6kxl", "quality-Q6:")]:
        for field, pat, fmt in [("kld_mean", r"KLD mean ([\d.]+)", "kld"), ("kld_p99", r"p99 ([\d.]+)", "kld"),
                                ("top1", r"same top-1 ([\d.]+)%", "pct"), ("ppl", r"\| PPL ([\d.]+)", "ppl")]:
            text, src = text_at(ladder, tag, pat)
            ds.add(f"tiers.{key}.{field}", float(text), src, fmt)
    # UD-Q8_K_XL's gate (2026-12-06): the served build's quality run
    rel = "evals/2026-12-06/a3b-q8kxl-kld/quality-q8kxl.json"
    q = read_json(rel)["quality"]
    for field, key, fmt in [("kld_mean", "kld_mean", "kld"), ("kld_p99", "kld_p99", "kld"), ("top1", "top1_pct", "pct"),
                            ("ppl", "ppl", "ppl")]:
        ds.add(f"tiers.q8kxl.{field}", q[key], f"{rel}#quality.{key}", fmt)
    # bpw: the file bpw from the source GGUF sizes, and the body bpw from tools/halo_card.py (2026-12-10)
    bpw = "evals/2026-12-10/a3b-pack-bpw/README.md"
    t = table_with(bpw, "File bpw")
    for key, tier in [("iq4xs", "UD-IQ4_XS"), ("q6kxl", "UD-Q6_K_XL"), ("q8kxl", "UD-Q8_K_XL")]:
        row = row_by_cell(t, "Tier", tier)
        rs = f"{bpw} line {row['line']}"
        ds.add(f"tiers.{key}.file_bpw", md_number(row["by_header"]["File bpw"]), rs, "num3")
        if not row["by_header"]["Body bpw"].startswith("not measured"):
            ds.add(f"tiers.{key}.body_bpw", md_number(row["by_header"]["Body bpw"]), rs, "num3")
    # the engines on one base: llama.cpp and Halocline on the same UD-Q6_K_XL GGUF
    t = table_with(kld, "mean KLD")
    for key, eng, kvf in [("llamacpp", "llama.cpp", "f16"), ("halo_int8", "Halocline", "int8"), ("halo_fp16", "Halocline", "fp16")]:
        row = next(r for r in t["rows"] if eng in r["by_header"]["engine"] and r["by_header"]["KV"] == kvf)
        rs = f"{kld} line {row['line']}"
        ds.add(f"engines.{key}.label", eng, rs)
        ds.add(f"engines.{key}.kv", kvf, rs)
        ds.add(f"engines.{key}.kld_mean", md_number(row["by_header"]["mean KLD"]), rs, "kld")
        ds.add(f"engines.{key}.kld_p99", md_number(row["by_header"]["p99"]), rs, "kld")
        ds.add(f"engines.{key}.top1", md_number(row["by_header"]["same top-1"]), rs, "pct")
        ds.add(f"engines.{key}.ppl", md_number(row["by_header"]["PPL"]), rs, "ppl")
    # decode, release builds, ABBA: UD-IQ4_XS against UD-Q6_K_XL (runs 4 and 3 of the tail eval)
    t = table_with(tail, "struct")
    for key, run in [("iq4xs", "4"), ("q6kxl", "3")]:
        row = row_by_cell(t, "run", run)
        rs = f"{tail} line {row['line']}"
        for f in ("conv", "struct", "prose"):
            ds.add(f"abba.{key}.{f}", md_number(row["by_header"][f]), rs, "tps")
        ds.add(f"abba.{key}.pp16k", md_number(row["by_header"]["pp16384 (engine)"]), rs, "tps")
    # decode on one branch: UD-Q6_K_XL against UD-Q8_K_XL, and Q8_K_XL with --bf16-tc
    for key, rel in [("q6kxl", f"{q8}/bench-q6kxl-same-build.json"), ("q8kxl", f"{q8}/bench-q8kxl.json"),
                     ("q8kxl_tc", f"{q8}/bench-q8kxl-bf16tc.json")]:
        b = read_json(rel)
        for row in b["summary"]:
            name = row["test"].split()[-1]
            ds.add(f"branch.{key}.{name}", row["tok_s_mean"], f"{rel}#summary[{row['test']}].tok_s_mean", "tps")
        r0 = b["results"][0]
        ds.add(f"branch.{key}.t1_ms", r0["verify_ms_by_t"]["1"], f"{rel}#results[0].verify_ms_by_t.1", "ms")
        ds.add(f"branch.{key}.lossy", ", ".join(b.get("lossy") or []) or "none", f"{rel}#lossy")
    # 500K on UD-Q8_K_XL
    rel = f"{q8}/needle-500k.json"
    n = read_json(rel)
    ds.add("needle.prompt_tokens", n["prompt_tokens"], f"{rel}#prompt_tokens", "tokens")
    ds.add("needle.max_context", n["max_context"], f"{rel}#max_context", "tokens")
    ds.add("needle.kv", n["kv"], f"{rel}#kv")
    ds.add("needle.prefill", n["prefill_tok_s"], f"{rel}#prefill_tok_s", "tps")
    ds.add("needle.decode", n["decode_tok_s"], f"{rel}#decode_tok_s", "tps")
    ds.add("needle.at", n["needle_at_fraction"] * 100, f"{rel}#needle_at_fraction", "pct")
    ds.add("needle.exact", "exact" if n["answer"].strip() == n["expected"] else "wrong", f"{rel}#answer")
    # the KV formats (measured on the UD-IQ4_XS pack): memory at 500K, divergence from the most precise cache, speed
    t = table_with(kv, "KV + drafter")
    for f in ("int8", "k8v4", "q4_0"):
        row = row_by_cell(t, "KV", f)
        rs = f"{kv} line {row['line']}"
        ds.add(f"kv.mem.{f}.label", f, rs)
        ds.add(f"kv.mem.{f}.kv_gib", md_number(row["by_header"]["KV + drafter"]), rs, "gib")
        ds.add(f"kv.mem.{f}.on_card", md_number(row["by_header"]["experts in VRAM"].split("(")[1]), rs, "pct")
    # this table's header escapes a pipe (mean |dlogp|), so its cells are read by position:
    # depth, reference, format, same top-1, mean |dlogp|, max, mean KL, max KL
    t = table_with(kv, "mean KL")
    for depth, ref, f in [("250K", "fp16", "int8"), ("250K", "fp16", "k8v4"), ("250K", "fp16", "q4_0"),
                          ("500K", "int8", "k8v4"), ("500K", "int8", "q4_0")]:
        row = next(r for r in t["rows"] if r["cells"][0] == depth and r["cells"][2] == f)
        if len(row["cells"]) != 8 or row["cells"][1] != ref:
            raise LookupError(f"{kv} line {row['line']}: the divergence row is not depth/reference/format/... as read")
        row = {"line": row["line"], "by_header": {"same top-1": row["cells"][3], "mean KL": row["cells"][6]}}
        rs = f"{kv} line {row['line']}"
        k = f"kv.div.d{depth.lower()}_{f}"
        ds.add(f"{k}.depth", depth, rs)
        ds.add(f"{k}.ref", ref, rs)
        ds.add(f"{k}.format", f, rs)
        ds.add(f"{k}.argmax", row["by_header"]["same top-1"], rs)
        ds.add(f"{k}.mean_kl", md_number(row["by_header"]["mean KL"]), rs, "num3")
    t = table_with(kv, "500K decode")
    for f in ("int8", "k8v4", "q4_0"):
        row = row_by_cell(t, "KV", f)
        rs = f"{kv} line {row['line']}"
        ds.add(f"kv.speed.{f}.d500_decode", md_number(row["by_header"]["500K decode"]), rs, "tps")
        ds.add(f"kv.speed.{f}.d500_hit", md_number(row["by_header"]["500K cache hit"]), rs, "pct")
    text, src = text_at(kv, "pack `Qwen4-35B-A3B-UD-IQ4_XS", r"(UD-IQ4_XS)")
    ds.add("kv.pack", text, src)
    # the floor (2026-12-09): BF16 against its own base, only the arithmetic changed, and the Q8 same-weights pair
    floor = "evals/2026-12-09/a3b-bf16-same-weights/README.md"
    t = table_with(floor, "mean KLD")
    for arm, key in [("BZ", "control"), ("BB", "batch"), ("BN", "placement")]:
        row = row_by_cell(t, "arm", arm)
        ds.add(f"floor.label.{key}", row["by_header"]["what changes against the base"], f"{floor} line {row['line']}")
    for arm, key in [("BZ", "control"), ("BB", "batch"), ("BN", "placement")]:
        row = row_by_cell(t, "arm", arm)
        rs = f"{floor} line {row['line']}"
        ds.add(f"floor.{key}.kld", md_number(row["by_header"]["mean KLD"].split("±")[0]), rs, "kld")
        ds.add(f"floor.{key}.top1", md_number(row["by_header"]["same top-1"].split("±")[0]), rs, "pct")
    sw = "evals/2026-12-07/a3b-q8kxl-same-weights/README.md"
    t = table_with(sw, "mean KLD")
    for arm, key in [("L1", "sw_llamacpp"), ("H1", "sw_halo")]:
        row = row_by_cell(t, "arm", arm)
        ds.add(f"floor.label.{key}", row["by_header"]["what changes against the base"], f"{sw} line {row['line']}")
    for arm, key in [("L1", "sw_llamacpp"), ("H1", "sw_halo")]:
        row = row_by_cell(t, "arm", arm)
        rs = f"{sw} line {row['line']}"
        ds.add(f"floor.{key}.kld", md_number(row["by_header"]["mean KLD"].split("±")[0]), rs, "kld")
        ds.add(f"floor.{key}.top1", md_number(row["by_header"]["same top-1"].split("±")[0].rstrip("%")), rs, "pct")
    text, src = text_at(sw, "int8 KV minus fp16 KV", r"\+([\d.]+) ± [\d.]+ \(z \+[\d.]+\)")
    ds.add("floor.kv_cost", float(text), src, "kld_delta")
    # KV streaming identity, placement pinned (2026-12-09)
    ident = "evals/2026-12-09/a3b-kv-resident-identity/README.md"
    tables = [t for t in md_tables(ident) if "Probes byte-identical to full-a" in t["header"]]
    if len(tables) != 2:
        raise LookupError(f"{ident}: expected the default- and pinned-placement tables, found {len(tables)}")
    for t, key in zip(tables, ("default", "pinned")):
        row = row_by_cell(t, "Arm", "r20480")
        ds.add(f"identity.{key}.identical", md_number(row["by_header"]["Probes byte-identical to full-a"].split("/")[0]),
               f"{ident} line {row['line']}", "int")
    ds.add("identity.probes", 12, f"{ident} line 19", "int")
    return ds


def build_kernels() -> Dataset:
    """The sm_89 hot paths: the E0 kernels one arm at a time on the A3B, their parity, which shapes and types each
    fused kernel takes (from the source lines that decide it), and the BF16 product."""
    ds = Dataset("kernels")
    e0 = "evals/2026-12-05/a3b-e0-kernels"
    q8 = "evals/2026-12-05/a3b-q8kxl"
    ds.add("word.sm", text_at("README.md", "sm_89", r"(sm_89)")[0], line_with("README.md", "sm_89"))
    # the arms, each one change on the same engine, pack and flags
    t = table_with(f"{e0}/README.md", "what it adds")
    for key, arm, rel in [("main", "main", "bench-main.json"), ("hc", "hc read", "bench-hc-read.json"),
                          ("heads", "heads", "bench-heads-draft-vocab.json"), ("all", "all", "bench-all.json")]:
        row = next(r for r in t["rows"] if r["by_header"]["arm"] == arm)
        rs = f"{e0}/README.md line {row['line']}"
        ds.add(f"arms.{key}.label", arm, rs)
        ds.add(f"arms.{key}.branch", row["by_header"]["branch"].split(" ")[0], rs)
        ds.add(f"arms.{key}.adds", row["by_header"]["what it adds"], rs)
        b = read_json(f"{e0}/{rel}")
        for r in b["summary"]:
            name = r["test"].split()[-1]
            ds.add(f"arms.{key}.{name}", r["tok_s_mean"], f"{e0}/{rel}#summary[{r['test']}].tok_s_mean", "tps")
        vt = b["results"][0]["verify_ms_by_t"]
        for k in ("1", "2", "3"):
            ds.add(f"arms.{key}.t{k}", vt[k], f"{e0}/{rel}#results[0].verify_ms_by_t.{k}", "ms")
        ds.add(f"arms.{key}.window", b["results"][0]["ms_per_window"], f"{e0}/{rel}#results[0].ms_per_window", "ms")
        ds.add(f"arms.{key}.per_window", b["results"][0]["tokens_per_window"], f"{e0}/{rel}#results[0].tokens_per_window", "num2")
        ds.add(f"arms.{key}.draft_vocab", "yes" if "--draft-vocab" in b.get("engine_args", "") else "no",
               f"{e0}/{rel}#engine_args")
    # each arm's gain over main on the conversation fixture
    base = read_json(f"{e0}/bench-main.json")
    conv0 = next(r["tok_s_mean"] for r in base["summary"] if r["test"] == "tg conv")
    for key, rel in [("hc", "bench-hc-read.json"), ("heads", "bench-heads-draft-vocab.json"), ("all", "bench-all.json")]:
        conv = next(r["tok_s_mean"] for r in read_json(f"{e0}/{rel}")["summary"] if r["test"] == "tg conv")
        ds.add(f"arms.{key}.gain", (conv / conv0 - 1) * 100,
               f"computed: tg conv in {e0}/{rel} over {e0}/bench-main.json", "pct")
    # parity, from the README's table and each test's own last line
    t = table_with(f"{e0}/README.md", "result")
    for i, row in enumerate(r for r in t["rows"] if r["by_header"]["test"]):
        rs = f"{e0}/README.md line {row['line']}"
        f = row["by_header"]["file"]
        verdict_line = read_lines(f"{e0}/{f}")[-1]
        verdict = verdict_line.split(":", 1)[1].strip()
        ds.add(f"parity.r{i}.test", row["by_header"]["test"], rs)
        ds.add(f"parity.r{i}.shape", row["by_header"]["shape"], rs)
        ds.add(f"parity.r{i}.result", verdict, f"{e0}/{f} line {len(read_lines(f'{e0}/{f}'))}")
    ds.add("parity.count", i + 1, f"computed: the rows of the parity table in {e0}/README.md", "int")
    # the hc read's launch, from its parity run's own log
    rel = f"{e0}/parity-hc_read_ada_parity_3_--a3b.txt"
    text, src = text_at(rel, "hc read: sm_89 kernel", r"(\d+) CTAs of (\d+) threads")
    ds.add("hc.ctas", int(text), src, "int")
    ds.add("hc.threads", int(text_at(rel, "hc read: sm_89 kernel", r"CTAs of (\d+) threads")[0]), src, "int")
    text, src = text_at(rel, "T=1: 1 CTA(s) per SM", r"at (\d+) bytes")
    ds.add("hc.smem", int(text), src, "bytes")
    # which shapes and types each fused kernel takes, read from the lines that decide it
    mid = "src/models/qwen4exp/kernels/mid_chain_ada.cu"
    ds.add("paths.mid.q8", text_at(mid, "ada_inst<8, 8, 8, kAbNJA3B>()", r"<(8, 8, 8),")[0],
           line_with(mid, "ada_inst<8, 8, 8, kAbNJA3B>()"))
    ds.add("paths.mid.q6", text_at(mid, "ada_inst<14, 14, 14, kAbNJA3B>()", r"<(14, 14, 14),")[0],
           line_with(mid, "ada_inst<14, 14, 14, kAbNJA3B>()"))
    ds.add("paths.mid.q6q8", text_at(mid, "ada_inst<14, 14, 8, kAbNJA3B>()", r"<(14, 14, 8),?")[0],
           line_with(mid, "ada_inst<14, 14, 8, kAbNJA3B>()"))
    glue = "src/models/qwen4exp/kernels/dec_moe_host.cuh"
    ds.add("paths.glue.ff", int(text_at(glue, "n_ff <= 640 && n_ff % qk == 0", r"n_ff <= (\d+)")[0]),
           line_with(glue, "n_ff <= 640 && n_ff % qk == 0"), "int")
    tail = "src/models/qwen4exp/kernels/dec_moe.cuh"
    ds.add("paths.tail.q6pairs", text_at(tail, "X(12, 14) X(13, 14) X(14, 14) X(23, 12)",
                                        r"(X\(12, 14\) X\(13, 14\) X\(14, 14\) X\(23, 12\))")[0],
           line_with(tail, "X(12, 14) X(13, 14) X(14, 14) X(23, 12)"))
    dtc = "src/models/qwen4exp/kernels/dense_tc.cu"
    ds.add("paths.dense_tc.mma", text_at(dtc, "mma.sync.aligned.m16n8k32", r"mma\.sync\.aligned\.(m16n8k32\.row\.col\.s32\.s8\.s8\.s32)")[0],
           line_with(dtc, "mma.sync.aligned.m16n8k32"))
    tc = "src/kernels/cuda/bf16_proj.cu"
    ds.add("paths.bf16_tc.mma", text_at(tc, "mma.sync.aligned.m16n8k16", r"mma\.sync\.aligned\.(m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32)")[0],
           line_with(tc, "mma.sync.aligned.m16n8k16"))
    # the BF16 product: window time by token count, UD-Q6_K_XL against UD-Q8_K_XL and Q8_K_XL with --bf16-tc
    for key, rel in [("q6", f"{q8}/bench-q6kxl-same-build.json"), ("q8", f"{q8}/bench-q8kxl.json"),
                     ("q8tc", f"{q8}/bench-q8kxl-bf16tc.json")]:
        vt = read_json(rel)["results"][0]["verify_ms_by_t"]
        for k in ("1", "2", "3"):
            ds.add(f"bf16.{key}.t{k}", vt[k], f"{rel}#results[0].verify_ms_by_t.{k}", "ms")
    return ds


def build_hosts() -> Dataset:
    """The host: where pcie_frac, the CPU pool and the worker count move sparse decode on the reference machine, the
    probe against an idle link, and the host table (one measured row, one row from a third-party bandwidth figure)."""
    ds = Dataset("hosts")
    ev = "evals/2026-12-06/pcie-frac-cpu-matrix"
    sj = f"{ev}/summary.json"
    s = read_json(sj)
    runs = {(r["group"], r["name"]): r for r in s["runs"]}
    fx = ("conv", "struct", "prose")

    def run(group, name):
        return runs[(group, name)], f"{sj}#runs[{group}/{name}]"

    # the words the page shows that carry digits
    ds.add("word.frac", "pcie_frac", line_with("docs/hosting.md", "## pcie_frac"))
    ds.add("word.cpu", text_at(f"{ev}/hardware.txt", "CPU", r"CPU\s+(.*?),")[0], line_with(f"{ev}/hardware.txt", "CPU"))
    ds.add("word.isa", *text_at(f"{ev}/probe.txt", "no AVX-512", r"run on (AVX-2)"))
    ds.add("word.noisa", "AVX-512", line_with(f"{ev}/probe.txt", "no AVX-512"))
    ds.add("word.zen", "Ryzen 9 7950X / 7950X3D", line_with("docs/hosting.md", "AMD Ryzen 9 7950X / 7950X3D"))
    ds.add("word.zen_dram", "DDR5-6000", line_with("docs/hosting.md", "72.85 GB/s at DDR5-6000"))
    # the probe and the host
    ds.add("probe.gbps", float(text_at(f"{ev}/hardware.txt", "host-to-device", r"host-to-device ([\d.]+) GB/s")[0]),
           line_with(f"{ev}/hardware.txt", "host-to-device"), "gbps")
    ds.add("probe.cold1", float(text_at(f"{ev}/probe_idle_link.txt", "cold 1MiB", r"best ([\d.]+) GB/s")[0]),
           line_with(f"{ev}/probe_idle_link.txt", "cold 1MiB"), "gbps")
    ds.add("probe.idle_gen", int(text_at(f"{ev}/probe_idle_link.txt", "idle_gen", r"idle_gen=(\d+)")[0]),
           line_with(f"{ev}/probe_idle_link.txt", "idle_gen"), "int")
    ds.add("host.ram", float(text_at(f"{ev}/hardware.txt", "RAM", r"read ([\d.]+) GB/s")[0]),
           line_with(f"{ev}/hardware.txt", "RAM"), "gbps")
    ds.add("host.zen_ram", float(text_at("docs/hosting.md", "72.85 GB/s", r"([\d.]+) GB/s at DDR5")[0]),
           line_with("docs/hosting.md", "72.85 GB/s"), "gbps")
    ds.add("host.probe_workers", int(text_at(f"{ev}/probe.txt", "suggested", r"--pool-workers (\d+)")[0]),
           line_with(f"{ev}/probe.txt", "suggested"), "int")
    ds.add("pcie_max", s["pcie_experts_max"], f"{sj}#pcie_experts_max", "num2")
    # table: decode against pcie_frac at the auto cache, the mean of the two runs
    fracs = ["0.00", "0.19", "0.37", "0.55", "0.75", "1.00"]
    for i, f in enumerate(fracs):
        rs = [run("runs", f"frac-{f}-{x}")[0] for x in "ab"]
        src = f"computed: the mean of {sj}#runs[runs/frac-{f}-a] and #runs[runs/frac-{f}-b]"
        ds.add(f"frac.r{i}.label", f, f"{sj}#runs[runs/frac-{f}-a].pcie_frac")
        for k in fx:
            ds.add(f"frac.r{i}.{k}", sum(r["tps"][k] for r in rs) / len(rs), src, "tps")
    ds.add("frac.count", len(fracs), f"computed: the pcie_frac values in {ev}/sweep.sh", "int")
    sp = s["frac_spread"]["runs"]
    for k in fx:
        ds.add(f"frac.spread.{k}", sp[k]["range_pct"], f"{sj}#frac_spread.runs.{k}.range_pct", "pct")
    # table: the arms
    arms = [("auto", "timing", "frac-"), ("ctx", "lowhit", "ctx262k-frac-"), ("c3000", "lowhit", "cache3000-frac-"),
            ("c1500", "lowhit", "cache1500-frac-")]
    labels = {"auto": "auto cache, 8K context", "ctx": "262K context", "c3000": "--expert-cache 3000",
              "c1500": "--expert-cache 1500"}
    for key, group, pre in arms:
        rs = [r for (g, n), r in runs.items() if g == group and n.startswith(pre)]
        r, src = run(group, pre + "0.55")
        t = r["timing"]["struct"]
        ds.add(f"arms.{key}.label", labels[key], line_with(f"{ev}/README.md", "| " + labels[key] + " |"))
        ds.add(f"arms.{key}.slots", r["expert_slots"], f"{src}.expert_slots", "int")
        ds.add(f"arms.{key}.hits", r["hit_pct"]["struct"], f"{src}.hit_pct.struct", "pct")
        ds.add(f"arms.{key}.cpu_experts", t["cpu_experts"], f"{src}.timing.struct.cpu_experts", "num2")
        ds.add(f"arms.{key}.cpu_ms", t["cpu_ms"], f"{src}.timing.struct.cpu_ms", "ms")
        ds.add(f"arms.{key}.wait_ms", t["gpu_wait_ms"], f"{src}.timing.struct.gpu_wait_ms", "ms")
        ds.add(f"arms.{key}.window_ms", t["ms_per_window"], f"{src}.timing.struct.ms_per_window", "ms")
        tps = [x["tps"]["struct"] for x in rs]
        ds.add(f"arms.{key}.lo", min(tps), f"computed: the least struct tok/s of {sj}#runs[{group}/{pre}*]", "tps")
        ds.add(f"arms.{key}.hi", max(tps), f"computed: the most struct tok/s of {sj}#runs[{group}/{pre}*]", "tps")
        ds.add(f"arms.{key}.pcie", max(x["timing"]["struct"]["pcie_experts"] for x in rs),
               f"computed: the most PCIe experts of {sj}#runs[{group}/{pre}*]", "num2")
    # table: pool workers at the auto cache, timed
    for w, name in [(4, "workers-4-frac-0.55"), (8, "workers-8-frac-0.55"), (15, "workers-15-frac-0.55"),
                    (23, "frac-0.55")]:
        r, src = run("timing", name)
        ds.add(f"workers.w{w}.n", r["pool_workers"], f"{src}.pool_workers", "int")
        for k in fx:
            ds.add(f"workers.w{w}.{k}", r["tps"][k], f"{src}.tps.{k}", "tps")
        ds.add(f"workers.w{w}.cpu_ms", r["timing"]["struct"]["cpu_ms"], f"{src}.timing.struct.cpu_ms", "ms")
    # 23 against 8 workers where the cache is small
    for key, name in [("c1500_w23", "cache1500-frac-0.55"), ("c1500_w8", "cache1500-w8-frac-0.55")]:
        r, src = run("lowhit", name)
        ds.add(f"low.{key}.n", r["pool_workers"], f"{src}.pool_workers", "int")
        ds.add(f"low.{key}.struct", r["tps"]["struct"], f"{src}.tps.struct", "tps")
    a, b = runs[("lowhit", "cache1500-frac-0.55")], runs[("lowhit", "cache1500-w8-frac-0.55")]
    ds.add("low.loss", (1 - b["tps"]["struct"] / a["tps"]["struct"]) * 100,
           f"computed: struct tok/s of {sj}#runs[lowhit/cache1500-w8-frac-0.55] over #runs[lowhit/cache1500-frac-0.55]", "pct")
    a, b = runs[("timing", "frac-0.55")], runs[("timing", "workers-8-frac-0.55")]
    ds.add("workers.loss8", (1 - b["tps"]["struct"] / a["tps"]["struct"]) * 100,
           f"computed: struct tok/s of {sj}#runs[timing/workers-8-frac-0.55] over #runs[timing/frac-0.55]", "pct")
    return ds


def build_quantlab() -> Dataset:
    """quant-lab: the Qwen4-35B-A3B sensitivity sweep and the same-size allocator."""
    ds = Dataset("quantlab")
    root = "evals/2026-12-11/quant-lab-sensitivity"
    rows_rel = f"{root}/data/sens-q4km-mixB.jsonl"
    base_rel = f"{root}/data/sens-q4km-mixB-base.json"
    readme_rel = f"{root}/README.md"
    alloc_rel = f"{root}/data/logs/alloc-report-q4km-same.md"
    hashes_rel = f"{root}/data/logs/kldbase-sha256.txt"
    rows = [json.loads(line) for line in (ROOT / rows_rel).read_text().splitlines()]
    base = json.loads((ROOT / base_rel).read_text())
    floors = {"security": 0.00318, "code": 0.001868, "agentic": 0.004662, "systems": 0.00222}
    weights = {"security": 0.35, "code": 0.30, "agentic": 0.20, "systems": 0.10}
    pick = next(r for r in rows if r["group"] == "attn_qkv_split" and r["type"] == "Q5_K")
    total = gated = 0.0
    for d, v in pick["domains"].items():
        delta = v["kld_mean"] - base["domains"][d]["kld_mean"]
        gate = 0.0 if abs(delta) < floors.get(d, 0.0) else delta
        tail = 0.05 * (v["kld_p99"] - base["domains"][d]["kld_p99"])
        gated += weights[d] * (gate + tail)
        total += weights[d]
    systems_delta = pick["domains"]["systems"]["kld_mean"] - base["domains"]["systems"]["kld_mean"]
    ds.add("model", "Qwen4-35B-A3B", readme_rel, "text")
    ds.add("reference", "Q8_0", readme_rel, "text")
    ds.add("runs", len(rows), "computed: the sweep rows", "int")
    ds.add("groups", len({r["group"] for r in rows}), "computed: the sweep rows", "int")
    ds.add("candidates", len({r["type"] for r in rows}), "computed: the sweep rows", "int")
    ds.add("domains", len(pick["domains"]), "computed: the sweep rows", "int")
    ds.add("bases", len((ROOT / hashes_rel).read_text().splitlines()), hashes_rel, "int")
    ds.add("pick.changed", 1, "computed: one group changed in the allocator report", "int")
    ds.add("pick.group", pick["group"], rows_rel, "text")
    ds.add("pick.from", "Q8_0", readme_rel, "text")
    ds.add("pick.to", pick["type"], rows_rel, "text")
    ds.add("pick.dmb", pick["dbytes"] / 1e6, rows_rel, "num2")
    ds.add("pick.cost", gated / total, rows_rel, "kld_delta")
    ds.add("pick.systems_delta", systems_delta, rows_rel, "kld_delta")
    ds.add("pick.systems_floor", floors["systems"], alloc_rel, "kld")
    ds.add("pick.systems_ratio", systems_delta / floors["systems"], rows_rel, "num2")
    ds.add("pairs", "layer 9 expert 131, layer 9 expert 215, layer 10 expert 8, "
                 "layer 11 expert 193, layer 13 expert 177", alloc_rel, "text")
    ds.add("links.report", "https://github.com/T-Crypt/halocline/blob/main/evals/2026-12-11/quant-lab-sensitivity/README.md", readme_rel, "text")
    ds.add("links.dataset", "https://huggingface.co/datasets/ttindall/quant-lab-qwen4-35b-a3b-sensitivity", readme_rel, "text")
    return ds


def build_mistral5() -> Dataset:
    """Mistral 5 Nano Preview: architecture facts from the ported research docs on main, the verified converter
    result from commit b8fee339 and the 0.6.0 release gate's measured section B numbers. Speed ABBA, full-pack bpw,
    the MXFP8 trunk 100-chunk gate and the external reference are still open sentinels."""
    ds = Dataset("mistral5")
    readme_doc = "docs/internal/research/halo-mistral-2026-12/README.md"
    plan_doc = "docs/internal/research/halo-mistral-2026-12/PLAN.md"
    fp8_doc = "docs/internal/research/halo-mistral-2026-12/FP8-CACHE.md"
    nemo_doc = "docs/internal/research/halo-mistral-2026-12/NEMOCHONK-4090.md"
    perf_doc = "docs/mistral5-performance.md"
    qfn_doc = "docs/mistral5-qfn-matrix.md"
    gate_doc = "gates/m5-v060.md"
    change_doc = "docs/changelog/0.6.0.md"
    models_doc = "docs/models/index.md"
    root_readme = "README.md"

    def br(line):
        return f"{readme_doc} line {line}"

    def plan(line):
        return f"{plan_doc} line {line}"

    def fp8(line):
        return f"{fp8_doc} line {line}"

    def nemo(line):
        return f"{nemo_doc} line {line}"

    def perf(line):
        return f"{perf_doc} line {line}"

    def conv(line):
        return f"commit:b8fee339:docs/mistral5-performance.md line {line}"

    def qfn(line):
        return f"{qfn_doc} line {line}"

    def gate(line):
        return f"{gate_doc} line {line}"

    def change(line):
        return f"{change_doc} line {line}"

    def models(line):
        return f"{models_doc} line {line}"

    def root(line):
        return f"{root_readme} line {line}"

    # identity and status
    ds.add("model.family", "Mistral 5", br(6))
    ds.add("model.name", "Mistral 5 Nano Preview", br(13))
    ds.add("model.codename", "NemoChonk-Nano-95B-A7B-Preview", br(6))
    ds.add("model.arch", "mistral5", br(20))
    ds.add("model.vendor", "Mistral AI", br(6))
    ds.add("model.release", "2026-12-17", br(6))
    ds.add("model.license", "Mistral 5 Ecosystem Open-Weight License", br(29))
    ds.add("status.phase", "v0.6.0", "plan: mistral5-main-blueprint.md Multi-model maturity phases (Phase 1 v0.6.0: mistral5)")
    ds.add("status.on_main", "on main", "site: release state v0.6.0 (docs/changelog/0.6.0.md)")
    ds.add("status.phase_note", "Mistral 5 Nano is on main in v0.6.0. The 0.6.0 release gate measured its GPU tests, serve smoke, pinned greedy identity and 100-chunk KLD against the BF16-trunk self-reference; speed ABBA and the external reference remain open.", "site: release state v0.6.0 and gates/m5-v060.md")
    ds.add("status.tagline", "The second model family, on main in v0.6.0.", "site: release state v0.6.0 (docs/changelog/0.6.0.md)")
    ds.add("status.nav_note", "on main from v0.6.0", "site: release state v0.6.0 (docs/changelog/0.6.0.md)")
    ds.add("status.card", "A new architecture adapter on the single-GPU Ada path: 95.2B total, 6.7B active.", "plan: mistral5-main-blueprint.md objective")
    ds.add("status.most_promising", "the second model family", "site: release state v0.6.0 (docs/changelog/0.6.0.md)")

    # architecture facts (research branch docs)
    ds.add("facts.total", "95.2B", br(21))
    ds.add("facts.active", "6.7B", br(21))
    ds.add("facts.sublayers", 72, br(22), "int")
    ds.add("facts.gdp_layers", 32, br(22), "int")
    ds.add("facts.gdp_householder", 3, plan(85), "int")
    ds.add("facts.sparse_layers", 8, br(22), "int")
    ds.add("facts.sparse_nope", "NoPE", plan(100))
    ds.add("facts.indexer_heads", 4, plan(102), "int")
    ds.add("facts.indexer_topk", 2048, plan(101), "int")
    ds.add("facts.moe_layers", 28, br(22), "int")
    ds.add("facts.moe_experts", 512, br(23), "int")
    ds.add("facts.moe_topk", 10, br(23), "int")
    ds.add("facts.moe_shared", 1, br(23), "int")
    ds.add("facts.moe_latent", 768, br(23), "int")
    ds.add("facts.moe_hidden", 4096, br(23), "int")
    ds.add("facts.moe_activation", "clamped ReLU^2", br(39))
    ds.add("facts.dense_mlps", 4, br(22), "int")
    ds.add("facts.streams", 3, br(24), "int")
    ds.add("facts.position", "NoPE", br(24))
    ds.add("facts.context", 262144, br(25), "tokens")
    ds.add("facts.vocab", 262144, br(26), "tokens")
    ds.add("facts.tokenizer", "Tekken v15", br(26))
    ds.add("facts.draft", "up to three MTP drafts", br(27))
    ds.add("facts.vision", "Pixtral encoder; not packed", br(28))

    # pack options and the verified converter result
    ds.add("pack.experts_name", "MXFP4 experts", nemo(12))
    ds.add("pack.experts_detail", "trained as MXFP4", nemo(12))
    ds.add("pack.experts_status", "ship as MXFP4", nemo(12))
    ds.add("pack.default", "exact MXFP4 experts with a near-BF16 trunk", line_with(root_readme, "exact MXFP4 experts with a near-BF16 trunk"))
    ds.add("pack.q8_name", "UD-Q8_K_XL", gate(63))
    ds.add("pack.q8_size", 63082597226, line_with("docs/models/mistral5.md", "63,082,597,226 bytes"), "bytes")
    ds.add("pack.q8_role", "flagship, reference precision", "site: pack recommendation (reviews/iq3s-vs-q8-why.md, 2026-12-31; gates/m5-v060.md line 63)")
    ds.add("pack.q8_experts", "the exact MXFP4 blobs", gate(271))
    ds.add("pack.q8_trunk_count", "1,041 BF16 tensors plus 11 Q8_0 tensors (82,305,024 B, 0.8% of tensor bytes)", gate(271))
    ds.add("pack.q8_bf16_share", "99.2%", "computed: 100% minus the 0.8% Q8_0 tensor bytes at gates/m5-v060.md (271)", "text")
    ds.add("pack.trunk_name", "MXFP8 trunk", br(194))
    ds.add("pack.trunk_option", "MXFP4 experts with an MXFP8 block-32 trunk", "site: opt-in pack option (docs/mistral5-performance.md line 8; README.md Models on main)")
    ds.add("pack.trunk_detail", "E4M3 block-32 with stored UE8M0 scales", plan(343))
    ds.add("pack.trunk_derived", "derived UE8M0 scales for the 32 GDP layers and the untied head", conv(1707))
    ds.add("pack.trunk_status", "at load; lossy", line_with("docs/configuration/index.md", "| `trunk` | engine"))
    ds.add("pack.iq3s_name", "IQ3_S pack", perf(52))
    ds.add("pack.iq3s_detail", "source-quantized trunk and per-layer IQ experts", perf(52))
    ds.add("pack.iq3s_mix", "per-layer mixed IQ2/IQ3 target blobs", qfn(22))
    ds.add("pack.iq3s_low", "some layers at 2 bits", "site: IQ3_S per-layer mixed IQ2/IQ3 blobs (docs/mistral5-qfn-matrix.md line 22; reviews/iq3s-vs-q8-why.md section 5)")
    ds.add("pack.iq3s_role", "withdrawn; its pack and sources were removed", "site: withdrawn 2026-12-31 (operator: IQ3_S not worth using; no decode gain, no Halocline KLD)")
    ds.add("pack.iq3s_kld", "no Halocline KLD run exists", "site: no Halocline KLD run on IQ3_S (reviews/iq3s-vs-q8-why.md)")
    ds.add("pack.iq3s_2bit_note", "Requantizing them to about 2.7 bits is a real loss, and nobody has published its KLD.", nemo(87))
    ds.add("pack.iq3s_keep_rule", "withdrawn 2026-12-31", "site: removed 2026-12-31 (reviews/iq3s-vs-q8-why.md; docs/precision/mistral5.md)")
    ds.add("pack.converter_commit", "b8fee339", conv(1704))
    ds.add("pack.scope", "the 32 GDP layers and the untied output head", conv(1707))
    ds.add("pack.values", 2768240640, conv(1712), "int")
    ds.add("pack.bf16_bytes", 5536481280, conv(1712), "bytes")
    ds.add("pack.mxfp8_bytes", 2854748160, conv(1713), "bytes")
    ds.add("pack.saved_bytes", 2681733120, conv(1713), "bytes")
    ds.add("pack.bf16_gib", 5.157, conv(1712), "gib3")
    ds.add("pack.mxfp8_gib", 2.659, conv(1713), "gib3")
    ds.add("pack.saved_gib", 2.498, conv(1713), "gib3")
    ds.add("pack.bpw", 2854748160 * 8 / 2768240640,
           "computed: MXFP8 bytes x 8 / values from commit b8fee339 docs/mistral5-performance.md (1712-1713)", "num2")
    ds.add("pack.rule", "per 32 input values: the smallest power-of-two scale that keeps the maximum at most 448, then one E4M3 rounding", conv(1708))
    ds.add("pack.runtime_status", "mxfp8_proj computes weight-only",
           line_with("docs/internal/research/halo-mistral-2026-12/MXFP8-MATH.md", "mxfp8_proj` computes"))

    # fp8 KV cache (opt-in; the default stays BF16)
    ds.add("kv.format", "fp8", fp8(1))
    ds.add("kv.name", "fp8 KV cache", fp8(1))
    ds.add("kv.target_name", "Target sparse MQA KV row", fp8(8))
    ds.add("kv.target_bytes", 528, fp8(8), "bytes")
    ds.add("kv.indexer_name", "DSA indexer K cache row", fp8(12))
    ds.add("kv.indexer_bytes", 132, fp8(12), "bytes")
    ds.add("kv.status", "BF16 default", fp8(3))

    # 0.6.0 release gate (section B): measured on the reference card, 2026-12-31
    prec = "docs/precision/mistral5.md"
    mods = "docs/models/mistral5.md"
    ds.add("gate.chunks", 100, gate(268), "int")
    ds.add("gate.rows", 25500, line_with(prec, "25,500 rows"), "int")
    ds.add("gate.hardware", "RTX 4090", line_with(prec, "on the RTX 4090"), "text")
    ds.add("gate.power_w", 350, line_with(prec, "on the RTX 4090"), "int")
    ds.add("gate.kv_bf16", "BF16 KV", "site: gate arm label")
    ds.add("gate.kv_fp8", "FP8 KV", "site: gate arm label")
    ds.add("gate.base_ppl", 6.9232, line_with(prec, "Arm (100 chunks"), "ppl")
    ds.add("gate.bf16_kld", 0.00119, line_with(prec, "| UD-Q8_K_XL, `--kv bf16` |"), "kld")
    ds.add("gate.bf16_ci", "[0.00108, 0.00130]", line_with(prec, "| UD-Q8_K_XL, `--kv bf16` |"), "text")
    ds.add("gate.bf16_top1", 98.57, line_with(prec, "| UD-Q8_K_XL, `--kv bf16` |"), "pct")
    ds.add("gate.bf16_ppl", 6.9265, line_with(prec, "| UD-Q8_K_XL, `--kv bf16` |"), "ppl")
    ds.add("gate.fp8_kld", 0.00150, line_with(prec, "| UD-Q8_K_XL, `--kv fp8` |"), "kld")
    ds.add("gate.fp8_ci", "[0.00139, 0.00161]", line_with(prec, "| UD-Q8_K_XL, `--kv fp8` |"), "text")
    ds.add("gate.fp8_top1", 98.37, line_with(prec, "| UD-Q8_K_XL, `--kv fp8` |"), "pct")
    ds.add("gate.fp8_ppl", 6.9307, line_with(prec, "| UD-Q8_K_XL, `--kv fp8` |"), "ppl")
    ds.add("gate.basis", "BF16-trunk self-reference", line_with(prec, "The base is a BF16-trunk and MXFP4-expert self-reference"), "text")
    ds.add("gate.ci_label", "95% interval", line_with(prec, "| Arm (100 chunks"), "text")
    ds.add("gate.log", "/home/tcrypt/halo-gates/rel060/RESULT.md on aphotic", line_with(mods, "RESULT.md"), "text")
    ds.add("gate.gpu", "23 of 23 mistral5_* GPU tests pass", line_with(mods, "23 of 23"), "text")
    ds.add("gate.gpu_skip", "On the non-AVX-512 i9-14900K, mistral5_colmajor_down_test and mistral5_device_moe_gpu_test skip their CPU-pool sections and still run their GPU checks.", line_with(mods, "23 of 23"), "text")
    ds.add("gate.smoke", "Serve smoke on UD-Q8_K_XL: the chat request answers \"Paris\" and the get_weather tool call returns {\"city\": \"Paris\"} with HTTP 200. A smoke test makes no speed claim.", line_with(mods, "Serve smoke on UD-Q8_K_XL"), "text")
    ds.add("gate.identity", "two --spec 0 starts, two --spec 4 --draft-window 4 --suffix-draft 0 starts, and pinned --spec 4 against --spec 0 --short-read 0", line_with(prec, "two `--spec 0` starts, two `--spec 4"), "text")
    ds.add("gate.identity_note", "The unpinned --spec 4 two-start arm still differs (struct token 243), so the invariant is greedy identity for a fixed execution configuration.", line_with(prec, "The unpinned `--spec 4` two-start arm still differs"), "text")
    ds.add("gate.speed_pending", "No speed ABBA ran on the 0.6.0 build; B5 (UD-Q8_K_XL against IQ3_S) was skipped after the IQ3_S pack was withdrawn.", line_with(mods, "No speed ABBA ran on the 0.6.0 build"), "text")
    ds.add("gate.note", "The gate scores the default engine path, including the tensor-core WY GDP scan and one-term grouped experts, against the self-reference; it does not isolate each rounding.", line_with(prec, "The gate scores the default engine path"), "text")

    # 20-chunk screens recorded on the research branch
    ds.add("quality.chunks", 20, perf(8), "int")
    ds.add("quality.hardware", "RTX 4090", perf(1))
    ds.add("quality.basis", "frozen BF16 self-reference", perf(960))
    ds.add("quality.note", "historical local development observations, not reproducible repository evidence or acceptance claims", perf(3))
    ds.add("quality.mxfp8_name", "MXFP8 trunk", perf(8))
    ds.add("quality.mxfp8_kld", 0.00372, perf(8), "kld")
    ds.add("quality.mxfp8_top1", 97.27, perf(8), "pct")
    ds.add("quality.fp8kv_name", "FP8 KV", perf(842))
    ds.add("quality.fp8kv_experts", "MXFP4 experts, not IQ3_S", perf(842))
    ds.add("quality.fp8kv_kld", 0.00140, perf(842), "kld")
    ds.add("quality.fp8kv_se", 0.00022, perf(842), "kld")
    ds.add("quality.fp8kv_top1", 98.65, perf(842), "pct")
    ds.add("quality.not_gate", "only a 20-chunk branch screen", line_with(prec, "The MXFP8 trunk has only its 20-chunk branch screen"), "text")
    ds.add("quality.base_kind", "BF16-trunk + MXFP4-expert control", gate(272))
    ds.add("quality.external_name", "jesdga/basalt-quality-v2", gate(356))
    ds.add("quality.external_status", "No scorer for it exists on rel/0.6.0", gate(358))
    ds.add("quality.external_rule", "do not invent a score", gate(359))
    ds.add("quality.external_model_note", "do not call it an external BF16 model", gate(273))

    # open items: speed and full-pack bpw are still unmeasured on 0.6.0
    sentinel = "site: sentinel (no Mistral 5 benchmark or full-pack bpw run exists on 0.6.0)"
    ds.add("pending.speed", "not yet measured", sentinel)
    ds.add("pending.prefill", "not yet measured", sentinel)
    ds.add("pending.bpw", "not yet measured", sentinel)
    ds.add("pending.runtime", "on main", "site: release state v0.6.0 (docs/changelog/0.6.0.md)")
    ds.add("pending.note", "Mistral 5 Nano is on main from v0.6.0. The 0.6.0 release gate measured the GPU tests, serve smoke, pinned greedy identity and 100-chunk KLD; speed ABBA, the MXFP8 trunk's 100-chunk gate and the external reference are still open.", "site: open-items note for the Mistral 5 page")
    ds.add("pending.speed_note", "No Mistral 5 speed ABBA ran on the 0.6.0 build; B5 was skipped after the IQ3_S pack was withdrawn. The serve smoke makes no speed claim.", "site: open note for Mistral 5 speed")
    ds.add("pending.kld_note", "no external BF16 KLD base exists for this model", br(214))
    ds.add("pending.bpw_note", "Whole-pack bits per weight waits on a measured pack run; the converter table shows only the verified derived MXFP8 set.", "site: open note for Mistral 5 pack bpw")
    ds.add("pending.converter_note", "The runtime MXFP8 GDP and head path is in the engine; the converter table records the pack change.", "site: converter note for the Mistral 5 page")
    ds.add("pending.mxfp8", "not run", "site: the MXFP8 trunk has only a 20-chunk branch screen")
    ds.add("pending.external", "no score", "site: external reference has no scorer on 0.6.0")
    ds.add("pending.vision", "not run", "site: Mistral 5 vision parity has not run on the card")

    # doc paths shown on the page (all on main, ported from the halo-mistral research branch)
    ds.add("sources.readme", readme_doc, "site: Mistral 5 doc path on main")
    ds.add("sources.plan", plan_doc, "site: Mistral 5 doc path on main")
    ds.add("sources.fp8", fp8_doc, "site: Mistral 5 doc path on main")
    ds.add("sources.performance", perf_doc, "site: Mistral 5 doc path on main")
    ds.add("sources.qfn_matrix", qfn_doc, "site: Mistral 5 doc path on main")
    ds.add("sources.gates", gate_doc, "site: Mistral 5 gate request path")
    ds.add("sources.converter_commit", "b8fee339", conv(1704))
    ds.add("sources.port_note", "The Mistral 5 research docs are ported to main under docs/internal/research/halo-mistral-2026-12/, with docs/mistral5-performance.md and docs/mistral5-qfn-matrix.md beside the model guides.", "site: ported Mistral 5 docs on main")
    return ds


def build_families() -> Dataset:
    """The model-family roadmap and the single-GPU Ada (sm_89) positioning. Supported rows come from the
    repository docs; the 2026-12-31 family plan defers other families until they run reliably here."""
    ds = Dataset("families")
    phase = "plan: mistral5-main-blueprint.md Multi-model maturity phases"
    desc = "plan: repo-description-draft.md (2026-12-31)"
    label = "site: site navigation label"

    ds.add("engine.model", "single-GPU", desc)
    ds.add("engine.arches", "NVIDIA Ada (sm_89) cards", desc)
    ds.add("engine.note", "Model families run as architecture adapters in one binary.", desc)
    ds.add("engine.reference", "Reference card", desc)
    ds.add("engine.headline", "One engine, single-GPU Ada, several model families", "site: site positioning headline")

    ds.add("nav.supported", "Supported now", label)
    ds.add("nav.next", "Next", label)
    ds.add("nav.planned", "Deferred", label)
    ds.add("nav.planned_title", "Other families", label)
    ds.add("nav.planned_note", "Deferred until they run reliably here", label)

    ds.add("supported.family", "Qwen4", line_with("docs/models/index.md", "Qwen4 family"))
    ds.add("supported.state", "supported today", "site: family status label")
    ds.add("supported.path", "sparse and dense paths", "site: family path label")
    ds.add("supported.note", "three models", "docs/models/index.md line 7")

    ds.add("mistral5.state", "supported today", "site: release state v0.6.0 (docs/changelog/0.6.0.md)")
    ds.add("mistral5.phase", "v0.6.0", phase)
    ds.add("mistral5.path", "new architecture adapter", desc)
    ds.add("mistral5.note", "second model family, on main in v0.6.0; 100-chunk gate measured against its self-reference", "site: release state v0.6.0 (docs/changelog/0.6.0.md) and gates/m5-v060.md")

    policy = "site: docs/roadmap.md 2026-12-31 family plan"
    wave = "plan: halo-plan-2026-12-31/PLAN.md Update 11:56 MST"

    ds.add("muse.family", "Muse-Glimmer-1.5", wave)
    ds.add("muse.model", "Muse-Glimmer-1.5 dense", wave)
    ds.add("muse.state", "planned", wave)
    ds.add("muse.phase", "later", wave)
    ds.add("muse.path", "dense line", wave)
    ds.add("muse.note", "dense, planned to ride the 27B dense line later", wave)

    ds.add("deferred.family", "Other families", policy)
    ds.add("deferred.model", "DeepSeek and NVIDIA models", policy)
    ds.add("deferred.state", "deferred", policy)
    ds.add("deferred.phase", "no version planned", policy)
    ds.add("deferred.note", "not planned for main soon; they join when they run reliably on our hardware", policy)

    ds.add("finetunes", "Uncensored and community fine-tunes of supported models run through the same architecture adapters from their packs, with no new family branch.", policy)
    ds.add("overview", "Four models across two families run on main: Qwen3.8-Flash-Next, Qwen4-35B-A3B and Qwen3.8-27B in the Qwen4 family, and Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) in Mistral 5.", "site: docs/models/index.md line 7 and README.md Models on main (release 0.6.0)")
    ds.add("planned.summary", "Muse-Glimmer-1.5 dense later", policy)
    ds.add("planned.after_note", "Roadmap: Qwen4 and Mistral 5 on main today; Muse-Glimmer-1.5 dense later on the 27B dense line; DeepSeek and NVIDIA model families deferred until they run reliably on our hardware. A future family has no page until its engine work and gates land.", policy)
    return ds


BUILDERS = {
    "layers": build_layers,
    "machine": build_machine,
    "sparse": build_sparse,
    "dense": build_dense,
    "compare": build_compare,
    "regress": build_regress,
    "boundary": build_boundary,
    "runs": build_runs,
    "qwen4": build_qwen4,
    "kernels": build_kernels,
    "hosts": build_hosts,
    "quantlab": build_quantlab,
    "mistral5": build_mistral5,
    "families": build_families,
}


def build_all() -> dict[str, dict]:
    return {name: builder().as_json() for name, builder in BUILDERS.items()}


def write_all() -> list[Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in build_all().items():
        path = DATA_DIR / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        written.append(path)
    return written


def check_all() -> int:
    bad = 0
    for name, data in build_all().items():
        path = DATA_DIR / f"{name}.json"
        if not path.exists():
            print(f"missing data file: {path.relative_to(ROOT)}")
            bad += 1
            continue
        have = json.loads(path.read_text())
        if have != data:
            print(f"stale data file: {path.relative_to(ROOT)} (run python3 site/extract.py --write)")
            bad += 1
    if bad:
        return 1
    print(f"data current: {len(BUILDERS)} files, {sum(len(b['_sources']) for b in build_all().values())} sourced values")
    return 0


def main(argv: list[str]) -> int:
    if "--write" in argv:
        for path in write_all():
            print(f"wrote {path.relative_to(ROOT)}")
        return 0
    if "--check" in argv:
        return check_all()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
