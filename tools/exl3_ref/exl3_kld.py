#!/usr/bin/env python3
"""Score an EXL3 model against a llama.cpp KL-divergence base, row for row in ppl_gate's format.

EXL3 is a reference line on the bpw charts and is never served (roadmap D1, amended 2026-12-10). This tool runs
exllamav3 next to Halocline for scoring only. It reads the evaluation tokens out of the base file and feeds those ids
to the model, so every scored row sits at the same (chunk, pos) as the Halocline and llama.cpp rows and the paired
differences line up. It never tokenizes the text itself.

Each chunk is one forward pass of all n_ctx tokens, the base's own batch shape (llama-perplexity writes a stock
512-token base in one batch). The row arithmetic is PplGate::row's (include/halo/program/ppl_gate.hpp), so
`tools/ppl_gate.py --report` and `--diff` read the output unchanged:

  chunk pos target nll nll_base kld same_top top top_base dlogp_top_base

  python3 tools/exl3_ref/exl3_kld.py -m MODEL_DIR --base base.kld --out DIR [--chunks 100]

Run it from a venv with exllamav3 installed. The row arithmetic needs only numpy, so the tests run without it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppl_gate import read_base, summary  # noqa: E402


def row_u16(n_vocab: int) -> int:
    """uint16s per stored row: two floats (scale, min log-prob) and the vocabulary padded to an even count."""
    return 4 + 2 * ((n_vocab + 1) // 2)


def header_bytes(path: str) -> int:
    with open(path, "rb") as f:
        return 24 if f.read(8) == b"_logitsF" else 20


def base_rows(path: str, n_ctx: int, n_vocab: int, n_chunk: int, first: int) -> np.ndarray:
    """The stored rows as a [n_chunk, rows, row_u16] uint16 memmap."""
    rows = n_ctx - 1 - first
    off = header_bytes(path) + 4 * n_ctx * n_chunk
    return np.memmap(path, dtype="<u2", mode="r", offset=off, shape=(n_chunk, rows, row_u16(n_vocab)))


def score_row(lg: np.ndarray, stored: np.ndarray, tgt: int) -> tuple:
    """PplGate::row on one position: lg is the model's float32 logits over the base's vocabulary."""
    scale, min_lp = stored[:4].view("<f4")
    b = stored[4:4 + lg.shape[0]].astype(np.float32)
    top = int(np.argmax(lg))
    maxv = lg[top]
    lse = np.float32(maxv + np.float32(np.log(np.sum(np.exp((lg - maxv).astype(np.float64))))))
    nll = float(lse) - float(lg[tgt])
    lb = np.float32(scale) * b + np.float32(min_lp)
    nll_base = -float(lb[tgt])
    top_b = int(np.argmax(lb))
    m = lb > np.float32(-16.0)
    kld = float(np.sum(np.exp(lb[m].astype(np.float64)) * (lb[m].astype(np.float64) - lg[m] + float(lse))))
    dlogp = abs(float(lg[top_b] - lse) - float(lb[top_b]))
    return nll, nll_base, kld, int(top == top_b), top, top_b, dlogp


def format_row(chunk: int, pos: int, tgt: int, r: tuple) -> str:
    nll, nll_base, kld, same, top, top_b, dlogp = r
    return f"{chunk}\t{pos}\t{tgt}\t{nll:.6f}\t{nll_base:.6f}\t{kld:.7g}\t{same}\t{top}\t{top_b}\t{dlogp:.6f}\n"


def run(a) -> int:
    import torch
    from exllamav3 import model_init

    n_ctx, n_vocab, n_chunk, first, chunks = read_base(a.base)
    stored = base_rows(a.base, n_ctx, n_vocab, n_chunk, first)
    n = min(a.chunks, n_chunk)
    model, config, _, _ = model_init.init(a, override_dynamic_seq_len=max(2048, n_ctx), max_output_size=n_ctx,
                                          max_output_factor=5)
    bpw_layer, bpw_head, _ = model.get_storage_info()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.tsv"
    meta = {"model_dir": str(Path(a.model_dir).resolve()), "base": str(Path(a.base).resolve()),
            "n_ctx": n_ctx, "n_vocab": n_vocab, "first": first, "chunks": n,
            "exl3_bpw_layer": bpw_layer, "exl3_bpw_head": bpw_head,
            "torch": torch.__version__, "exllamav3": __import__("exllamav3.version").version.__version__,
            "batch_shape": f"one forward of {n_ctx} tokens per chunk", "attn_mode": "flash_attn_nc"}
    t0 = time.time()
    with torch.inference_mode(), open(rows_path, "w") as f:
        for k in range(n):
            ids = torch.tensor([chunks[k]], dtype=torch.long)
            logits = model.forward(ids, {"attn_mode": "flash_attn_nc"})[0].float()
            if logits.shape[-1] < n_vocab:
                sys.exit(f"the model's vocabulary ({logits.shape[-1]}) is smaller than the base's ({n_vocab})")
            lg_all = logits[first:n_ctx - 1, :n_vocab].cpu().numpy()
            for r in range(n_ctx - 1 - first):
                pos = first + r
                tgt = chunks[k][pos + 1]
                f.write(format_row(k, pos, tgt, score_row(lg_all[r], stored[k, r], tgt)))
            f.flush()
            print(f"chunk {k + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    meta["seconds"] = round(time.time() - t0, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    text = summary(str(rows_path), {"exl3 bpw": f"{bpw_layer:.2f} layer / {bpw_head:.2f} head"})
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="llama.cpp KL-divergence base")
    ap.add_argument("--out", required=True, help="output directory: rows.tsv, meta.json, summary.txt")
    ap.add_argument("--chunks", type=int, default=100)
    from exllamav3 import model_init
    model_init.add_args(ap, cache=False)
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
