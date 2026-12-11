# A3B pack bpw: the three Unsloth tiers, 2026-12-10

Two ways to state a pack's bits per weight, both measured:

- **File bpw**: the source GGUF's bytes × 8 / 56,376,690,560 parameters, the number a downloader sees. Sizes come from
  `unsloth/Qwen4-35B-A3B-GGUF` at `3260a77d6f04` (2026-12-09), summed over each tier's `.gguf` shards.
- **Body bpw**: `tools/halo_card.py bpw` on the `.halo` pack, which recomputes the decoder's bytes from `meta.tensors`
  and `experts.layout` and leaves the head, the PLE table and the drafter out (the EXL3 convention; #68).

The parameters count is the audit on the Q8_0 proxy: 912 tensors, 56,376,690,560 parameters. A "56.82B" figure seen
elsewhere is a transposition; 56,376,690,560 is the audited count.

| Tier | File bpw | File GiB | Body bpw | Pack |
|---|---:|---:|---:|---|
| UD-IQ4_XS | 4.5461 | 29.84 | not measured (no A3B IQ4_XS pack on aphotic) | |
| UD-Q6_K_XL | 7.4089 | 48.63 | 6.6830 | `Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo` |
| UD-Q8_K_XL | 8.8392 | 58.01 | 8.8656 | `Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo` |

## Commands

```
python3 - <<'EOF'   # file bpw, on a host with the HF CLI's venv
from huggingface_hub import HfApi
api = HfApi()
i = api.model_info("unsloth/Qwen4-35B-A3B-GGUF", files_metadata=True)
for q in ("UD-IQ4_XS", "UD-Q6_K_XL", "UD-Q8_K_XL"):
    n = sum((s.size or 0) for s in i.siblings if s.rfilename.startswith(q + "/") and s.rfilename.endswith(".gguf"))
    print(q, n, n * 8 / 56376690560)
EOF

# tools/halo_card.py at 95bc51b (git hash-object c8a43dfc864a)
python3 tools/halo_card.py bpw /data/models/halocline/packs/Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo
python3 tools/halo_card.py bpw /mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo
```

The Q8_K_XL body sits above its file bpw because its attention, state-space and shared-expert tensors are stored at
16 bits while the same tensors in the Q6 pack are Q8_0 or lower. That is the pack's own mix, not a mistake: the file
bpw averages the whole pack, the body bpw only the decoder.

KLD values the page charts against these (from the existing evals, not this one): UD-IQ4_XS 0.06587 and UD-Q6_K_XL
0.02690 (`evals/2026-12-04/a3b-gdn-a3b-and-kld`), UD-Q8_K_XL 0.02164 (`evals/2026-12-06/a3b-q8kxl-kld`).
