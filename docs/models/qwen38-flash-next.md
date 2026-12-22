# Qwen3.8-Flash-Next (sparse)

The sparse path. Qwen3.8-Flash-Next is a 125B-parameter mixture-of-experts model
with 6B activated per token, plus a 51B n-gram embedding table and a 4B MTP layer
([card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
[report](https://arxiv.org/abs/2608.30320)).

| Property | Value |
|---|---|
| Architecture id | `qwen4exp` |
| Layers | 48: 36 Gated DeltaNet, 12 Qwen Sparse Attention |
| Experts | 512 per layer, 10 routed plus 1 shared, intermediate dimension 640 |
| Hidden size | 2,560 |
| Context | 262,144 native |
| Vocabulary | 248,320 |
| Drafting | MTP layer, `--spec 8` |

## Pack

From Unsloth's UD-IQ4_XS v3.1 shards at revision `814db05f`, 93,672,359,738 bytes. The converter is not installed with
the program; run it from a source checkout with its `.venv`:

```sh
.venv/bin/python tools/convert/mtp_fetch.py fetch --out mtp-qfn
.venv/bin/python tools/convert/convert.py --gguf Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
    --no-vision --compat-bf16 --mtp-source mtp-qfn --out QFN-UD-IQ4_XS.halo
```

The pack copies the quantized tensors byte for byte. The draft layer adds 0.77 GiB (sections `mtp/dense` and
`mtp/experts`); the 31 BF16 source tensors are 4.9 GiB and are hash-checked per tensor. The 195 `hc_*` tensors are cast
from Q8_0 to BF16 at conversion (`--compat-bf16`), an interim step the KLD numbers include. The sources, their
revisions and sizes are listed in [SPECS.md](../internal/SPECS.md).

### Optional draft64 pack

The [two-slot UD-IQ3_XXS evaluation](../../evals/2026-12-03/qwen38-flash-next-draft64/README.md)
shows how to add the shipped draft64 ID list to a copy of an existing Flash-Next MTP pack.
For a new GGUF conversion, use `--draft-vocab tools/draft_vocab/data/qwen38-27b-wikitext103-src-n65536.bin` with `--mtp-source`.
Do not combine `--draft-vocab` with `--sections-from`. Only the drafter uses the subset. The verifier still scores the full vocabulary.

Basalt's 24,000-token Qwen4-MTP ranking is available as
`tools/draft_vocab/data/qwen4-mtp-basalt-n24000.bin` (with its provenance in the `.json` beside it) for Flash-Next
and Qwen4-35B-A3B (`qwen4exp`) drafters through the same `--draft-vocab` flag; it is Basalt's ranking, not a re-run
of `tools/draft_vocab/make_draft_vocab.py`. Still to measure on the card: acceptance and decode on conv/struct/prose
at 8K/32K/128K, greedy identity with drafting on and off, and unchanged KLD (the verifier still scores the full
vocabulary).

## Run

```sh
halocline serve QFN-UD-IQ4_XS.halo --host 127.0.0.1 --port 8092 \
    --spec 8 --prefill auto --max-context 262144 --kv int8
```

The card holds part of the experts; the rest wait in page-locked RAM and stream over PCIe. In the greedy identity run
on the reference machine (8,192 tokens of context, no drafter) the start placed 18.2 GiB of experts in VRAM (7,961
slots), 41.3 GiB page-locked in RAM and none on the SSD
([`halocline-greedy-identity`](../../evals/2026-11-17/halocline-greedy-identity/)). The adaptive tier then moves the
most used experts onto the card ([adaptive expert tier](../configuration/adaptive.md)).

## What is measured

- KLD against BF16 and the KV choice:
  [`evals/2026-11-17/halocline-kv-kld`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-kv-kld).
- Speed, including the needle checks at 36K and 137K:
  [`halocline-llama-swap`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-llama-swap).
- Greedy identity across the removals:
  [`halocline-greedy-identity-final`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-greedy-identity-final).
- The roundings and the gate: [precision](../precision/qwen38-flash-next.md).

## Vision

The pack is built in two forms. The command above builds the reference pack with `--no-vision`. A pack built with
`--mmproj` and the release's projector GGUF instead adds `vision/mmproj` and `vision/text_vocab` and takes images
([the vision run](../running.md#vision---vision)). With `--vision dynamic` the encoder runs on the card in borrowed
expert-cache slots: the median time to the first token on an image fell from 15.1 to 16.1 s on the CPU encoder to 1.22 s, at
the same peak VRAM ([`halocline-vision-dynamic`](../../evals/2026-11-20/halocline-vision-dynamic/)).

## History

Multi-GPU, the peer expert tier and NVFP4 packs were removed with the sm_89 scope. The
[changelog](../changelog/index.md) records them.
