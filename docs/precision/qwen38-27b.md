# Qwen3.8-27B precision

> [!NOTE]
> Status 2026-11-18: measured. The KV formats below are scored against the BF16 reference at 36,864 tokens and at
> depth (65,536 to 174,080); the dense default is the 262,144-token profile (`--long-context`).

## The reference

| Item | Value |
|---|---|
| Base file | `qwen38-27b-bf16-base.kld`, 12,664,728,820 bytes, sha256 `9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30` |
| Made by | `llama-perplexity --kl-divergence-base`, llama.cpp `5676dfbe0`, wikitext-2 `wiki.test.raw`, 100 chunks of 512 tokens, `-b 8192 -ub 8192` |
| Base PPL | 6.7437 (6.7411 on the scored rows) |
| Hosted at | [jesdga/basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) at `a65bae55` |

Each model has its own base because PPL and KLD are only comparable for the same model and tokenizer; the sparse
path's base is `flashnext-bf16-base.kld`.

## The gate

`halocline-bench --quality 100 --kld-base qwen38-27b-bf16-base.kld` scores the decode path and reports mean, median and p99
KLD, top-1 agreement, PPL, and a paired per-chunk difference with a 95% interval. The method is in
[quality.md](quality.md).

Both Unsloth quants were scored on the same 100-chunk gate with int8 KV. UD-Q4_K_XL scores 0.00582 mean KLD and 96.67%
top-1; UD-IQ4_XS scores 0.01618 and 94.31%
([`halocline-dense-quality`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-dense-quality/)).
UD-Q4_K_XL is 2.8 times closer to BF16 and is the dense baseline.

The dense path serves two profiles. The default is `--long-context`: rotated 4-bit K and V at 262,144 tokens with the
drafter's int8 ring over 32,768 cells. That fits UD-Q4_K_XL on a 24 GB card with 53 MiB to spare; images
still run on the card (`--vision dynamic`), the encoder in the borrowed prompt workspace. The lower-KLD lever is K8V4 at 175,616 tokens: +0.00072 over int8
at 65,536, so 0.00112 closer to BF16 than rotated 4-bit at the same depth.

## What has run (2026-11-17 onward)

- The D4 gate on both quants ([`evals/2026-11-17/halocline-dense-quality`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-dense-quality/)):
  UD-Q4_K_XL with int8 KV scores 0.00582 mean KLD and 96.67% top-1 against BF16, within llama.cpp's own error bar on
  the same GGUF (0.00573 with f16 KV). UD-IQ4_XS scores 0.0162, 2.8 times worse, so UD-Q4_K_XL is the dense baseline.
- K8V4 KV against int8 on UD-Q4_K_XL ([`evals/2026-11-17/halocline-d8-kv`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-d8-kv/)):
  below.
- Since then: KLD at depth from 65,536 to 174,080 (the section below,
  [`halocline-d8-depth`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-d8-depth/) and
  [`halocline-long-context`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-18/halocline-long-context/)),
  NInfer's quality at depth ([`ninfer-depth-ppl`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-18/ninfer-depth-ppl/)),
  and the S1 and W22 decode kernels. The task suite has not run.
- The speed floor to beat: NInfer-Qwen3.8-27B on the same card measured 112.4 to 118.3 tok/s warm decode,
  118.3 decode and 3,215 prompt at 36K, 93.0 decode and 2,155 prompt at 137K
  ([`evals/2026-11-16/halocline-p0-floors`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-16/halocline-p0-floors/)).

## The comparison

The dense path's goal is lower KLD and better output than NInfer and llama.cpp on the same card and model. The rules:

- the same BF16 base for every arm;
- NInfer's weights differ because it requantizes, and the table says so rather than hiding it;
- speed is ABBA in one session, one engine on the card, power limit recorded;
- KLD near the baseline does not rank models, so the task suite in `docs/roadmap.md` runs beside it.

D2 to D4 have landed. The NInfer quality arm (D7) ran on 2026-11-18: on target-token dNLL against the same BF16 bases,
Halocline K8V4 sits at +0.00176 at 65,536 and +0.00196 at 140,288, against NInfer's +0.01989 and +0.02013, about 10
times farther from BF16 ([`ninfer-depth-ppl`](../../evals/2026-11-18/ninfer-depth-ppl/)). NInfer exposes no logits, so
KLD is not possible for it; dNLL is the shared axis. Halocline wins quality, and NInfer wins the prose decode rows
(D5).

## KV formats and context (2026-11-17)

The K8V4 cache is in the dense GQA path (`--kv k8v4`, `src/kernels/cuda/gqa_attn.cu` and `dense_ops.cu`): K stays the
int8 form the dense path already had, V is stored in rotated q4_0 blocks (`include/halo/kernels/kv_q4_layout.hpp`, the
quantizer and block the sparse path's `q4_0` cache ships). The rotation is applied at the cache write and each head's
attention output is rotated back once, which is exact: a Hadamard transform commutes with attention over V.

| Format | Bytes a cell (one attention layer) | Max context on UD-Q4_K_XL, MTP and vision | Mean KLD at 36K (100 chunks) |
|---|---|---|---|
| `fp16` | 4,096 | 71,188 | not scored (the reference format) |
| `int8` | 2,112 | 130,832; 138,061 with `--mtp-kv int8` | 0.00582, top-1 96.67% |
| `k8v4` | 1,632 | 164,094; **175,629 with `--mtp-kv int8`**; 187,183 adding the 32K drafter ring | 0.00676, top-1 96.39%: +0.00093 [+0.00074, +0.00113] paired |
| `q4_0` | 1,152 | 220,035; 241,285 with `--mtp-kv int8`; **265,176 adding the 32K ring** (262,144 fits) | 0.00779, top-1 96.07%: +0.00197 [+0.00167, +0.00228] paired |

Context numbers from `tests/kernels/dense_kv_planner_test.cpp` with the planner's own formula and the 7,597 MiB
UD-Q4_K_XL leaves free with vision packs; the q4_0 row from the same test on `d8-q4` (`evals/2026-11-17/halocline-dense-quality/fit/`). The 262,144-cell totals at
int8 (11,830 MiB) and fp16 (19,766 MiB) are pinned by the same test. A cell is 4 KV heads of 256 values plus the
format's scales; K8V4 is 1,024 bytes of K codes, 32 bytes of K scales and 576 bytes of V blocks. KLD from
[`evals/2026-11-17/halocline-d8-kv`](https://github.com/T-Crypt/halocline/tree/main/evals/2026-11-17/halocline-d8-kv/).

- **K8V4's cost is small and measurable**: +16% mean KLD over int8 at 36K, 0.28 top-1 points, for 27% more context at
  the same drafter settings. The depth bases show it does not grow with depth (the table below).
- **The drafter's cache is free**: `--mtp-kv int8` gives byte-identical scored rows to `--mtp-kv fp16`, because the
  verify pass decides every token. It buys 7,000 to 11,500 cells and is the recommended setting with either format.
- Speed: decode within 2% of int8; prefill -2.1% at 16K and -4.6% at 36K (8-warp kernel, ABBA).
- 262,144 cells need 4-bit K too: rotated q4_0 K and V (`--kv q4_0`, 1,152 bytes a cell) costs +0.00104 over K8V4 at
  36K (paired), so each 4-bit half adds about 0.001. At 36K decode is on par; at depth the tiled Q4 decode kernel was
  20-30% slower than K8V4 until W22's staged Q4 kernel (2026-11-18). Prefill is -8% at 16K and -15% at 36K (ABBA,
  `halocline-d8-kv`), and the 137K needle prefills at 1,644 against 2,295 t/s (`halocline-long-context`); its prompt
  kernel runs 4 warps only. 262,144 cells fit only with both drafter levers (`--mtp-kv int8 --mtp-window 32768`), which
  is what `--long-context` sets.

## KV formats at depth (2026-11-18)

The depth gate answered that question for K8V4: its cost does not grow. Each depth's base scores 1,024 rows after a
prefix of that many tokens, 16 chunks ([`halocline-d8-depth`](../../evals/2026-11-17/halocline-d8-depth/)); compare
formats within a depth, since each depth scores different text. The rotated 4-bit rows at 140,288 and 174,080 come from
the 262K profile's gate, which uses the same bases ([`halocline-long-context`](../../evals/2026-11-18/halocline-long-context/)).

| Depth | int8 | K8V4 (paired vs int8) | rotated 4-bit |
|---|---|---|---|
| 36,864 (the 100-chunk gate, [`halocline-d8-kv`](../../evals/2026-11-17/halocline-d8-kv/)) | 0.00582 | +0.00093 [+0.00074, +0.00113] | +0.00197 [+0.00167, +0.00228] vs int8 |
| 65,536 | 0.00418 | +0.00072 [+0.00050, +0.00095] | 0.00602, +0.00185 [+0.00135, +0.00234] vs int8; +0.00112 [+0.00080, +0.00144] vs K8V4 |
| 140,288 | 0.00494 | +0.00066 [+0.00050, +0.00082] | 0.00676, +0.00116 [+0.00096, +0.00137] vs K8V4 |
| 174,080 | does not fit | 0.00654 alone | 0.00762, +0.00108 [+0.00092, +0.00125] vs K8V4 |
| 261,119 | | | not measured |

Rotated 4-bit K and V at 261,119 has not run: that protocol needs 262,152 cells, past the model's 262,144. The profile
itself serves 262,144 and found a needle at 252,483 tokens.

## Packed prompt reads

The [paired decode check](../../evals/2027-01-01/qwen-060-device/) compares serial generation with two packed prompts and separate continuation requests.
With INT8 KV, serial and packed reads scored PPL 6.7336 and 6.7334 on the same 100 chunks.
Mean KLD against BF16 was 0.00582 and 0.00583 respectively. Both had 96.67% top-1 agreement after rounding.
The top prediction differed between paths on 312 of 25,500 rows. The paired interval for mean KLD change includes zero.
