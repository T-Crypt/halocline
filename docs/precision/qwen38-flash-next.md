# Qwen3.8-Flash-Next precision

What the sparse path computes in, where it rounds, and what that costs against BF16. The method is shared:
[how quality is measured](quality.md). The measured tables are in
[`halocline-kv-kld`](../../evals/2026-11-17/halocline-kv-kld/); this page explains where the roundings come from.

## The reference

| Item | Value |
|---|---|
| Base file | `flashnext-bf16-base.kld`, 12,664,728,820 bytes, sha256 `c4e0221632607324d314556b8813d772867c300454ecdea37f1bf9d5555cf1a9` |
| Made by | `llama-perplexity --kl-divergence-base`, llama.cpp `436f6f89e`, wikitext-2 `wiki.test.raw`, 100 chunks of 512 tokens, `-b 8192 -ub 8192` |
| Base PPL | 3.2749 (3.2733 on the scored rows) |
| Hosted at | [jesdga/basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) at `a65bae55` |

The gate scores 256 to 510 rows of each chunk through the decode path, in verify windows of 3 tokens. The window tokens
are reference text, so the drafter's output never enters the score. Reported: mean, median and p99 KLD, top-1 agreement,
PPL, and a paired per-chunk difference with a 95% interval.

## Weights

The pack keeps Unsloth's mixed-encoding 4-bit file: every quantized tensor's codes and scales are copied, not
re-quantized. The file is 93,672,359,738 bytes; IQ4_XS is one of several encodings in it, not the whole file.

Two roundings enter at conversion:

- **The `hc_*` cast.** 195 tensors are Q8_0 in the GGUF and BF16 in the pack (`--compat-bf16`). The engine reads BF16
  hc tensors before it makes its own 8-bit `hc8` copies. The cast is interim, and the KLD numbers include it.
- **The draft layer.** 31 BF16 `mtp.*` tensors from the model repository, hash-checked per tensor, packed as the
  `mtp/dense` and `mtp/experts` sections (0.77 GiB). A drafted token is verified against the target model, so the drafter
  cannot change output.

## Decode

- Experts run as int8 MMQ: the IQ4_XS codes decode inside the dot product, activations quantize to q8_1, and the
  accumulation is exact int32 per block with fp32 scales.
- Experts that do not fit the card run on the CPU over AVX2, from the page-locked RAM complement. The CPU computes the
  same values with its own kernels; placement changes latency, not text.
- The KV cache holds int8 codes with a scale per block. The paired gate put int8 ahead of k8v4 and q4_0 and level with
  fp16, and fp16 halves the 131K prefill, so int8 is the setting
  ([`halocline-kv-kld`](../../evals/2026-11-17/halocline-kv-kld/)).
- The 36 Gated DeltaNet layers keep a fixed-size recurrent state in fp32; the 12 Qwen Sparse Attention layers keep the KV
  cache and read a fixed 2,048-token budget through a small indexer.

## Prefill and the Ada kernels

Prefill routes the same experts through MMQ with longer chunks, and gives the CPU 0.6 of the streamed experts
(`--prefill-cpu-share`). The kernels use what Ada has: int8, BF16 and FP16 `mma.sync`, `cp.async` and 99 KB opt-in
shared memory. Ada has no FP4 tensor cores, thread-block clusters, TMA or programmatic dependent launch, and no kernel
here relies on them. The kernels live in `src/kernels/cuda/`, `src/models/qwen4exp/kernels/` and `src/prefill/`;
[`ADA_PORT_NOTES.md`](../internal/ADA_PORT_NOTES.md) records what each replaced and the development A/Bs.

One kernel fact worth stating: FP8 W8A8 is not exact on Ada. The E4M3 `mma.sync` form loses too many bits in its sums at
K 6144 for the parity test, so the FP8 prompt product decodes to FP16 and runs FP16 `mma.sync` with fp32 accumulation.

## Limits

- The gate scores 512-token chunks, so it cannot see KV rounding that builds up deep in a long context. Needle retrieval
  at 36K and 137K is the current guard; KLD at depth is open work in [`docs/testing.md`](../testing.md).
- The weight quant's share of the KLD is not isolated. The four KV formats span 0.0065 KLD and the whole build reads
  0.0820 ([`halocline-kv-kld`](../../evals/2026-11-17/halocline-kv-kld/)).
- The `hc_*` BF16 cast is interim.

## MFlashKV KV storage

`--mflashkv --kv int8 --kv-resident N` stores streamed KV blocks on local NVMe instead of in pinned RAM.
Only INT8 is supported. Each block moves in two 4 KiB pages without new rounding.
The [author's results](../../evals/2026-12-23/mflashkv/run-record.txt) are from `terminaltor` (RTX 4090, 450 W), not the reference machine.

- [`mflashkv_kv_parity`](../../evals/2026-12-23/mflashkv/parity/) compared K, V and both scale arrays with the host INT8 reference.
- With `--kv-resident 20480`, all 300 greedy tokens per fixture matched RAM KV streaming for conv, struct and prose.
  [Combined token SHA-256](../../evals/2026-12-23/mflashkv/identity-mflash/python/stdout):
  `d3f35e72895649ff98d0301d313073de1e15fd67b4766d57db22bd34767ca576`.
- At [32768 prompt tokens](../../evals/2026-12-23/mflashkv/mflash-abba/), MFlashKV saved 0.77 GiB of pinned KV RAM but reduced prefill and decode throughput.
