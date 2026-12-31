# Precision

Each model has one page for what it computes in and what each rounding costs. The method is shared.

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): the sparse path, its KLD against BF16, the KV choice and the speed numbers.
- [Qwen3.8-27B](qwen38-27b.md): the dense path's reference, gate and KV formats, measured against BF16 at 36,864
  tokens and at depth.
- [Qwen4-35B-A3B](../models/qwen4-a3b.md#quality-against-bf16): KLD against its own BF16 base for UD-Q8_K_XL,
  UD-Q6_K_XL and UD-IQ4_XS, on the model guide until it has its own page.
- [Mistral 5 Nano](mistral5.md): native MXFP4 experts, the MXFP8 block-32 trunk rule, BF16X, the FP8 KV rows, and
  why IQ3_S is not the default.
- [How quality is measured](quality.md): the gate, the BF16 references, greedy identity and reproduction commands.

The [Q8_0 CPU row check](../../evals/2026-12-12/q8-pool/) compares multi-token expert outputs with single-token
ggml and a double-precision reference. It checks the CPU arithmetic, not greedy identity through the full model.

History: DeepSeek-V4.1-Flash was removed with the sm_89 scope. The [changelog](../changelog/index.md) records it.
