# Models

A model is one `.halo` pack, mixture-of-experts (sparse) or dense. The server reads the architecture from the pack and
picks the chat format, tool syntax and thinking switch. One server process serves one pack; to serve several on one
card, run one server each behind the [console](../console.md).

Two model families run on `main`: the Qwen4 family (three models) and Mistral 5 Nano (one model), four models in
all. The Qwen4 family runs two paths:

|  | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Qwen3.8-27B |
|---|---|---|---|
| Path | sparse | sparse | dense |
| Architecture id | `qwen4exp` | `qwen4exp` | `qwen35` |
| Shape | 48 layers (36 Gated DeltaNet, 12 Qwen Sparse Attention); 512 experts, 10 routed plus 1 shared | 40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention); 256 experts, 8 routed plus 1 shared | 64 layers (48 Gated DeltaNet, 16 gated attention); dense FFN |
| Context | 262,144 | 1,048,576 native; served at 262,144 | 262,144 |
| Weights | Unsloth UD-IQ4_XS v3.1, converted to a pack | Unsloth UD-Q8_K_XL v3.1 (the default), UD-Q6_K_XL or UD-IQ4_XS v3.1, converted to a pack | Unsloth UD-Q4_K_XL or UD-IQ4_XS v3.1, converted losslessly |
| Drafting | MTP drafter, `--spec 8` | MTP drafter from the base checkpoint, `--spec 8` | the GGUF's MTP layer, `--spec 8` |
| `--kv` | int8 (measured best), fp16, k8v4, q4_0 | int8 at 262,144; k8v4 or q4_0 past it | q4_0 (served, `--long-context`), fp16, int8, k8v4 |
| Status | runs, gated | runs; KLD against its BF16 base measured | runs, gated, served at 262,144 tokens |
| Guide | [Flash-Next](qwen38-flash-next.md) | [Qwen4-35B-A3B](qwen4-a3b.md) | [Qwen3.8-27B](qwen38-27b.md) |
| Precision | [Flash-Next](../precision/qwen38-flash-next.md) | [on the guide](qwen4-a3b.md#quality-against-bf16) | [Qwen3.8-27B](../precision/qwen38-27b.md) |

Mistral 5 Nano (`mistral5`, NemoChonk-Nano-95B-A7B-Preview) runs on `main` from 0.6.0: 95.2B total and 6.7B
active per token, 32 Gated DeltaProduct mixers, 8 sparse-MQA layers with a 4-head DSA indexer (top 2,048), 28 latent
shortcut MoE layers (512 experts, top 10 plus 1 shared), 4 dense MLPs and a 3-stream wide residual, NoPE, Tekken v15
tokenizer with a 262,144-token vocabulary, one MTP layer (`--spec 4` default) and Pixtral vision (`--vision dynamic`).
Its default `--kv` is `bf16` (`fp16` is an alias; `fp8` is opt-in and `int8` is refused) and its default `--trunk` is
`bf16x` (`bf16`, `mxfp8` and `bf16x-lossless` are available). The 0.6.0 release gate measured it on the reference
card: 23 of 23 GPU tests, the UD-Q8_K_XL serve smoke, pinned greedy identity, and the 100-chunk KLD against its
BF16-trunk self-reference: 0.00119 mean / 98.57% top-1 with `--kv bf16` and 0.00150 / 98.37% with `--kv fp8`
([`gates/m5-v060.md`](../../gates/m5-v060.md) B; records in [`evals/2026-12-31/release-0.6.0/`](../../evals/2026-12-31/release-0.6.0/README.md), raw logs under `~/halo-gates/rel060/RESULT.md` on aphotic). No
speed ABBA has run for Mistral 5 on 0.6.0. The guide is
[Mistral 5](mistral5.md), its precision page is [Mistral 5](../precision/mistral5.md), the historical measurements
are in [Mistral 5 performance](../mistral5-performance.md) and the capability comparison is the
[QFN matrix](../mistral5-qfn-matrix.md).

The dense path is the plan of record for Qwen4-27B. The ordered work, with accept criteria, is in
[the roadmap](../roadmap.md).

History: DeepSeek-V4.1-Flash and the multi-GPU paths were removed with the sm_89 scope, and their pages are gone. The
[changelog](../changelog/index.md) records them.
