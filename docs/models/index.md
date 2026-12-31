# Models

A model is one `.halo` pack, mixture-of-experts (sparse) or dense. The server reads the architecture from the pack and
picks the chat format, tool syntax and thinking switch. One server process serves one pack; to serve several on one
card, run one server each behind the [console](../console.md).

Halocline runs the Qwen4 family only. Three models on two paths:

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

Mistral 5 Nano (`mistral5`, NemoChonk 5 Nano) is ported to main on `bp/m5-main` (in progress, 2026-12-31). It is
built only with `mistral5` in `HALO_MODELS` (`-DHALO_MODELS="qwen4exp;qwen35;mistral5"`). The MXFP4 pack carries the
MTP layer (`--spec 4` default); the compact native IQ pack carries the companion MTP GGUF's layer too (`--spec 4`
default) and supports a no-MTP build with `--spec 0`. See
[Mistral 5 performance](../mistral5-performance.md) and the [QFN matrix](../mistral5-qfn-matrix.md).

The dense path is the plan of record for Qwen4-27B. The ordered work, with accept criteria, is in
[the roadmap](../roadmap.md).

History: DeepSeek-V4.1-Flash and the multi-GPU paths were removed with the sm_89 scope, and their pages are gone. The
[changelog](../changelog/index.md) records them.
