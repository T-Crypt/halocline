# Review: the Carbon family round

Review of [the Carbon family round](appendix/carbon-family-round.md), 2026-12-09. Checked against `main` at `6cd86a6`,
the transformers `qwen4` code, the A3B `config.json`, the repo's evals and the cited arXiv pages. No GPU run backs this
page. Numbers carry a label: *measured* (an eval in the repo), *arithmetic*, *estimate* or *unmeasured*.

## Verdict

Keep two things: rotated int8 KV as a pilot, and a 131,072-token int8 profile for Qwen3.8-27B. Drop or rework the
rest. Three of the draft's headline plans are already in `main`: FP32 GDN state, host-side PLE with every A3B
IQ4_XS expert on the card, and a static VRAM-prefix split for dense `--kv-resident`. Two rest on numbers taken from
the wrong model: the 25.1 ms round and the Flash-Next expert count. The arithmetic-floor target (0.0216 to 0.0080 or
lower) has no mechanism, since the floor is what any change of arithmetic costs on the same Q8 weights.

## Holds

- **Qwen4-27B shape, in part.** The dense `qwen4` class keeps GDN, QSA (`indexed_attention`) and the 4-stream gated
  residual, and deletes experts and PLE (transformers #51678, `modular_qwen4.py`). The 4 KV heads and 24 query heads
  are carried over from Qwen3.8-27B, not from any Qwen4 source.
- **KV arithmetic.** 2,112 B a cell at 4 KV heads, 33 KiB a token over 16 layers, 4,224 MiB at 131,072 and 8,448 MiB
  at 262,144. A3B: 10,560 B a token, 2,640 MiB at 262,144. GDN state: 60 / 108 / 144 MiB fp32 for A3B / Flash-Next /
  27B. All *arithmetic*, and they agree with the family report.
- **The output gate is nonlinear,** so an inverse rotation of V cannot fold into `W_o`. It has to run inside the
  attention, before the gate. The shipped H256-rotated q4_0 path (`include/halo/kernels/kv_q4_layout.hpp`) already
  works that way.
- **GQA widths** 8, 12 and 6 per KV head. `qsa_dec_attn.cu` builds groups of 8 and 12; 6 is the 27B port item.
- **QuaRot** ([arXiv 2404.00456](https://arxiv.org/abs/2404.00456)) rotates the KV cache and quantizes it to 4 bits.
  **FR-Spec** ([arXiv 2502.14856](https://arxiv.org/abs/2502.14856)) is a frequency-ranked draft vocabulary that keeps
  the output distribution.
- **D-1, a 131,072-token int8 profile on Qwen3.8-27B, fits on paper.** K8V4 at 175,616 tokens uses 4.27 GiB of KV;
  int8 at 131,072 uses 4.125 GiB, so it fits the same budget (*arithmetic*, *unmeasured*). int8 beats K8V4 by 0.00072
  at 65,536 (`evals/2026-11-17/halocline-d8-depth`), and K8V4 beats q4_0 by about 0.0011. A third profile, int8 at
  131,072, is a lower-KLD choice than both shipped profiles for anyone who fits in 128K. It needs a load probe and the
  depth gate, no new code.

## Already in `main`

| Draft claim | What `main` does | Source |
| --- | --- | --- |
| S-3: keep GDN state in FP32 to stop drift | Both paths keep it in fp32 | `docs/precision/qwen38-flash-next.md` ("fixed-size recurrent state in fp32"); `src/dense/internal.hpp` (`float* gdn`) |
| M-1: host-pinned PLE puts every A3B expert in VRAM | PLE is read from RAM (`--ple-io ram`). UD-IQ4_XS keeps every expert slot on the card at 262,144 | `docs/models/qwen4-a3b.md`; PR 61 `README.md` ("only UD-IQ4_XS keeps all of them") |
| D-2: `CLOCK_BYPASS_SPLIT`, a static VRAM prefix with the tail read from the host mirror, for full attention | Dense `--kv-resident` already keeps each layer's first N positions on the card and reads the rest over the bus every token. CLOCK runs only on the QSA streaming path | `docs/configuration/index.md`, `kv-resident` row |
| S-1(a): router logits without Q8_1 activations | Router logits come from a BF16 weight on fp32 activations (`project_bf16`) | `src/models/qwen4exp/decode/layer.cpp`; PR 61 `quality-floor.md` |

## Wrong

1. **The 25.1 ms against 23.8 ms round is the dense model, not Flash-Next.** It is Qwen3.8-27B's short-prose round
   against NInfer, and the cause is the multi-row ffn-down GEMV at T4 and T5
   (`evals/2026-11-19/halocline-dense-profile-fixed`). M-2 builds a Flash-Next plan on it.
2. **Flash-Next has 512 experts with 10 routed, not 256 with 8** (`docs/models/qwen38-flash-next.md`). With the draft's
   own independence formula, unique experts a layer are about 29 at T = 2 and 83 at T = 8 (*arithmetic*), not 23 and
   63. Real routing is correlated, so both are upper bounds. "2.30 tok/round at `--spec 8`" has no source in the repo.
3. **The arithmetic floor cannot be engineered to 0.008.** The 0.0175 floor is llama.cpp scored against its own base
   on the same UD-Q8_K_XL weights, in another batch shape (`evals/2026-12-07/a3b-q8kxl-same-weights`). Making Halocline's
   arithmetic more exact is one more arithmetic change, and the Q8 weights are a perturbation of BF16 that crosses the
   same near-ties. Pilot A's GO threshold (0.0216 to 0.0080) therefore asks for something no precision flag can
   deliver. PR 61's routing-flip pilot decides whether the floor is routing; run it first.
4. **D-3 is already refuted by its own condition.** The measured dense round grows from 22.02 ms at T = 1 to 29.84 ms at
   T = 5, 1.36x, at short context (`evals/2026-11-19/halocline-dense-profile-fixed`). The draft predicts under 1.18x.
   Verify at T up to 5 runs MMVQ GEMV (`kMmvqMaxRows = 5`), not tensor-core tiles.
5. **The CPU split-reduce for 262K dense is compute-bound, not bandwidth-bound.** At T = 5 the host tail of about
   114,688 tokens costs, per round, 6 tokens x 24 heads x 114,688 keys x 16 layers, about 264 M softmax exponentials,
   plus about 2.7e11 int8 multiply-adds for QK and PV (*arithmetic*). That comes to over 100 ms a round on an i9-14900K
   (*estimate*), not the 36 to 45 ms the draft derives from DDR5 bandwidth alone. The 49 to 55 tok/s figure does not
   follow. A CPU partial also changes the summation order, so rows are not byte-identical. The draft's own gate allows
   5e-5 of logit drift, which fails the repo's lossless rule (roadmap standing order 7).
6. **M-3 cannot prefetch a QSA layer's misses early.** A layer's selection needs that layer's own input, so its miss
   list exists only after its indexer runs (PR 61 `post-day4-review.md`). Misses cannot hide behind the GDN layers in
   front of it.
7. **The PLE table is not 10,000,000 x 2,048.** The A3B config has 16 hash heads (n-gram orders 2 and 3 x 8 heads), each
   with its own prime-sized table near 10 M rows, concatenated to `ple_embed_dim` 2,048. Each head's row is 128 wide.
   The parameter count matches; the layout does not. The earlier blueprint's 160 M x 128 picture is the right one.
8. **The indexer cache is fp32 in `main`, not fp16 or int8.** `qsa.hpp` keeps fp32 pooled keys. An fp16 or int8 copy
   changes selection, so the draft's indexer slabs (256 MiB fp16 for the 27B; 96 MiB int8 for Flash-Next) are lossy.
   At fp32 Flash-Next's pooled keys are 384 MiB at 262K (*arithmetic*). The 27B's indexer may be 16 x 256 rather than
   4 x 128 (dense class default), which would make its fp32 keys 1 GiB at 262K.
9. **NInfer's +0.0199 and +0.0201 are target-token dNLL, not KLD.** NInfer exposes no logits (roadmap D7,
   `evals/2026-11-18/ninfer-depth-ppl`).
10. **E-1 lists a Q8_0 27B pack.** No Q8 dense tier fits 24 GB; UD-Q6_K_XL is 25.3 GB (`docs/qwen4-27b.md`).
11. **Citations.** KVLinC ([2510.05373](https://arxiv.org/abs/2510.05373)) does not rotate keys (PR 61 correction).
    [2611.38968](https://arxiv.org/abs/2611.38968) studies 4, 6 and 8-bit recurrent-state quantization in GDN hybrids,
    and [2609.30950](https://arxiv.org/abs/2609.30950) low-bit recurrent states. Neither compares FP32 with BF16 or
    reports long-context drift or loops, which is what S-3 cites them for.
12. **Unsourced figures:** "community dense row (10.2.1)", the "55 GiB engine RAM floor", the 1,323 MiB MTP sidecar,
    Strata 0.2.10 as "DFlash2 + q4_0 KV" (Strata was retired 2026-11-18), and vLLM fp8 KV that "fails Hadamard MSE".

## Kept

| Item | Where it goes | Gate |
| --- | --- | --- |
| Rotated int8 KV (K8V8_rot) | PR 61 item 2, unchanged | PR 61's offline pilot on real dumps (2x error reduction in 8 of 10 layers) before any kernel |
| int8 KV at 131,072 on Qwen3.8-27B (D-1) | a third dense profile | load probe, then the depth gate at 32K and 128K against K8V4 and q4_0 |
| Adaptive draft width on the sparse path (M-2's idea, not its numbers) | roadmap S3 (draft depth from the cost model) | measured unique experts per round and acceptance by position on Flash-Next |
| The determinism torture test (failure mode 5) | PR 62 width-invariance gate | rejected-draft state leaks show as T = 1 against T = 8 differences |
| Sink and state telemetry (failure mode 1) | `halocline-probe`, report only | none; it explains a loop, it does not gate |
