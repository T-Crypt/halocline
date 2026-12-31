# MXFP8 trunk: weight math vs the reference and what the KLD arms measure (2026-12-17)

Scope: the 112 `qscale_weight` matrices (104 trunk: dense FFN w1/w2, sparse MQA wq/wk/wv/wo, indexer wq_b,
shared experts w1/w2; 8 MTP: the MTP counterparts plus `mtp_linear`). All 112 source `qscale_weight` tensors are F32
`[out, in/32]` positive exact powers of two, so the conversion is deterministic.

## Weight side: matches the reference exactly

Converter (`tools/convert/mistral5.py::quantize_mxfp8_block32`) implements
`Mistral5-NemoChonk-Preview model.py::quantize_weight_to_mxfp8`:

1. `w = float32(BF16 weight)` (exact).
2. Per 32-value block along input: `scaled = w / scale_f32` (float32; scale is a power of two, so exact).
3. `scaled = clamp(scaled, -448, 448)`.
4. `code = float8_e4m3fn(scaled)` round-to-nearest-even, finite saturation at +/-448.
5. `e8m0 = (float_bits(scale_f32) >> 23) & 0xff` (reference `mxfp8_scale_exponents`).

The pack stores `code` as GGUF type 44 (`F8_E4M3`) and `e8m0` as type 24 (`I8`) under `.qscale_weight`.
Dequantization is `code_f32 * 2^(e8m0 - 127)` (`code_f32` has a 3-bit mantissa; the product is exact in fp32).
Sample verification on the real checkpoint (rows 0..3 of `layers.12.attention.wk.weight` plus its scale) matched an
independent scalar transcription byte for byte; all 112 scales passed the positive-power-of-two check.

## Engine side: what `mxfp8_proj` computes (arm W, weight-only)

`src/models/mistral5/kernels/mxfp8.cu`:
- one warp per output row, 8 warps per block;
- lane `l` visits `k = 32*b + l` for `b = 0..in/32-1`; for each block it computes
  `scale_code = ldexpf(1.0f, e8m0[b] - 127) * e4m3_to_f32(code[row,k])` in fp32 (E4M3 decode via
  `__nv_cvt_fp8_to_halfraw`/`__half2float`; power-of-two multiply is exact);
- accumulates `acc[t] += scale_code * x[t][k]` in fp32 for `t < n_tok` (up to 8 rows), then reduces the 32 lanes
  with a `shfl_down` tree (`16,8,4,2,1`). The reduction order is per-lane block stride then warp tree, not
  sequential k order;
- writes fp32 `y[t][row]`; inputs are fp32 activations, with no activation rounding or activation quantization.

Equivalently: `y[t][o] = sum_k x_f32[t][k] * (e4m3_to_f32(code[o,k]) * 2^(e8m0[o,k/32]-127))`.

## Difference from the reference serving math (the KLD arms)

Reference serving (`model.py` + `wide_residual._rms_norm_store` / block-scaled MXFP8 linear) uses the same weights
but dynamically quantizes the BF16 activation to block-32 E4M3 before the product:
- after the norm, each 32-value group of the BF16 activation takes `amax`, `scale = ceil_pow2(max(amax, floor)/448)`
  via `bits = (float_bits(max|y| * (1/448)) + ...)` (the ceiling form in the research note 2.2), then
  `q = clamp(y / scale, +/-448)` to E4M3 RNE;
- the product is E4M3 code x E4M3 code with the per-32 scales applied in the accumulator (the reference's
  `qdynamic_act: true`).

That gives two separable KLD arms against the frozen BF16-trunk + MXFP4-expert base:
1. **Arm W (implemented):** converted MXFP8 weights, decoded to fp32 and multiplied against the engine's fp32
   activations (`mxfp8_proj`). This isolates the weight-quantization error from activation quantization.
2. **Arm WA (not implemented):** add dynamic block-32 E4M3 activation quantization (UE8M0 ceiling scale) before the
   same 112 projections. Without it, arm W should score better than the reference's W8A8 path; it does not prove
   the reference's dynamic-activation precision is safe.

Other unwired levers: the pack converts all 112 pairs (including the 8 MTP matrices); a trunk-only arm WA2 could
exclude MTP, and both arms should be measured on the same 100-chunk base (`branches/halo-mistral/scripts/`), 20
chunks first then 100. Greedy/logit equality is expected only for the BF16 pack path (`--trunk bf16`), not for
MXFP8 relative to BF16; no KLD number is claimed until the main agent runs the gate.
