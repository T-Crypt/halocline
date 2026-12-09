# FP8 E4M3 against int8 for QSA K and V, synthetic tensors, 2026-12-09

**Synthetic. No engine, no GPU, no real K or V.** This CPU script draws random keys and values, quantizes them several
ways, and scores the error. It tests one claim from an external blueprint (Appendix A of
[`docs/internal/research/qwen4-a3b-plans-2026-12/`](../../../docs/internal/research/qwen4-a3b-plans-2026-12/README.md)):
that a Hadamard rotation followed by FP8 E4M3 in blocks of 32 beats the engine's int8 in blocks of 64. The magnitudes
below say nothing about Qwen4-35B-A3B's real cache. Only the direction carries over, and it follows from the number
formats.

## Command

```
python3 -m venv venv && venv/bin/pip install numpy==2.2.6 ml_dtypes==0.7.0
venv/bin/python -I kv_fp8_vs_int8_synthetic.py > kv_fp8_vs_int8_synthetic.out.txt
```

Python 3.13.18, numpy 2.2.6, ml_dtypes 0.7.0, seed 0. A rerun on 2026-12-09 reproduced
`kv_fp8_vs_int8_synthetic.out.txt` byte for byte (sha256 `e58bfc1b72a4e0e4f962953cbfac73fda91ce284153b1e630a6b812950e291e2`).

## Setup

- 4,096 keys of width 256, 64 random queries, attention logits scaled to a standard deviation of 3.
- `gauss`: i.i.d. normal keys and values.
- `structured`: Student-t (5 degrees of freedom) keys with lognormal channel scales, nonzero channel means, 6 outlier
  channels at 20x in dims 64 to 255, and NEOX RoPE on dims 0 to 63. This mimics Qwen4's partial rotation; it is my
  assumption about the shape of real QSA keys, not a measurement.
- Scales are fp16 and absmax per block: 127 for int8, 448 for E4M3. Centering subtracts a 128-token mean from dims 64 to
  255, as the blueprint proposes.
- Metrics: relative MSE of K (or V), relative RMS of the attention logits, mean softmax KL over the 64 queries, and the
  relative MSE of the attention output for V.

## Result (from `kv_fp8_vs_int8_synthetic.out.txt`)

| K scheme | gauss K relMSE | structured K relMSE | structured attention KL |
|---|---|---|---|
| int8 b64 raw (the engine today) | 3.53e-05 | 2.73e-04 | 2.68e-03 |
| int8 b64 + H256 (the rotation `kv_q4_layout` already ships) | 3.52e-05 | 1.80e-05 | 1.43e-04 |
| int8 b32 + split H64 + centering | 2.87e-05 | 7.83e-06 | 2.30e-04 |
| fp8 b32 raw | 5.74e-04 | 7.93e-05 | 1.58e-04 |
| **fp8 b32 + split H64 + centering (blueprint)** | **5.77e-04** | **4.64e-04** | **1.08e-02** |

| V scheme | structured V relMSE | structured output relMSE |
|---|---|---|
| int8 b64 raw | 8.74e-05 | 7.10e-05 |
| fp8 b32 + H64 (blueprint) | 5.86e-04 | 5.87e-04 |

## What it shows

- After rotation the blocks look Gaussian, and int8's uniform grid beats E4M3's 3-bit mantissa by about 16x to 25x in
  K relMSE on these draws. FP8 wins only on raw, unrotated, outlier-heavy keys, the opposite of what the blueprint feeds
  it.
- Rotated int8 at the same 1,056 B cell cuts structured-key error by about 15x against today's raw int8. That is the arm
  worth testing on real tensors.

## What it does not show

Real K and V. The pilot that decides the format dumps post-RoPE Q, K and V for the 10 QSA layers from llama.cpp and
scores these arms on the real selected cells. Its go/no-go rule is in the plan's README.
