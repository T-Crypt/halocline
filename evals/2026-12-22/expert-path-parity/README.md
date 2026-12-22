# Expert path parity: activation rounding on the CPU and GPU (2026-12-22)

Issue #214: a different expert placement changes the top token on 3.4% to 5.5% of rows. This run measures, on the
CPU alone, how far the CPU expert path is from a model of the GPU expert path for each type pair the two shipped
sparse packs use.

Host: i9-12900HK, AVX2 and AVX-VNNI, no AVX-512. Command:

```sh
build/native_expert_parity --act-rounding
```

Raw output: `act-rounding-part1.txt`. For each pair and activation kind (3 tokens each: normal N(0,1); normal with
4 values per token multiplied by 20 to 50; Student-t with 3 degrees of freedom), the table gives the relative error
against an fp64 expert (ggml `to_float` weights, exact activations):

- `a`: the present CPU path (`native_quant_act` / `native_gu_rows` / `native_quant_h` / `native_down_rows`; Q2_0 down
  through the pool's `ActQ` chunks and `q2_rows_any`).
- `b`: a plain C model of the GPU path: `q8_1` activations with the GPU rounding rule (`d = amax/127` in fp32,
  `roundf(x/d)`, fp16 stored scale), exact dots in fp64.
- `c`: the CPU path's own activation format (Q8_K, Q8_0 or ActQ) with exact dots in fp64.
- `d`: `rel(a, b)`; `c-b`: activation rounding difference; `a-c`: CPU dot and accumulation error.

Weights: random floats quantized by ggml for Q5_0, Q2_0, Q6_K and Q8_0. ggml reads but cannot write the i-quant
formats (`include/halo/ggml/ggml.h:75`), so IQ3_XXS, IQ4_XS, IQ2_S and IQ4_NL use valid random blocks with small fp16
scales. Type pairs and layer counts come from
`evals/2026-11-17/halocline-greedy-identity/new.err`: IQ3_XXS/Q5_0 (20), IQ4_XS/Q5_0 (13), IQ3_XXS/IQ4_NL (8),
IQ4_XS/IQ4_NL (4), IQ2_S/IQ4_NL (1), IQ2_S/Q2_0 (2); plus A3B Q6_K/Q6_K (UD-Q6_K_XL) and Q8_0/Q8_0 (UD-Q8_K_XL).

## Result

- **Activation rounding is essentially all of the CPU to GPU difference for the i-quant gate/up types and Q6_K.**
  `a == c` to about 1e-7, and `d == c-b`: for example IQ3_XXS/Q5_0 full expert normal 1.58e-2, outlier 4.23e-2,
  heavy 2.48e-2; IQ4_XS/Q5_0 1.58e-2, 3.57e-2, 2.37e-2; IQ2_S/IQ4_NL 1.54e-2, 4.03e-2, 2.78e-2; Q6_K/Q6_K 2.20e-2,
  3.30e-2, 3.28e-2. The CPU kernel's own dot and accumulation error `a-c` is 6e-8 to 3e-7.
- The cause is the activation block size: Q8_K (one scale per 256 values) on the CPU against q8_1 (one scale per 32
  values) on the GPU. The outlier and heavy-tailed columns widen the gap from about 1.3e-2 to 4.5e-2 in the gate/up
  part.
- Q8_0/Q8_0 and the Q5_0 and IQ4_NL down parts have `c-b = 0` on these inputs: the CPU's Q8_0 multiply-by-inverse
  rounding and the GPU's divide-and-half-away rounding produced the same codes and fp16 scale in every block. Their
  CPU to GPU difference is only float order, 8e-8 to 2.6e-7.
- Q2_0 down (the pool's ActQ path, 32-value chunks with fp32 scale) is close to q8_1: `c-b` 1.9e-4 to 2.5e-4, `a-c`
  2.6e-7 to 3.5e-7.
