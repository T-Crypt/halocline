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

Part 1 uses random weights and generated activations, not a real prompt. Weights: random floats quantized by ggml for
Q5_0, Q2_0, Q6_K and Q8_0. ggml reads but cannot write the i-quant formats (`include/halo/ggml/ggml.h:75`), so
IQ3_XXS, IQ4_XS, IQ2_S and IQ4_NL use valid random blocks with small fp16 scales. Type pairs and layer counts come from
`evals/2026-11-17/halocline-greedy-identity/new.err`: IQ3_XXS/Q5_0 (20), IQ4_XS/Q5_0 (13), IQ3_XXS/IQ4_NL (8),
IQ4_XS/IQ4_NL (4), IQ2_S/IQ4_NL (1), IQ2_S/Q2_0 (2); plus A3B Q6_K/Q6_K (UD-Q6_K_XL) and Q8_0/Q8_0 (UD-Q8_K_XL).

## Result

- **Activation rounding is essentially all of the CPU to GPU difference for the i-quant gate/up types and Q6_K.**
  `a == c` to about 1e-7, and `d == c-b`: for example IQ3_XXS/Q5_0 full expert normal 1.58e-2, outlier 4.23e-2,
  heavy 2.48e-2; IQ4_XS/Q5_0 1.58e-2, 3.57e-2, 2.37e-2; IQ2_S/IQ4_NL 1.54e-2, 4.03e-2, 2.78e-2; Q6_K/Q6_K 2.20e-2,
  3.30e-2, 3.28e-2. The CPU kernel's own dot and accumulation error `a-c` is 6e-8 to 3.5e-7 (`iq2_s/q2_0` reaches
  3.45e-7; all other pairs are at most 2.63e-7).
- The cause is the activation block size: Q8_K (one scale per 256 values) on the CPU against q8_1 (one scale per 32
  values) on the GPU. The outlier and heavy-tailed columns widen the gap from about 1.3e-2 to 4.5e-2 in the gate/up
  part.
- Q8_0/Q8_0 and the Q5_0 and IQ4_NL down parts have `c-b = 0` on these inputs: the CPU's Q8_0 multiply-by-inverse
  rounding and the GPU's divide-and-half-away rounding produced the same codes and fp16 scale in every block. Their
  CPU to GPU difference is only float order, 8e-8 to 2.6e-7.
- Q2_0 down (the pool's ActQ path, 32-value chunks with fp32 scale) is close to q8_1: `c-b` 1.9e-4 to 2.5e-4, `a-c`
  2.6e-7 to 3.5e-7.

## Prototype: `--exp cpu_act32=1`

The flag quantizes the CPU activation per 32 values with the GPU q8_1 rule (amax/127 in fp32, `roundf(x/d)`,
fp16 rounded stored scale) and the i-quant rows apply one scale per 32 values. The Q8_0 block layout is unchanged and
is filled with the same rule; the Q2_0 ActQ chunks use the same rule and its fp16 scale. `block_q8_32` is 288 bytes
per 256 values (codes 256 + eight fp32 scales 32; the scales are widened from fp16 to fp32 so one 32-byte load reads
all eight), smaller than Q8_K's 292 bytes (which carries 32 bytes of 16-value sums the i-quant rows do not read). The
largest rows: Flash-Next Q8_K gate/up 2,920 bytes (old) against 2,880 (new) of `kNativeActBytes` 6,144; A3B Q8_K
down 584 against 576 of `kNativeHBytes` 3,072; Q8_0 stays 34 bytes per 32. At the header maxima (`kNativeMaxFF`
2304, hidden 5120): Q8_K activation 5,840 old against 5,760 new of 6,144, and Q8_K down 2,628 against 2,592 of 3,072;
Q8_0 down 2,448 of 3,072. No buffer size changes and no overflow.

Versions per type pair:

- AVX2 and AVX-VNNI gate/up rows: IQ3_XXS, IQ4_XS, IQ2_S (the Flash-Next gate/up types). The scalar rows in
  `src/kernels/cpu/act32.cpp` are bit-exact with them.
- AVX2 and AVX-VNNI Q6_K gate/up and down rows: A3B UD-Q6_K_XL; the scalar Q6_K rows are bit-exact with them. A
  generic scalar fallback (ggml `to_float`, double dot) covers every other Q8_K type.
- Q5_0, IQ4_NL, Q8_0 and Q2_0: the existing rows consume the block_q8_0 or ActQ layout with the new quantizer; no
  new dot kernel.

Part 1 again with column `e` (the prototype): `act-rounding-with-prototype.txt`. For every pair `e-b` is now
6e-8 to 3.1e-7 (two `iq2_s/q2_0` cases reach 3.11e-7; all others are at most 2.63e-7), the CPU dot and accumulation
float order, against 1.3e-2 to 4.5e-2 before. Example full expert IQ3_XXS/Q5_0 outlier: `a 4.38e-2`,
`b 1.69e-2`, `e 1.69e-2`, `e-b 9.4e-8`; IQ4_XS/Q5_0 outlier: `a 3.74e-2`, `b 1.68e-2`, `e 1.68e-2`, `e-b 9.2e-8`;
Q6_K/Q6_K outlier: `a 3.38e-2`, `b 1.60e-2`, `e 1.60e-2`, `e-b 6.1e-8`; Q2_0 down outlier `c-b 2.5e-4`, `e-b 2.5e-7`.

Bench (`avx-bench-act32-v2.txt`): one expert, old and new, ABBA A B B A A B, 3 runs each, one thread, cache-resident,
including activation quantizers. Load average was 1.94 at the start and 1.87 at the end. Medians of the 3 runs, us
per expert (the in-cache case):

| Pair | tokens | old | new | new/old |
|---|--:|--:|--:|--:|
| IQ3_XXS/Q5_0 | 1 | 302.8 | 383.7 | 1.27 |
| IQ3_XXS/Q5_0 | 4 | 715.0 | 850.4 | 1.19 |
| IQ4_XS/Q5_0 | 1 | 235.7 | 261.7 | 1.11 |
| IQ4_XS/Q5_0 | 4 | 669.9 | 769.3 | 1.15 |
| IQ3_XXS/IQ4_NL | 1 | 248.1 | 325.8 | 1.31 |
| IQ3_XXS/IQ4_NL | 4 | 436.4 | 550.8 | 1.26 |
| IQ4_XS/IQ4_NL | 1 | 174.9 | 188.6 | 1.08 |
| IQ4_XS/IQ4_NL | 4 | 415.2 | 525.2 | 1.26 |
| IQ2_S/IQ4_NL | 1 | 255.4 | 304.6 | 1.19 |
| IQ2_S/IQ4_NL | 4 | 497.9 | 575.1 | 1.16 |
| IQ2_S/Q2_0 | 1 | 282.2 | 318.8 | 1.13 |
| IQ2_S/Q2_0 | 4 | 524.0 | 603.4 | 1.15 |
| Q6_K/Q6_K A3B | 1 | 135.3 | 138.9 | 1.03 |
| Q6_K/Q6_K A3B | 4 | 511.8 | 370.0 | 0.72 |
| Q8_0/Q8_0 A3B | 1 | 136.5 | 137.2 | 1.01 |
| Q8_0/Q8_0 A3B | 4 | 541.0 | 540.4 | 1.00 |

The ABBA table is the in-cache case. The large working-set (pool/RAM-limit) case is the `on 1 threads` column at the
top of the same file: for example IQ3_XXS 32 gu avx2 4.4 GB/s (286.2 us/call) on 1 threads against 4.9 GB/s
(257.5 us/call) in cache, and the old IQ3_XXS gate/up 5.2 GB/s (242.1 us/call) on 1 threads against 6.9 GB/s
(181.6 us/call) in cache. The down phase is 0.93 to 1.02 of old; the gate/up phase is 1.10 to 1.44 of old, which
sets the table above. The Q8_0 and Q6_K rows use the new activation layout without the pair-hadd overhead; Q6_K at
4 tokens is faster than old (0.72). The i-quant gate/up rows are above the 1.10 limit because the 32-value activation
scales need one horizontal reduction per 32-value group: the pair-hadd form adds 4 hadd, 4 permute, 4 convert and 4
FMA per 256-value block per token over the Q8_K row's single convert and FMA.

With the flag off, columns `a` to `d` in `act-rounding-with-prototype.txt` are identical to `act-rounding-part1.txt`
(72 of 72 rows), and the existing tests pass unchanged.

## Card run that decides it

The commands below use the pack and base file names of the placement run
(`evals/2026-12-22/expert-split-kld/README.md`: Flash-Next UD-IQ4_XS and A3B UD-Q6_K_XL) with the paths the evals
use; substitute the card's actual paths if they differ. Run one engine at a time.

```sh
# GPU expert parity for every type pair (Flash-Next at 2560/640; A3B at 2048/512)
build/native_expert_parity --synthetic iq3_xxs/q5_0 iq4_xs/q5_0 iq3_xxs/iq4_nl iq4_xs/iq4_nl iq2_s/iq4_nl iq2_s/q2_0
build/native_expert_parity --geometry 2048 512 --synthetic q6_K/q6_K q8_0/q8_0

# Flash-Next UD-IQ4_XS, 100 chunks, --kv int8, only --expert-cache changes
PACK=/mnt/models/halocline/packs/QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo
BASE=/data/models/halocline/kld-bases/flashnext-bf16-base.kld
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out off-6400 -- --kv int8 --expert-cache 6400
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out off-1700 -- --kv int8 --expert-cache 1700
python3 tools/ppl_gate.py --diff off-6400/rows.tsv off-1700/rows.tsv
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out on-6400 -- --kv int8 --expert-cache 6400 --exp cpu_act32=1
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out on-1700 -- --kv int8 --expert-cache 1700 --exp cpu_act32=1
python3 tools/ppl_gate.py --diff on-6400/rows.tsv on-1700/rows.tsv
python3 tools/ppl_gate.py --diff off-6400/rows.tsv on-6400/rows.tsv

# Qwen4-35B-A3B UD-Q6_K_XL, the arms of the placement run (4000 against 2000)
PACK=/mnt/models/halocline/packs/Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo
BASE=/data/models/halocline/kld-bases/qwen4-35b-a3b-bf16-base.kld
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out a3b-off-4000 -- --kv int8 --expert-cache 4000
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out a3b-off-2000 -- --kv int8 --expert-cache 2000
python3 tools/ppl_gate.py --diff a3b-off-4000/rows.tsv a3b-off-2000/rows.tsv
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out a3b-on-4000 -- --kv int8 --expert-cache 4000 --exp cpu_act32=1
python3 tools/ppl_gate.py --model "$PACK" --base "$BASE" --chunks 100 --t 3 --out a3b-on-2000 -- --kv int8 --expert-cache 2000 --exp cpu_act32=1
python3 tools/ppl_gate.py --diff a3b-on-4000/rows.tsv a3b-on-2000/rows.tsv
python3 tools/ppl_gate.py --diff a3b-off-4000/rows.tsv a3b-on-4000/rows.tsv
```

The A3B Q6_K AVX2 rows are 0.72x old at 4 tokens and 1.03x at 1 token (table above); the scalar fallback covers
other Q8_K types only. The i-quant Flash-Next rows are above 1.10 at 1 and 4 tokens (table above).

## Checks

- `native_expert_parity --cpu-synthetic q6_K/q8_0 q2_K/q8_0 q3_K/q8_0`: 0 failures (`cpu-synthetic.txt`).
- `native_expert_parity --act-rounding`: 0 failures (`act-rounding-with-prototype.txt`).
- `iq_avx2_test`: 9,432 base/vnni and gathered-row comparisons, 0 failures; act32 rows 864 comparisons, 0
  mismatches; quantizers 216 comparisons, 0 mismatches; Q6_K rows 576 comparisons, 0 mismatches (`iq_avx2_test.txt`).
- `pool_native_test`: 670 runs over 10 formats, 0 mismatches; scheduling contract 420 cases passed
  (`pool_native_test.txt`); with `--act32` the same 670 runs and 420 cases pass (`pool_native_test-act32.txt`).
- `ctest --test-dir build -L cpu -j 3`: 100% tests passed out of 112 (`ctest-cpu.txt`).
- `tools/check_cu_includes.sh` rc 0; `tools/check_model_layering.sh` rc 0; `tools/check_platform_boundary.sh`
  `platform boundary: ok`; `tools/check_stderr_logging.sh` `stderr logging: ok` (`tools-checks.txt`).
