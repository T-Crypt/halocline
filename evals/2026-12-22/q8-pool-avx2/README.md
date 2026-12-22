# Q8_0 multi-token CPU rows on a CPU without AVX-512

`use_q8_multi` limited these rows to AVX-512 hosts, although they use AVX2 only. This run checks that the output is the
same without AVX-512, and that the rows are faster on the reference machine's i9-14900K. They are: the pool takes 15% to
21% less time on the main workloads with 4 or 8 P-cores, and 4% to 6% less with 8 P-cores and 16 E-cores. This is a pool
microbenchmark. Serving speed does not change (below).

## Parity

Host: i9-12900HK in a KVM guest, 12 CPUs, AVX2, no AVX-512. Release, GCC, 2026-12-22.

- `parity.cpp` from [`../../2026-12-12/q8-pool`](../../2026-12-12/q8-pool/README.md), with its AVX-512 requirement
  removed: 6,400 ranges, bitwise equal to single-token ggml. The hash is `8418355fe4794056`, the one the 7950X3D gave.
- `pool_native_test`: 670 runs over 10 formats, 0 mismatches. `pool_stress` and `pool_affinity_test` pass.
- `screen.cpp` here: every pool result equal to single-token ggml.

The guest hides which CPUs are P-cores and a build ran beside it, so no time from this host is recorded.

## Serving

`tools/abba_gate.py` (PR #231), 2026-12-22, RTX 4090 at 350 W, against the 0.5.3 release: A3B UD-Q8_K_XL with
`--expert-cache 3000`, so the CPU runs 8% to 17% of the decode experts. Files are in [`serving/`](serving/).

| | 0.5.3 | This change | Change |
|---|---:|---:|---:|
| 32K prompt, tok/s | 9,791.1, 9,759.0 | 9,807.5, 9,781.6 | +0.2% |
| Decode conv, tok/s | 125.6, 125.6 | 125.8, 125.4 | +0.0% |
| Decode struct, tok/s | 174.9, 175.0 | 174.5, 174.7 | -0.2% |
| Decode prose, tok/s | 136.3, 133.0 | 136.3, 132.9 | -0.0% |
| Mean KLD, 25,500 rows | 0.02130 | 0.02130 | `rows.tsv` byte-identical in all 4 runs |

900 greedy tokens match. The pool gain does not reach decode here. A window holds 2 to 3 tokens and most experts are in
VRAM, so few CPU experts likely get more than one token at a time; that count was not measured.

## Speed on the i9-14900K

[Raw ABBA output](timings.txt), run 2026-12-22 at 08:28 with no engine loaded and a one-minute load of 0.06. Arm A links
`main`'s CPU library, arm B this change. The table is the change in p50 pool time, B against A. Negative is faster.

| CPUs | Workers | Skew | Reverse | Even | Mixed | Pairs | Eight tokens each | Single token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 P-cores | 3 | -21.00% | -19.92% | -21.14% | -21.61% | -14.53% | -39.08% | +1.91% |
| 8 P-cores | 7 | -15.13% | -17.95% | -20.33% | -16.09% | -11.04% | -37.41% | +0.36% |
| 8 P-cores, 16 E-cores | 23 | -5.14% | -6.34% | -4.16% | -3.46% | -5.97% | -33.25% | +0.12% |

All three masks pass the 2026-12-12 rule: over 2% off each main workload, no control over +3%, no p95 over +5%. Every
result equals the single-token output. The single-token control should not move, and it stays within 2%.

[screen.cpp](screen.cpp) is the 2026-12-12 screen with generated Q8_0 weights in place of the UD-Q8_K_XL pack, which is
not on the machine now. A Q8_0 row costs the same whatever its values are.

```sh
# in a tree built from each side; screen-A links main's library, screen-B this change's
c++ -std=c++20 -O3 -DNDEBUG -Iinclude evals/2026-12-22/q8-pool-avx2/screen.cpp \
    -Lbuild -lkernels_cpu -lplatform -lggml_quants -ldl -o build/screen-B
python3 -Bu evals/2026-12-22/q8-pool-avx2/compare.py build/screen-A build/screen-B \
    0,2,4,6,8,10,12,14 0,2,4,6 0,2,4,6,8,10,12,14,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
```

SHA-256: screen-A `ccf1b877d55551f80ae73ff148ae0fb9189874b0c71360aefa7b46f242f7d579`, screen-B
`58f6dc1fdce53ba804011f0344a19dd972c6c873cc1d9de86cbe799f291a02f7`.
