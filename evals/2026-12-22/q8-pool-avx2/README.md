# Q8_0 multi-token CPU rows on a CPU without AVX-512

`use_q8_multi` limited these rows to AVX-512 hosts, although they use AVX2 only. This run checks that the output is the
same without AVX-512. **The speed is not measured yet.** The change must not merge until the screen below passes on the
i9-14900K.

## Parity

Host: i9-12900HK in a KVM guest, 12 CPUs, AVX2, no AVX-512. Release, GCC, 2026-12-22.

- `parity.cpp` from [`../../2026-12-12/q8-pool`](../../2026-12-12/q8-pool/README.md), with its AVX-512 requirement
  removed: 6,400 ranges, bitwise equal to single-token ggml. The hash is `8418355fe4794056`, the one the 7950X3D gave.
- `pool_native_test`: 670 runs over 10 formats, 0 mismatches. `pool_stress` and `pool_affinity_test` pass.
- `screen.cpp` here: every pool result equal to single-token ggml.

The guest hides which CPUs are P-cores and a build ran beside it, so no time from this host is recorded.

## Speed screen to run

[screen.cpp](screen.cpp) is the 2026-12-12 screen with generated Q8_0 weights in place of the UD-Q8_K_XL pack.
[compare.py](compare.py) keeps that screen's pass rule and takes the CPU masks as arguments. Link arm A against `main`
and arm B against this change, then run on an idle host:

```sh
c++ -std=c++20 -O3 -DNDEBUG -Iinclude evals/2026-12-22/q8-pool-avx2/screen.cpp \
    -Lbuild -lkernels_cpu -lplatform -lggml_quants -ldl -o build/screen-B
# i9-14900K: 8 P-cores, 4 P-cores, 8 P-cores with 16 E-cores. Check lscpu -e first.
python3 -Bu evals/2026-12-22/q8-pool-avx2/compare.py build/screen-A build/screen-B \
    0,2,4,6,8,10,12,14 0,2,4,6 0,2,4,6,8,10,12,14,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
```
