# Decode packed MXFP4 pairs without changing the pack

State (2026-12-18, branch `m5-mxfp4-unpack`): implemented in `e2m1x2_f32`, wired into the four MXFP4 expert decode
loops, and checked on the host CPU. The SASS record is under `gates/mxfp4-unpack/`. No GPU run was made here: the GPU
parity and quality gates are listed at the end with their exact commands, and they have not run.

## Plan (as submitted at 20d1888)

Design only. [llama.cpp draft #34534](https://github.com/ggml-org/llama.cpp/pull/34534) explores packed lookups on HIP.
Its results do not establish an Ada speedup. The local starting point is `e2m1x2_permute` in
`include/halo/kernels/narrow_bf16.cuh`.

### Implementation plan

- Inspect the generated instructions for `e2m1` in `mxfp4.cu` and `mxfp4_group.cu`. Stop if the compiler already emits an
  equivalent sequence.
- Prototype a shared pair decoder using byte permutations. Decode both nibbles from the byte each lane already owns.
  Convert the exact unscaled values to float before applying the existing scale arithmetic.
- Preserve signed zero, UE8M0 scaling, lane ownership and accumulation order. Avoid a pack rewrite, activation
  quantization or a new reduction tree.
- Keep the activation clamp, BF16 rounding points and expert combination unchanged. Evaluate independently of row tiling.

### Checks

Compare all packed bytes and scale edge cases against the scalar decoder. Check output bits on real expert shapes.
Compare per-function SASS, register use and kernel time before measuring decode throughput. Reject the change if spills
or extra conversions erase the savings.

## Step 1: what the compiler already emitted for `e2m1`

Not a permutation. `cuobjdump -sass` on the parent's objects (the build's own nvcc command line: `-O3 -DNDEBUG
-std=c++20 --generate-code=arch=compute_89,code=[compute_89,sm_89]`) expands `mag[v & 7]` into a branchless select
chain. Per packed byte, in all four kernels:

- eight `ISETP.EQ.AND` against the byte offsets `0, 4, 8, 0xc, 0x10, 0x14, 0x18, 0x1c` for each nibble: 16 per byte;
- eight predicated `IMAD.MOV.U32` per nibble writing the magnitudes' f32 bits (`0x3f000000 0x3f800000 0x3fc00000
  0x40000000 0x40400000 0x40800000 0x40c00000`, and `RZ` for code 0): 16 per byte;
- one `FSEL Rd, Rs, -Rs, P` per nibble for the sign, fed by `LOP3 ... 0x8` and `ISETP.GT.AND P, R, -1`: 2 per byte.

That is 34 of `w1_kernel`'s 79-instruction byte loop. Neither object contains a `PRMT`, and the eight magnitudes never
come from a constant bank or from shared memory. The compiler does not already emit the sequence, so the change is made.

## The decoder

`e2m1x2_f32` in `include/halo/kernels/narrow_bf16.cuh`: one `e2m1x2_permute` over the byte the lane already owns, with
the eight magnitudes' **bf16** patterns as the tables, then a shift and a mask to widen each half to f32.

    const unsigned p = e2m1x2_permute(c, 0, 0x3f3f3f00u, 0x40404040u, 0xc0800000u, 0xc0804000u);
    lo = __uint_as_float(p << 16);
    hi = __uint_as_float(p & 0xffff0000u);

The four table words are the ones `e2m1x8_bf16x2_scaled` already uses for `0, 0.5, 1, 1.5, 2, 3, 4, 6` (`0x0000 0x3f00
0x3f80 0x3fc0 0x4000 0x4040 0x4080 0x40c0`), so the pair decoder and the bf16x2 mma route read the same magnitudes.
The widening is a shift, not a conversion: bf16 is the top half of f32, which is what `include/halo/kernels/bf16_bits.hpp`
states and what `f32_from_bf16` does. Code 8 gives `0x80000000`, so negative zero keeps its sign bit: the sign arrives
through `e2m1x2_permute`'s `| ((b & 0x08) << 12) | ((b & 0x80) << 24)` and the shift only carries it up to f32's.

`mxfp4.cu` (`w1_kernel`, `w2_kernel`) and `mxfp4_group.cu` (`w1_group_kernel`, `w2_group_kernel`) call it on the byte
they loaded and keep the arithmetic exactly as it was written:

    float lo, hi;
    e2m1x2_f32(c, lo, hi);
    acc += sc * (lo * x[2 * b] + hi * x[2 * b + 1]);

Kernel names, signatures and launch configurations, `group_scale`'s UE8M0 arithmetic, the lane stride (`b = lane;
b < 384; b += 32`, and 2048 for w2), the `warp_sum` shuffle tree, `w1`'s clamped relu^2 with its two BF16 rounding
points, and `combine_kernel` are unchanged. The per-file `e2m1` helper is deleted: nothing uses it. No flag, no default,
no fallback path.

`lo` and `hi` hold the same f32 values the scalar decoder returned, so the FP expression sees the same operands and
ptxas keeps its contraction choices: 5 `FMUL` + 2 `FFMA` per byte in `w1`, 10 `FMUL` + 4 `FFMA` per two-byte body in
`w2`, before and after the change. The GPU parity run below is what turns that into a bitwise claim about the kernel.

## SASS: instruction count, registers, spills

`cuobjdump -sass` and `cuobjdump -res-usage`, parent and branch, same command line. "Byte loop" is the body the loop's
backward branch jumps over; `w2`'s is two bytes per iteration.

| function | byte loop | whole function | REG | STACK / LOCAL |
|---|---|---|---|---|
| `w1_kernel` | 79 → 57 (1 byte) | 208 → 184 | 28 → 28 | 0 / 0 both |
| `w2_kernel` | 146 → 98 (2 bytes) | 224 → 176 | 38 → 37 | 0 / 0 both |
| `w1_group_kernel` | 79 → 57 (1 byte) | 208 → 184 | 27 → 27 | 0 / 0 both |
| `w2_group_kernel` | 145 → 98 (2 bytes) | 248 → 200 | 35 → 37 | 0 / 0 both |
| `combine_kernel` | none (untouched) | 416 → 416 | 40 → 40 | 0 / 0 both |

Per byte the change removes the 34-instruction select chain (16 `ISETP.EQ.AND`, 16 predicated `IMAD.MOV.U32`, 2 `FSEL`)
and adds 2 `PRMT`, for 22 instructions less in `w1` and 24 less in `w2`. Loads per byte are unchanged: two byte loads
and two `LDG.E.CONSTANT` f32 loads in both builds. No `CVT` and no f16 or bf16 widening instruction appears, no `STL`
or `LDL` appears in either build and `LOCAL` stays 0, so nothing spilled: the design's reject condition is not met.
Register use moves by at most two, which does not change occupancy at these counts on sm_89. Kernel time is not
measured here; it needs the card.

`gates/mxfp4-unpack/` holds the record: `sass-old.funcs.txt` and `sass-new.funcs.txt` (the per-function hashes
`tools/halocline/sass_gate.py funcs` writes, for the two changed objects) and `sass-compare.txt`, which is that tool's
own `compare-funcs` output:

    DIFFERS: src/models/mistral5/kernels/mxfp4.cu.o _ZN4halo6models8mistral57kernels40_ANON_9w1_kernelEPKPKhPKfPfiii
    DIFFERS: src/models/mistral5/kernels/mxfp4.cu.o _ZN4halo6models8mistral57kernels40_ANON_9w2_kernelEPKPKhPKfS9_Pfii
    DIFFERS: src/models/mistral5/kernels/mxfp4_group.cu.o _ZN4halo6models8mistral57kernels47_ANON_15w1_group_kernelEPKmPKiiiPKfPfii
    DIFFERS: src/models/mistral5/kernels/mxfp4_group.cu.o _ZN4halo6models8mistral57kernels47_ANON_15w2_group_kernelEPKmPKiiiPKfPfii
    1 identical, 4 differ, 0 gone, 0 new

Only the four decode functions differ. `combine_kernel` sits in one of the changed objects and was not touched: it
hashes the same on both sides, `8746514e43780605`.

`sass_gate.py funcs` walks every `.cu.o` a build directory knows, so it cannot be pointed at just the parent's two
objects. The parent side was hashed with that file's own `func_hashes()`, over the parent's sources (`git show
20d1888:src/models/mistral5/kernels/mxfp4.cu`, and the same for `mxfp4_group.cu`; both are byte-identical to the branch
base) compiled outside the checkout with that build's own command line, taken from `ninja -C build -t commands <object>`.
The object column is the checkout-relative path on both sides, so `compare-funcs` pairs the rows, and the anonymous
namespace tag the two compile directories would otherwise disagree on is normalised by the tool itself.

## Checks that ran (host CPU)

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
          -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON \
          -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
    cmake --build build --target model_mistral5 kernels -j3
    cmake --build build --target mistral5_mxfp4_decoder_test -j3
    ctest --test-dir build -R mistral5_mxfp4_decoder_test --output-on-failure

The CUDA objects build without a new warning. `mxfp4.cu` carries one nvcc `#177-D`, `kBlobBytes was declared but never
referenced`: it is on the parent too (there at line 17, here at line 19) and that line is outside this change's scope,
so it stays.

`tests/models/mistral5/mxfp4_decoder_test.cpp` is host only: no CUDA headers, no runtime calls, registered with
`halo_cpu_test`. It models `prmt.b32` (source-byte selection plus the sign-replicate form) and runs the header's
instruction sequence through that model. It checks:

- the `prmt` model, against byte selections written out by hand from the instruction's definition, sign replicate included;
- the decoder, against the 16 E2M1 values' f32 bit patterns written out as literals, and against signed zero in each half;
- all 256 packed bytes against the scalar decoder the kernels used, bit for bit, and against the bits of
  `e2m1x8_bf16x2_via_f16` (the maintainer's suggested comparison), bit for bit;
- one term at every packed byte, every UE8M0 scale byte and six activation pairs: 393216 terms, bit for bit;
- the UE8M0 scale bytes 0, 1, 126, 127, 128, 254 and 255: `2^-127` (subnormal) through `2^127`, and 255 giving `+inf`,
  which is what the unchanged `group_scale` already did;
- w1 and w2 warp rows of a full 3342336-byte blob with the real section strides (the test asserts the four sections fill
  the blob exactly): the 32 lane partials, the warp sum, and `w1`'s clamped relu^2 with its BF16 rounding points, bit
  for bit against the scalar decoder;
- those warp sums against the double-precision CPU dequantize and accumulate, which is the reference CONTRIBUTING.md
  item 1 asks for; comparing against the scalar decoder alone only ever compares two GPU paths with each other.

    Test #6: mistral5_mxfp4_decoder_test ......   Passed    0.01 sec
    100% tests passed out of 1        OK: 0 failures

Error against the double reference, as the test prints it. `rel(terms)` divides by the sum of the `|terms|`; `rel(sum)`
divides by the reference sum, so it grows when terms cancel.

| cases | max abs | max rel(sum) | max rel(terms) | inf/nan | zero-ref |
|---|---|---|---|---|---|
| one term, all 256 scale bytes: 393216 | 2.028e+31 | 1 | 9.69e-07 | 3400 | 16830 |
| one term, scale bytes 20..230: 324096 | 1.813e+24 | 1 | 6.95e-08 | 0 | 13926 |
| one term, scale bytes 0,1,126,127,128,254,255: 10752 | 2.028e+31 | 1 | 9.69e-07 | 2378 | 396 |
| w1 warp sum, 8 rows x 384 bytes: 8 | 6.807e-04 | 3.48e-07 | 1.68e-08 | 0 | 0 |
| w2 warp sum, 8 rows x 2048 bytes: 8 | 4.494e-03 | 5.06e-07 | 1.89e-08 | 0 | 0 |

The absolute column is large where the block scale is large: at scale byte 230 a term is about 2^103, so 6.95e-08 of it
is 1.8e+24. `max rel(sum) = 1` is a byte whose two terms cancel exactly, not a decode error; the same rows put
`rel(terms)` at 6.95e-08, about one float ulp. The blob rows, where a real row's terms accumulate, sit at 1.68e-08 and
1.89e-08 of the sum of `|terms|`.

That the checks can fail was tested. Three single-token edits to the test's own copy of the decoder, each applied to a
copy outside the checkout, gave: a table word changed by one bit, or the widening shift removed, or the low nibble's
sign OR removed. Each run exits 1 with 8 `FAIL` lines covering the value table, the 256-byte comparisons, the lane
partials, the warp sums and the relative-error bounds.

## Pending gates (GPU; none of these ran here)

A host model of `prmt.b32` cannot show what the instruction does on the card. These gates close that gap.

1. Grouped against single-row, bitwise, on the card (`tests/models/mistral5/prefill_parity_test.cpp`, which already
   compares `mxfp4_expert_ffn` with `mxfp4_expert_w1_group` / `_w2_group` / `_combine` in a `same_bits` loop):

       cmake --build build --target mistral5_prefill_parity_test -j3
       ctest --test-dir build -R mistral5_prefill_parity_test --output-on-failure

2. The header's shared E2M1 table on the card. `narrow_bf16_parity` predates this change and checks the existing
   `e2m1x8_bf16x2_via_f16` route; it proves the shared table words behave on the device, but it does not call
   `e2m1x2_f32` (that gap closes with gate 3):

       cmake --build build --target narrow_bf16_parity -j3
       ctest --test-dir build -R narrow_bf16_parity --output-on-failure

3. The GPU parity case this change needed: the three fixtures in `tests/models/mistral5/prefill_parity_test.cpp`,
   committed with this update. `mxfp4_host_model.hpp` holds the host model (the same `prmt.b32`-model, pair decoder and
   UE8M0 scale arithmetic `mistral5_mxfp4_decoder_test.cpp` runs, factored to a shared header). The fixtures run the
   grouped w1/w2 and combine kernels over an expert blob's rows on the card: exact-dyadic codes and scales so every
   term is exact in f32 (bitwise against the host model), random codes against a double reference with a 1e-5 bound on
   the relative error of the summed terms, and `combine` against the host `fmaf` chain bitwise. They compiled clean
   with `-Wall -Wextra -Wpedantic`; they have not run, because this change has no GPU window. They are gated as
   `halo_gpu_test`, so a cardless `ctest` skips them with exit 77 rather than false-passing.

4. Bitwise-unchanged engine output, with the expert tiers pinned (CONTRIBUTING item 3):

       python3 tools/greedy_identity.py <previous build>/halocline build/halocline --model <mistral5 pack> -- --spec 0

5. Kernel time and end-to-end speed, which decide whether this merges at all (CONTRIBUTING item 2): a microbench line
   and an `halocline-bench` row, at a stated power limit, ABBA against the parent build with the tiers pinned. The
   instruction counts above are a reason to measure, not a measured gain.

## Not done

No GPU run of any kind. Until gate 1 or 3 runs, the claim that the kernels' output bits are unchanged rests on the
unchanged expression and the unchanged FP mix in SASS, not on measured output. No kernel time, no KLD or PPL figure, no
`halocline-bench` row. The gate 3 fixtures exist and compile but have not run. The `kBlobBytes` warning in `mxfp4.cu`
is left where it is.
