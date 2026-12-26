# W2 overflow check

The previous test skipped every nonfinite result. A NaN in an ordinary row could escape the error bound.
The test now checks each result against the scale bytes for its row.
`group_scale` in `mxfp4.cu` computes `ldexpf(1.0f, b - 127)`.
Scale byte 255 produces `2^128`, which overflows float but fits in double.
Only rows with that byte should produce nonfinite GPU results in this fixture.
The double reference and the sum of absolute terms must stay finite for every row.
The numerical bound still applies only to finite GPU values.

## Reproduction

Use the [Release configuration](README.md) on `88647be87ce0e7bcc19b41dc8baec47fd7cd3460` and on this revision.
Run `ninja -C build mistral5_prefill_parity_test` followed by `build/mistral5_prefill_parity_test` on an idle GPU.
For each negative control, change only the following read in a scratch copy of `tests/models/mistral5/prefill_parity_test.cpp`.
Recompile the copy with the same Release flags, `-Werror` and the test header directory. Link against the same libraries.

```diff
-                const float g = got[(size_t) slot * latent + (size_t) r];
+                const float g = slot == 0 && r == 0 ? NAN : got[(size_t) slot * latent + (size_t) r];
```

## Results

Each executable ran in its own Berth allocation on an RTX 4090 at 450 W with driver 620.85.02.
The service stayed inactive with zero restarts. Its last activation was 2026-12-18 20:59:43 EST.
The load values are the one-minute averages before execution. All three stderr streams were empty.

```text
parent with injected NaN, load 0.3193, exit 0
SHA256 684bbd878b98d23d34fe92cbed1c8f34d4ac6680618292dbb1aae62711464a8a
     gate3 random w2 vs double: checked 1535, inf/nan 769, max abs 0.009068, max rel(terms) 4.07e-08
all prefill parity tests passed

new test with injected NaN, load 0.1738, exit 1
SHA256 de686fcf4c37e030e53c86a2ba4dfbd22b8524d392fb49fd052119c2d0fbefcd
     gate3 random w2 vs double: checked 1535, inf/nan 769, max abs 0.009068, max rel(terms) 4.07e-08
FAIL gate3 W2 finite and overflow rows match their scale classes

new test without injection, load 0.1230, exit 0
SHA256 5cd82398e5a18cd8e72f1290a9040f0f21b80df19b6447fca611d0ce22412c18
     gate3 random w2 vs double: checked 1536, inf/nan 768, max abs 0.009068, max rel(terms) 4.07e-08
all prefill parity tests passed
```
