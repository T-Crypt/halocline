# Batch wide residual operations and cache static gates

Design only for `halo-mistral` at `20d1888`. Mistral mixes three residual streams with learned scalar logits. Unlike dynamic hyper-connections, these factors do not depend on the token. `Session::forward_rows` currently launches wide kernels inside row loops. This is separate from the single-token graph in #131.

### First control

Add `tests/models/mistral5/wide_rows_gpu_test.cpp` and register `mistral5_wide_rows_gpu_test` with `halo_gpu_test` in `CMakeLists.txt`. Use distinct inputs for every stream and row. Record the existing per-row outputs and updated BF16 streams. Deliberately reuse the first row for the second. Require the comparison to fail on that row.

### Implementation plan

1. Start in `src/models/mistral5/kernels/ops.cu`. Keep the arithmetic of `wide_read_kernel` and `wide_write_kernel` intact. Add row counts to the declarations in `include/halo/models/mistral5/kernels.hpp`.
2. Give each read block one row. Preserve its thread count, reduction tree, `kEps` and shared buffer. Index writes by row and hidden coordinate. The stream stride is `3 * kH`. The update stride is `kH`.
3. Replace the attention, shortcut, FFN and final readout loops in `src/models/mistral5/model.cpp`. Both shortcut and attention reads must see the original block input before any write.
4. Test batching independently. Then compute read, write and retention factors once on the device after weight resolution. Reuse `bf_to_f`, `silence_sigmoid`, `bf_round` and `kMaxForget` in the original order.
5. Give the model ownership of coefficient storage. Keep distinct offsets for each layer and the final readout. Skip absent FFN or shortcut tensors. Release storage on failed loads and teardown.

### Decision criteria

Configure with `-DHALO_MODELS=mistral5 -DBUILD_TESTING=ON`. Run `ctest --test-dir build -R '^mistral5_wide_rows_gpu_test$'` on Ada after building the target. Include singleton, verification and partial prefill blocks. Require bitwise GPU parity and report error against a double reference separately.

Compare launch counts, wide-phase time and end-to-end decode. Reject changed rounding or a single-row regression. Retain batching alone if coefficient caching adds no benefit.
