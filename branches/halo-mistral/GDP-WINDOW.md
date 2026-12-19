# GDP window kernels for 2..4 row verification

Design only. No code changed by this file. Base: `halo-mistral` at `20d1888`. This plan is
design input for an upstream Mistral 5 (`mistral5`) pull request. A junior implementer works one commit at a
time. Read the file named at each owner before you edit it.

## 1. Objective

The GDP mixer in `src/models/mistral5/kernels/ops.cu` runs one token per kernel launch. `forward_rows`
(`src/models/mistral5/model.cpp:1854`) loops that launch chain `T` times for a verify window. After each row,
`model.cpp:1927-1939` copies the whole GDP state and the whole conv history to a slot. It uses two
`cudaMemcpyAsync` calls. Slot 0 stays a pre-window snapshot. A partial accept restores one slot
(`state_restore_slot`, `src/models/mistral5/state_slots.hpp`).

The required result: for a stateful decode window of `T` rows, `2 <= T <= 4`, three kernels replace the
per-token chain.

1. One window convolution launch. It writes each intermediate row's conv history triple into that row's slot.
   It writes each row's conv result to the row scratch, as today.
2. One GDP recurrence launch. It advances the state in registers and writes each intermediate post-row state
   into that row's slot.
3. One gated RMSNorm launch. It normalizes all `T` rows in one launch.

Rules the design keeps:

- The pre-window slot 0 copy stays. The live state is the input of row 0. The kernels destroy it.
- The final row's state and conv history stay in the live buffers. They are never copied to a slot.
- Intermediate results reach the slots inside the kernels. No `cudaMemcpyAsync` runs inside a kernel.
- Every output bit stays identical to the current per-token chain at the same input and the same `T`.

## 2. Difference from the two other approaches

The two summaries below describe the two other open designs. This checkout holds no reference to either number.
Read both pull requests before you write the PR description. Correct this section if a summary is wrong.

- Not PR #136. #136 replays state: it keeps one state copy and re-runs rows after an accept to rebuild the
  accepted prefix. This design never replays. Each row's state is written once, when the row is computed.
- Not PR #131. #131 captures CUDA graphs of the single-row decode path. It keeps the per-token kernels and the
  copy schedule. This design changes the kernel contract itself. A later graph pass can capture these three
  launches instead. This PR does not touch graphs.

## 3. Scope

In scope:

- `src/models/mistral5/kernels/ops.cu`: new `__global__` kernels, new host wrappers.
- `include/halo/models/mistral5/kernels.hpp`: three new declarations.
- `src/models/mistral5/state_slots.hpp`: one new decision function.
- `src/models/mistral5/model.cpp`: dispatch in the GDP branch of `forward_rows`, dead copy removal.
- `tests/models/mistral5/gdp_window_test.cpp`: new GPU parity test.
- `tests/models/mistral5/verify_state_test.cpp`: extended with the decision function.
- `CMakeLists.txt`: one test registration, beside `mistral5_prefill_parity_test` at lines 207-211.
- `branches/halo-mistral/README.md`: one line about the verify window path.

Out of scope. Do not change these:

- The per-token `conv4_kernel`, `gdp_kernel`, `rmsnorm_gated_kernel` and their wrappers. Prefill chunks and
  single-row decode keep them.
- `prefill_chunk` and the two `save_state_rows == false` call sites (`model.cpp:1196`, `model.cpp:1331`).
- The drafter, MTP caches, sparse MQA, the indexer, expert code, KV formats.
- `save_state_rows`, `state_capture_T_`, `state_to_slot`, `slot_to_state`, `commit_position`.
- The existing per-token abort texts. `tools/check_stderr_logging.sh` sees new texts only.

## 4. Implementation plan

### Buffers and layout

The state buffers come from `model.cpp:55-94` and `model.cpp:1441-1442`. Each bullet gives the shape and the
float count.

- `gdp_state_` is the live GDP state. Shape `[32][24][64][128]` fp32. Count 6,291,456 floats.
- `conv_state_` is the live conv history. Shape `[32][3][16896]` fp32. Count 1,621,056 floats.
- `gdp_slots_` holds four GDP snapshots. Shape `[4][32][24][64][128]` fp32. Count 25,165,824 floats.
- `conv_slots_` holds four conv snapshots. Shape `[4][32][3][16896]` fp32. Count 6,484,224 floats.

- `kGdpLayers = 32`, `kGdpHeads = 24`, `kGdpK = 128`, `kGdpV = 64`, `kHouse = 3`, `kConvCh = 16896`,
  `kMaxWindow = 4`. `kConvCh = 3072 + 9216 + 4608`.
- A window of `T` rows uses slots `0` to `T-1`. The allocation `kMaxWindow` covers `T = 4`. Add no allocation.
- Slot stride equals the whole-layer total: `gdp_total_floats()` for `gdp_slots_`, `conv_total_floats()` for
  `conv_slots_`. The in-loop copies at `model.cpp:1932-1937` already use that stride.
- Per-layer base inside a slot: `gdp_layer = 24*64*128` and `conv_layer = 3*16896` floats, times `gdp_index`.
- A conv slot holds `[3][kConvCh]`, the live history triple after the row. It never holds a conv result. The
  old copy stores `conv_state_` bytes only (`model.cpp:1935-1937`). Keep that meaning.
- The conv result of each row goes to the row scratch. The scratch is `qconv_`, `kconv_` or `vconv_`. This is
  today's behaviour at `model.cpp:1919-1921`. The kernel writes it through `out`. The recurrence reads that
  scratch. It never reads a conv slot.
- The projections already batch over rows. `proj(b.gdp_wq, norm_, qraw_, kH, 3072, T)` writes row `t` at
  `t*3072`. The window convolution reads `qraw_ + t*3072` directly. Add no raw copy.
- The conv and GDP scratch buffers are `prefill_rows_ * <cols>` floats (`model.cpp:1013-1015`).
  `forward_rows` already rejects `T > prefill_rows_` (`model.cpp:1858`). `T <= 4` fits. Add no allocation.

### Decision function, in `state_slots.hpp`

```cpp
// Rows handled by the GDP window kernels. 0 means: use the per-token kernels.
inline int gdp_window_rows(int T, bool save_state_rows) {
    return (save_state_rows && T >= 2 && T <= 4) ? T : 0;
}
```

Extend `tests/models/mistral5/verify_state_test.cpp` with a table for this function. Cover `T = 1, 2, 3, 4, 5`
with `save_state_rows` true and false. Expect the window only for `2..4` with `save_state_rows` true. This is
the only host-side rule. Add no environment variable.

### Window convolution kernel and wrapper

Kernel `conv4_window_kernel`. One block covers `kConvCh` channels. Grid stays `(C + 255) / 256` with 256
threads, as in `conv4_silu`.

Per thread, for channel `i`, keep the taps in registers:

```text
x0 = hist[0*C+i], x1 = hist[1*C+i], x2 = hist[2*C+i]
for t in 0..T-1:
    x3 = raw[t*C + i]
    acc = w[i*4+0]*x0 + w[i*4+1]*x1 + w[i*4+2]*x2 + w[i*4+3]*x3
    o   = acc / (1 + expf(-acc))
    out[t*C + i] = o                                      # conv result row, read by the recurrence
    hist[0*C+i] = x1; hist[1*C+i] = x2; hist[2*C+i] = x3  # shift, same order as conv4_kernel
    if slot_stride > 0 and t < T-1:                       # the state after row t
        slot_dst = conv_slot + (t+1)*slot_stride + layer_base
        slot_dst[0*C + i] = x1; slot_dst[1*C + i] = x2; slot_dst[2*C + i] = x3
```

- Same operands and same order as `conv4_kernel` (`ops.cu:138-149`). Same `bf_to_f`, same SiLU form.
- One thread owns one channel index `i`. It touches only `i` in `hist`, `raw`, `out` and the slot. No thread
  reads another thread's tap. That is why the shift needs no barrier.
- The shift happens after the dot product and before the next row. This matches the per-token sequence exactly.
- Row `T-1` needs no slot write. Its triple is already the live `hist`.
- `layer_base` is `gdp_index * 3 * kConvCh`. The kernel adds it. The caller passes the section base.
- The kernel writes `out` for every row, slot path or not. `out` is `qconv_`, `kconv_` or `vconv_`. The
  recurrence reads it. Keep the row stride `C`.
- `slot_stride > 0` selects the slot writes. `slot_stride == 0` means "write no slot". A stateful window
  always passes a nonzero stride.

The wrapper `conv4_silu_window` takes these arguments. First `raw`, `hist` and `conv_w`. Then `C` and `out`.
Then `conv_slot`, `slot_stride`, `gdp_index`, `T` and `stream`.

Call `conv4_silu_window` three times per window. Call it for q, for k and for v.

### GDP recurrence window kernel and wrapper

Kernel `gdp_window_kernel`. It uses the same launch as `gdp_kernel`: one block per head, 128 threads
(`ops.cu:433`, `ops.cu:152-217`). Reuse the existing `warp_sum` and `block_sum` code. Keep the same shared
arrays `qn`, `kn`, `red`, `gsh`, `betash`.

Per row `t`, in the same order as the single-row kernel:

```text
qv  = q[t*q_stride + tid]                     # out-of-range lanes contribute 0
qscale = rsqrtf(block_sum(qv*qv) + 1e-6f) * rsqrtf((float)kdim)
qn[tid] = qv * qscale                         # only tid < kdim
for j in 0..house-1:
    kv = k[(t*house + j)*k_stride + tid]
    kn[j][tid] = kv * rsqrtf(block_sum(kv*kv) + 1e-6f)
if tid == 0:
    dl = decay_logits[t*heads + h] + bf_to_f(dt_bias[h])
    gsh = -expf(bf_to_f(a_log[h])) * (dl > 20 ? dl : log1pf(expf(dl)))
    for j: betash[j] = silence_sigmoid(beta_logits[t*heads*house + j])
if tid < vdim:
    vi = tid, S = state + ((h*vdim + vi)*kdim)
    decay = expf(gsh)
    for d: S[d] *= decay
    for j in 0..house-1:
        pred = sum_d S[d] * kn[j][d]
        vj   = v[(t*house + j)*v_stride + vi]
        delta = betash[j] * (vj - pred)
        for d: S[d] += delta * kn[j][d]
    if gdp_slot != nullptr and t < T-1:      # the state after row t
        slot_dst = gdp_slot + (t+1)*slot_stride + layer_base + (h*vdim + vi)*kdim
        for d: slot_dst[d] = S[d]
    for d: o += S[d] * qn[d]
    out[t*out_stride + vi] = o
```

- Recompute `qscale`, `kn`, `gsh` and `betash` inside the row loop. They depend on the row. Do not hoist.
- `a_log[h]` and `dt_bias[h]` are constant across rows. Read them per row anyway. Same expression, same result.
- Keep `S` in the same registers across rows. Thread `tid` owns state row `(h, vi)` for the whole window.
- Slot writes happen after the last update of row `t` and before the output dot. Row `T-1` is the exception.
  Row `T-1` writes nothing. The live `state` keeps its post-row value.
- Slot write guard: only `gdp_slot != nullptr` and `t < T-1`. Slot `0` is never touched. A stateful window
  always passes a slot buffer.
- Slot target for row `t`, for the thread that owns `(h, vi)`:
  `gdp_slot + (t+1)*slot_stride + layer_base + (h*vdim + vi)*kdim`, with
  `layer_base = gdp_index * 24*64*128`.
  The `layer_base` term is `model.cpp:1932-1933`'s `gi * gdp_layer` in the old copy.
- Row pointers use the strides the caller passes: `q_stride = 3072`, `k_stride = 9216`, `v_stride = 4608`,
  `out_stride = 1536`, `decay 24`, `beta 72`. The base pointers are `qconv_`, `kconv_`, `vconv_`, `decay_`,
  `beta_` and `gdp_raw_`. This matches the per-row call at `model.cpp:1922-1924`.
- All `__syncthreads()` calls stay inside the row loop, outside the `tid < vdim` branch. Every thread must
  reach them the same number of times. Check this first if you get a hang.

The wrapper `gdp_recurrence_window` takes these arguments. First `q`, `k`, `v`, `decay_logits` and
`beta_logits`. Then `a_log`, `dt_bias` and `heads`. Then `kdim`, `vdim`, `house`, `T` and `gdp_index`. Then the
row strides `q_stride`, `k_stride` and `v_stride`. Then `state`, `gdp_slot` and `slot_stride`. It ends with
`out`, `out_stride` and `stream`.

### Gated RMSNorm window kernel and wrapper

Kernel `rmsnorm_gated_window_kernel`. The per-row `rmsnorm_gated_groups` launches one block per group
(`ops.cu:437-442`). Its kernel body is at `ops.cu:219-246`. The window launch is `<<<groups * T, group_size>>>`,
so `24 * 4 = 96` blocks of 64 threads for a 4-row window. Decode
`t = blockIdx.x / groups`, `g = blockIdx.x % groups`.

- Pointers use the row stride: `x + t*row_stride + g*group_size`, same for `gate`, `w` and `out`. In the model
  all three strides are `1536` (`gdp_raw_`, `gdp_gate_`, `gdp_gated_`).
- Arithmetic order stays identical to the single-row kernel. Same `silu`, same `warp_sum`, same `rsqrtf`, same
  `eps`.
- Output goes to `out + t*out_stride + g*group_size`. Use `out_stride = 1536` in the model.

The wrapper `rmsnorm_gated_groups_window` takes `x`, `gate` and `weight`. Then `groups`, `group_size` and
`eps`. Then `T`, `row_stride`, `out` and `stream`.

### Error handling

Follow the file's existing style. The wrappers validate before launch. `check()` (`ops.cu:19-24`) stays for
CUDA errors. `std::abort()` stays the failure action.

Validate each condition before the launch. Report the named message on `stderr`.

- `T < 1` or `T > 4` in any window wrapper. Message: `mistral5 gdp_window: bad rows T=%d`.
- `kdim != 128`, `vdim != 64` or `house != 3`. Message: `mistral5 gdp_window: unsupported geometry`.
- A conv `C` outside 3072, 9216 and 4608. Message: `mistral5 conv4_window: unsupported C=%d`.
- `slot_stride != 0` with a null slot pointer. Message: `mistral5 gdp_window: missing slot buffer`.
- `gdp_index < 0`. Message: `mistral5 gdp_window: bad layer %d`.
- A CUDA error after launch. Use the existing `check()` names for the three wrappers.

- Print to `stderr` with `std::fprintf`. Match the existing prefix `mistral5 `. The pattern to copy is the
  geometry guard in the `gdp_recurrence` wrapper (`ops.cu:429-432`). It rejects before the launch.
- In `model.cpp`, keep the existing guard at `model.cpp:1146`: a capture without slots fails with
  `mistral5: no state slots for a verify window`. Add no new host-side silent fallback. If the decision
  function returns a nonzero `T` and a buffer is missing, fail the request. Do not fall back to per-row.

### model.cpp integration

Inside the `if (b.mixer_kind == 0)` branch of `forward_rows` (`model.cpp:1902-1944`):

1. Keep the six `proj(...)` calls as they are. They already run `T` rows.
2. Compute `const int W = gdp_window_rows(T, save_state_rows);` once per layer, beside `state` and `vhist`
   (`model.cpp:1904-1908`).
3. When `W > 0`, run the three window launches once. Call `conv4_silu_window` for q, k and v. Then call
   `gdp_recurrence_window`. Then call `rmsnorm_gated_groups_window`. The conv calls pass `qraw_`, `kraw_` and
   `vraw_` as `raw`. They pass `qhist`, `khist` and `vhist` as `hist`. They pass `qconv_`, `kconv_` and
   `vconv_` as `out`. The recurrence takes
   those three conv buffers, `decay_`, `beta_`, `state`, `gdp_raw_` and `b.gdp_index`. The gated call takes
   `gdp_raw_`, `gdp_gate_`, `b.gdp_onorm` and `gdp_gated_`, with row stride `1536`. Pass `conv_slots_` with
   stride `conv_total_floats()` and `gdp_slots_` with stride `gdp_total_floats()`. The kernels add the
   `gdp_index * (3 * kConvCh)` and `gdp_index * (kGdpHeads * kGdpV * kGdpK)` layer bases themselves.
4. When `W == 0`, run the current per-row loop unchanged.
5. Delete the `if (save_state_rows && t < T - 1)` copy block at `model.cpp:1927-1939`. The kernels now own
   those writes.
6. `save_state_rows` stays a parameter. It still selects the dispatch and the old loop. Do not change the
   `forward_rows` signature. Three call sites exist: `model.cpp:1150`, `1196`, `1331`. Change none of them.
7. `pend()` and the profiler phase names stay. Keep `pbegin(kProfGdp, kProfBucketGdp)` (`model.cpp:1917`) and
   the matching `pend()` (`model.cpp:1941`) around the new path.

### Failure fixture, written first

Test file: `tests/models/mistral5/gdp_window_test.cpp`. Model it on
`tests/models/mistral5/prefill_parity_test.cpp`: `check()` helper, `same_bits()`, `std::mt19937 rng(321)`, raw
`cudaMalloc`, `return 1` when `failures != 0`. Include `"halo/models/mistral5/kernels.hpp"` for the wrappers.

Fixture inputs, one GDP layer first (`gdp_index = 0`), then a two-layer case to prove the layer base:

1. `w` for q, k and v: random `uint16_t` BF16 bits in the same range as the existing tests.
2. `hist`: 3 rows of `C` random floats in `[-0.5, 0.5]`.
3. `raw`: `T` rows of `C` random floats, in the model's projection buffers or in test buffers.
4. `q`, `k`, `v`, `decay_logits`, `beta_logits`, `a_log`, `dt_bias`: random values at real geometry. Use
   `heads = 24`, `kdim = 128`, `vdim = 64`, `house = 3`, `T = 4`.
5. Slots: allocate 4 slot blocks. Each block covers the layers under test. The stride between blocks stands in
   for `conv_total_floats()` and `gdp_total_floats()`. Slot 0 gets the pre-window snapshot. Slots 1..3 get the
   poison `0x3f800000` (the float 1.0 bits). Keep a host copy of slot 0.

Assertions, all of them required:

1. Convolution results, GDP outputs and gated outputs equal the per-token chain bitwise. Produce the reference
   with a clone of the state and history run through the old per-token wrappers. Compare the conv results, the
   GDP outputs and the gated outputs with `same_bits()`.
2. Every intermediate slot matches the reference snapshot. After the window call, slots `1..3` hold the GDP
   state and the conv history triple after rows `0..2`. A leftover poison bit fails the test. This is the
   assertion that catches a missing slot write.
3. The live state and the live conv history hold the post-row-3 values. Compare bitwise with the old path.
4. Slot 0 is unchanged after the whole window. Compare the device bytes with the host copy.
5. Window-width independence: run `T = 2` and `T = 4` on the same prefix. Row 0 and row 1 results and states
   match bitwise across the two runs.
6. The two-layer case: layer 1's slot writes land at `gdp_index = 1` and never touch layer 0's range.
7. Error paths run as child processes. Start each child from the test with the wrapper call in a helper mode.
   The modes are `gdp_window_test --abort-rows`, `--abort-geom` and `--abort-slot`. Check a nonzero exit and
   the exact message substring in `stderr`. This proves the wrapper rejects before launch.

Order of work, so the red state is observable:

1. Add the three declarations to `include/halo/models/mistral5/kernels.hpp`.
2. Write the test. Add a schedule switch inside the test file. Mode `copy` follows the old per-token schedule
   with the slot copies. Mode `no-copy` follows the same per-token calls and leaves the copies out. The
   `no-copy` run is the red state.
3. Run with mode `no-copy`. Assertions 2 to 4 must fail with poison left in slots 1..3. Record that output. It
   is the failing fixture for the PR.
4. Run with mode `copy`. All assertions must pass. This proves the assertions hold for the current behaviour.
5. Move the `copy` schedule into a temporary host shim `gdp_window_shim.cpp` in the test target, behind the new
   wrapper names. The run must still pass. The shim is the reference behaviour.
6. Replace the shim with the real kernels in `ops.cu`. Keep the shim out of the final commit.
7. Then change `model.cpp`.

Commit order:

1. `mistral5: add the GDP window test and its declarations` (test, shim, CMake). Include the red output in the
   PR description.
2. `mistral5: add GDP window kernels` (`ops.cu`, `kernels.hpp`).
3. `mistral5: run verify windows through the GDP window kernels`. Files: `state_slots.hpp`, `model.cpp` and the
   test extension.
4. `mistral5: document the GDP window path` (branch README).

### Docs to update

One line in `branches/halo-mistral/README.md`, in the speed section: stateful decode windows of 2..4 rows run
the GDP conv, recurrence and gated norm as one window launch each. Intermediate slots are written by the
kernels. No number, no speed claim.

## 5. Build and test names

Build with `sm_89`, `-DHALO_MODELS=mistral5`, `-DWERROR=ON`, on a free RTX 4090 host. The engine holds
23.4 GiB of VRAM. Stop or switch the `Halocline-Mistral-5-Nano` fleet entry first. See
`branches/halo-mistral/README.md`.

- `cmake -S . -B build-89` with `-G Ninja`, `-DCMAKE_BUILD_TYPE=Release` and `-DCMAKE_CUDA_ARCHITECTURES=89`.
  Add `-DHALO_MODELS=mistral5`. Run one command per bullet. Do not add shell operators.
- `ninja -C build-89 mistral5_gdp_window_test` and `mistral5_verify_state_test`.
- `ctest --test-dir build-89 -L cpu -j 16`. The selection must include the state test.
- `ctest --test-dir build-89 -L gpu -R mistral5_gdp_window_test -j 1`.
- `ctest --test-dir build-89 -L gpu -j 1`. Check both runs for new failures and new skips.
- Run `tools/check_cu_includes.sh`. Run `tools/check_model_layering.py`. Run `tools/verify.sh`.
- Run `tools/halocline/sass_gate.py` if the release flow requires it.
- Run `tools/check_stderr_logging.sh` if the release flow requires it.
- `tools/greedy_identity.py REF NEW --model PACK`. Use the conv, struct and prose prompts.
- Use 300 tokens and temperature 0. Run `--spec 0` and `--spec 4`.

Test registration, beside `mistral5_prefill_parity_test` at `CMakeLists.txt:207-211`:

```cmake
add_executable(mistral5_gdp_window_test tests/models/mistral5/gdp_window_test.cpp)
target_include_directories(mistral5_gdp_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(mistral5_gdp_window_test PRIVATE model_mistral5 ${_gpu_runtime_target})
halo_gpu_test(NAME mistral5_gdp_window_test COMMAND mistral5_gdp_window_test)
set_tests_properties(mistral5_gdp_window_test PROPERTIES TIMEOUT 180)
```

During commit 1 only, the test target also compiles `gdp_window_shim.cpp`.

## 6. Acceptance

1. `mistral5_gdp_window_test` passes. All assertions in section 4 pass. The report names each one.
2. `mistral5_verify_state_test` passes with the new `gdp_window_rows` table.
3. `ctest --test-dir build-89 -L gpu -j 1` shows no new failure or new skip. The cpu suite shows no new
   failure.
4. Build is warning-clean with `-DWERROR=ON`.
5. `tools/greedy_identity.py` prints `GREEDY IDENTICAL` for the old build against the new build. Run all three
   prompts with `--spec 0`. It also prints `GREEDY IDENTICAL` for `--spec 4` against `--spec 0` on the new
   build.
6. A two-turn chat and one `--spec 4` run with a partial accept finish without any
   `mistral5: rolling the verify window state back failed` message.
7. Device allocation reports the same slot bytes as the base build.
8. `tools/check_cu_includes.sh`, `tools/check_model_layering.py` and `tools/verify.sh` pass.
9. Logs and identity output go under `branches/halo-mistral/evals/<date>/gdp-window/`. Keep every file.
10. The PR text contains no performance claim. State the change and the checks only.

## 7. Stop conditions

Stop and report to the issue tracker when one of these happens.

1. The window arithmetic cannot stay bitwise identical to the per-token chain. Do not widen a tolerance. Do not
   reorder a reduction or an accumulation.
2. A `__syncthreads()` inside the row loop deadlocks. Do not restructure the block before you report it.
3. A projection or conv scratch buffer is too small for the row stride you need. Report the buffer and the
   size. Do not read past it.
4. The slot array cannot hold index `T-1`. `kMaxWindow = 4` gives slots `0..3`. Report the numbers.
5. `greedy_identity.py` is not identical. Keep both token streams and both logs. Do not continue.
6. Upstream asks for one of the other designs: state replay (#136) or per-row graph capture (#131). Stop before
   the merge commit and ask.
7. The maintainer rejects kernel duplication and asks to replace the per-token path for all row counts. Stop.
   That change also moves prefill, and prefill is out of scope here.
8. A reviewer asks for a speed number. State that this PR carries no measurement. Do not add a benchmark in
   the same change.
9. An unrelated edit is needed in `model.cpp` for the code to compile. Report it. Do not include it silently.
