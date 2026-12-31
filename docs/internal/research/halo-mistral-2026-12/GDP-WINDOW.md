# GDP prefill and verification

`Session::gdp_sequence` combines six BF16 input projections in one launch for one to four rows without tensor cores.
Larger blocks use tiled projections. Exact multi-row blocks use five additional launches per GDP layer:

1. `conv4_silu_window` processes q, k and v separately. Only the first eight-row tile reads and updates live history. Other tiles read their predecessors from the input.
2. `gdp_recurrence_window` keeps each state row in registers, including for single-token decode. Shared memory transposes the state for reads and writes.
3. `rmsnorm_gated_groups_window` processes all groups and rows together.

With split-BF16 prefill, blocks above eight rows normalize queries and keys before the scan.
Eight lanes share each value channel. This changes FP32 reduction order and stores only the final recurrent state.

Prefill passes null slot pointers and zero strides. It updates only live state, even in a session with a drafter.
Verification accepts two to four rows. Slot zero holds the initial state. Row `t` writes slot `t + 1` except on the last row.
The last row updates live state. `state_restore_slot` selects the committed state after partial acceptance.

`mistral5_gdp_window_test` checks single-token decode, 17-row prefill and verification against a scalar recurrence, bit for bit.
`mistral5_gdp_window_guard_test` checks launch guards. The four-row limit applies only when saving intermediate states.

## Original verification design at `20d1888`

Implementation and design notes for the upstream Mistral 5 (`mistral5`) pull request. Base:
`halo-mistral` at `20d1888`. The branch implements these kernels; the 2026-12-19 follow-up fixes the
section offsets and the shared weight indexing the earlier revision stated wrongly.

## 1. Objective

The GDP mixer in `src/models/mistral5/kernels/ops.cu` runs one token per kernel launch. `forward_rows`
(`src/models/mistral5/model.cpp:1857`) loops that launch chain `T` times for a verify window. After each row,
the copy block at `model.cpp:1946-1958` copies the whole GDP state and the whole conv history to a slot. It
uses two `cudaMemcpyAsync` calls. Slot 0 stays a pre-window snapshot. A partial accept restores one slot
(`state_restore_slot`, `src/models/mistral5/state_slots.hpp`).

The required result: for a stateful decode window of `T` rows, `2 <= T <= 4`, three kernels replace the
per-token chain.

1. One window convolution launch. It writes each intermediate row's conv history triple into that row's slot.
   It writes each row's conv result to the row scratch, as today.
2. One GDP recurrence launch. It advances the state in place and writes each intermediate post-row state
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
- `include/halo/models/mistral5/kernels.hpp`: three new declarations and `conv4_window_section_offset`.
- `src/models/mistral5/state_slots.hpp`: unchanged; `state_slot_after_row` and `state_restore_slot` keep the
  slot schedule.
- `src/models/mistral5/model.cpp`: `gdp_window_rows` helper (`model.cpp:72-73`) and the dispatch in the GDP
  branch of `forward_rows`; the per-row loop and its copy block stay for `W == 0`.
- `tests/models/mistral5/gdp_window_guard_test.cpp`: new host guard test.
- `tests/models/mistral5/gdp_window_test.cpp`: new GPU parity and slot test.
- `tests/models/mistral5/verify_state_test.cpp`: unchanged; covers the slot schedule.
- `CMakeLists.txt`: `mistral5_gdp_window_guard_test` and `mistral5_gdp_window_test` registrations at lines
  177-188.

Out of scope. Do not change these:

- The per-token `conv4_kernel`, `gdp_kernel`, `rmsnorm_gated_kernel` and their wrappers. Prefill chunks and
  single-row decode keep them.
- `prefill_chunk` and the two `save_state_rows == false` call sites (`model.cpp:1199`, `model.cpp:1334`).
- The drafter, MTP caches, sparse MQA, the indexer, expert code, KV formats.
- `save_state_rows`, `state_capture_T_`, `state_to_slot`, `slot_to_state`.
- The existing per-token abort texts. `tools/check_stderr_logging.sh` sees new texts only.

## 4. Implementation plan

### Buffers and layout

The state buffers and their constants come from `model.cpp:58-85`, `model.cpp:140-144` and
`model.cpp:1028-1032`; `gdp_total_floats()` and `conv_total_floats()` are at `model.cpp:1444-1445`. Each
bullet gives the shape and the float count.

- `gdp_state_` is the live GDP state. Shape `[32][24][64][128]` fp32. Count 6,291,456 floats.
- `conv_state_` is the live conv history. Per layer the layout is `[3][3072] | [3][9216] | [3][4608]` fp32
  (`32` layers). Count 1,622,016 floats (`32 * 3 * 16,896 = 32 * 50,688`).
- `gdp_slots_` holds four GDP snapshots. Shape `[4][32][24][64][128]` fp32. Count 25,165,824 floats.
- `conv_slots_` holds four conv snapshots. Layout `[4][32]` layers of `[3][3072] | [3][9216] | [3][4608]` fp32.
  Count 6,488,064 floats.

- `kGdpLayers = 32`, `kGdpHeads = 24`, `kGdpK = 128`, `kGdpV = 64`, `kHouse = 3`, `kConvCh = 16896`,
  `kMaxWindow = 4`. `kConvCh = 3072 + 9216 + 4608`.
- A window of `T` rows uses slots `0` to `T-1`. The allocation `kMaxWindow` covers `T = 4`. Add no allocation.
- Slot stride equals the whole-layer total: `gdp_total_floats()` for `gdp_slots_`, `conv_total_floats()` for
  `conv_slots_`. The per-row copies at `model.cpp:1951-1956` already use that stride.
- Per-layer base inside a slot: `gdp_layer = 24*64*128 = 196,608` and
  `conv_layer = 3*3072 + 3*9216 + 3*4608 = 3*kConvCh = 50,688` floats, times `gdp_index`. Inside a conv layer
  the q, k and v sections start at `0`, `3*3072` and `3*3072 + 3*9216`.
- A conv slot holds the layer's three history sections (`[3][3072] | [3][9216] | [3][4608]`), each the live
  history triple after the row. It never holds a conv result. The old copy stores `conv_state_` bytes only
  (`model.cpp:1954-1956`). Keep that meaning.
- The conv result of each row goes to the row scratch. The scratch is `qconv_`, `kconv_` or `vconv_`. This is
  today's behaviour at `model.cpp:1938-1940`. The kernel writes it through `out`. The recurrence reads that
  scratch. It never reads a conv slot.
- The projections already batch over rows. `proj(b.gdp_wq, norm_, qraw_, kH, 3072, T)` writes row `t` at
  `t*3072`. The window convolution reads `qraw_ + t*3072` directly. Add no raw copy.
- The conv and GDP scratch buffers are `prefill_rows_ * <cols>` floats (`model.cpp:1016-1018`).
  `forward_rows` already rejects `T > prefill_rows_` (`model.cpp:1861`). `T <= 4` fits. Add no allocation.

### Decision function, in `model.cpp`

```cpp
// The window width the GDP kernels run as one launch: the stateful verify windows of 2..4 rows, 0 for
// anything else (the per-row loop). The caller adds the slot-buffer guard.
constexpr int gdp_window_rows(int T, bool save_state_rows) { return save_state_rows && T >= 2 ? T : 0; }
```

It sits in the anonymous namespace at `model.cpp:72-73`; `save_state_rows` false and `T = 1` give 0. The
caller adds the slot-buffer check at `model.cpp:1924`, so `W` is nonzero only when `save_state_rows` is true,
`T >= 2`, and both slot buffers exist. Decode windows stay within `2..4` because `decode_window` limits `T` to
`max_window()` (at most `kMaxWindow = 4`); the kernel wrappers reject `T < 1` or `T > 4`. `state_slots.hpp`
and `tests/models/mistral5/verify_state_test.cpp` are unchanged. Add no environment variable.

### Window convolution kernel and wrapper

Kernel `conv4_window_kernel`. One block covers `kConvCh` channels. Grid stays `(C + 255) / 256` with 256
threads, as in `conv4_silu`.

Per thread, for channel `i`, keep the taps in registers:

```text
x1 = hist[1*C + i], x2 = hist[2*C + i]
for t in 0..T-1:
    x0 = hist[0*C + i], x3 = raw[t*C + i]
    hist[0*C + i] = x1; hist[1*C + i] = x2; hist[2*C + i] = x3
    acc = bf_to_f(w[i*4+0])*x0 + bf_to_f(w[i*4+1])*x1 + bf_to_f(w[i*4+2])*x2 + bf_to_f(w[i*4+3])*x3
    out[t*C + i] = acc / (1 + expf(-acc))          # conv result row, read by the recurrence
    if slot_stride > 0 and t < T-1:                 # the post-row triple, oldest first: the live hist now
        slot_dst = conv_slot + (t+1)*slot_stride + layer_base + i
        slot_dst[0*C] = hist[0*C + i]; slot_dst[1*C] = hist[1*C + i]; slot_dst[2*C] = hist[2*C + i]
    x1 = x2
    x2 = x3
```

- Same operands and same order as `conv4_kernel` (`ops.cu:140-151`). Same `bf_to_f`, same SiLU form.
- One thread owns one channel index `i`. It touches only `i` in `hist`, `raw`, `out` and the slot. No thread
  reads another thread's tap. That is why the shift needs no barrier.
- Each row writes the new history triple into `hist` and shifts the register taps (`x1 = x2; x2 = x3`) at
  the end of the row for the next iteration. This matches the per-token sequence exactly.
- Row `T-1` needs no slot write. Its triple is already the live `hist`.
- `layer_base` is `gdp_index * 3 * kConvCh + section_offset`, where the offset is `0` for q (`C = 3072`),
  `3 * 3072` for k (`C = 9216`) and `3 * 3072 + 3 * 9216` for v (`C = 4608`). `conv4_window_section_offset`
  holds that map. The kernel adds `layer_base` to the slot destination.
- The kernel writes `out` for every row, slot path or not. `out` is `qconv_`, `kconv_` or `vconv_`. The
  recurrence reads it. Keep the row stride `C`.
- `slot_stride > 0` selects the slot writes. `slot_stride == 0` means "write no slot". A stateful window
  always passes a nonzero stride.

The wrapper `conv4_silu_window` takes these arguments. First `raw`, `hist` and `conv_w`. Then `C` and `out`.
Then `conv_slot`, `slot_stride`, `gdp_index`, `T` and `stream`.

Call `conv4_silu_window` three times per window. Call it for q, for k and for v.

### GDP recurrence window kernel and wrapper

Kernel `gdp_window_kernel`. It uses the same launch as `gdp_kernel`: one block per head, 128 threads
(`ops.cu:596`, `ops.cu:154-218`). Reuse the existing `warp_sum` and `block_sum` code. Keep the same shared
arrays `qn`, `kn`, `red`, `gsh`, `betash`, and stage the head's state in a padded shared array
`s_state[128][65]` (`[kdim][vdim + 1]`): the padding keeps both the per-row compute accesses and the
coalesced row copies bank-conflict-free. The state moves between `state`, `gdp_slot` and shared only at the
window boundaries and the intermediate slot copies below, never inside the per-row arithmetic.

Before the row loop, all 128 threads load `state` into shared in row order (`s_state[tid][k] =
state[(h*vdim + k)*kdim + tid]`, `k < vdim`) and sync. After the loop, the same cooperative copy writes the
post-row-`T-1` shared state back to `state`.

Per row `t`, in the same order as the single-row kernel:

```text
    qv = (tid < kdim) ? q[t*q_stride + h*kdim + tid] : 0
    qsq = block_sum(qv*qv)
    qscale = rsqrtf(qsq + 1e-6f) * rsqrtf((float)kdim)
    if tid < kdim: qn[tid] = qv * qscale
    for j in 0..house-1:
        kv = (tid < kdim) ? k[t*k_stride + (h*house + j)*kdim + tid] : 0
        ksq = block_sum(kv*kv)
        if tid < kdim: kn[j][tid] = kv * rsqrtf(ksq + 1e-6f)
    if tid == 0:
        dl = decay_logits[t*heads + h] + bf_to_f(dt_bias[h])
        sp = dl > 20 ? dl : log1pf(expf(dl))
        gsh = -expf(bf_to_f(a_log[h])) * sp
        for j in 0..house-1:
            betash[j] = silence_sigmoid(beta_logits[t*heads*house + h*house + j])
    __syncthreads()                          # publish gsh/betash before tid < vdim reads them
    if tid < vdim:
        vi = tid
        decay = expf(gsh)
        for d: s_state[d][vi] *= decay
        for j in 0..house-1:
            pred = sum_d s_state[d][vi] * kn[j][d]
            vj   = v[t*v_stride + (h*house + j)*vdim + vi]
            delta = betash[j] * (vj - pred)
            for d: s_state[d][vi] += delta * kn[j][d]
        o = 0
        for d: o += s_state[d][vi] * qn[d]
        out[t*out_stride + h*vdim + vi] = o
    __syncthreads()                          # state row done; before qn/kn are overwritten
    if gdp_slot != nullptr and t < T-1:      # the state after row t, coalesced over all 128 threads
        slot_base = gdp_slot + (t+1)*slot_stride + layer_base + h*vdim*kdim
        for k in 0..vdim-1:
            if tid < kdim: slot_base[k*kdim + tid] = s_state[tid][k]
```

- Recompute `qscale`, `kn`, `gsh` and `betash` inside the row loop. They depend on the row. Do not hoist.
- `a_log[h]` and `dt_bias[h]` are constant across rows. Read them per row anyway. Same expression, same result.
- Thread `tid` owns state row `(h, vi)` for the whole window and reads and writes it in shared, in the same
  operation order as the per-row kernel. The state values and results are bitwise identical.
- Slot writes happen after the row's update and output dot. Row `T-1` is the exception. Row `T-1` writes
  nothing. The cooperative copy after the row writes `gdp_slot` rows contiguously: thread `tid` stores
  column `tid` of every row, so each warp's store is coalesced.
- Slot write guard: only `gdp_slot != nullptr` and `t < T-1`. Slot `0` is never touched. A stateful window
  always passes a slot buffer.
- Slot target for row `t` is row `k` at
  `gdp_slot + (t+1)*slot_stride + layer_base + (h*vdim + k)*kdim`, with
  `layer_base = gdp_index * 24*64*128`.
  The `layer_base` term is `model.cpp:1951-1952`'s `gi * gdp_layer` in the old copy.
- Row pointers use the strides the caller passes: `q_stride = 3072`, `k_stride = 9216`, `v_stride = 4608`,
  `out_stride = 1536`, `decay 24`, `beta 72`. The base pointers are `qconv_`, `kconv_`, `vconv_`, `decay_`,
  `beta_` and `gdp_raw_`. This matches the per-row call at `model.cpp:1941-1943`.
- All `__syncthreads()` calls stay inside the row loop, outside the `tid < vdim` branch: inside `block_sum`,
  after the `tid == 0` block and at the end of each row. Every thread must reach them the same number of
  times. Check this first if you get a hang. The end-of-row barrier publishes the shared state before the
  cooperative slot copy, and the next row's `block_sum` barrier holds the copy complete before the next
  state update.

The wrapper `gdp_recurrence_window` takes these arguments. First `q`, `k`, `v`, `decay_logits` and
`beta_logits`. Then `a_log`, `dt_bias` and `heads`. Then `kdim`, `vdim`, `house`, `T` and `gdp_index`. Then the
row strides `q_stride`, `k_stride` and `v_stride`. Then `state`, `gdp_slot` and `slot_stride`. It ends with
`out`, `out_stride` and `stream`.

### Gated RMSNorm window kernel and wrapper

Kernel `rmsnorm_gated_window_kernel`. The per-row `rmsnorm_gated_groups` launches one block per group
(`ops.cu:601-605`). Its kernel body is at `ops.cu:221-248`. The window launch is `<<<groups * T, group_size>>>`,
so `24 * 4 = 96` blocks of 64 threads for a 4-row window. Decode
`t = blockIdx.x / groups`, `g = blockIdx.x % groups`.

- Pointers use the row stride: `x + t*row_stride + g*group_size`, same for `gate` and `out`. The shared
  weight `w` has no row stride: it is indexed `g*group_size + thread`. In the model the row strides are
  `1536` (`gdp_raw_`, `gdp_gate_`, `gdp_gated_`).
- Arithmetic order stays identical to the single-row kernel. Same `silu`, same `warp_sum`, same `rsqrtf`, same
  `eps`.
- Output goes to `out + t*out_stride + g*group_size`. Use `out_stride = 1536` in the model.

The wrapper `rmsnorm_gated_groups_window` takes `x`, `gate` and `weight`. Then `groups`, `group_size` and
`eps`. Then `T`, `row_stride`, `out`, `out_stride` and `stream`.

### Error handling

Follow the file's existing style. The wrappers validate before launch. `check()` (`ops.cu:21-27`) stays for
CUDA errors. `std::abort()` stays the failure action.

Validate each condition before the launch. Report the named message through `halo::log::error("halo mistral5", ...)`,
which writes stderr as `halo mistral5: error: <text>`.

- `T < 1` or `T > 4` in any window wrapper. Message: `conv4_window: bad rows T=%d` in `conv4_silu_window`,
  `gdp_window: bad rows T=%d` in `gdp_recurrence_window` and `rmsnorm_gated_groups_window`.
- `kdim != 128`, `vdim != 64` or `house != 3`. Message: `gdp_window: unsupported geometry` in
  `gdp_recurrence_window`.
- A conv `C` outside 3072, 9216 and 4608. Message: `conv4_window: unsupported C=%d` in `conv4_silu_window`.
- `slot_stride != 0` with a null slot pointer. Message: `gdp_window: missing slot buffer` in
  `conv4_silu_window` and `gdp_recurrence_window`.
- `gdp_index < 0`. Message: `gdp_window: bad layer %d` in `conv4_silu_window` and `gdp_recurrence_window`.
- A CUDA error after launch. Use the existing `check()` names for the three wrappers.

- Call `halo::log::error("halo mistral5", ...)`. The header `halo/log.hpp` is included at `ops.cu:9` and
  `check()` uses the same tag. The pattern to copy is the geometry guard in `gdp_recurrence_window`
  (`ops.cu:571-574`). It rejects before the launch.
- In `model.cpp`, keep the existing guard at `model.cpp:1149`: a capture without slots fails with
  `mistral5: no state slots for a verify window`. Add no new host-side silent fallback. The window dispatch
  at `model.cpp:1924` also checks both slot pointers, so a verify window never reaches `forward_rows` with
  `save_state_rows` true and a missing slot buffer.

### model.cpp integration

Inside the `if (b.mixer_kind == 0)` branch of `forward_rows` (`model.cpp:1905-1964`):

1. Keep the six `proj(...)` calls as they are. They already run `T` rows.
2. Compute
   `const int W = gdp_window_rows(T, save_state_rows) && gdp_slots_ != nullptr && conv_slots_ != nullptr ? T : 0;`
   once per layer at `model.cpp:1924`; `state` and `vhist` are at `model.cpp:1906-1911`.
3. When `W > 0`, run the three window launches once. Call `conv4_silu_window` for q, k and v. Then call
   `gdp_recurrence_window`. Then call `rmsnorm_gated_groups_window`. The conv calls pass `qraw_`, `kraw_` and
   `vraw_` as `raw`. They pass `qhist`, `khist` and `vhist` as `hist`. They pass `qconv_`, `kconv_` and
   `vconv_` as `out`. The recurrence takes
   those three conv buffers, `decay_`, `beta_`, `state`, `gdp_raw_` and `b.gdp_index`. The gated call takes
   `gdp_raw_`, `gdp_gate_`, `b.gdp_onorm` and `gdp_gated_`, with row stride `1536`. Pass `conv_slots_` with
   stride `conv_total_floats()` and `gdp_slots_` with stride `gdp_total_floats()`. The kernels add the
   `gdp_index * 3 * kConvCh + section_offset` and `gdp_index * (kGdpHeads * kGdpV * kGdpK)` layer bases
   themselves.
4. When `W == 0`, run the current per-row loop unchanged (`model.cpp:1937-1959`).
5. The `if (save_state_rows && t < T - 1)` copy block stays in that per-row loop (`model.cpp:1946-1958`).
   The window path (`W > 0`) skips it; the kernels own those writes.
6. `save_state_rows` stays a parameter. It still selects the dispatch and the old loop. Do not change the
   `forward_rows` signature. Three call sites exist: `model.cpp:1153`, `1199`, `1334`. Change none of them.
7. `pend()` and the profiler phase names stay. Keep `pbegin(kProfGdp, kProfBucketGdp)` (`model.cpp:1920`) and
   the matching `pend()` (`model.cpp:1960`) around the new path.

### Failure fixture, written first

Status: the device fixture is in the tree as `tests/models/mistral5/gdp_window_test.cpp` and registered as the
GPU target `mistral5_gdp_window_test` (label `gpu`, timeout 120, exits 77 with no device). It runs the parity
and slot assertions below on the card: at real geometry (`heads = 24`, `kdim = 128`, `vdim = 64`, `house = 3`,
`T = 4` and `T = 2`) it checks bitwise equality with the per-token chain for the conv, GDP and gated outputs,
the live GDP state and live conv history, every intermediate slot after rows 0..2 with slots 1..3 poisoned with
`0x3f800000`, slot 0 unchanged, T=2 versus T=4 prefix independence, the two-layer `gdp_index = 1` isolation,
and the three abort child modes (`--abort-rows`, `--abort-geom`, `--abort-slot`). The host guard test
`mistral5_gdp_window_guard_test` runs the same rejections without a device.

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

Build with `sm_89`, `-DHALO_MODELS=mistral5`, `-DBUILD_TESTING=ON`, `-DWERROR=ON`, on a free RTX 4090 host.
The engine holds 23.4 GiB of VRAM. Stop or switch the `Halocline-Mistral-5-Nano` fleet entry first. See
`branches/halo-mistral/README.md`.

- `cmake -S . -B build-89` with `-G Ninja`, `-DCMAKE_BUILD_TYPE=Release` and `-DCMAKE_CUDA_ARCHITECTURES=89`.
  Add `-DHALO_MODELS=mistral5` and `-DBUILD_TESTING=ON` (`CMakeLists.txt:16` defaults `BUILD_TESTING` to
  `OFF`). `HALO_MODELS` accepts a semicolon list from `qwen4exp qwen35 mistral5` (`cmake/models.cmake:6-9`,
  default all three); `-DHALO_MODELS=mistral5` builds only mistral5. Run one command per bullet. Do not add
  shell operators.
- `ninja -C build-89 mistral5_gdp_window_guard_test` and `mistral5_verify_state_test`.
- `ninja -C build-89 mistral5_gdp_window_test`.
- `ctest --test-dir build-89 -L cpu -j 16`. The selection must include the state test and the guard test.
- `ctest --test-dir build-89 -L cpu -R mistral5_gdp_window_guard_test -j 1`.
- `ctest --test-dir build-89 -L gpu -j 1`. Check both runs for new failures and new skips.
- Run `tools/check_cu_includes.sh`. Run `tools/check_model_layering.py`. Run `tools/verify.sh`.
- Run `tools/check_stderr_logging.sh` (also run by `tools/verify.sh`).
- Record per-function SASS with `tools/halocline/sass_gate.py funcs` on the base and new builds and
  `tools/halocline/sass_gate.py compare-funcs` on the two records. Unchanged kernels must hash the same;
  only the changed functions may differ.
- `tools/greedy_identity.py REF NEW --model PACK`. Use the conv, struct and prose prompts.
- Use 300 tokens and temperature 0. Run the default (`--spec 0` for `mistral5`) and `-- --spec 4` (both
  builds with `--spec 4`).

Test registration, after `mistral5_verify_state_test` (`CMakeLists.txt:172-176`), at `CMakeLists.txt:177-188`:

```cmake
# the GDP window wrappers' pre-launch guards, each run as a child process (host only)
add_executable(mistral5_gdp_window_guard_test tests/models/mistral5/gdp_window_guard_test.cpp)
target_include_directories(mistral5_gdp_window_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(mistral5_gdp_window_guard_test PRIVATE model_mistral5 ${_gpu_runtime_target})
halo_cpu_test(NAME mistral5_gdp_window_guard_test COMMAND mistral5_gdp_window_guard_test)
set_tests_properties(mistral5_gdp_window_guard_test PROPERTIES TIMEOUT 60)
# the GDP window kernels' bitwise parity with the per-token chain and the intermediate slot writes (card)
add_executable(mistral5_gdp_window_test tests/models/mistral5/gdp_window_test.cpp)
target_include_directories(mistral5_gdp_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(mistral5_gdp_window_test PRIVATE model_mistral5 ${_gpu_runtime_target})
halo_gpu_test(NAME mistral5_gdp_window_test COMMAND mistral5_gdp_window_test)
set_tests_properties(mistral5_gdp_window_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
```

The guard target compiles only `tests/models/mistral5/gdp_window_guard_test.cpp`; the GPU target compiles only
`tests/models/mistral5/gdp_window_test.cpp`.

## 6. Acceptance

1. `mistral5_gdp_window_guard_test` passes: the child-process rejections for bad rows, geometry and missing
   slot buffer, and the `conv4_window_section_offset` map. `mistral5_gdp_window_test` passes on the card: the
   bitwise parity, slot, window-width, two-layer base and abort child assertions in section 4.
2. `mistral5_verify_state_test` passes (the slot schedule: `state_slot_after_row` and `state_restore_slot`).
3. `ctest --test-dir build-89 -L gpu -j 1` shows no new failure or new skip. The cpu suite shows no new
   failure.
4. Build is warning-clean with `-DWERROR=ON`.
5. `tools/greedy_identity.py` prints `GREEDY IDENTICAL` for the old build against the new build on all three
   prompts, both with the default `--spec 0` and with `-- --spec 4` (both builds run `--spec 4`).
6. A two-turn chat and one `--spec 4` run with a partial accept finish without any
   `mistral5: rolling the verify window state back failed` message.
7. Device allocation reports the same slot bytes as the base build.
8. `tools/check_cu_includes.sh`, `tools/check_model_layering.py`, `tools/verify.sh` (which includes
   `tools/check_stderr_logging.sh`) and the per-function SASS record from `tools/halocline/sass_gate.py funcs`
   and `compare-funcs` pass: unchanged kernels hash the same, only the new window kernels differ.
9. Logs and identity output go under `branches/halo-mistral/evals/<date>/gdp-window/`. Keep every file.
10. The PR text carries no speedup claim. Include the CONTRIBUTING profile lines: the kernel microbench line
    and the `halocline-bench` end-to-end line.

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
8. A reviewer asks for a speed number. Supply the profile CONTRIBUTING requires for every change: a
   microbench line for the kernel (µs per call and achieved GB/s or TFLOP/s against the bytes or FLOPs it
   moves) and an end-to-end number from `halocline-bench` (ms per decode window and passes per second, not
   only tok/s).
9. An unrelated edit is needed in `model.cpp` for the code to compile. Report it. Do not include it silently.

## 8. Launch count correction (2026-12-20 snapshot, `3ea3ca7`)

Sections 1 and 4 describe three kernel types, not three launches. The window path makes five launches per GDP layer:

- `conv4_silu_window` runs separately for q, k and v.
- `gdp_recurrence_window` runs once.
- `rmsnorm_gated_groups_window` runs once.

Each launch covers the full window. This count excludes projections and the pre-window snapshot.
The recurrence synchronizes after loading shared state and again inside the row loop.
See `src/models/mistral5/model.cpp:1924-1936` and `src/models/mistral5/kernels/ops.cu:457-480,490-600,654-662`.
The [drafting screen](evals/2026-12-20/gdp-draft/) measures decode time, not launch counts or isolated kernel speed.
