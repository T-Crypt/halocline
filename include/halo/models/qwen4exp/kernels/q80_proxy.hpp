// include/halo/models/qwen4exp/kernels/q80_proxy.hpp - the two-stage draft head for a Q8_0 head (n_in 2560, or 2048 for the A3B): the 2-bit copy of
// q5k_head.hpp packed from Q8_0 rows, the rows near the best approximate score rescored exactly, and the Q8_0 rows of
// a subset read from the whole head through a row map.  The rows are the head's bit planes (q80_vhead.hpp), 2720
// bytes each; every value is the Q8_0 row's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::kernels {

/// The 2-bit copy (q5k_proxy_bytes(n_cap) bytes) packed from the head's rows (row r at r * 2720 bytes): copy rows
/// [row0, row0 + n).  With `rows`, copy row r is packed from head row rows[r]; a negative entry leaves the row as it is.
void q80_proxy_pack(const void* q80_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream,
                    const int32_t* rows, int n_in);   // n_in: the head width (no default: 2048 rows read as 2560 overrun)
/// The 2-bit copy's bytes for n_cap rows of n_in values (q5k_proxy_bytes at n_in 2560; less at 2048).
size_t q80_proxy_bytes(int64_t n_cap, int n_in);

/// q5k_proxy_top1 for Q8_0 rows: the approximate pass over the 2-bit copy, the near-best rows rescored exactly (the
/// bits of native_q8_0_mmvq's one-column logits), the exact best is the pick.  `scratch`: q5k_proxy_scratch_bytes(n_cap).
/// `rows_by_map`: q80_rows is the whole head and the copy's row r is its row map[r].
bool q80_proxy_top1(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, void* scratch, void* stream,
                    bool rows_by_map, int n_in);
/// q80_proxy_top1 for drawn drafts, with the rescored rows' list as q5k_proxy_list leaves it.
bool q80_proxy_list(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, int32_t* list_rows, float* list_ex,
                    int32_t* list_n, void* scratch, void* stream, bool rows_by_map, int n_in);

/// One column: y[r] = row rows[r] of `weights` (Q8_0, n_in 2560 or 2048) . x_q8_1, the bits of native_q8_0_mmvq on the
/// gathered rows, the weights read cache-streaming.  A negative entry reads row 0 (its logit is masked afterwards).
void q80_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                   void* stream);

}  // namespace halo::kernels
