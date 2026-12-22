// The parked-conversation cell image a Mistral 5 session writes: branches/halo-mistral/PARKED-CELLS.md.
// Pure host code, so the layout and its rules build and test without CUDA. save_cells and restore_cells in
// model.cpp write and read it here, and the host test exercises this same code instead of a second copy of the
// numbers.
//
// One ConversationKv per sparse layer. The layer's K rows go in `k`, its V rows go in `v`, and the indexer K rows
// go in `k_scale`: all are per-cell buffers, so the store divides their bytes by the cell count and cuts them at any
// position (src/core/conversation_store.cpp:1270-1273). `v_scale` and `pooled` stay empty and `pooled_rows` stays 0.
// `pooled` is the per-pooled-row buffer of float elements (src/core/conversation_store.cpp:703-708,
// `kv_part_bytes`): the store gives it no bytes when `pooled_rows` is 0, and its blocky rule rejects a `pooled`
// buffer with `pooled_rows` 0 (src/core/conversation_store.cpp:1277-1278), so indexer rows put there are not
// written.
#pragma once

#include "halo/models/mistral5/fp8_cache.hpp"

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5::parked {

// The store's KV format id for the unrounded 16-bit layout: 1 fp16, 2 int8, 3 K8V4, 4 Q4
// (include/halo/dense/model.hpp:126-129). The rows are raw 16-bit values, BF16 for this cache.
inline constexpr int kFormat16Bit = 1;
// The FP8 target cache stores each row as one [K|V|scales] record and each indexer row as one [K|scale] record.
inline constexpr int kFormatFp8Rows = 5;
// The BF16 drafter cache can carry the FP8 indexer rows of --kv fp8.
inline constexpr int kFormat16BitFp8Index = 6;
inline constexpr int64_t kHeads = 1;    // one KV head; K and V each have head_dim BF16 values per cell
inline constexpr int64_t kPageSize = 1;  // one position per cell

// Bytes of one K plane or one V plane at `positions` (BF16).
constexpr size_t kv_plane_bytes(int head_dim, int64_t positions) {
    return positions < 0 ? 0 : (size_t) positions * (size_t) head_dim * 2;
}
// Both BF16 planes of one sparse layer. The index rows count separately.
constexpr size_t kv_bytes(int head_dim, int64_t positions) {
    return 2 * kv_plane_bytes(head_dim, positions);
}
constexpr size_t scale_bytes(int idx_dim, int64_t positions) {
    return positions < 0 ? 0 : (size_t) positions * (size_t) idx_dim * 2;
}
// A session's whole image: every sparse layer once. Zero when the session keeps no cells.
constexpr size_t cells_bytes(int layers, int head_dim, int idx_dim, int64_t positions) {
    return positions < 0 ? 0 : (size_t) layers * (kv_bytes(head_dim, positions) + scale_bytes(idx_dim, positions));
}
// FP8 target layer rows at `positions`: one --kv row plus one indexer row per cell.
constexpr size_t fp8_layer_bytes(int64_t positions) {
    return positions < 0 ? 0 : (size_t) positions * (size_t) (fp8::kKvRowBytes + fp8::kIndexerRowBytes);
}

// A stored image may exceed the requested prefix. Each buffer must cover that prefix.
template <class Kv>
constexpr bool image_matches(const Kv& k, int head_dim, int idx_dim, int64_t positions) {
    return k.format == kFormat16Bit && k.cells >= positions && k.heads == kHeads && k.head_dim == head_dim &&
           k.page_size == kPageSize && k.idx_dim == idx_dim && k.pooled_rows == 0 && k.pooled.size() == 0 &&
           k.v_scale.size() == 0 && k.k.size() >= kv_plane_bytes(head_dim, positions) &&
           k.v.size() >= kv_plane_bytes(head_dim, positions) &&
           k.k_scale.size() >= scale_bytes(idx_dim, positions);
}
template <class Kv>
constexpr bool image_matches_fp8(const Kv& k, int head_dim, int idx_dim, int64_t positions) {
    return k.format == kFormatFp8Rows && k.cells >= positions && k.heads == kHeads && k.head_dim == head_dim &&
           k.page_size == kPageSize && k.idx_dim == idx_dim && k.pooled_rows == 0 && k.pooled.size() == 0 &&
           k.v.size() == 0 && k.v_scale.size() == 0 &&
           k.k.size() >= (size_t) positions * (size_t) fp8::kKvRowBytes &&
           k.k_scale.size() >= (size_t) positions * (size_t) fp8::kIndexerRowBytes;
}
template <class Kv>
constexpr bool image_matches_drafter(const Kv& k, int head_dim, int idx_dim, int64_t positions, bool fp8_index) {
    return k.format == (fp8_index ? kFormat16BitFp8Index : kFormat16Bit) && k.cells >= positions &&
           k.heads == kHeads && k.head_dim == head_dim && k.page_size == kPageSize && k.idx_dim == idx_dim &&
           k.pooled_rows == 0 && k.pooled.size() == 0 && k.v_scale.size() == 0 &&
           k.k.size() >= kv_plane_bytes(head_dim, positions) &&
           k.v.size() >= kv_plane_bytes(head_dim, positions) &&
           k.k_scale.size() >= (fp8_index ? (size_t) positions * (size_t) fp8::kIndexerRowBytes
                                          : scale_bytes(idx_dim, positions));
}

}  // namespace halo::models::mistral5::parked
