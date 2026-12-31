// include/halo/models/mistral5/kv_union.hpp - device-side union-selected sparse KV row gather.
//
// A decode/verify window of at most 8 query rows selects overlapping KV cells. These kernels
// build the union of the selected cells in device memory, remap every selection to its compact
// union index, and copy each unique cell once into a shared scratch area. Attention then reads
// that scratch with cache_row_stride 0 and the remap array as idx.
//
// Selection width per row follows the existing gather convention: when k_dev is null, row r has
// min(nk_base + r, 2048) entries; otherwise it has clamp(*k_dev + 1 + r, 0, 2048) and nk_base is
// ignored. ids is [rows][2048] device memory, or null for contiguous selection s. Each call
// launches 3 kernels (workspace epoch reset, union build and remap, unique-row gather), never
// synchronizes with the host, and is safe for stream graph capture. The workspace is
// self-initializing after allocation, must be 8-byte aligned, and must not be used by concurrent
// calls on different streams.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5::kernels {

// Stride of one row's selection ids and remap indices, and the maximum row count.
inline constexpr int kKvUnionTopK = 2048;
inline constexpr int kKvUnionMaxRows = 8;

// Device workspace bytes required by the union gather calls below.
inline constexpr size_t kKvUnionWorkspaceBytes = 459008;
inline size_t kv_union_workspace_bytes() { return kKvUnionWorkspaceBytes; }

// Unique-cell gather for up to 8 FP8 KV rows (528-byte rows).
// dev_rows: [prefix] resident rows followed by [ring_cells] ring slots.
// host_rows: mapped host pointer to tail cells, starting at logical cell prefix.
// ring_tags: [ring_cells] device tags, required when ring_cells > 0. Logical cell p resolves to
//   dev_rows[p] when p < prefix, to dev_rows[prefix + (p & (ring_cells - 1))] when ring_cells > 0
//   and ring_tags[p & (ring_cells - 1)] == p, and otherwise to host_rows[p - prefix].
// scratch: rows * 2048 * 528 bytes. Unique cells land at scratch[u] for 0 <= u < U.
// remap: [rows][2048] int32. remap[r * 2048 + s] = u for each valid selection s of row r.
// Returns false without launching for unsupported geometry or missing required pointers.
bool gather_kv_rows_fp8_split_batch_ring_union(
    const uint8_t* dev_rows, const uint8_t* host_rows, int prefix, int ring_cells,
    const int32_t* ring_tags, const int32_t* ids, int nk_base, const int32_t* k_dev, int rows,
    uint8_t* scratch, int32_t* remap, void* workspace, void* stream);

// Unique-cell gather for up to 8 BF16 KV rows (K and V are 256 uint16 each).
// The cell resolution, width and remap rules match the FP8 call. k_scratch and v_scratch each
// hold rows * 2048 * 256 uint16; unique cells land at k_scratch[u * 256], v_scratch[u * 256].
bool gather_kv_rows_bf16_split_batch_ring_union(
    const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k, const uint16_t* host_v,
    int prefix, int ring_cells, const int32_t* ring_tags, const int32_t* ids, int nk_base,
    const int32_t* k_dev, int rows, uint16_t* k_scratch, uint16_t* v_scratch, int32_t* remap,
    void* workspace, void* stream);

}  // namespace halo::models::mistral5::kernels
