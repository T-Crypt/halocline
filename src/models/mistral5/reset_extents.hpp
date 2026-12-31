// src/models/mistral5/reset_extents.hpp - which sparse-cache rows a session reset must clear, host only.
//
// A new sequence used to zero every row of every sparse cache. On a 131072-cell context a 256-token request
// cleared about 500 times the cache work it did itself. Only rows written since the last full clear can hold a
// stale cell, so a session keeps two high-water marks: one for the target's sparse layers, one for the drafter's
// MTP layer. A new sequence clears just those rows.
//
// The interval math names no CUDA call, so tests/models/mistral5/verify_state_test.cpp checks it with no card, and
// the session hands it a cudaMemsetAsync visitor. See branches/halo-mistral/RESET-EXTENTS.md.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5 {

/// One sparse-cache buffer class: `layers` copies of `stride` bytes, each holding rows of `row_bytes` bytes from its
/// start. A layout that keeps K and V apart gives two buffers over one stride; a packed FP8 row gives one buffer.
/// `stride` stays the capacity stride the session allocated, so a short clear never reaches another layer's rows.
struct CacheBuffer {
    void* base = nullptr;
    int layers = 1;
    size_t stride = 0;
    size_t row_bytes = 0;
};

/// Zero rows [0, rows) of each buffer: `visit(span_start, bytes)` once per layer, in buffer order. A null base is a
/// class this session does not allocate (no drafter, or the other cache format). `rows` 0 visits nothing. Returns
/// false at the first visit that fails, and visits no further span, so a caller can report an incomplete clear.
template <class Visit>
inline bool for_each_clear_span(const CacheBuffer* buffers, int count, int64_t rows, Visit&& visit) {
    if (rows <= 0) return true;
    for (int b = 0; b < count; ++b) {
        const CacheBuffer& buf = buffers[b];
        if (buf.base == nullptr) continue;
        const size_t bytes = (size_t) rows * buf.row_bytes;
        for (int layer = 0; layer < buf.layers; ++layer) {
            char* span = static_cast<char*>(buf.base) + (size_t) layer * buf.stride;
            if (!visit(span, bytes)) return false;
        }
    }
    return true;
}

/// The exclusive end of the rows written since the last full clear, for one class of cache.
/// Raising only moves the mark up, and clamps to the cache capacity. A rejected verify window, a rolled-back draft
/// or a restore of a shorter conversation leaves the rows it wrote dirty, so no path lowers a mark. Only
/// `cleared()` does, and only after a reset's clears have run on the card.
class CacheMarks {
public:
    explicit CacheMarks(int64_t capacity) : capacity_(capacity < 0 ? 0 : capacity) {}

    /// Rows [0, row_end) may hold written cells from now on. Call this before enqueueing a kernel that writes
    /// sparse KV or indexer rows, so a kernel that fails to enqueue cannot hide a dirty row from the next reset.
    void raise(int64_t row_end) {
        if (row_end > end_) end_ = row_end > capacity_ ? capacity_ : row_end;
    }
    int64_t end() const { return end_; }
    void cleared() { end_ = 0; }

private:
    int64_t capacity_ = 0;
    int64_t end_ = 0;
};

/// Raise both dirty-extent marks for a cache restore. The restore writes target and drafter rows, and `raise`
/// never lowers a mark, so one call covers both classes at any restored row count.
inline void raise_restore_marks(CacheMarks& target, CacheMarks& drafter, int64_t row_end) {
    target.raise(row_end);
    drafter.raise(row_end);
}

}  // namespace halo::models::mistral5
