// src/models/mistral5/expert_prefetch.hpp - the --prefetch-experts background walk (host side).
//
// One sequential walk over the pack's mapped experts section.  prefetch_experts() splits the span into chunks of
// kPrefetchChunkBytes and hands each chunk to the caller's read function, in order, with the offset measured from
// the start of the span.  It owns nothing: the caller owns the file, the scratch buffer of kPrefetchChunkBytes, the
// reader thread and its join.  It changes no byte of the model and no output.
//
// A read function that returns false ends the walk, and so does a stop requested before a chunk.  The walk returns
// the bytes the reads that answered true covered, which is what the caller logs.  Neither case is fatal: the mapping
// stays valid and the demand-paging path keeps serving every byte, so the run continues.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stop_token>

namespace halo::models::mistral5 {

/// The one chunk size of the prefetch walk.  The caller sizes its scratch buffer with it, and prefetch_experts()
/// never asks a read for more than it, so one fixed buffer serves any span.
inline constexpr size_t kPrefetchChunkBytes = 8u << 20;

/// Walks [0, bytes) in chunks of at most kPrefetchChunkBytes.  For each chunk it calls `read(offset, count)`, where
/// `offset` is relative to the start of the span and `count` is at least one and at most kPrefetchChunkBytes; the
/// last chunk carries the remainder.  It stops at a read that returns false, and before a read once `stop` asks to
/// stop.  It returns the bytes the reads that returned true covered: 0 for an empty span, and 0 for a stop asked
/// before the first chunk.  The counts of a walk that was neither failed nor stopped add up to `bytes`.
template <class Read>
inline uint64_t prefetch_experts(std::stop_token stop, uint64_t bytes, Read read) {
    uint64_t covered = 0;
    while (covered < bytes && !stop.stop_requested()) {
        const uint64_t remaining = bytes - covered;
        const size_t count = remaining < kPrefetchChunkBytes ? static_cast<size_t>(remaining) : kPrefetchChunkBytes;
        if (!read(covered, count)) break;
        covered += count;
    }
    return covered;
}

static_assert(kPrefetchChunkBytes == 8u * 1024u * 1024u,
              "the prefetch chunk stays 8 MiB: the caller sizes its scratch buffer with it");

}  // namespace halo::models::mistral5
