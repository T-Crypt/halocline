// src/models/mistral5/prefetch_hint.hpp - which expert blobs one grouped MoE block asks the OS to read ahead.
//
// A grouped block reads the blobs of the experts it does not hold in the VRAM expert cache from the pack's mapped
// experts view.  Each of those reads is a page fault until the OS holds the pages.  This header names the blobs a
// block may ask the OS for ahead of its own copies: the experts its routing plan requires, the ones the cache does
// not hold, each of them once, at most kPrefetchHintBlobs of them.
//
// It plans only.  It copies nothing, pins nothing and touches no plan: the block's chunk order, its kernel order and
// its arithmetic stay what they were.  The caller turns the returned ids into addresses and hands them to
// halo::platform::advise_willneed, which is a hint the OS may ignore.
#pragma once

#include "expert_group.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace halo::models::mistral5 {

/// A per-block cap on how many experts one grouped block asks the OS for: at most this many, each once.  This cap
/// does not bound the block's real reads.  One kernel chunk streams at most kGroupScratchBlobs (32) missed blobs
/// through the scratch area, and one chunk holds at most kGroupEntries (2048) uses.  A block has T * kTopK uses, so a
/// prefill block reaches 2048 * 10 uses and spans many chunks, and its distinct cache-miss experts can top 64 (up to
/// kExperts).  64 is only where the hint list stops: 204 MiB of hints per block (64 blobs of 3,342,336 bytes).  A
/// missed expert past the cap is simply not hinted; its pages still arrive on the block's own demand reads.
inline constexpr int kPrefetchHintBlobs = 64;

/// Fills `out` with the experts of `plan` whose blobs this block reads from the mapped view: those `resident` marks
/// 0, in the plan's group order, each one once, at most `max_hints` of them.  `resident` and `seen` have
/// `n_experts` bytes; `seen` is the scratch that keeps one blob out of the list twice, so the helper zeroes it first
/// and the caller's content never matters.  `max_hints` of 0 asks for nothing.  Throws for a bad geometry or an
/// expert id outside the range.  Neither `plan` nor `resident` is changed, and nothing here reaches the file or the
/// OS.
inline void plan_grouped_prefetch(std::vector<int32_t>& out, const ExpertGroupPlan& plan, const uint8_t* resident,
                                  uint8_t* seen, int n_experts, int max_hints) {
    if (n_experts <= 0 || max_hints < 0 || resident == nullptr || seen == nullptr)
        throw std::invalid_argument("prefetch_hint: bad geometry");
    out.clear();
    for (int e = 0; e < n_experts; ++e) seen[e] = 0;
    if (max_hints == 0) return;
    int taken = 0;
    for (const int32_t e : plan.group_expert) {
        if (e < 0 || e >= n_experts) throw std::invalid_argument("prefetch_hint: expert id outside range");
        if (resident[(size_t) e] != 0 || seen[(size_t) e] != 0) continue;
        seen[(size_t) e] = 1;
        out.push_back(e);
        if (++taken == max_hints) break;
    }
}

}  // namespace halo::models::mistral5
