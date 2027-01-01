// include/halo/models/qwen4exp/decode/mtp_vocab.hpp - the MTP drafter's token-subset file, checked on the host.
//
// The list is the token ids of the draft head's rows, row r = ids[r]: int32 little-endian, strictly ascending inside the
// vocabulary (tools/draft_vocab writes this format).  A repeated id would give q two slots for one token, while the
// verifier looks a token up once, so bind refuses a list that is not strictly ascending and names the index.  An
// empty list is legal: it means no subset file and the draft head runs over the whole vocabulary (1ef053b4 had
// refused it, which broke every default qwen4exp pack with --spec > 0).
#pragma once

#include <cstdint>
#include <string>

namespace halo::core {

/// Validates one draft vocabulary list: ids in [0, n_vocab) and strictly ascending.  Empty on success, else an error
/// naming the offending index.
inline std::string draft_vocab_error(const int32_t* ids, int64_t n, int64_t n_vocab) {
    if (n == 0) return {};   // no subset file: the whole head
    for (int64_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab) {
            return "mtp: the draft vocabulary holds a token id outside the vocabulary at index " + std::to_string(i) +
                   " (id " + std::to_string(ids[i]) + ")";
        }
        if (i > 0 && ids[i] <= ids[i - 1]) {
            return "mtp: the draft vocabulary's index " + std::to_string(i) + " (id " + std::to_string(ids[i]) +
                   ") does not follow index " + std::to_string(i - 1) + " (id " + std::to_string(ids[i - 1]) +
                   "): the ids must be strictly ascending";
        }
    }
    return {};
}

}  // namespace halo::core
