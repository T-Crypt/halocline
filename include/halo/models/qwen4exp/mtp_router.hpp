// halo/models/qwen4exp/mtp_router.hpp - the expert/top-k pairs the draft layer's router runs.
#pragma once

#include <cstdint>
#include <string>

namespace halo::models::qwen4exp {

// native_router_topk has compiled kernels for exactly these two pairs: Flash-Next (512, 10) and A3B (256, 8).
inline bool mtp_router_supported(int64_t n_expert, int64_t top_k) {
    return (n_expert == 512 && top_k == 10) || (n_expert == 256 && top_k == 8);
}

// Empty when the pair runs, or when a dense drafter (no experts) has no router; else a refusal naming both values.
inline std::string mtp_router_refusal(int64_t n_expert, int64_t top_k) {
    if (n_expert == 0 && top_k == 0) return {};
    if (mtp_router_supported(n_expert, top_k)) return {};
    return "the draft layer's router has no compiled path for " + std::to_string(n_expert) + " experts and top-" +
           std::to_string(top_k) + "; this build runs 512 experts with top-10 and 256 experts with top-8";
}

}  // namespace halo::models::qwen4exp
