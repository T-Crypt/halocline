#pragma once

#include "halo/model/adapter.hpp"
#include "halo/program/options.hpp"

namespace halo::models::mistral5 {

struct Options : program::CommonOptions {
    bool diag_mistral_timing = false;   ///< --diag-mistral-timing: teardown timing and scratch-reuse counters
    bool diag_no_gdp_graphs = false;    ///< --diag-no-gdp-graphs: run the GDP mixer direct, never capture
    std::string diag_sparse_force;      ///< --diag-sparse-force full|bypass
    bool diag_layer_major = false;      ///< --diag-mistral-layer-major: layer-major prefill loop
    int diag_moe_terms = 1;             ///< --diag-mistral-moe-terms 1|2: grouped expert activation terms
    int adapt_every = 4;                ///< --adapt-every: adaptive tier round every N decode windows (0: off)
    bool adapt_every_given = false;
    int adapt_swaps = 16;               ///< --adapt-swaps: most experts one round moves across layers (0: off)
    float adapt_decay = 0.7f;           ///< --adapt-decay: usage multiplier after each round
    bool adapt_decay_set = false;
    std::string trunk;                  ///< --trunk bf16|mxfp8|bf16x|bf16x-lossless: BF16 pack trunk format at load (empty: bf16x)
    bool prefill_tc = false;            ///< --prefill-tc: single-term BF16 prefill (lossy, opt-in)
};

/// Mistral5 load-time options carried through the shared ModelLoadOptions hook.
struct LoadOptions final : model::ModelLoadOptions {
    bool diag_mistral_timing = false;
    bool diag_no_gdp_graphs = false;
    std::string diag_sparse_force;
    bool prefill_tc = false;
    bool runtime_mxfp8 = false;
    int runtime_bf16x = 0;
    bool layer_major = false;
    int moe_terms = 1;
};

}  // namespace halo::models::mistral5
