#pragma once

#include "halo/program/options.hpp"

namespace halo::models::mistral5 {

struct Options : program::CommonOptions {
    bool kv_host = false;               ///< --kv-host: pinned host sparse K/V caches
    bool diag_mistral_timing = false;   ///< --diag-mistral-timing: teardown timing and scratch-reuse counters
    bool diag_no_gdp_graphs = false;    ///< --diag-no-gdp-graphs: run the GDP mixer direct, never capture
    std::string diag_sparse_force;      ///< --diag-sparse-force full|bypass
};

}  // namespace halo::models::mistral5
