// include/halo/kernels/cvec_loader.hpp - builds the control-vector tables from GGUF control-vector files.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace halo::mistral5::kernels {

struct ControlVectorSpec {
    std::vector<std::pair<std::string, float>> files;
    int first = -1, last = -1;
    int mode = 1;          ///< 0 = project, 1 = add
    int single = -1;       ///< project mode: one direction layer everywhere
    std::string arch;      ///< the model architecture name, for the hint check
};

/// Loads the GGUF direction rows into the shared control-vector tables. `summary` is what INFO reports.
bool load_control_vectors(const ControlVectorSpec& spec, int64_t n_layers, int64_t n_embd, int64_t hc,
                          std::string& summary, std::string& err);

}  // namespace halo::mistral5::kernels
