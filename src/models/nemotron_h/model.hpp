// src/models/nemotron_h/model.hpp - the NemotronH-MoE (NVIDIA Nemotron-Cascade-3 30B-A3B) adapter entry points.
#pragma once

#include "halo/model/adapter.hpp"

#include <memory>
#include <string>

namespace halo {
class GgufFile;
}

namespace halo::models::nemotron_h {

/// Empty when the pack's metadata is the Cascade-shaped NemotronH-MoE this adapter runs; else why not.
std::string validate_meta(const GgufFile& g);
model::ModelDesc describe_meta(const GgufFile& g);
std::unique_ptr<model::LoadedModel> load_model(const model::LoadRequest& req, std::string& err);

}  // namespace halo::models::nemotron_h
