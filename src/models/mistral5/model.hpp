// src/models/mistral5/model.hpp - the loaded mistral5 weights and session factory.
#pragma once

#include "halo/model/adapter.hpp"

#include <memory>
#include <string>

namespace halo::models::mistral5 {

model::ModelDesc describe_model();
struct LoadOptions;
std::shared_ptr<struct Model> load_model(const std::string& path, const model::LoadRequest& req,
                                         const LoadOptions& options, std::string& err);
std::unique_ptr<model::ModelSession> make_session(std::shared_ptr<Model> model, int64_t max_context, int spec,
                                                  int64_t mtp_window, bool draft, bool kv_fp8, int64_t kv_resident,
                                                  bool no_gdp_graphs, const std::string& sparse_force,
                                                  bool diag_mistral_timing, bool layer_major, std::string& err);

}  // namespace halo::models::mistral5
