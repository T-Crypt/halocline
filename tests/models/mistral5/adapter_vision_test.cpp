// tests/models/mistral5/adapter_vision_test.cpp - the Mistral 5 load request keeps --vision (dynamic) and the
// model's own options; the load still refuses --vision-external.
#include "halo/model/adapter.hpp"
#include "halo/models/mistral5/options.hpp"
#include "halo/program/options.hpp"

#include <memory>
#include <string>

namespace halo::models::mistral5 {
std::unique_ptr<halo::model::ModelAdapter> make_adapter();
}

int main() {
    const auto adapter = halo::models::mistral5::make_adapter();
    const auto common = adapter->make_options();
    auto& o = static_cast<halo::models::mistral5::Options&>(*common);
    o.vision = true;
    o.vision_in_engine = true;
    o.vision_weights = "on-demand";
    o.adapt_swaps = 0;
    o.trunk = "bf16";
    o.prefill_tc = true;
    o.diag_moe_terms = 2;

    halo::model::LoadRequest req;
    adapter->fill_load_request(o, req);
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++failures;
        }
    };
    check(req.vision, "--vision sets the vision flag");
    check(req.vision_in_engine, "--vision propagates vision_in_engine");
    check(req.vision_weights == "on-demand", "--vision-weights propagates");
    check(req.adapt_swaps == 0, "--adapt-swaps propagates");
    const auto* lo = dynamic_cast<const halo::models::mistral5::LoadOptions*>(req.model_options.get());
    check(lo != nullptr && lo->runtime_bf16x == 0 && lo->prefill_tc && lo->moe_terms == 2,
          "--trunk and diagnostics reach the model load options");

    // With a missing pack the load still reaches the file open, not a vision refusal.
    req.paths = {"/nonexistent/mistral5-adapter-vision-test.halo"};
    std::unique_ptr<halo::model::LoadedModel> model;
    const auto in_engine = adapter->load(req, model);
    check(!in_engine.ok() && in_engine.message.find("--vision-external is not supported") == std::string::npos,
          "dynamic vision is accepted by the Mistral 5 load");

    o.vision_in_engine = false;
    halo::model::LoadRequest external;
    adapter->fill_load_request(o, external);
    external.paths = req.paths;
    const auto refused = adapter->load(external, model);
    check(!refused.ok() && refused.message.find("--vision-external is not supported") != std::string::npos,
          "--vision-external is still refused");

    if (failures != 0) return 1;
    std::printf("mistral5 adapter vision test: PASSED\n");
    return 0;
}
