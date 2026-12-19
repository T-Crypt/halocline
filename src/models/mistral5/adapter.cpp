// src/models/mistral5/adapter.cpp - the mistral5 architecture adapter.
#include "halo/model/adapter.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/diag.hpp"
#include "halo/log.hpp"
#include "halo/model/flags.hpp"
#include "halo/program/options.hpp"
#include "halo/program/tokenizer.hpp"
#include "model.hpp"

#include <cstdlib>
#include <memory>

namespace halo::models::mistral5 {
namespace {

class Loaded final : public model::LoadedModel {
public:
    Loaded(std::shared_ptr<Model> m, model::ModelDesc d, int64_t max_context, int spec, bool draft, bool kv_fp8)
        : m_(std::move(m)), d_(std::move(d)), ctx_(max_context), spec_(spec), draft_(draft), kv_fp8_(kv_fp8) {}

    const model::ModelDesc& desc() const override { return d_; }

    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override {
        std::string err;
        out = mistral5::make_session(m_, ctx_, spec_, draft_, kv_fp8_, err);
        if (!out) return {model::Status::Error, err};
        return {};
    }

private:
    std::shared_ptr<Model> m_;
    model::ModelDesc d_;
    int64_t ctx_ = 0;
    int spec_ = 0;
    bool draft_ = false;
    bool kv_fp8_ = false;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "mistral5"; }

    std::string validate(const GgufFile& g) const override {
        const MetaValue* a = g.get("general.architecture");
        if (a == nullptr || a->s != "mistral5") return "mistral5: general.architecture is not mistral5";
        for (const char* need : {"tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit",
                                 "layers.5.gate.weight", "layers.0.attention.wq.weight"}) {
            if (g.find(need) == nullptr) return std::string("mistral5: the pack has no ") + need;
        }
        return {};
    }

    model::ModelDesc describe(const GgufFile&) const override { return describe_model(); }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? kDefaultSpec : 0;
    }

    const char* quality_flags() const override { return "--spec 0"; }
    int quality_window() const override { return 1; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.spec_given && (o.spec < 0 || o.spec > 4)) {
            halo::log::error("halo mistral5", "--spec %d: 0 (off) to 4 (the MTP window)", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? kDefaultSpec : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            halo::log::warn("halo mistral5", "--spec %d off: the pack has no MTP drafter", o.spec);
            o.spec = 0;
        }
        if (const int dw = halo::core::diagnostics().draft_window; dw != 0 && (dw < 1 || dw > 4)) {
            halo::log::error("halo mistral5", "--draft-window %d: 0 (the policy chooses) or a width of 1 to 4 rows",
                             dw);
            return 2;
        }
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "bf16" && o.kv != "fp8") {
            halo::log::error("halo mistral5", "--kv %s: bf16 (default, stores as stored) or fp8 (reference FP8 KV and indexer caches)",
                             o.kv.c_str());
            return 2;
        }
        return std::nullopt;
    }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (a == "--spec") {
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
        } else if (a == "--draft-window") {
            halo::core::diagnostics().draft_window = std::atoi(args.next("--draft-window"));
        } else if (a == "--draft-vocab") {
            o.draft_vocab = args.next("--draft-vocab");
        } else if (a == "--kv") {
            o.kv = args.next("--kv");
        } else {
            return false;
        }
        return true;
    }

    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        if (req.paths.empty()) return {model::Status::Error, "mistral5: no model file"};
        if (req.vision && !req.vision_in_engine)
            return {model::Status::Error, "mistral5: --vision-external is not supported; use --vision (dynamic)"};
        if (!req.kv.empty() && req.kv != "fp16" && req.kv != "bf16" && req.kv != "fp8")
            return {model::Status::Error, "mistral5: --kv " + req.kv + " is not supported; choices are bf16 (default, stores as stored) and fp8 (reference FP8 KV 528-byte rows + FP8 indexer 132-byte rows, BF16 MTP KV + FP8 MTP indexer)"};
        if (req.spec > 4) return {model::Status::Error, "mistral5: --spec " + std::to_string(req.spec) + " is above the 4-row MTP window"};
        std::string err;
        auto m = load_model(req.paths.front(), req, err);
        if (!m) return {model::Status::Error, err};
        model::ModelDesc d = describe_model();
        out = std::make_unique<Loaded>(std::move(m), std::move(d), req.max_context > 0 ? req.max_context : 8192,
                                       req.spec, req.draft, req.kv == "fp8");
        return {};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer/tekken.json", "mistral5"}; }

    PreTokenizer pretokenizer() const override { return {"mistral", program::tokenizer::pretok_mistral}; }

    model::TokenNames token_names() const override {
        return {{"</s>"}, "", "[IMG]", "", ""};
    }

    program::grammar::ToolForm tool_form() const override { return {}; }

private:
    static constexpr int kDefaultSpec = 4;
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && t->get("mtp_linear.weight") != nullptr;
    }
};

}  // namespace
}  // namespace halo::models::mistral5

namespace halo::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }
}  // namespace halo::models::mistral5
