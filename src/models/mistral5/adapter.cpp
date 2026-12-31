// src/models/mistral5/adapter.cpp - the mistral5 architecture adapter.
#include "halo/model/adapter.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/diag.hpp"
#include "halo/log.hpp"
#include "halo/model/flags.hpp"
#include "halo/models/mistral5/options.hpp"
#include "halo/models/mistral5/mistral_forms.hpp"
#include "halo/program/options.hpp"
#include "halo/program/tokenizer.hpp"
#include "model.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <memory>

namespace halo::models::mistral5 {
namespace {

class Loaded final : public model::LoadedModel {
public:
    Loaded(std::shared_ptr<Model> m, model::ModelDesc d, int64_t max_context, int spec, int64_t mtp_window, bool draft,
           bool kv_fp8, int64_t kv_resident, bool no_gdp_graphs, std::string sparse_force, bool diag_mistral_timing,
           bool layer_major)
        : m_(std::move(m)), d_(std::move(d)), ctx_(max_context), spec_(spec), mtp_window_(mtp_window), draft_(draft),
          kv_fp8_(kv_fp8), kv_resident_(kv_resident),
          no_gdp_graphs_(no_gdp_graphs), sparse_force_(std::move(sparse_force)),
          diag_mistral_timing_(diag_mistral_timing), layer_major_(layer_major) {}

    const model::ModelDesc& desc() const override { return d_; }

    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override {
        std::string err;
        out = mistral5::make_session(m_, ctx_, spec_, mtp_window_, draft_, kv_fp8_, kv_resident_, no_gdp_graphs_,
                                     sparse_force_, diag_mistral_timing_, layer_major_, err);
        if (!out) return {model::Status::Error, err};
        return {};
    }

private:
    std::shared_ptr<Model> m_;
    model::ModelDesc d_;
    int64_t ctx_ = 0;
    int spec_ = 0;
    int64_t mtp_window_ = 0;
    bool draft_ = false;
    bool kv_fp8_ = false;
    int64_t kv_resident_ = 0;
    bool no_gdp_graphs_ = false;
    std::string sparse_force_;
    bool diag_mistral_timing_ = false;
    bool layer_major_ = false;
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
        // finish_flags() sets the default and may widen it for suffix lookup, so trust a set spec when a drafter exists.
        if (o.spec >= 2) return has_drafter(o.model) ? o.spec : 0;
        if (o.spec_given || o.spec != 0) return 0;
        return has_drafter(o.model) ? kDefaultSpec : 0;
    }

    const char* quality_flags() const override { return "--spec 0"; }
    int quality_window() const override { return 1; }

    std::optional<int> finish_flags(program::CommonOptions& common) const override {
        Options& o = static_cast<Options&>(common);
        if (const auto code = validate_common_options(o, common_vram_floor_mib())) return code;
        // the draft width law learns each window's round time: a fixed table is sized for the dense Qwen path
        o.draft_costs = "measured";
        if (o.resident_budget_given) {
            o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
            o.resident_headroom = 0;
        }
        if (!o.mmap_experts && !o.resident_cpu_experts && !o.expert_profile.empty()) {
            o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
            o.resident_headroom = 0;
        }
        if (o.resident_cpu_experts && !o.mmap_experts) {
            halo::log::error("halo mistral5", "--resident-cpu-experts requires --mmap-experts");
            return 2;
        }
        if (o.no_capture) o.diag_no_gdp_graphs = true;
        if (o.prefill_given && o.prefill_auto) o.prefill_auto_max = std::min<int64_t>(o.prefill_auto_max, 16384);
        if (o.prefill_given && !o.prefill_auto && (o.prefill_chunk < 8 || o.prefill_chunk > 16384)) {
            halo::log::error("halo mistral5", "--prefill must be auto or 8..16384 tokens");
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > 8)) {
            halo::log::error("halo mistral5", "--spec %d: 0 (off) to 8 (the MTP window)", o.spec);
            return 2;
        }
        const bool drafter = has_drafter(o.model);
        if (!o.spec_given) o.spec = drafter ? kDefaultSpec : 0;
        if (!o.draft_vocab.empty() && (o.spec < 2 || !drafter)) {
            halo::log::error("halo mistral5", "--draft-vocab needs the pack's MTP drafter (--spec 2..8)");
            return 2;
        }
        if (o.spec >= 2 && !drafter) {
            halo::log::warn("halo mistral5", "--spec %d off: the pack has no MTP drafter", o.spec);
            o.spec = 0;
        }
        if (o.mtp_window < 0) {
            halo::log::error("halo mistral5", "--mtp-window %lld: 0 (every cell) or the cells the drafter reads",
                             (long long) o.mtp_window);
            return 2;
        }
        if (o.mtp_window > 0 && o.spec < 2) {
            halo::log::error("halo mistral5", "--mtp-window needs the pack's MTP drafter (--spec 2..8)");
            return 2;
        }
        if (const int dw = halo::core::diagnostics().draft_window; dw != 0 && (dw < 1 || dw > 8)) {
            halo::log::error("halo mistral5", "--draft-window %d: 0 (the policy chooses) or a width of 1 to 8 rows",
                             dw);
            return 2;
        }
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "bf16" && o.kv != "fp8") {
            halo::log::error("halo mistral5", "--kv %s: bf16 (default), fp16 (same rows), or fp8 (reference FP8 caches)",
                             o.kv.c_str());
            return 2;
        }
        if (o.adapt_every < 0 || o.adapt_swaps < 0 || !(o.adapt_decay > 0.0f && o.adapt_decay <= 1.0f)) {
            halo::log::error("halo mistral5",
                             "--adapt-every/--adapt-swaps must be >= 0 and --adapt-decay must be in (0, 1]");
            return 2;
        }
        if (o.diag_moe_terms != 1 && o.diag_moe_terms != 2) {
            halo::log::error("halo mistral5", "--diag-mistral-moe-terms must be 1 or 2");
            return 2;
        }
        if (!o.adapt_every_given && o.serve) o.adapt_every = 1;
        if (!o.adapt_decay_set) o.adapt_decay = o.serve ? 0.85f : 0.7f;
        if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
            o.mtp_max_t = o.spec;
            o.spec = std::min(o.spec + 2, 8);
        }
        if (o.serve && o.spec < 2) {
            o.spec = 1;
            o.suffix_draft = 0;
        }
        if (!o.mtp_window_given && o.spec >= 2) o.mtp_window = 4096;
        if (o.kv_resident < 0) {
            halo::log::error("halo mistral5", "--kv-resident must be >= 0");
            return 2;
        }
        if (o.prefill_tc)
            o.lossy.push_back({"--prefill-tc", "--prefill-tc rounds prompt projections to BF16 once and changes reduction order"});
        return std::nullopt;
    }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& common, int& code) const override {
        Options& o = static_cast<Options&>(common);
        if (parse_common_flag(a, args, o, code)) {
        } else if (parse_expert_flag(a, args, o, code)) {
        } else if (a == "--draft-window") {
            const std::string text = args.next("--draft-window");
            char* end = nullptr;
            errno = 0;
            const long value = std::strtol(text.c_str(), &end, 10);
            if (text.empty() || end == text.c_str() || *end != '\0' || errno == ERANGE || value < 0 || value > 8) {
                halo::log::error("halo mistral5", "--draft-window %s: expected 0 (the policy chooses) or 1 to 8 rows",
                                 text.c_str());
                code = 2;
                return true;
            }
            halo::core::diagnostics().draft_window = (int) value;
        } else if (a == "--kv-resident") {
            o.kv_resident = std::atoll(args.next("--kv-resident"));
        } else if (a == "--diag-mistral-timing") {
            o.diag_mistral_timing = true;
        } else if (a == "--diag-no-gdp-graphs") {
            o.diag_no_gdp_graphs = true;
        } else if (a == "--diag-sparse-force") {
            o.diag_sparse_force = args.next("--diag-sparse-force");
        } else if (a == "--diag-mistral-layer-major") {
            o.diag_layer_major = true;
        } else if (a == "--diag-mistral-moe-terms") {
            const std::string text = args.next("--diag-mistral-moe-terms");
            if (text != "1" && text != "2") {
                halo::log::error("halo mistral5", "--diag-mistral-moe-terms %s: expected 1 or 2", text.c_str());
                code = 2;
                return true;
            }
            o.diag_moe_terms = std::atoi(text.c_str());
        } else if (a == "--profile") {
            halo::core::diagnostics().profile = true;
        } else if (a == "--adapt-every") {
            const std::string text = args.next("--adapt-every");
            char* end = nullptr;
            errno = 0;
            const long value = std::strtol(text.c_str(), &end, 10);
            if (text.empty() || end == text.c_str() || *end != '\0' || errno == ERANGE || value < 0 ||
                value > 1000000) {
                halo::log::error("halo mistral5", "--adapt-every %s: expected a non-negative integer", text.c_str());
                code = 2;
                return true;
            }
            o.adapt_every = (int) value;
            o.adapt_every_given = true;
        } else if (a == "--adapt-swaps") {
            const std::string text = args.next("--adapt-swaps");
            char* end = nullptr;
            errno = 0;
            const long value = std::strtol(text.c_str(), &end, 10);
            if (text.empty() || end == text.c_str() || *end != '\0' || errno == ERANGE || value < 0 ||
                value > 1000000) {
                halo::log::error("halo mistral5", "--adapt-swaps %s: expected a non-negative integer", text.c_str());
                code = 2;
                return true;
            }
            o.adapt_swaps = (int) value;
        } else if (a == "--adapt-decay") {
            const std::string text = args.next("--adapt-decay");
            char* end = nullptr;
            errno = 0;
            const float value = std::strtof(text.c_str(), &end);
            if (text.empty() || end == text.c_str() || *end != '\0' || errno == ERANGE || !(value > 0.0f) ||
                value > 1.0f) {
                halo::log::error("halo mistral5", "--adapt-decay %s: expected a number in (0, 1]", text.c_str());
                code = 2;
                return true;
            }
            o.adapt_decay = value;
            o.adapt_decay_set = true;
        } else if (a == "--trunk") {
            const std::string value = args.next("--trunk");
            if (value != "bf16" && value != "mxfp8" && value != "bf16x" && value != "bf16x-lossless") {
                halo::log::error("halo mistral5", "--trunk %s: expected bf16, mxfp8, bf16x or bf16x-lossless",
                                  value.c_str());
                code = 2;
                return true;
            }
            o.trunk = value;
        } else if (a == "--prefill-tc") {
            o.prefill_tc = true;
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
            return {model::Status::Error, "mistral5: --kv " + req.kv + " is not supported; choices are bf16 (default, stores as stored), fp16 (same BF16 rows), and fp8 (reference FP8 KV 528-byte rows + FP8 indexer 132-byte rows, BF16 MTP KV + FP8 MTP indexer)"};
        if (req.spec > 8) return {model::Status::Error, "mistral5: --spec " + std::to_string(req.spec) + " is above the 8-row MTP window"};
        if (req.mtp_window < 0) return {model::Status::Error, "mistral5: --mtp-window must be 0 or more"};
        const LoadOptions* options = nullptr;
        if (req.model_options) {
            options = dynamic_cast<const LoadOptions*>(req.model_options.get());
            if (options == nullptr) return {model::Status::Error, "mistral5: wrong model load options"};
        }
        static const LoadOptions defaults;
        const LoadOptions& lo = options != nullptr ? *options : defaults;
        std::string err;
        auto m = load_model(req.paths.front(), req, lo, err);
        if (!m) return {model::Status::Error, err};
        model::ModelDesc d = describe_model();
        out = std::make_unique<Loaded>(std::move(m), std::move(d), req.max_context > 0 ? req.max_context : 8192,
                                       req.spec, req.mtp_window, req.draft, req.kv == "fp8", req.kv_resident,
                                       lo.diag_no_gdp_graphs, lo.diag_sparse_force, lo.diag_mistral_timing,
                                       lo.layer_major);
        return {};
    }

    void fill_load_request(const program::CommonOptions& common, model::LoadRequest& req) const override {
        const Options& o = static_cast<const Options&>(common);
        req.vision = o.vision;
        req.vision_in_engine = o.vision_in_engine;
        req.vision_weights = o.vision_weights;
        req.mtp_window = o.mtp_window;
        req.adapt_every = o.adapt_every;
        req.adapt_swaps = o.adapt_swaps;
        req.adapt_decay = o.adapt_decay;
        req.cvec_files = o.cvec_files;
        req.cvec_first = o.cvec_first;
        req.cvec_last = o.cvec_last;
        req.cvec_mode = o.cvec_mode;
        req.cvec_single = o.cvec_single;
        req.kv_resident = o.kv_resident;
        auto lo = std::make_shared<LoadOptions>();
        lo->diag_no_gdp_graphs = o.diag_no_gdp_graphs;
        lo->diag_sparse_force = o.diag_sparse_force;
        lo->diag_mistral_timing = o.diag_mistral_timing;
        lo->runtime_mxfp8 = o.trunk == "mxfp8";
        lo->runtime_bf16x = 1;
        if (o.trunk == "bf16" || o.trunk == "mxfp8") lo->runtime_bf16x = 0;
        else if (o.trunk == "bf16x-lossless") lo->runtime_bf16x = 2;
        lo->prefill_tc = o.prefill_tc;
        lo->layer_major = o.diag_layer_major;
        lo->moe_terms = o.diag_moe_terms;
        req.model_options = std::move(lo);
    }

    std::unique_ptr<program::CommonOptions> make_options() const override {
        return std::make_unique<Options>();
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer/tekken.json", "mistral5"}; }

    PreTokenizer pretokenizer() const override { return {"mistral", program::tokenizer::pretok_mistral}; }

    model::TokenNames token_names() const override {
        return {{"</s>"}, "", "[IMG]", "", "", "[THINK]", "[/THINK]"};
    }

    program::grammar::ToolForm tool_form() const override { return mistral5_tool_form(); }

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
