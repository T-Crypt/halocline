// src/models/nemotron_h/adapter.cpp - registers NemotronH-MoE (`nemotron_h_moe`): the Nemotron-Cascade-3 30B-A3B
// architecture, its LM Studio tokenizer (tekken pre-tokenizer, ChatML template) and its Qwen-shaped tool calls.
#include "models/nemotron_h/adapter.hpp"
#include "models/nemotron_h/model.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/log.hpp"
#include "halo/model/flags.hpp"
#include "halo/program/nemotron_forms.hpp"
#include "halo/program/options.hpp"

#include <cstdlib>

namespace halo::models::nemotron_h {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "nemotron_h_moe"; }

    std::string validate(const GgufFile& meta) const override { return validate_meta(meta); }

    model::ModelDesc describe(const GgufFile& meta) const override { return describe_meta(meta); }

    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        if (req.paths.empty()) return {model::Status::Error, "nemotron_h_moe: no model file"};
        if (req.vision) return {model::Status::Error, "nemotron_h_moe: this model is text-only"};
        if (!req.kv.empty() && req.kv != "fp16")
            return {model::Status::Error, "nemotron_h_moe: --kv " + req.kv + " is not supported; use fp16"};
        if (req.spec > 1)
            return {model::Status::Error, "nemotron_h_moe: --spec " + std::to_string(req.spec) +
                                              " is not supported (this model has no drafter)"};
        std::string err;
        out = load_model(req, err);
        if (!out) return {model::Status::Error, err};
        return {};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotron"}; }

    PreTokenizer pretokenizer() const override { return {"tekken", program::tokenizer::pretok_tekken}; }

    model::TokenNames token_names() const override { return program::nemotron_token_names(); }

    program::grammar::ToolForm tool_form() const override { return program::nemotron_tool_form(); }

    const char* model_name() const override { return "Nemotron-Labs-Cascade-3-30B-A3B"; }

    const char* quality_flags() const override { return "--spec 0"; }
    int quality_window() const override { return 1; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (a == "--kv") {
            o.kv = args.next("--kv");
        } else if (a == "--spec") {
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
        } else {
            return false;
        }
        return true;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.spec_given && (o.spec < 0 || o.spec > 1)) {
            halo::log::error("halo nemotron_h_moe", "--spec %d: 0 (off) or 1 (this model has no drafter)", o.spec);
            return 2;
        }
        if (o.spec_given) o.spec = 0;
        if (!o.kv.empty() && o.kv != "fp16") {
            halo::log::error("halo nemotron_h_moe", "--kv %s: fp16 only (the NoPE attention cache is fp16)",
                             o.kv.c_str());
            return 2;
        }
        if (!o.max_context_given) o.max_context = 262144;
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace halo::models::nemotron_h
