// Flash-Next adapter. Decode, prefill and the drafter stay on the engine's own paths (core/verify, prefill,
// mtp); this adapter owns the architecture guard, the geometry and the side-table/tokenizer descriptions.
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/meta.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/start_refusal.hpp"
#include "halo/core/weights.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/models/qwen4exp/decode/native_head.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/models/qwen4exp/decode/verify.hpp"
#include "halo/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "load/helpers.hpp"
#include "halo/program/memory_plan.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/kernels/dec_moe.hpp"
#include "unicode_flags.hpp"
#include "halo/models/qwen4exp/options.hpp"
#include "halo/program/qwen_forms.hpp"

namespace halo::models::qwen4exp {
namespace {

constexpr const char* kPrefix = "qwen4exp.";

class Adapter final : public model::ModelAdapter {
    mutable std::string name_{"Qwen3.8-Flash-Next"};

public:
    const char* arch() const override { return "qwen4exp"; }

    std::string validate(const GgufFile& g) const override {
        core::ModelGeometry geom;
        if (read_geometry(g, geom).empty())
            name_ = is_a3b_shape(geom) ? "Qwen4-35B-A3B" : is_dense_shape(geom) ? "Qwen4-27B" : "Qwen3.8-Flash-Next";
        return halo::core::refuse_settings(validate_meta(g));
    }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    model::Result load(const model::LoadRequest&, std::unique_ptr<model::LoadedModel>&) const override {
        return {model::Status::NotImplemented, "Flash-Next runs its own start"};
    }

    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        return run_engine(static_cast<Options&>(o), cards);
    }

    // pinned tiers; without --resident-experts a pack larger than free RAM is refused
    const char* quality_flags() const override { return "--spec 5 --adapt-swaps 0 --resident-experts"; }
    int quality_window() const override { return 0; }

    const char* model_name() const override { return name_.c_str(); }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        return {{model::SideTableSpec::Kind::Ple, "per_layer_token_embd.weight", 0, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }

    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }

    model::TokenNames token_names() const override { return program::qwen_token_names(); }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        return qwen4exp::parse_flag(name, args, static_cast<Options&>(o), code);
    }
    // --gpu-plan's memory section: the start's sizing from the pack's meta and index sections alone (the dense index
    // table, the experts layout text, the hc8 table and the GGUF view's tensor table; no weight byte is read and no
    // device is opened).  Sections: weights by section (dense, head, drafter, hc8), the session at the asked context
    // (KV cache and recurrent state), the expert cache the free VRAM leaves after those, the hit-path scratch, the
    // 96 MiB the planner keeps for a server's verify windows, and the reserve.
    bool plan_memory(const program::CommonOptions& co, const std::string& path, uint64_t free_bytes,
                     program::MemoryProfile& out, std::string& err) const override {
        core::ModelFile file;
        if (!file.open(path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) return false;
        core::ModelSources srcs;
        core::model_sources(file, srcs);
        if (srcs.dense.empty() || srcs.dense_index.empty() || srcs.experts.empty() || srcs.experts_layout.empty() ||
            srcs.hc8.empty()) {
            err = path + " lacks the dense, dense.index, experts, experts.layout or hc8 section";
            return false;
        }
        core::ModelGeometry g;
        bool ple_optional = false;
        {
            const GgufFile meta(path);   // register_gguf_view answers with meta.gguf_kv
            if (std::string e = read_geometry(meta, g); !e.empty()) { err = e; return false; }
            if (std::string e = check_ple_pack(meta, ple_optional); !e.empty()) { err = e; return false; }
        }
        const core::PackFiles pf = core::PackFiles::from(srcs);
        uint64_t dense_bytes = 0, head_bytes = 0, mtp_bytes = 0;
        if (!core::WeightTable::pool_bytes(pf, dense_bytes, err, nullptr)) return false;
        if (!core::NativeHead::plan_bytes({path}, head_bytes, err)) return false;
        const bool draft = planned_spec(co) >= 2 && !srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() &&
                           !srcs.mtp_experts.empty();
        if (draft && !core::MtpDrafter::plan_bytes(core::MtpFiles::from(srcs, co.draft_vocab), g, mtp_bytes, err)) return false;
        std::set<std::string> index_names;
        generate::for_each_index_name(pf.index, [&](const std::string& n) { index_names.insert(n); });
        const uint64_t hc8_bytes = core::Verifier::hc8_plan_bytes([&](const std::string& n) { return index_names.count(n) > 0; }, g);
        // the experts' layout text (a small section): the largest blob and the total over all layers
        std::vector<uint8_t> text;
        if (!core::read_range(srcs.experts_layout, text, err) ||
            !halo::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), g.n_layers, g.n_expert, err,
                                                         g.n_embd, g.n_ff)) return false;
        const uint64_t blob = halo::kernels::cpu::expert_layout().max_blob;
        const int64_t K = g.n_expert_used;
        out = {};
        out.arch = arch();
        out.model = model_name();
        out.kv_format = co.kv;
        out.context = co.max_context;
        out.weights = {{"dense", dense_bytes}, {"head", head_bytes}, {"drafter", mtp_bytes}, {"hc8", hc8_bytes}};
        out.kv = core::session_bytes(g, co.max_context, K, 0, -1, ple_optional);   // KV cache and recurrent state of one session
        out.sparse = true;
        out.experts_total = g.n_layers * g.n_expert;
        out.expert_blob = blob;
        out.scratch = halo::kernels::moe_hit_grouped_scratch_bytes(K, g.n_embd, g.n_ff);
        out.capture = 96ull << 20;   // layer_plan's kWindowMib: a server's verify windows, allocated after the cache
        out.reserve = (uint64_t) std::max(co.vram_reserve_mib, 0) << 20;
        uint64_t fixed = out.kv + out.scratch + out.capture + out.reserve;
        for (const auto& w : out.weights) fixed += w.bytes;
        const int64_t slots = free_bytes > fixed && blob > 0 ? (int64_t) ((free_bytes - fixed) / blob) : 0;
        out.expert_slots = slots;
        out.expert_cache = (uint64_t) slots * blob;
        out.free_bytes = free_bytes;
        return true;
    }

    // the pack's drafter runs in windows of 8 unless --spec says otherwise (resolve_model_options)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        core::ModelFile file;
        std::string err;
        if (o.model.empty() || !file.open(o.model, err)) return 0;
        core::ModelSources srcs;
        core::model_sources(file, srcs);
        // a sparse pack's drafter carries mtp/experts; a dense pack's (the 27B) does not (it has no experts section)
        const bool drafter = !srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() &&
                             (!srcs.mtp_experts.empty() || srcs.experts.empty());
        return drafter ? 8 : 0;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        return qwen4exp::finish_flags(static_cast<Options&>(o));
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace halo::models::qwen4exp
