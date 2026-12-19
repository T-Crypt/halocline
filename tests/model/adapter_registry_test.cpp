// tests/model/adapter_registry_test.cpp - the adapter registry: lookup by architecture, the replaced guard and DeepSeek
// the deepseek41 cases went with that adapter (Halocline, 2026-11-16). Host only: no model and no runtime are linked.
#include "../core/gguf_fixture.hpp"
#include "halo/model/adapter.hpp"
#include "meta_adapters.hpp"

#include <cstdio>
#include <filesystem>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using namespace halo;
    test::register_meta_adapters();
    check(model::find_adapter("qwen4exp") != nullptr, "the qwen4exp adapter is registered");
    check(model::find_adapter("llama") == nullptr, "an unknown architecture has no adapter");

    const auto dir = std::filesystem::temp_directory_path() / "halo_adapter_registry_test";
    std::filesystem::create_directories(dir);
    using namespace fixture;

    write(dir / "other.gguf", {str("general.architecture", "llama")}, {});
    check(model::check_architecture(GgufFile((dir / "other.gguf").string())).find("no model adapter") != std::string::npos,
          "an unregistered architecture is refused by name");

    write(dir / "qwen.gguf", {str("general.architecture", "qwen4exp")}, {});
    check(model::check_architecture(GgufFile((dir / "qwen.gguf").string())).find("block_count") != std::string::npos,
          "qwen4exp without its keys is refused");

    // the shipped Flash-Next pack's geometry keys (QFN-UD-IQ4_XS-v3.1)
    auto qwen4exp_keys = [](uint64_t layers, uint64_t embd, uint64_t experts, uint64_t used, uint64_t ff,
                            uint64_t heads, uint64_t ssm_v, uint64_t ssm_inner, uint64_t lr) {
        return std::vector<Kv>{str("general.architecture", "qwen4exp"),
                               u32("qwen4exp.block_count", layers),
                               u32("qwen4exp.embedding_length", embd),
                               u32("qwen4exp.expert_count", experts),
                               u32("qwen4exp.expert_used_count", used),
                               u32("qwen4exp.expert_feed_forward_length", ff),
                               u32("qwen4exp.attention.head_count", heads),
                               u32("qwen4exp.attention.head_count_kv", 2),
                               u32("qwen4exp.attention.key_length", 256),
                               u32("qwen4exp.attention.indexer.head_count", 4),
                               u32("qwen4exp.attention.indexer.key_length", 128),
                               u32("qwen4exp.full_attention_interval", 4),
                               u32("qwen4exp.ssm.state_size", 128),
                               u32("qwen4exp.ssm.group_count", 16),
                               u32("qwen4exp.ssm.time_step_rank", ssm_v),
                               u32("qwen4exp.ssm.conv_kernel", 4),
                               u32("qwen4exp.ssm.inner_size", ssm_inner),
                               u32("qwen4exp.hyper_connection.count", 4),
                               u32("qwen4exp.hyper_connection.low_rank", lr)};
    };
    write(dir / "fn.gguf", qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320), {});
    {
        const GgufFile fn((dir / "fn.gguf").string());
        check(model::check_architecture(fn).empty(), "the Flash-Next geometry is accepted");
        const model::ModelDesc d = model::find_adapter("qwen4exp")->describe(fn);
        check(d.n_layers == 48 && d.n_embd == 2560 && d.n_expert == 512 && d.n_expert_used == 10 && d.n_ff_exp == 640,
              "describe reads the Flash-Next geometry from the pack");
        core::ModelGeometry g;
        check(models::qwen4exp::read_geometry(fn, g).empty() && g.ssm_conv_channels == 10240 && g.hc_dim() == 10240,
              "the derived GDN and gated-residual widths match the kernels'");
    }
    write(dir / "pruned.gguf", qwen4exp_keys(48, 2560, 384, 10, 640, 24, 48, 6144, 320), {});
    check(model::check_architecture(GgufFile((dir / "pruned.gguf").string())).empty(),
          "a pruned pack with fewer experts is accepted");

    // the leaked Qwen4-35B-A3B shape on the Qwen3.6-35B-A3B backbone (hc_lr assumed n_embd / 8)
    write(dir / "a3b.gguf", qwen4exp_keys(40, 2048, 256, 8, 512, 16, 32, 4096, 256), {});
    {
        const GgufFile a3b((dir / "a3b.gguf").string());
        const std::string e = model::check_architecture(a3b);
        check(e.empty(), "the A3B shape is accepted (its kernels are done, kA3BKernelsReady)");
        core::ModelGeometry g;
        kernels::Qwen4Shape shape = kernels::Qwen4Shape::FlashNext;
        check(models::qwen4exp::read_geometry(a3b, g).empty() && models::qwen4exp::shape_of(g, shape) &&
                  shape == kernels::Qwen4Shape::A3B,
              "the A3B pack is recognised as the A3B shape");
        const model::ModelDesc d = model::find_adapter("qwen4exp")->describe(a3b);
        check(d.n_layers == 40 && d.n_embd == 2048 && d.n_expert == 256 && d.n_expert_used == 8 && d.n_ff_exp == 512,
              "describe reads the A3B geometry from the pack");
    }
    // the A3B size with another gated-residual rank: refused with the dimensions that differ from the prediction
    write(dir / "a3b_lr.gguf", qwen4exp_keys(40, 2048, 256, 8, 512, 16, 32, 4096, 320), {});
    {
        const std::string e = model::check_architecture(GgufFile((dir / "a3b_lr.gguf").string()));
        check(e.find("not the widths it was predicted with") != std::string::npos &&
                  e.find("hyper_connection.low_rank 320 (kernels: 256)") != std::string::npos,
              "an A3B-sized pack with other widths names each difference");
    }
    write(dir / "odd.gguf", qwen4exp_keys(48, 2560, 512, 10, 640, 32, 48, 6144, 320), {});
    {
        const std::string e = model::check_architecture(GgufFile((dir / "odd.gguf").string()));
        check(e.find("no kernels for") != std::string::npos && e.find("attention.head_count 32") != std::string::npos,
              "another shape is refused with its dimensions");
    }

    // the vocabulary is the pack's token list, not a constant
    {
        std::vector<Kv> kv = qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320);
        std::vector<std::string> tokens(1000);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = "t" + std::to_string(i);
        kv.push_back(str_array("tokenizer.ggml.tokens", tokens));
        write(dir / "fn_vocab.gguf", kv, {});
        const GgufFile fn((dir / "fn_vocab.gguf").string());
        check(model::check_architecture(fn).empty() && model::find_adapter("qwen4exp")->describe(fn).n_vocab == 1000,
              "describe reads n_vocab from the pack's token list");
        check(model::find_adapter("qwen4exp")->describe(GgufFile((dir / "fn.gguf").string())).n_vocab == 0,
              "a pack without a token list states no vocabulary");
    }

    // the predicted Qwen4-27B shape (docs/qwen4-27b.md): dense, no expert keys, feed_forward_length 17408
    auto q27_keys = [](uint64_t lr) {
        return std::vector<Kv>{str("general.architecture", "qwen4exp"),
                               u32("qwen4exp.block_count", 64),
                               u32("qwen4exp.embedding_length", 5120),
                               u32("qwen4exp.feed_forward_length", 17408),
                               u32("qwen4exp.attention.head_count", 24),
                               u32("qwen4exp.attention.head_count_kv", 4),
                               u32("qwen4exp.attention.key_length", 256),
                               u32("qwen4exp.attention.indexer.head_count", 4),
                               u32("qwen4exp.attention.indexer.key_length", 128),
                               u32("qwen4exp.full_attention_interval", 4),
                               u32("qwen4exp.ssm.state_size", 128),
                               u32("qwen4exp.ssm.group_count", 16),
                               u32("qwen4exp.ssm.time_step_rank", 48),
                               u32("qwen4exp.ssm.conv_kernel", 4),
                               u32("qwen4exp.ssm.inner_size", 6144),
                               u32("qwen4exp.hyper_connection.count", 4),
                               u32("qwen4exp.hyper_connection.low_rank", lr)};
    };
    {
        std::vector<Kv> kv = q27_keys(640);
        kv.push_back(str_array("tokenizer.ggml.tokens", std::vector<std::string>(248320, "x")));
        write(dir / "q27.gguf", kv, {});
        const GgufFile q27((dir / "q27.gguf").string());
        core::ModelGeometry g;
        kernels::Qwen4Shape shape = kernels::Qwen4Shape::FlashNext;
        check(models::qwen4exp::read_geometry(q27, g).empty() && g.n_expert == 0 && g.n_expert_used == 0 &&
                  g.n_ff == 17408 && g.n_embd == 5120 && g.n_layers == 64 && g.hc_lr == 640 && g.n_head_kv == 4 &&
                  g.ssm_conv_channels == 10240 && g.hc_dim() == 20480,
              "a 27B pack without expert keys reads as dense, with its FFN width from feed_forward_length");
        check(models::qwen4exp::shape_of(g, shape) && shape == kernels::Qwen4Shape::Q27,
              "the 27B pack is recognised as the Q27 shape");
        const std::string e = model::check_architecture(q27);
#ifdef HALO_Q27_GATE_BUILD
        static_assert(models::qwen4exp::k27BKernelsReady, "HALO_Q27_GATE_BUILD must enable the 27B shape");
        check(e.empty(), "the 27B shape is accepted when HALO_Q27_GATE_BUILD is on");
#else
        static_assert(!models::qwen4exp::k27BKernelsReady, "a normal build keeps k27BKernelsReady false");
        check(e.find("Qwen4-27B shape, whose kernels are not finished yet") != std::string::npos,
              "the 27B shape is refused by name in a normal build");
#endif
        const model::ModelDesc d = model::find_adapter("qwen4exp")->describe(q27);
        check(d.n_layers == 64 && d.n_embd == 5120 && d.n_expert == 0 && d.n_expert_used == 0 && d.n_ff_exp == 0 &&
                  d.n_vocab == 248320,
              "describe reads the 27B geometry and vocabulary from the pack, with no expert width");
    }
    {
        std::vector<Kv> kv = q27_keys(640);
        kv.push_back(u32("qwen4exp.expert_count", 0));
        kv.push_back(u32("qwen4exp.expert_used_count", 0));
        write(dir / "q27_zero.gguf", kv, {});
        core::ModelGeometry g;
        kernels::Qwen4Shape shape = kernels::Qwen4Shape::FlashNext;
        check(models::qwen4exp::read_geometry(GgufFile((dir / "q27_zero.gguf").string()), g).empty() &&
                  models::qwen4exp::shape_of(g, shape) && shape == kernels::Qwen4Shape::Q27,
              "a 27B pack with expert_count 0 is the Q27 shape too");
    }
    {
        std::vector<Kv> kv = q27_keys(640);
        kv.erase(kv.begin() + 3);   // feed_forward_length
        write(dir / "q27_noff.gguf", kv, {});
        check(model::check_architecture(GgufFile((dir / "q27_noff.gguf").string())) ==
                  "missing qwen4exp.feed_forward_length (a pack without routed experts names its FFN width)",
              "a pack without routed experts must name its FFN width");
    }
    {
        std::vector<Kv> kv = q27_keys(640);
        kv.push_back(u32("qwen4exp.expert_used_count", 8));
        write(dir / "q27_used.gguf", kv, {});
        check(model::check_architecture(GgufFile((dir / "q27_used.gguf").string())) == "missing qwen4exp.expert_count",
              "expert_used_count without expert_count is refused");
    }
    {
        write(dir / "q27_lr.gguf", q27_keys(320), {});
        const std::string e = model::check_architecture(GgufFile((dir / "q27_lr.gguf").string()));
        check(e.find("no routed experts but is not the Qwen4-27B shape") != std::string::npos &&
                  e.find("hyper_connection.low_rank 320 (kernels: 640)") != std::string::npos &&
                  e.find("expert_count") == std::string::npos,
              "a dense pack with other widths names each difference from the 27B shape");
    }
    {
        // a Flash-Next-sized pack whose experts were all pruned is not Flash-Next
        std::vector<Kv> kv = qwen4exp_keys(48, 2560, 0, 0, 640, 24, 48, 6144, 320);
        kv.push_back(u32("qwen4exp.feed_forward_length", 640));
        write(dir / "fn_none.gguf", kv, {});
        core::ModelGeometry g;
        kernels::Qwen4Shape shape = kernels::Qwen4Shape::FlashNext;
        check(models::qwen4exp::read_geometry(GgufFile((dir / "fn_none.gguf").string()), g).empty() &&
                  !models::qwen4exp::shape_of(g, shape) &&
                  models::qwen4exp::geometry_diff(g, core::ModelGeometry{}).find("expert_count 0 (kernels: at most 512)") !=
                      std::string::npos,
              "a pack with expert_count 0 is not the Flash-Next shape");
    }

    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
