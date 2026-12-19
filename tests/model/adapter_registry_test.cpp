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

    // The optional Qwen4 keys llama.cpp writes: absent takes the compiled value, the compiled value passes, and
    // any other value is refused by its own key before the shape check.
    const auto flash = qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320);
    auto with = [&](Kv kv) {
        auto v = flash;
        v.push_back(std::move(kv));
        return v;
    };
    auto refused = [&](const std::vector<Kv>& kv, const char* key) {
        write(dir / "opt.gguf", kv, {});
        const std::string e = model::check_architecture(GgufFile((dir / "opt.gguf").string()));
        return e.find(key) != std::string::npos && e.find("this build runs") != std::string::npos;
    };
    check(refused(with(u32("qwen4exp.attention.indexer.top_k", 1024)), "qwen4exp.attention.indexer.top_k"),
          "a 1024 indexer top_k is refused by key");
    check(refused(with(u32("qwen4exp.attention.indexer.block_size", 8)), "qwen4exp.attention.indexer.block_size"),
          "an indexer block_size other than 4 is refused by key");
    check(refused(with(u32("qwen4exp.attention.indexer.local_blocks", 4)), "qwen4exp.attention.indexer.local_blocks"),
          "indexer local_blocks other than zero is refused by key");
    check(refused(with(u32("qwen4exp.attention.indexer.kpool", 8)), "qwen4exp.attention.indexer.kpool"),
          "indexer kpool other than 4 is refused by key");
    check(refused(with(boolean("qwen4exp.attention.indexer.kpool_select_tail", false)),
                  "qwen4exp.attention.indexer.kpool_select_tail"),
          "disabled indexer kpool_select_tail is refused by key");
    check(refused(with(i32("qwen4exp.attention.indexer.candidate_source_layer", 2)),
                  "qwen4exp.attention.indexer.candidate_source_layer"),
          "candidate_source_layer other than -1 is refused by key");
    check(refused(with(u32("qwen4exp.attention.indexer.candidate_top_k_blocks", 512)),
                  "qwen4exp.attention.indexer.candidate_top_k_blocks"),
          "candidate_top_k_blocks other than zero is refused by key");
    check(refused(with(u32("qwen4exp.attention.indexer.candidate_block_size", 32)),
                  "qwen4exp.attention.indexer.candidate_block_size"),
          "candidate_block_size other than zero is refused by key");
    check(refused(with(u32("qwen4exp.hyper_connection.sinkhorn_iterations", 3)),
                  "qwen4exp.hyper_connection.sinkhorn_iterations"),
          "hyper_connection.sinkhorn_iterations other than zero is refused by key");
    check(refused(with(f32("qwen4exp.hyper_connection.epsilon", 0.5f)), "qwen4exp.hyper_connection.epsilon"),
          "hyper_connection.epsilon other than 0 or 1e-6 is refused by key");
    check(refused(with(f32("qwen4exp.hyper_connection.magnitude", 1.5f)), "qwen4exp.hyper_connection.magnitude"),
          "hyper_connection.magnitude other than 0 or 2 is refused by key");
    check(refused(with(boolean("qwen4exp.hyper_connection.single_pass", true)),
                  "qwen4exp.hyper_connection.single_pass"),
          "hyper_connection.single_pass is refused by key");
    check(refused(with(arr_u32("qwen4exp.attention.types", {0, 1, 0, 0})), "qwen4exp.attention.types"),
          "a wrong indexer types array is refused by key");
    check(refused(with(arr_u32("qwen4exp.attention.indexer.source_layers", {0, 1})),
                  "qwen4exp.attention.indexer.source_layers"),
          "a wrong indexer source_layers array is refused by key");
    check(refused(with(arr_u32("qwen4exp.attention.compress_ratios", {4})), "qwen4exp.attention.compress_ratios"),
          "a wrong compress_ratios array is refused by key");
    check(refused(with(arr_bool("qwen4exp.attention.recurrent_layers", {1, 1})),
                  "qwen4exp.attention.recurrent_layers"),
          "a wrong recurrent_layers array is refused by key");
    check(refused(with(u32("qwen4exp.ple.ngram_size", 4)), "qwen4exp.ple.ngram_size"),
          "a PLE n-gram size other than 3 is refused by key");
    check(refused(with(u32("qwen4exp.ple.heads_per_ngram", 4)), "qwen4exp.ple.heads_per_ngram"),
          "a PLE heads_per_ngram other than 8 is refused by key");
    check(refused(with(u32("qwen4exp.ple.conv_kernel", 3)), "qwen4exp.ple.conv_kernel"),
          "a PLE conv_kernel other than 4 is refused by key");
    check(refused(with(arr_u32("qwen4exp.ple.layers", {0})), "qwen4exp.ple.layers"),
          "a PLE layer other than 1 is refused by key");
    check(refused(with(arr_u32("qwen4exp.ple.layer_multipliers", {1, 2})),
                  "qwen4exp.ple.layer_multipliers"),
          "a PLE layer_multipliers array of another length is refused by key");
    check(refused(with(arr_u32("qwen4exp.ple.head_vocab_sizes", {10, 10})), "qwen4exp.ple.head_vocab_sizes"),
          "a PLE head_vocab_sizes array of another length is refused by key");
    check(refused(with(arr_u32("qwen4exp.ple.head_offsets", {0, 1})), "qwen4exp.ple.head_offsets"),
          "a PLE head_offsets array of another length is refused by key");
    {
        std::vector<uint64_t> sizes(16, 10), offsets(16);
        for (size_t i = 1; i < offsets.size(); ++i) offsets[i] = offsets[i - 1] + 10;
        auto bad = with(arr_u32("qwen4exp.ple.head_vocab_sizes", sizes));
        bad.push_back(arr_u32("qwen4exp.ple.head_offsets", offsets));
        check(!refused(bad, "qwen4exp.ple.head_offsets") &&
                  model::check_architecture(GgufFile((dir / "opt.gguf").string())).empty(),
              "a PLE vocab/offset pair that adds up is accepted");
        offsets[3] = 99;
        bad.pop_back();
        bad.push_back(arr_u32("qwen4exp.ple.head_offsets", offsets));
        check(refused(bad, "qwen4exp.ple.head_offsets"), "PLE head_offsets that are not a running sum are refused by key");
    }
    {
        auto good = with(u32("qwen4exp.attention.indexer.top_k", 2048));
        good.push_back(u32("qwen4exp.attention.indexer.block_size", 4));
        good.push_back(boolean("qwen4exp.attention.indexer.kpool_select_tail", true));
        good.push_back(f32("qwen4exp.hyper_connection.epsilon", 1e-6f));
        good.push_back(f32("qwen4exp.hyper_connection.magnitude", 2.0f));
        std::vector<uint64_t> types(48, 0), rec(48, 1), ratios(48, 0);
        for (size_t i = 3; i < 48; i += 4) { rec[i] = 0; ratios[i] = 4; }
        good.push_back(arr_u32("qwen4exp.attention.types", types));
        good.push_back(arr_u32("qwen4exp.attention.compress_ratios", ratios));
        good.push_back(arr_bool("qwen4exp.attention.recurrent_layers", rec));
        good.push_back(u32("qwen4exp.ple.ngram_size", 3));
        good.push_back(u32("qwen4exp.ple.heads_per_ngram", 8));
        good.push_back(u32("qwen4exp.ple.conv_kernel", 4));
        good.push_back(arr_u32("qwen4exp.ple.layers", {1}));
        good.push_back(arr_u32("qwen4exp.ple.layer_multipliers", {3, 5, 7}));
        write(dir / "opt.gguf", good, {});
        const std::string e = model::check_architecture(GgufFile((dir / "opt.gguf").string()));
        check(e.empty(), "the compiled optional-key values are accepted");
    }

    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
