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
    // output gate: sigmoid is the compiled gate; silu is refused by the key that names it
    {
        auto with_gate = [&](const char* key, const char* gate) {
            auto v = qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320);
            v.push_back(str(key, gate));
            return v;
        };
        write(dir / "gate_sigmoid.gguf", with_gate("qwen4exp.output_gate_type", "sigmoid"), {});
        check(model::check_architecture(GgufFile((dir / "gate_sigmoid.gguf").string())).empty(),
              "a pack with output_gate_type sigmoid is accepted");
        write(dir / "gate_silu.gguf", with_gate("qwen4exp.output_gate_type", "silu"), {});
        {
            const std::string e = model::check_architecture(GgufFile((dir / "gate_silu.gguf").string()));
            check(e.find("qwen4exp.output_gate_type") != std::string::npos && e.find("silu") != std::string::npos,
                  "output_gate_type silu is refused by key name");
        }
        write(dir / "gate_fallback.gguf", with_gate("qwen4exp.hidden_activation", "silu"), {});
        {
            const std::string e = model::check_architecture(GgufFile((dir / "gate_fallback.gguf").string()));
            check(e.find("qwen4exp.hidden_activation") != std::string::npos && e.find("silu") != std::string::npos,
                  "hidden_activation silu is refused by key name");
        }
        {
            auto v = with_gate("qwen4exp.output_gate_type", "sigmoid");
            v.push_back(str("qwen4exp.hidden_activation", "silu"));
            write(dir / "gate_override.gguf", v, {});
            check(model::check_architecture(GgufFile((dir / "gate_override.gguf").string())).empty(),
                  "output_gate_type takes precedence over hidden_activation");
        }
        write(dir / "gate_other.gguf", with_gate("qwen4exp.output_gate_type", "gelu"), {});
        {
            const std::string e = model::check_architecture(GgufFile((dir / "gate_other.gguf").string()));
            check(e.find("qwen4exp.output_gate_type") != std::string::npos && e.find("gelu") != std::string::npos,
                  "an unknown output_gate_type is refused by value");
        }
    }
    // optional PLE: no table and no blk.*.ple_* tensors is a valid pack; a lone half is refused by name
    {
        auto ple_pack = [&](std::vector<Tensor> extra) {
            write(dir / "ple.gguf", qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320), extra);
            const GgufModel m({(dir / "ple.gguf").string()});
            bool optional = false;
            const std::string e = models::qwen4exp::check_ple_pack(m, optional);
            return std::make_pair(e, optional);
        };
        auto [e0, optional0] = ple_pack({});
        check(e0.empty() && optional0, "a pack without PLE is accepted as optional");
        auto [e1, optional1] = ple_pack({{"blk.1.ple_key.weight", {1}, 0, 1}});
        check(!optional1 && e1.find("blk.*.ple_*") != std::string::npos &&
                  e1.find("per_layer_token_embd.weight") != std::string::npos,
              "PLE tensors without the table are refused by name");
        auto [e2, optional2] = ple_pack({{"per_layer_token_embd.weight", {1}, 0, 1}});
        check(!optional2 && e2.find("per_layer_token_embd.weight") != std::string::npos,
              "the PLE table without its tensors is refused by name");
        auto [e3, optional3] = ple_pack({{"per_layer_token_embd.weight", {1}, 0, 1},
                                        {"blk.1.ple_key.weight", {1}, 0, 1},
                                        {"blk.1.ple_value.weight", {1}, 0, 1}});
        check(e3.empty() && !optional3, "a pack with the table and PLE tensors enables the PLE");
        check(models::qwen4exp::is_ple_tensor_name("blk.27.ple_conv1d.weight") &&
                  !models::qwen4exp::is_ple_tensor_name("blk.1.pleasure.weight") &&
                  !models::qwen4exp::is_ple_tensor_name("blk.ple_key.weight") &&
                  !models::qwen4exp::is_ple_tensor_name("per_layer_token_embd.weight"),
              "only blk.<layer>.ple_* names count as PLE tensors");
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

    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
