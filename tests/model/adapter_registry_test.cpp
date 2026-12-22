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
                            uint64_t heads, uint64_t ssm_v, uint64_t ssm_inner, uint64_t lr,
                            uint64_t idx_heads = 4, uint64_t idx_dim = 128) {
        return std::vector<Kv>{str("general.architecture", "qwen4exp"),
                               u32("qwen4exp.block_count", layers),
                               u32("qwen4exp.embedding_length", embd),
                               u32("qwen4exp.expert_count", experts),
                               u32("qwen4exp.expert_used_count", used),
                               u32("qwen4exp.expert_feed_forward_length", ff),
                               u32("qwen4exp.attention.head_count", heads),
                               u32("qwen4exp.attention.head_count_kv", 2),
                               u32("qwen4exp.attention.key_length", 256),
                               u32("qwen4exp.attention.indexer.head_count", idx_heads),
                               u32("qwen4exp.attention.indexer.key_length", idx_dim),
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
    for (bool a3b : {false, true}) {
        const int k = a3b ? 8 : 10;
        const int limit = a3b ? 256 : 512;
        for (int experts : {k - 1, k, limit / 2, limit + 1}) {
            const auto keys = a3b ? qwen4exp_keys(40, 2048, experts, k, 512, 16, 32, 4096, 256)
                                  : qwen4exp_keys(48, 2560, experts, k, 640, 24, 48, 6144, 320);
            write(dir / "width.gguf", keys, {});
            const GgufFile pack((dir / "width.gguf").string());
            const std::string e = model::check_architecture(pack);
            if (experts < k || experts > limit) {
                check(e.find("expert_count " + std::to_string(experts) + " ") != std::string::npos,
                      "reject expert counts outside the routed width and kernel limit");
            } else {
                core::ModelGeometry g;
                check(e.empty() && models::qwen4exp::read_geometry(pack, g).empty() &&
                          models::qwen4exp::is_a3b_shape(g) == a3b,
                      "pruning preserves the model family down to the routed width");
            }
        }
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
    // the 16 x 256 indexer shape: a normal build refuses it by name; the test-only option lifts that shape only
    write(dir / "indexer16x256.gguf", qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320, 16, 256), {});
    {
        const std::string e = model::check_architecture(GgufFile((dir / "indexer16x256.gguf").string()));
#ifdef HALO_TEST_16X256_CHAIN
        check(e.empty(), "the 16 x 256 indexer shape is accepted under HALO_TEST_16X256_CHAIN");
        write(dir / "indexer16x128.gguf", qwen4exp_keys(48, 2560, 512, 10, 640, 24, 48, 6144, 320, 16, 128), {});
        const std::string e2 = model::check_architecture(GgufFile((dir / "indexer16x128.gguf").string()));
        check(e2.find("no kernels for") != std::string::npos &&
                  e2.find("attention.indexer.head_count 16 (kernels: 4)") != std::string::npos,
              "the test-only lift accepts 16 x 256 only, not 16 x 128");
#else
        check(e.find("no kernels for") != std::string::npos &&
                  e.find("attention.indexer.head_count 16 (kernels: 4)") != std::string::npos &&
                  e.find("attention.indexer.key_length 256 (kernels: 128)") != std::string::npos,
              "a normal build refuses the 16 x 256 indexer shape by name");
#endif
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
    check(refused(with(u32("qwen4exp.rope.dimension_count", 128)), "qwen4exp.rope.dimension_count"),
          "a rope dimension count other than 64 is refused by key");
    check(refused(with(arr_u32("qwen4exp.rope.dimension_sections", {16, 8, 8, 0})), "qwen4exp.rope.dimension_sections"),
          "rope sections other than 11/11/10 are refused by key");
    check(refused(with(f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5f)),
                  "qwen4exp.attention.layer_norm_rms_epsilon"),
          "a norm epsilon other than 1e-6 is refused by key");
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
        good.push_back(u32("qwen4exp.rope.dimension_count", 64));
        good.push_back(arr_u32("qwen4exp.rope.dimension_sections", {11, 11, 10, 0}));
        good.push_back(f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f));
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
    {
        // the real A3B pack's optional keys: block_count 40 plus its MTP drafter layer (nextn_predict_layers 1)
        // in the two per-layer arrays; the drafter layer is QSA (compress ratio 4, not recurrent)
        auto arr_u64 = [](const std::string& k, const std::vector<uint64_t>& v) {
            Kv x;
            x.key = k;
            x.type = 9;
            x.elem = 10;
            x.arr = v;
            return x;
        };
        auto a3b_pack = qwen4exp_keys(40, 2048, 256, 8, 512, 16, 32, 4096, 256);
        std::vector<uint64_t> ratios, rec;
        for (int i = 0; i < 40; ++i) {
            const bool qsa = i % 4 == 3;
            ratios.push_back(qsa ? 4 : 0);
            rec.push_back(qsa ? 0 : 1);
        }
        ratios.push_back(4);
        rec.push_back(0);
        a3b_pack.push_back(u32("qwen4exp.nextn_predict_layers", 1));
        a3b_pack.push_back(u32("qwen4exp.attention.indexer.top_k", 2048));
        a3b_pack.push_back(arr_u32("qwen4exp.attention.compress_ratios", ratios));
        a3b_pack.push_back(arr_bool("qwen4exp.attention.recurrent_layers", rec));
        a3b_pack.push_back(arr_u32("qwen4exp.ple.layers", {1}));
        a3b_pack.push_back(u32("qwen4exp.ple.ngram_size", 3));
        a3b_pack.push_back(u32("qwen4exp.ple.heads_per_ngram", 8));
        a3b_pack.push_back(u32("qwen4exp.ple.conv_kernel", 4));
        a3b_pack.push_back(arr_u64("qwen4exp.ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull}));
        a3b_pack.push_back(arr_u64("qwen4exp.ple.head_vocab_sizes",
                                   {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339}));
        a3b_pack.push_back(arr_u64("qwen4exp.ple.head_offsets",
                                   {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                                    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
                                    150002747}));
        write(dir / "opt.gguf", a3b_pack, {});
        check(model::check_architecture(GgufFile((dir / "opt.gguf").string())).empty(),
              "the real A3B key layout with its MTP layer is accepted");
        auto bad_ratio = a3b_pack;
        for (Kv& k : bad_ratio)
            if (k.key == "qwen4exp.attention.compress_ratios") k.arr[40] = 0;
        check(refused(bad_ratio, "qwen4exp.attention.compress_ratios"),
              "an MTP compress ratio that is not the indexer ratio is refused by key");
        auto bad_rec = a3b_pack;
        for (Kv& k : bad_rec)
            if (k.key == "qwen4exp.attention.recurrent_layers") k.arr[40] = 1;
        check(refused(bad_rec, "qwen4exp.attention.recurrent_layers"),
              "a recurrent MTP layer in recurrent_layers is refused by key");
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
        write(dir / "q27_lr.gguf", q27_keys(512), {});
        const std::string e = model::check_architecture(GgufFile((dir / "q27_lr.gguf").string()));
        check(e.find("no routed experts but is not the Qwen4-27B shape") != std::string::npos &&
                  e.find("hyper_connection.low_rank 512 (kernels: 640)") != std::string::npos &&
                  e.find("expert_count") == std::string::npos,
              "a dense pack with other widths names each difference from the 27B shape");
    }
    // every candidate value the public code names is the 27B shape; a value outside them is not
    {
        auto q27_with = [&](uint64_t ff, uint64_t lr, uint64_t heads, uint64_t width) {
            std::vector<Kv> kv = q27_keys(lr);
            for (Kv& k : kv) {
                if (k.key == "qwen4exp.feed_forward_length") k.u = ff;
                if (k.key == "qwen4exp.attention.indexer.head_count") k.u = heads;
                if (k.key == "qwen4exp.attention.indexer.key_length") k.u = width;
            }
            write(dir / "q27_cand.gguf", kv, {});
            const GgufFile f((dir / "q27_cand.gguf").string());
            core::ModelGeometry g;
            kernels::Qwen4Shape shape = kernels::Qwen4Shape::FlashNext;
            const bool read = models::qwen4exp::read_geometry(f, g).empty();
            const bool known = read && models::qwen4exp::shape_of(g, shape) && shape == kernels::Qwen4Shape::Q27;
            if (known && (g.n_ff != (int64_t) ff || g.hc_lr != (int64_t) lr || g.idx_key_dim != (int64_t) width)) return std::string("geometry changed");
            const std::string e = model::check_architecture(f);
#ifdef HALO_Q27_GATE_BUILD
            return known && e.empty() ? std::string() : "refused: " + e;
#else
            return known && e.find("kernels are not finished yet") != std::string::npos ? std::string() : "refused: " + e;
#endif
        };
        for (uint64_t ff : {14336, 17408})
            for (uint64_t lr : {320, 640})
                for (auto [heads, width] : {std::pair<uint64_t, uint64_t>{4, 128}, {16, 256}})
                    check(q27_with(ff, lr, heads, width).empty(), "a candidate 27B shape is recognised");
        check(q27_with(16384, 640, 4, 128).find("feed_forward_length 16384 (kernels: 17408)") != std::string::npos,
              "an FFN width outside the candidates is refused by name");
        for (auto [heads, width] : {std::pair<uint64_t, uint64_t>{4, 256}, {16, 128}})
            check(q27_with(14336, 640, heads, width).find("attention.indexer.") != std::string::npos,
                  "an indexer no kernel is built for is refused by name");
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
                  models::qwen4exp::geometry_diff(g, core::ModelGeometry{}).find("expert_count 0 (kernels: 10 to 512)") !=
                      std::string::npos,
              "a pack with expert_count 0 is not the Flash-Next shape");
    }

    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
