// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "halo/artifact/gguf_reader.hpp"
#include "halo/model/adapter.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/models/qwen4exp/kernels/dims.hpp"

#include <string>

namespace halo::models::qwen4exp {

// The compiled kernels and ModelGeometry's defaults name the same shape.
static_assert(core::ModelGeometry{}.n_embd == halo::kernels::cpu::H, "n_embd: ModelGeometry and geometry.hpp differ");
static_assert(core::ModelGeometry{}.n_ff == halo::kernels::cpu::FF, "n_ff: ModelGeometry and geometry.hpp differ");
static_assert(core::ModelGeometry{}.n_expert == halo::kernels::cpu::NE, "n_expert: ModelGeometry and geometry.hpp differ");
static_assert(core::ModelGeometry{}.n_expert_used == halo::kernels::cpu::K, "K: ModelGeometry and geometry.hpp differ");

// The pack's own geometry, every dimension read from its metadata.  The keys every qwen4exp pack has carried are
// required (block_count first, so a file without its keys is refused by that name); a later key a pack does not carry
// keeps the compiled value.  A pack without routed experts (no expert keys, or expert_count 0: the dense 27B) has
// n_expert and n_expert_used 0 and takes n_ff from feed_forward_length, its dense FFN width, which it must carry.
// Empty on success, else the first missing key.
inline std::string read_geometry(const GgufFile& f, core::ModelGeometry& g) {
    g = core::ModelGeometry{};
    struct Key {
        const char* key;
        int64_t* field;
        bool required;
    };
    const Key keys[] = {
        {"qwen4exp.block_count", &g.n_layers, true},
        {"qwen4exp.embedding_length", &g.n_embd, true},
        {"qwen4exp.attention.head_count", &g.n_head, true},
        {"qwen4exp.attention.head_count_kv", &g.n_head_kv, true},
        {"qwen4exp.full_attention_interval", &g.qsa_interval, false},
        {"qwen4exp.attention.key_length", &g.head_dim, false},
        {"qwen4exp.attention.indexer.head_count", &g.idx_q_heads, false},
        {"qwen4exp.attention.indexer.key_length", &g.idx_key_dim, false},
        {"qwen4exp.ssm.state_size", &g.ssm_state_size, false},
        {"qwen4exp.ssm.group_count", &g.ssm_k_heads, false},
        {"qwen4exp.ssm.time_step_rank", &g.ssm_v_heads, false},
        {"qwen4exp.ssm.conv_kernel", &g.ssm_d_conv, false},
        {"qwen4exp.ssm.inner_size", &g.ssm_value_dim, false},
        {"qwen4exp.hyper_connection.count", &g.hc, false},
        {"qwen4exp.hyper_connection.low_rank", &g.hc_lr, false},
        {"qwen4exp.expert_feed_forward_length", &g.n_ff, false},
    };
    for (const Key& k : keys) {
        const MetaValue* v = f.get(k.key);
        if (v == nullptr || !v->is_num()) {
            if (k.required) return std::string("missing ") + k.key;
            continue;
        }
        *k.field = (int64_t) v->u;
    }
    auto num = [&](const char* key) -> const MetaValue* {
        const MetaValue* v = f.get(key);
        return v != nullptr && v->is_num() ? v : nullptr;
    };
    const MetaValue* experts = num("qwen4exp.expert_count");
    const MetaValue* used = num("qwen4exp.expert_used_count");
    if (experts == nullptr && used != nullptr) return "missing qwen4exp.expert_count";
    if (experts != nullptr && experts->u > 0) {
        if (used == nullptr) return "missing qwen4exp.expert_used_count";
        g.n_expert = (int64_t) experts->u;
        g.n_expert_used = (int64_t) used->u;
    } else {   // no routed experts: one dense FFN per layer
        g.n_expert = 0;
        g.n_expert_used = used != nullptr ? (int64_t) used->u : 0;
        const MetaValue* ff = num("qwen4exp.feed_forward_length");
        if (ff == nullptr) return "missing qwen4exp.feed_forward_length (a pack without routed experts names its FFN width)";
        g.n_ff = (int64_t) ff->u;
    }
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    return {};
}

// The shape the Qwen4-35B-A3B leaks describe (2026-11, unconfirmed; docs/qwen4-a3b.md): the Qwen3.6-35B-A3B backbone
// with Flash-Next's layers.  Its widths are kernels::qwen4exp_dims::A3B's.
inline core::ModelGeometry a3b_geometry() {
    using D = halo::kernels::qwen4exp_dims::A3B;
    core::ModelGeometry g;
    g.n_embd = D::N; g.n_layers = 40; g.hc = D::HC; g.hc_lr = D::LR;
    g.n_expert = D::NE; g.n_expert_used = D::KT; g.n_ff = D::FF;
    g.n_head = D::NH; g.n_head_kv = D::NKV; g.ssm_k_heads = D::HK; g.ssm_v_heads = D::HV; g.ssm_state_size = D::S;
    g.ssm_value_dim = D::S * D::HV;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    return g;
}
inline bool is_a3b_shape(const core::ModelGeometry& g) {
    return g.n_embd == 2048 && g.n_layers == 40 && g.n_expert == 256 && g.n_expert_used == 8;
}

/// Whether every path runs the A3B shape (the port in docs/qwen4-a3b.md).  The main decode and prompt paths do; the
/// A3B drafter's blob layout is still to come, so a pack that carries an MTP layer is refused when the drafter loads.
inline constexpr bool kA3BKernelsReady = true;

// The shape predicted for Qwen4-27B (docs/qwen4-27b.md, 2026-12-06): the Qwen3.8-27B backbone with the Qwen4 layers,
// dense (no routed experts, one SwiGLU per layer at 17,408).  Its widths are kernels::qwen4exp_dims::Q27's.
inline core::ModelGeometry q27_geometry() {
    using D = halo::kernels::qwen4exp_dims::Q27;
    core::ModelGeometry g;
    g.n_embd = D::N; g.n_layers = 64; g.hc = D::HC; g.hc_lr = D::LR;
    g.n_expert = D::NE; g.n_expert_used = D::KT; g.n_ff = D::FF;
    g.n_head = D::NH; g.n_head_kv = D::NKV; g.ssm_k_heads = D::HK; g.ssm_v_heads = D::HV; g.ssm_state_size = D::S;
    g.ssm_value_dim = D::S * D::HV;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    return g;
}
/// A pack without routed experts: the dense line, of which the 27B is the one predicted shape.
inline bool is_dense_shape(const core::ModelGeometry& g) { return g.n_expert == 0; }

/// Whether every path runs the 27B shape.  False until the kernels at 5120 (port plan step 3) and the dense FFN in
/// place of the routed experts exist, so a 27B pack is refused by name when it is opened, before any weight moves.
/// The test-only CMake option HALO_Q27_GATE_BUILD (default OFF) sets it true for a card gate run on a synthetic pack;
/// it is not an environment switch.
#ifdef HALO_Q27_GATE_BUILD
inline constexpr bool k27BKernelsReady = true;
#else
inline constexpr bool k27BKernelsReady = false;
#endif

// Every dimension of `g` that differs from the shape `k`; a pruned pack may carry fewer experts than `k` holds, and a
// shape without routed experts takes none.
inline std::string geometry_diff(const core::ModelGeometry& g, const core::ModelGeometry& k) {
    std::string diff;
    auto cmp = [&](const char* name, int64_t have, int64_t want, bool at_most = false) {
        if (at_most && want > 0 ? (have >= 1 && have <= want) : have == want) return;
        diff += std::string(diff.empty() ? "" : ", ") + name + " " + std::to_string(have) + " (kernels: " +
                (at_most && want > 0 ? "at most " : "") + std::to_string(want) + ")";
    };
    cmp("block_count", g.n_layers, k.n_layers);
    cmp("embedding_length", g.n_embd, k.n_embd);
    cmp("full_attention_interval", g.qsa_interval, k.qsa_interval);
    cmp("expert_count", g.n_expert, k.n_expert, true);
    cmp("expert_used_count", g.n_expert_used, k.n_expert_used);
    cmp(k.n_expert > 0 ? "expert_feed_forward_length" : "feed_forward_length", g.n_ff, k.n_ff);
    cmp("attention.head_count", g.n_head, k.n_head);
    cmp("attention.head_count_kv", g.n_head_kv, k.n_head_kv);
    cmp("attention.key_length", g.head_dim, k.head_dim);
    cmp("attention.indexer.head_count", g.idx_q_heads, k.idx_q_heads);
    cmp("attention.indexer.key_length", g.idx_key_dim, k.idx_key_dim);
    cmp("ssm.state_size", g.ssm_state_size, k.ssm_state_size);
    cmp("ssm.group_count", g.ssm_k_heads, k.ssm_k_heads);
    cmp("ssm.time_step_rank", g.ssm_v_heads, k.ssm_v_heads);
    cmp("ssm.conv_kernel", g.ssm_d_conv, k.ssm_d_conv);
    cmp("ssm.inner_size", g.ssm_value_dim, k.ssm_value_dim);
    cmp("hyper_connection.count", g.hc, k.hc);
    cmp("hyper_connection.low_rank", g.hc_lr, k.hc_lr);
    return diff;
}

/// The compiled shape geometry `g` is, or false when it is neither.
inline bool shape_of(const core::ModelGeometry& g, halo::kernels::Qwen4Shape& out) {
    if (geometry_diff(g, core::ModelGeometry{}).empty()) { out = halo::kernels::Qwen4Shape::FlashNext; return true; }
    if (geometry_diff(g, a3b_geometry()).empty()) { out = halo::kernels::Qwen4Shape::A3B; return true; }
    if (geometry_diff(g, q27_geometry()).empty()) { out = halo::kernels::Qwen4Shape::Q27; return true; }
    return false;
}

// Empty when this build runs geometry `g`, else why not: every dimension that differs from the shape it is closest to.
inline std::string unsupported_geometry(const core::ModelGeometry& g) {
    halo::kernels::Qwen4Shape s;
    if (shape_of(g, s)) {
        if (s == halo::kernels::Qwen4Shape::A3B && !kA3BKernelsReady)
            return "this pack is the Qwen4-35B-A3B shape, whose kernels are not finished yet (docs/qwen4-a3b.md)";
        if (s == halo::kernels::Qwen4Shape::Q27 && !k27BKernelsReady)
            return "this pack is the Qwen4-27B shape, whose kernels are not finished yet (docs/qwen4-27b.md, port plan "
                   "steps 2 and 3: the dense FFN and the kernels at n_embd 5120)";
        return {};
    }
    if (is_a3b_shape(g))
        return "this pack is the Qwen4-35B-A3B shape but not the widths it was predicted with (docs/qwen4-a3b.md): " +
               geometry_diff(g, a3b_geometry());
    if (is_dense_shape(g))
        return "this pack has no routed experts but is not the Qwen4-27B shape it was predicted with "
               "(docs/qwen4-27b.md): " + geometry_diff(g, q27_geometry());
    return "this pack is a qwen4exp shape this build has no kernels for: " + geometry_diff(g, core::ModelGeometry{});
}

inline std::string validate_meta(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    core::ModelGeometry g;
    if (std::string e = read_geometry(f, g); !e.empty()) return e;
    return unsupported_geometry(g);
}

inline model::ModelDesc describe_meta(const GgufFile& f) {
    core::ModelGeometry g;
    read_geometry(f, g);   // a missing key keeps the compiled value; validate_meta refuses such a file first
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = g.n_layers;
    d.n_embd = g.n_embd;
    d.n_expert = g.n_expert;
    d.n_expert_used = g.n_expert_used;
    d.n_ff_exp = g.n_expert > 0 ? g.n_ff : 0;   // a dense pack's n_ff is its FFN, not an expert's width
    // the vocabulary is the token list's length: the converter pads it to the checkpoint's vocab_size (0: not stated)
    if (const MetaValue* t = f.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace halo::models::qwen4exp
