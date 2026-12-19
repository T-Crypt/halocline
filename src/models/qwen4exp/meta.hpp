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

// The pack's own geometry, every dimension read from its metadata.  The six keys every qwen4exp pack has carried are
// required (block_count first, so a file without its keys is refused by that name); a later key a pack does not carry
// keeps the compiled value.  Empty on success, else the first missing key.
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
        {"qwen4exp.expert_count", &g.n_expert, true},
        {"qwen4exp.expert_used_count", &g.n_expert_used, true},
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

// Every dimension of `g` that differs from the shape `k`; a pruned pack may carry fewer experts than `k` holds.
inline std::string geometry_diff(const core::ModelGeometry& g, const core::ModelGeometry& k) {
    std::string diff;
    auto cmp = [&](const char* name, int64_t have, int64_t want, bool at_most = false) {
        if (at_most ? (have >= 1 && have <= want) : have == want) return;
        diff += std::string(diff.empty() ? "" : ", ") + name + " " + std::to_string(have) + " (kernels: " +
                (at_most ? "at most " : "") + std::to_string(want) + ")";
    };
    cmp("block_count", g.n_layers, k.n_layers);
    cmp("embedding_length", g.n_embd, k.n_embd);
    cmp("full_attention_interval", g.qsa_interval, k.qsa_interval);
    cmp("expert_count", g.n_expert, k.n_expert, true);
    cmp("expert_used_count", g.n_expert_used, k.n_expert_used);
    cmp("expert_feed_forward_length", g.n_ff, k.n_ff);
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
    return false;
}

// Empty when this build runs geometry `g`, else why not: every dimension that differs from the shape it is closest to.
inline std::string unsupported_geometry(const core::ModelGeometry& g) {
    halo::kernels::Qwen4Shape s;
    if (shape_of(g, s)) {
        if (s == halo::kernels::Qwen4Shape::A3B && !kA3BKernelsReady)
            return "this pack is the Qwen4-35B-A3B shape, whose kernels are not finished yet (docs/qwen4-a3b.md)";
        return {};
    }
    if (is_a3b_shape(g))
        return "this pack is the Qwen4-35B-A3B shape but not the widths it was predicted with (docs/qwen4-a3b.md): " +
               geometry_diff(g, a3b_geometry());
    return "this pack is a qwen4exp shape this build has no kernels for: " + geometry_diff(g, core::ModelGeometry{});
}

// A Qwen4 pack may carry no PLE module: no `per_layer_token_embd.weight` table and no `blk.*.ple_*`
// tensors.  Then the engine loads the pack and skips layer 1's PLE add.  A table without the tensors, or
// tensors without the table, is a broken pack and refused by name.
inline bool is_ple_tensor_name(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return false;
    size_t p = 4;
    while (p < name.size() && name[p] >= '0' && name[p] <= '9') ++p;
    return p > 4 && name.compare(p, 5, ".ple_") == 0;
}

struct PlePack {
    bool table = false;    // per_layer_token_embd.weight
    bool tensors = false;  // any blk.*.ple_* tensor
};

inline PlePack ple_pack(const GgufFile& g) {
    PlePack p;
    p.table = g.find("per_layer_token_embd.weight") != nullptr;
    for (const TensorInfo& t : g.tensors()) p.tensors = p.tensors || is_ple_tensor_name(t.name);
    return p;
}

inline PlePack ple_pack(const GgufModel& m) {
    PlePack p;
    for (size_t i = 0; i < m.size(); ++i) {
        const PlePack q = ple_pack(m.shard(i));
        p.table = p.table || q.table;
        p.tensors = p.tensors || q.tensors;
    }
    return p;
}

inline std::string check_ple_pack(const PlePack& p, bool& optional) {
    optional = !p.table && !p.tensors;
    if (p.tensors && !p.table) return "has blk.*.ple_* tensors but no per_layer_token_embd.weight";
    if (p.table && !p.tensors) return "has per_layer_token_embd.weight but no blk.*.ple_* tensors";
    return {};
}

// Empty when the pack is consistent, else what is missing.  `optional` is true for a shape without PLE.
inline std::string check_ple_pack(const GgufModel& m, bool& optional) {
    return check_ple_pack(ple_pack(m), optional);
}

inline std::string check_ple_pack(const GgufFile& g, bool& optional) {
    return check_ple_pack(ple_pack(g), optional);
}

// The attention output gate: transformers' Qwen4 config key `output_gate_type`, falling back to
// `hidden_act` when unset (configuration_qwen4_exp.py:192-194).  A GGUF carries `qwen4exp.output_gate_type`
// when the converter knows it, or llama.cpp's generic `qwen4exp.hidden_activation` (LLM_KV_HIDDEN_ACT,
// llama-arch.cpp:266).  No key means the existing packs' sigmoid gate.
inline std::string read_output_gate(const GgufFile& f, std::string& key, std::string& error) {
    key.clear();
    for (const char* candidate : {"qwen4exp.output_gate_type", "qwen4exp.hidden_activation"}) {
        const MetaValue* v = f.get(candidate);
        if (!v) continue;
        key = candidate;
        if (v->type != MetaType::STRING) {
            error = key + " is not a string";
            return {};
        }
        return v->s;
    }
    return "sigmoid";
}

// Empty when this build's sigmoid output gate matches the pack, else why not.
inline std::string validate_output_gate(const GgufFile& f) {
    std::string key, error;
    const std::string gate = read_output_gate(f, key, error);
    if (!error.empty()) return error;
    if (gate == "sigmoid") return {};
    if (gate == "silu")
        return key + " is 'silu'; this build implements the sigmoid output gate only";
    return key + " is '" + gate + "', expected 'sigmoid' or 'silu'";
}

inline std::string validate_meta(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    core::ModelGeometry g;
    if (std::string e = read_geometry(f, g); !e.empty()) return e;
    if (std::string e = unsupported_geometry(g); !e.empty()) return e;
    return validate_output_gate(f);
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
    d.n_ff_exp = g.n_ff;
    d.n_vocab = 248320;
    return d;
}

}  // namespace halo::models::qwen4exp
