// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "halo/artifact/gguf_reader.hpp"
#include "halo/model/adapter.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/models/qwen4exp/kernels/dims.hpp"
#include "halo/models/qwen4exp/kernels/ngram.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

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
    // Pruning changes the expert count, not the family or its routing width.
    return g.n_embd == 2048 && g.n_layers == 40 && g.n_expert_used == 8;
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
/// The 27B shape `g` is held against.  No config is public, so the FFN width, the hyper-connection rank and the indexer
/// each take every value the public code names (docs/qwen4-27b.md): a candidate value of `g` stays, any other value
/// falls back to the predicted one and shows up as a difference.  The runtime reads all four from the pack.
inline core::ModelGeometry q27_candidate(const core::ModelGeometry& g) {
    core::ModelGeometry k = q27_geometry();
    if (g.n_ff == 14336) k.n_ff = g.n_ff;
    if (g.hc_lr == 320) k.hc_lr = g.hc_lr;
    if (g.idx_q_heads == 16 && g.idx_key_dim == 256) { k.idx_q_heads = 16; k.idx_key_dim = 256; }
    return k;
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
    auto cmp = [&](const char* name, int64_t have, int64_t want, int64_t minimum = 0) {
        if (minimum ? (have >= minimum && have <= want) : have == want) return;
        diff += std::string(diff.empty() ? "" : ", ") + name + " " + std::to_string(have) + " (kernels: " +
                (minimum ? std::to_string(minimum) + " to " : "") + std::to_string(want) + ")";
    };
    cmp("block_count", g.n_layers, k.n_layers);
    cmp("embedding_length", g.n_embd, k.n_embd);
    cmp("full_attention_interval", g.qsa_interval, k.qsa_interval);
    cmp("expert_count", g.n_expert, k.n_expert, k.n_expert_used);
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


/// Flash-Next with its indexer widened to 16 query heads of 256 dims, nothing else changed.  The production
/// build refuses this shape by name; HALO_TEST_16X256_CHAIN lifts that refusal for the synthetic pack run.
inline core::ModelGeometry indexer16x256_geometry() {
    core::ModelGeometry g;
    g.idx_q_heads = 16;
    g.idx_key_dim = 256;
    return g;
}
inline bool is_16x256_indexer_shape(const core::ModelGeometry& g) {
    return geometry_diff(g, indexer16x256_geometry()).empty();
}

/// The compiled shape geometry `g` is, or false when it is neither.
inline bool shape_of(const core::ModelGeometry& g, halo::kernels::Qwen4Shape& out) {
    if (geometry_diff(g, core::ModelGeometry{}).empty()) { out = halo::kernels::Qwen4Shape::FlashNext; return true; }
#ifdef HALO_TEST_16X256_CHAIN
    if (is_16x256_indexer_shape(g)) { out = halo::kernels::Qwen4Shape::FlashNext; return true; }
#endif
    if (geometry_diff(g, a3b_geometry()).empty()) { out = halo::kernels::Qwen4Shape::A3B; return true; }
    if (geometry_diff(g, q27_candidate(g)).empty()) { out = halo::kernels::Qwen4Shape::Q27; return true; }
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
               "(docs/qwen4-27b.md): " + geometry_diff(g, q27_candidate(g));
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


// Every optional Qwen4 key llama.cpp writes is checked against the compiled value it would otherwise be read as.
// Absent keys take the compiled default; a present key that differs is refused by its own name before any weight moves.
inline std::string validate_optional_keys(const GgufFile& f, const core::ModelGeometry& g) {
    auto fail = [](const char* key, const std::string& have, const std::string& want) {
        return std::string(key) + " is " + have + "; this build runs " + want;
    };
    auto exact = [&](const char* key, int64_t want) -> std::string {
        const MetaValue* v = f.get(key);
        if (v == nullptr) return {};
        if (!v->is_num()) return fail(key, "not a number", std::to_string(want));
        const MetaValue* k = v;
        if (k->type == MetaType::F32 || k->type == MetaType::F64) {
            if ((double) k->f != (double) want)
                return fail(key, std::to_string(k->f), std::to_string(want));
        } else if ((int64_t) k->u != want) {
            return fail(key, std::to_string((int64_t) k->u), std::to_string(want));
        }
        return {};
    };
    auto number_is = [&](const char* key, double want, const char* want_text) -> std::string {
        const MetaValue* v = f.get(key);
        if (v == nullptr) return {};
        if (!v->is_num()) return fail(key, "not a number", want_text);
        if ((double) v->num() != want) return fail(key, std::to_string(v->num()), want_text);
        return {};
    };
    auto boolean = [&](const char* key, bool want) -> std::string {
        const MetaValue* v = f.get(key);
        if (v == nullptr) return {};
        if (!v->is_num() && v->type != MetaType::BOOL) return fail(key, "not a boolean", want ? "true" : "false");
        if (((v->u != 0) ? true : false) != want) return fail(key, v->u ? "true" : "false", want ? "true" : "false");
        return {};
    };
    // The kernels rotate 64 values of a head in the 11/11/10 sections and normalize with 1e-6.  No other key shows a
    // pack that wants something else: it would load and answer wrong.
    if (std::string e = exact("qwen4exp.rope.dimension_count", halo::kernels::qsa_real_shapes().n_rot); !e.empty()) return e;
    if (const MetaValue* v = f.get("qwen4exp.rope.dimension_sections"); v != nullptr) {
        const uint64_t want[] = {11, 11, 10, 0};
        bool same = v->type == MetaType::ARRAY && v->count >= 3 && v->count <= 4 && v->items.size() == v->count;
        for (size_t i = 0; same && i < v->items.size(); ++i) same = v->items[i].u == want[i];
        if (!same) return fail("qwen4exp.rope.dimension_sections", "another split", "11, 11, 10, 0");
    }
    if (const MetaValue* v = f.get("qwen4exp.attention.layer_norm_rms_epsilon");
        v != nullptr && !(v->is_num() && std::fabs((double) v->num() - 1e-6) < 1e-9))
        return fail("qwen4exp.attention.layer_norm_rms_epsilon",
                    v->is_num() ? std::to_string((double) v->num()) : "not a number", "1e-6");
    const int64_t top_k = halo::kernels::qsa_real_shapes().idx_top_k;
    const int64_t block = halo::kernels::qsa_real_shapes().idx_block;
    if (std::string e = exact("qwen4exp.attention.indexer.top_k", top_k); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.attention.indexer.block_size", block); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.attention.indexer.local_blocks", 0); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.attention.indexer.kpool", block); !e.empty()) return e;
    if (std::string e = boolean("qwen4exp.attention.indexer.kpool_select_tail", true); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.attention.indexer.candidate_source_layer", -1); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.attention.indexer.candidate_top_k_blocks", 0); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.attention.indexer.candidate_block_size", 0); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.hyper_connection.sinkhorn_iterations", 0); !e.empty()) return e;
    if (std::string e = number_is("qwen4exp.hyper_connection.epsilon", 0.0, "0 or 1e-6"); !e.empty()) {
        if (const MetaValue* v = f.get("qwen4exp.hyper_connection.epsilon");
            !(v && v->is_num() && (double) v->num() == (double) halo::kernels::NG_RMS_EPS))
            return e;
    }
    if (std::string e = number_is("qwen4exp.hyper_connection.magnitude", 0.0, "0 or 2"); !e.empty()) {
        if (const MetaValue* v = f.get("qwen4exp.hyper_connection.magnitude");
            !(v && v->is_num() && (double) v->num() == 2.0))
            return e;
    }
    if (std::string e = boolean("qwen4exp.hyper_connection.single_pass", false); !e.empty()) return e;
    // A source GGUF counts its MTP drafter layer in block_count and appends it to the per-layer arrays; the converter
    // lowers block_count to the main layers and leaves nextn_predict_layers and those arrays as the source wrote them.
    // The build's one drafter layer is QSA (dense attention over its window), so its entries are the QSA pattern.
    const int64_t n_layers = std::max<int64_t>(g.n_layers, 0);
    int64_t nextn = 0;
    if (const MetaValue* v = f.get("qwen4exp.nextn_predict_layers"); v != nullptr) {
        if (!v->is_num() || v->type == MetaType::F32 || v->type == MetaType::F64 || v->type == MetaType::BOOL ||
            (int64_t) v->u < 0 || (int64_t) v->u > 1)
            return fail("qwen4exp.nextn_predict_layers",
                        v->is_num() ? std::to_string((int64_t) v->num()) : "not a number", "0 or 1 drafter layer");
        nextn = (int64_t) v->u;
    }
    const uint64_t n_main = (uint64_t) n_layers;
    auto layer_array = [&](const MetaValue* v) {
        return v->type == MetaType::ARRAY && v->count <= v->items.size() &&
               (v->count == n_main || (nextn > 0 && v->count == n_main + (uint64_t) nextn));
    };
    // per-layer lists must match the one attention interval the pack states
    const int64_t interval = g.qsa_interval > 0 ? g.qsa_interval : 4;
    auto is_qsa_layer = [&](uint64_t i) {
        if (i >= n_main) return true;   // the MTP drafter layer
        return interval > 0 && (int64_t) ((i + 1) % (uint64_t) interval) == 0;
    };
    if (const MetaValue* v = f.get("qwen4exp.attention.types"); v != nullptr) {
        auto bad = [&](const std::string& have) { return fail("qwen4exp.attention.types", have, "0 or the QSA layer pattern"); };
        if (v->is_num()) {
            if ((int64_t) v->u != 0) return bad(std::to_string((int64_t) v->u));
        } else if (layer_array(v)) {
            bool zero = true, qsa = true;
            for (uint64_t i = 0; i < v->count; ++i) {
                const uint64_t x = v->items[(size_t) i].u;
                zero = zero && x == 0;
                qsa = qsa && ((x != 0) == is_qsa_layer(i));
            }
            if (!zero && !qsa) return bad("an array that is neither all zero nor the QSA layer pattern");
        } else {
            return bad("an array not of block_count entries");
        }
    }
    if (const MetaValue* v = f.get("qwen4exp.attention.indexer.source_layers"); v != nullptr) {
        if (v->type != MetaType::ARRAY) return fail("qwen4exp.attention.indexer.source_layers", "not an array", "QSA layers or all layers");
        if (v->count == 0) return {};   // no shared indexer layers: every QSA layer owns its keys
        bool all = layer_array(v);
        bool qsa = all;
        for (uint64_t i = 0; i < v->count && all; ++i) {
            const uint64_t x = v->items[(size_t) i].u;
            all = all && x == i;
            qsa = qsa && x == i && is_qsa_layer(i);
        }
        if (!qsa && !all) return fail("qwen4exp.attention.indexer.source_layers", "not this model's own layer list", "QSA layers or all layers");
    }
    // the compress ratio is the indexer's pooling width (`idx_block`), not the QSA layer interval: both are 4 today.
    if (const MetaValue* v = f.get("qwen4exp.attention.compress_ratios"); v != nullptr) {
        if (!layer_array(v))
            return fail("qwen4exp.attention.compress_ratios", "not a block_count array",
                        std::to_string(block) + " on QSA layers and 0 on GDN layers");
        for (uint64_t i = 0; i < v->count; ++i) {
            const uint64_t want = is_qsa_layer(i) ? (uint64_t) block : 0;
            if (v->items[(size_t) i].u != want)
                return fail("qwen4exp.attention.compress_ratios", "entry " + std::to_string(i), std::to_string(want));
        }
    }
    if (const MetaValue* v = f.get("qwen4exp.attention.recurrent_layers"); v != nullptr) {
        if (!layer_array(v))
            return fail("qwen4exp.attention.recurrent_layers", "not a block_count array", "true on GDN layers and false on QSA layers");
        for (uint64_t i = 0; i < v->count; ++i) {
            const bool want = !is_qsa_layer(i);
            if ((v->items[(size_t) i].u != 0) != want)
                return fail("qwen4exp.attention.recurrent_layers", "entry " + std::to_string(i), want ? "true" : "false");
        }
    }
    // PLE structure: one head set of 16 at layer 1; the hash constants and vocabularies themselves are read from the
    // pack, so only their lengths and the compiled n-gram shape are checked here.
    if (const MetaValue* v = f.get("qwen4exp.ple.layers"); v != nullptr) {
        if (v->type != MetaType::ARRAY || v->count != 1 || v->items.empty() || v->items[0].u != 1)
            return fail("qwen4exp.ple.layers", "not [1]", "[1]");
    }
    if (std::string e = exact("qwen4exp.ple.ngram_size", halo::kernels::NGRAM_SIZE); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.ple.heads_per_ngram", halo::kernels::HEADS_PER_NGRAM); !e.empty()) return e;
    if (std::string e = exact("qwen4exp.ple.conv_kernel", halo::kernels::PLE_CONV_KERNEL); !e.empty()) return e;
    auto ple_array = [&](const char* key, uint64_t n) -> std::string {
        const MetaValue* v = f.get(key);
        if (v == nullptr) return {};
        if (v->type != MetaType::ARRAY || v->count != n || v->items.size() != n)
            return fail(key, "not " + std::to_string(n) + " entries", std::to_string(n) + " entries");
        return {};
    };
    if (std::string e = ple_array("qwen4exp.ple.layer_multipliers", halo::kernels::NGRAM_SIZE); !e.empty()) return e;
    if (std::string e = ple_array("qwen4exp.ple.head_vocab_sizes", halo::kernels::PLE_N_HEADS); !e.empty()) return e;
    if (std::string e = ple_array("qwen4exp.ple.head_offsets", halo::kernels::PLE_N_HEADS); !e.empty()) return e;
    if (const MetaValue* v = f.get("qwen4exp.ple.head_offsets"); v != nullptr) {
        const MetaValue* sz = f.get("qwen4exp.ple.head_vocab_sizes");
        if (sz != nullptr) {
            uint64_t at = 0;
            for (size_t i = 0; i < v->items.size() && i < sz->items.size(); ++i) {
                if (v->items[i].u != at)
                    return fail("qwen4exp.ple.head_offsets", "entry " + std::to_string(i), std::to_string(at));
                at += sz->items[i].u;
            }
        }
    }
    return {};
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
    if (std::string e = validate_optional_keys(f, g); !e.empty()) return e;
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
    d.n_ff_exp = g.n_expert > 0 ? g.n_ff : 0;   // a dense pack's n_ff is its FFN, not an expert's width
    // the vocabulary is the token list's length: the converter pads it to the checkpoint's vocab_size (0: not stated)
    if (const MetaValue* t = f.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace halo::models::qwen4exp
