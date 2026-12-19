// src/models/nemotron_h/model.cpp - NemotronH-MoE (NVIDIA Nemotron-Cascade-3 30B-A3B) on one Ada card.
//
// Weights stay in the pack's GGUF bytes, resident in VRAM; the products run on the engine's MMQ (prompt chunks and
// grouped routed experts) and native mmvq (1..5-row windows), and the model's own kernels do the Mamba2 conv/scan/group
// norm, the 6 NoPE GQA layers, the router and the ReLU^2 MoE combine. One pack shape is supported: the Cascade 30B-A3B
// configuration (52 layers: 23 Mamba, 6 attention, 23 MoE; hidden 2688; 128 experts top-6 plus one shared).
#include "models/nemotron_h/model.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/checkpoint_regions.hpp"
#include "halo/core/model_file.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/dequant_bf16.hpp"
#include "halo/kernels/dense_ops.hpp"
#include "halo/kernels/elementwise.hpp"
#include "halo/kernels/f16_bits.hpp"
#include "halo/kernels/logprobs.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/kernels/sampler.hpp"
#include "halo/log.hpp"
#include "halo/models/nemotron_h/kernels.hpp"
#include "halo/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace halo::models::nemotron_h {
namespace {

using namespace k;
namespace mmq = prefill::mmq;

constexpr int kChunk = 512;        // prompt rows per forward
constexpr int kDecodeRows = 8;     // rows a decode window may hold (logits buffer)
constexpr int kMmvqRows = 5;       // at most this many columns on the native GEMV
constexpr int kMaxHist = 4096;     // penalty window cap (the server's)
constexpr const char* kPrefix = "nemotron_h_moe.";

struct Hparams {
    int n_layers = 0, n_embd = 0, n_head = 0, n_kv = 0, head_dim = 0;
    int64_t n_vocab = 0, context_length = 0;
    int64_t n_expert = 0, n_used = 0, n_ff = 0, n_ff_shexp = 0;
    int ssm_conv = 0, ssm_inner = 0, ssm_state = 0, ssm_groups = 0, ssm_rank = 0;
    float eps = 1e-5f, w_scale = 2.5f;
    std::vector<int> kinds;   // per layer: 0 Mamba, 1 attention, 2 MoE
    int n_mamba = 0, n_attn = 0, n_moe = 0;
};

bool read_hparams(const GgufFile& g, Hparams& h, std::string& err) {
    const MetaValue* a = g.get("general.architecture");
    if (!a || a->s != "nemotron_h_moe") {
        err = "nemotron_h_moe: general.architecture is not nemotron_h_moe";
        return false;
    }
    const auto u = [&](const char* key, uint64_t& out) -> bool {
        const MetaValue* v = g.get(std::string(kPrefix) + key);
        if (!v || !v->is_num()) {
            err = std::string("nemotron_h_moe: missing or non-numeric ") + kPrefix + key;
            return false;
        }
        out = v->u;
        return true;
    };
    const auto f = [&](const char* key, float& out) -> bool {
        const MetaValue* v = g.get(std::string(kPrefix) + key);
        if (!v || !v->is_num()) {
            err = std::string("nemotron_h_moe: missing or non-numeric ") + kPrefix + key;
            return false;
        }
        out = (float) v->num();
        return true;
    };
    const auto arr = [&](const char* key, std::vector<uint64_t>& out) -> bool {
        const MetaValue* v = g.get(std::string(kPrefix) + key);
        if (!v || v->type != MetaType::ARRAY) {
            err = std::string("nemotron_h_moe: missing array ") + kPrefix + key;
            return false;
        }
        out.clear();
        for (const MetaValue& x : v->items) out.push_back(x.u);
        return true;
    };
    uint64_t v = 0;
    if (!u("block_count", v)) return false;
    h.n_layers = (int) v;
    if (!u("embedding_length", v)) return false;
    h.n_embd = (int) v;
    if (!u("context_length", v)) return false;
    h.context_length = (int64_t) v;
    if (!u("vocab_size", v)) return false;
    h.n_vocab = (int64_t) v;
    if (!u("attention.head_count", v)) return false;
    h.n_head = (int) v;
    if (!u("attention.key_length", v)) return false;
    h.head_dim = (int) v;
    if (!u("expert_count", v)) return false;
    h.n_expert = (int64_t) v;
    if (!u("expert_used_count", v)) return false;
    h.n_used = (int64_t) v;
    if (!u("expert_feed_forward_length", v)) return false;
    h.n_ff = (int64_t) v;
    if (!u("expert_shared_feed_forward_length", v)) return false;
    h.n_ff_shexp = (int64_t) v;
    if (!u("ssm.conv_kernel", v)) return false;
    h.ssm_conv = (int) v;
    if (!u("ssm.inner_size", v)) return false;
    h.ssm_inner = (int) v;
    if (!u("ssm.state_size", v)) return false;
    h.ssm_state = (int) v;
    if (!u("ssm.group_count", v)) return false;
    h.ssm_groups = (int) v;
    if (!u("ssm.time_step_rank", v)) return false;
    h.ssm_rank = (int) v;
    if (!f("attention.layer_norm_rms_epsilon", h.eps)) {
        const MetaValue* e = g.get(std::string(kPrefix) + "attention.layer_norm_epsilon");
        if (!e || !e->is_num()) {
            err = "nemotron_h_moe: missing attention layer norm epsilon";
            return false;
        }
        h.eps = (float) e->num();
    }
    if (!f("expert_weights_scale", h.w_scale)) return false;
    uint64_t shared_count = 0, group_count = 0, group_used = 0, weights_norm = 0;
    if (!u("expert_shared_count", shared_count) || !u("expert_group_count", group_count) ||
        !u("expert_group_used_count", group_used) || !u("expert_weights_norm", weights_norm))
        return false;

    std::vector<uint64_t> kv_arr, ff_arr;
    if (!arr("attention.head_count_kv", kv_arr) || !arr("feed_forward_length", ff_arr)) return false;
    if ((int) kv_arr.size() != h.n_layers || (int) ff_arr.size() != h.n_layers) {
        err = "nemotron_h_moe: per-layer metadata arrays do not match block_count";
        return false;
    }
    h.kinds.resize((size_t) h.n_layers);
    // Cascade-3's exact shape. The kernels are specialized for it; another NemotronH variant needs its own adapters.
    if (h.n_layers != kLayers || h.n_embd != kHidden || h.n_head != kAttnHead || h.head_dim != kAttnDim)
        err = "nemotron_h_moe: this branch runs the Cascade 30B-A3B shape only (52 layers, hidden 2688, 32 heads x 128)";
    else if (h.n_vocab != kVocab)
        err = "nemotron_h_moe: vocabulary " + std::to_string((long long) h.n_vocab) + " is not " + std::to_string(kVocab);
    else if (h.n_expert != kExperts || h.n_used != kTopK || h.n_ff != kExpertFf || h.n_ff_shexp != kSharedFf)
        err = "nemotron_h_moe: expert shape is not 128 top-6 / 1856 plus shared 3712";
    else if (shared_count != 1 || group_count != 1 || group_used != 1 || weights_norm != 1)
        err = "nemotron_h_moe: unsupported expert grouping or weight normalisation";
    else if (std::fabs(h.w_scale - kRoutedScale) > 1e-6f)
        err = "nemotron_h_moe: expert_weights_scale is not 2.5";
    else if (h.ssm_conv != kSsmConv || h.ssm_inner != kSsmInner || h.ssm_state != kSsmState || h.ssm_groups != kSsmGroups ||
             h.ssm_rank != kSsmHeads || h.ssm_inner / h.ssm_rank != kSsmHeadDim)
        err = "nemotron_h_moe: ssm shape is not Mamba2 64x64, state 128, 8 groups, conv 4";
    else if (std::fabs(h.eps - kEps) > 1e-7f)
        err = "nemotron_h_moe: layer norm epsilon is not 1e-5";
    else if (h.context_length <= 0)
        err = "nemotron_h_moe: context_length is not positive";
    if (!err.empty()) return false;

    h.n_mamba = h.n_attn = h.n_moe = 0;
    for (int i = 0; i < h.n_layers; ++i) {
        const uint64_t kv = kv_arr[(size_t) i], ff = ff_arr[(size_t) i];
        if (ff != 0) {
            if (ff != (uint64_t) kExpertFf || kv != 0) {
                err = "nemotron_h_moe: layer " + std::to_string(i) + " is not a MoE block";
                return false;
            }
            h.kinds[(size_t) i] = 2;
            ++h.n_moe;
        } else if (kv != 0) {
            if (kv != (uint64_t) kAttnKv) {
                err = "nemotron_h_moe: layer " + std::to_string(i) + " has " + std::to_string((long long) kv) + " KV heads";
                return false;
            }
            h.kinds[(size_t) i] = 1;
            ++h.n_attn;
        } else {
            h.kinds[(size_t) i] = 0;
            ++h.n_mamba;
        }
    }
    if (h.n_mamba != 23 || h.n_attn != 6 || h.n_moe != 23) {
        err = "nemotron_h_moe: layer pattern is not 23 Mamba, 6 attention, 23 MoE";
        return false;
    }
    return true;
}

struct Lin {
    int type = -1;
    const void* w = nullptr;
    int64_t rows = 0, cols = 0;   // out, in
};

struct MambaW {
    Lin in, out;
    const float *conv_w = nullptr, *conv_b = nullptr, *a = nullptr, *dt_bias = nullptr, *d = nullptr, *norm_w = nullptr;
};
struct AttnW {
    Lin q, k, v, o;
};
struct MoeW {
    const float* router = nullptr;
    const float* bias = nullptr;
    Lin up, down, up_shared, down_shared;
};
struct LayerW {
    int kind = 0;   // 0 Mamba, 1 attention, 2 MoE
    const float* norm = nullptr;
    MambaW m;
    AttnW a;
    MoeW moe;
};

class Model final : public model::LoadedModel {
public:
    ~Model() override {
        mmq_ctx.reset();
        for (void* p : owned_) cudaFree(p);
    }

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_ctx_; }
    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override;

    bool load(const model::LoadRequest& req, std::string& err);

    Hparams h;
    std::vector<LayerW> layers;
    int64_t max_ctx_ = 0;
    const uint16_t* embd_ = nullptr;   // BF16 table [kVocab][kHidden] on the device
    const float* out_norm_ = nullptr;
    Lin head_;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<void*> owned_;

private:
    model::ModelDesc desc_;
};

// Forward declaration: the session class below owns the device scratch.
class Session;

}  // namespace

std::string validate_meta(const GgufFile& g) {
    Hparams h;
    std::string err;
    return read_hparams(g, h, err) ? std::string() : err;
}

model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = "nemotron_h_moe";
    d.n_layers = kLayers;
    d.n_embd = kHidden;
    d.n_vocab = kVocab;
    d.n_expert = kExperts;
    d.n_expert_used = kTopK;
    d.n_ff_exp = kExpertFf;
    d.n_expert_shared = 1;
    d.context_length = 1048576;
    Hparams h;
    std::string err;
    if (read_hparams(g, h, err)) {
        d.n_layers = h.n_layers;
        d.n_embd = h.n_embd;
        d.n_vocab = h.n_vocab;
        d.n_expert = h.n_expert;
        d.n_expert_used = h.n_used;
        d.n_ff_exp = h.n_ff;
        d.context_length = h.context_length;
    }
    return d;
}

namespace {

bool Model::load(const model::LoadRequest& req, std::string& err) {
    if (req.paths.empty()) {
        err = "nemotron_h_moe: no model file";
        return false;
    }
    const std::string& path = req.paths.front();
    if (path.size() > 5 && path.compare(path.size() - 5, 5, ".halo") == 0) {
        core::ModelFile mf;
        if (!mf.open(path, err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) return false;
    }
    GgufFile gg(path);
    if (!read_hparams(gg, h, err)) return false;
    max_ctx_ = req.max_context > 0 ? req.max_context : 262144;
    if (h.context_length > 0) max_ctx_ = std::min<int64_t>(max_ctx_, h.context_length);
    if (max_ctx_ <= 0) {
        err = "nemotron_h_moe: bad context length";
        return false;
    }
    desc_.arch = "nemotron_h_moe";
    desc_.n_layers = h.n_layers;
    desc_.n_embd = h.n_embd;
    desc_.n_vocab = h.n_vocab;
    desc_.n_expert = h.n_expert;
    desc_.n_expert_used = h.n_used;
    desc_.n_ff_exp = h.n_ff;
    desc_.n_expert_shared = 1;
    desc_.context_length = h.context_length;

    std::map<std::string, const TensorInfo*> ts;
    for (const TensorInfo& t : gg.tensors()) ts[t.name] = &t;
    const auto touch = [&](void* p) { owned_.push_back(p); return p; };
    const auto find = [&](const std::string& name) -> const TensorInfo* {
        auto it = ts.find(name);
        if (it == ts.end()) {
            err = "nemotron_h_moe: the pack has no " + name;
            return nullptr;
        }
        return it->second;
    };

    const auto upload_raw = [&](const TensorInfo* t) -> const void* {
        const size_t bytes = tensor_payload_bytes(*t);
        void* d = nullptr;
        if (cudaMalloc(&d, bytes ? bytes : 1) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "nemotron_h_moe: out of device memory for " + t->name;
            return nullptr;
        }
        touch(d);
        if (bytes && cudaMemcpy(d, gg.tensor_data(*t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "nemotron_h_moe: uploading " + t->name + " failed";
            return nullptr;
        }
        return d;
    };

    const auto load_lin = [&](const std::string& base, int64_t rows, int64_t cols, Lin& l) -> bool {
        const TensorInfo* t = find(base + ".weight");
        if (!t) return false;
        if (t->shape.size() != 2 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows) {
            err = "nemotron_h_moe: " + t->name + " is not a [" + std::to_string((long long) rows) + "][" +
                  std::to_string((long long) cols) + "] matrix";
            return false;
        }
        const int type = (int) t->type;
        if (!mmq::supported(type)) {
            err = "nemotron_h_moe: " + t->name + " is " + t->type_name() + "; the MMQ product does not cover this type";
            return false;
        }
        if (!mmq::fits(type, rows)) {
            err = "nemotron_h_moe: " + t->name + " (" + std::to_string((long long) rows) + " rows of " + t->type_name() +
                  ") has no MMQ tile on this card";
            return false;
        }
        const size_t need = mmq::matrix_bytes(type, rows, cols);
        if (tensor_payload_bytes(*t) != need) {
            err = "nemotron_h_moe: " + t->name + " is not whole matrices of " + t->type_name();
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload_raw(t);
        return l.w != nullptr;
    };

    const auto load_experts = [&](const std::string& base, int64_t rows, int64_t cols, Lin& l) -> bool {
        const TensorInfo* t = find(base + ".weight");
        if (!t) return false;
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != kExperts) {
            err = "nemotron_h_moe: " + t->name + " is not [" + std::to_string((long long) kExperts) + "][" +
                  std::to_string((long long) rows) + "][" + std::to_string((long long) cols) + "]";
            return false;
        }
        const int type = (int) t->type;
        if (!mmq::supported(type)) {
            err = "nemotron_h_moe: " + t->name + " is " + t->type_name() + "; the MMQ product does not cover this type";
            return false;
        }
        if (!mmq::fits(type, rows)) {
            err = "nemotron_h_moe: " + t->name + " (" + std::to_string((long long) rows) + " rows of " + t->type_name() +
                  ") has no MMQ tile on this card";
            return false;
        }
        const size_t need = mmq::matrix_bytes(type, rows, cols) * (size_t) kExperts;
        if (tensor_payload_bytes(*t) != need) {
            err = "nemotron_h_moe: " + t->name + " is not whole matrices of " + t->type_name();
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload_raw(t);
        return l.w != nullptr;
    };

    const auto load_f32 = [&](const std::string& name, int64_t elems, const float*& out) -> bool {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if ((int64_t) t->elements() != elems) {
            err = "nemotron_h_moe: " + name + " has " + std::to_string((long long) t->elements()) + " values, not " +
                  std::to_string((long long) elems);
            return false;
        }
        const uint8_t* src = gg.tensor_data(*t);
        std::vector<float> f((size_t) elems);
        if (t->type == 0) {
            std::memcpy(f.data(), src, (size_t) elems * 4);
        } else if (t->type == 30) {
            const uint16_t* b = (const uint16_t*) src;
            for (int64_t i = 0; i < elems; ++i) f[(size_t) i] = kernels::f32_from_bf16(b[i]);
        } else if (t->type == 1) {
            const uint16_t* b = (const uint16_t*) src;
            for (int64_t i = 0; i < elems; ++i) f[(size_t) i] = kernels::f32_from_f16(b[i]);
        } else {
            err = "nemotron_h_moe: " + name + " is " + t->type_name() + ", not F32, BF16 or F16";
            return false;
        }
        float* d = nullptr;
        if (cudaMalloc(&d, (size_t) elems * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "nemotron_h_moe: out of device memory for " + name;
            return false;
        }
        touch(d);
        if (cudaMemcpy(d, f.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "nemotron_h_moe: uploading " + name + " failed";
            return false;
        }
        out = d;
        return true;
    };

    // Token embedding: dequantize once to a BF16 table [vocab][hidden] in VRAM.
    {
        const TensorInfo* te = find("token_embd.weight");
        if (!te) return false;
        if (te->shape.size() != 2 || (int64_t) te->shape[0] != kHidden || (int64_t) te->shape[1] != kVocab) {
            err = "nemotron_h_moe: token_embd.weight is not [131072][2688]";
            return false;
        }
        const size_t table_bytes = (size_t) kVocab * kHidden * 2;
        uint16_t* table = nullptr;
        if (cudaMalloc((void**) &table, table_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "nemotron_h_moe: out of device memory for the token embedding";
            return false;
        }
        touch(table);
        if (te->type == 30) {
            if (cudaMemcpy(table, gg.tensor_data(*te), table_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "nemotron_h_moe: uploading token_embd.weight failed";
                return false;
            }
        } else if (kernels::dequant_bf16_supported((int) te->type)) {
            const size_t src_bytes = tensor_payload_bytes(*te);
            void* tmp = nullptr;
            if (cudaMalloc(&tmp, src_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "nemotron_h_moe: out of device memory to dequantize token_embd.weight";
                return false;
            }
            if (cudaMemcpy(tmp, gg.tensor_data(*te), src_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(tmp);
                err = "nemotron_h_moe: uploading token_embd.weight failed";
                return false;
            }
            kernels::dequant_bf16((int) te->type, tmp, 0, kVocab, kHidden, table, 0);
            const cudaError_t e = cudaDeviceSynchronize();
            cudaFree(tmp);
            if (e != cudaSuccess) {
                err = std::string("nemotron_h_moe: dequantizing token_embd.weight failed: ") + cudaGetErrorString(e);
                return false;
            }
        } else {
            err = "nemotron_h_moe: token_embd.weight is " + std::string(te->type_name()) +
                  ", which the embedding dequantizer does not read";
            return false;
        }
        embd_ = table;
    }
    if (!load_f32("output_norm.weight", kHidden, out_norm_)) return false;
    if (!load_lin("output", kVocab, kHidden, head_)) return false;

    layers.resize((size_t) kLayers);
    int mi = 0, ai = 0;
    for (int il = 0; il < kLayers; ++il) {
        LayerW& L = layers[(size_t) il];
        L.kind = h.kinds[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!load_f32(p + "attn_norm.weight", kHidden, L.norm)) return false;
        if (L.kind == 0) {
            if (!load_lin(p + "ssm_in", kSsmProj, kHidden, L.m.in) ||
                !load_lin(p + "ssm_out", kHidden, kSsmInner, L.m.out) ||
                !load_f32(p + "ssm_conv1d.weight", kSsmConvDim * kSsmConv, L.m.conv_w) ||
                !load_f32(p + "ssm_a", kSsmHeads, L.m.a) || !load_f32(p + "ssm_dt.bias", kSsmHeads, L.m.dt_bias) ||
                !load_f32(p + "ssm_d", kSsmHeads, L.m.d) || !load_f32(p + "ssm_norm.weight", kSsmInner, L.m.norm_w))
                return false;
            if (ts.count(p + "ssm_conv1d.bias") && !load_f32(p + "ssm_conv1d.bias", kSsmConvDim, L.m.conv_b)) return false;
            ++mi;
        } else if (L.kind == 1) {
            const int64_t aq = kAttnHead * kAttnDim, kv = kAttnKv * kAttnDim;
            if (!load_lin(p + "attn_q", aq, kHidden, L.a.q) || !load_lin(p + "attn_k", kv, kHidden, L.a.k) ||
                !load_lin(p + "attn_v", kv, kHidden, L.a.v) || !load_lin(p + "attn_output", kHidden, aq, L.a.o))
                return false;
            ++ai;
        } else {
            if (!load_f32(p + "ffn_gate_inp.weight", kExperts * kHidden, L.moe.router) ||
                !load_f32(p + "exp_probs_b.bias", kExperts, L.moe.bias) ||
                !load_experts(p + "ffn_up_exps", kExpertFf, kHidden, L.moe.up) ||
                !load_experts(p + "ffn_down_exps", kHidden, kExpertFf, L.moe.down) ||
                !load_lin(p + "ffn_up_shexp", kSharedFf, kHidden, L.moe.up_shared) ||
                !load_lin(p + "ffn_down_shexp", kHidden, kSharedFf, L.moe.down_shared))
                return false;
        }
    }
    (void) mi;
    (void) ai;
    mmq_ctx = std::make_unique<mmq::Context>();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    halo::log::info("halo nemotron_h_moe", "%d layers (%d Mamba, %d attention, %d MoE), %.2f GiB free, context %lld",
                      h.n_layers, h.n_mamba, h.n_attn, h.n_moe, (double) free_b / 1073741824.0, (long long) max_ctx_);
    return true;
}

// ---- the session --------------------------------------------------------------------------------------------------

class Session final : public model::ModelSession {
public:
    explicit Session(Model& m) : m_(m) {}

    ~Session() override {
        if (graph_) cudaGraphExecDestroy(graph_);
        if (s_) cudaStreamDestroy(s_);
        for (void* p : owned_) cudaFree(p);
    }

    bool init(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    int max_window() const override { return 1; }
    bool copy_drafts() const override { return false; }
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& rs) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override {
        (void) pos;
        (void) head;
        return {};
    }
    bool parks_cells() const override { return false; }
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    std::string info_words() const override {
        return "arch=nemotron_h_moe layers=52 mamba=23 attn=6 moe=23";
    }

private:
    template <class T>
    T* alloc(size_t n, std::string& err) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "nemotron_h_moe: out of device memory for the session";
            return nullptr;
        }
        owned_.push_back(p);
        return (T*) p;
    }
    bool forward(const int32_t* tokens, int T, int64_t pos, bool want_logits, std::string& err,
                 bool device_inputs = false, bool device_pos = false);
    void reset_state();
    void q8(const Lin& l, const float* x, float* y, int T);
    void q8_pre(const Lin& l, float* y, int T);   // xq_ already holds the q8_1 activations for l

    Model& m_;
    cudaStream_t s_ = nullptr;
    std::vector<void*> owned_;
    // per-conversation recurrent state
    float* conv_state_ = nullptr;   // [n_mamba][3][kSsmConvDim]
    float* ssm_state_ = nullptr;    // [n_mamba][kSsmHeads][kSsmHeadDim][kSsmState]
    std::vector<uint16_t*> kc_, vc_;   // per attention layer ordinal
    // forward scratch (kChunk rows)
    float *res_ = nullptr, *normed_ = nullptr, *mixer_ = nullptr, *proj_ = nullptr, *inner_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *attn_o_ = nullptr;
    float* attn_scratch_ = nullptr;   // the split decode attention's partials
    float *moe_up_ = nullptr, *moe_down_ = nullptr, *shared_h_ = nullptr, *shared_out_ = nullptr;
    uint8_t* moe_up_q8_ = nullptr;   // q8_1 blocks of the routed experts' ReLU^2 hidden (small windows)
    float *router_logits_ = nullptr, *weight_ = nullptr;
    int32_t *sel_ = nullptr, *bounds_ = nullptr, *row_of_ = nullptr, *src_tok_ = nullptr, *expert_of_ = nullptr;
    int32_t *iota_ = nullptr, *pairs_ = nullptr, *tok_ = nullptr;
    void *xq_ = nullptr, *xq2_ = nullptr;
    // decode / head
    float* logits_ = nullptr;
    int32_t* picks_ = nullptr;
    int32_t h_picks_[kDecodeRows] = {};
    int last_rows_ = 0;
    int64_t* d_pos_ = nullptr;
    int32_t tok_host_ = 0;
    int64_t pos_host_ = 0;
    int graph_state_ = 0;    // 0 warm-up next, 1 warm (capture next), 2 captured, -1 off
    cudaGraphExec_t graph_ = nullptr;
    // sampling state and optional buffers
    kernels::SamplerParams sampling_{};
    bool bias_on_ = false;
    float *d_bias_ = nullptr, *d_mask_ = nullptr;
    int32_t* d_hist_ = nullptr;
    float* lp_buf_ = nullptr;
};

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "nemotron_h_moe: no CUDA stream";
        return false;
    }
    const int nm = m_.h.n_mamba, na = m_.h.n_attn;
    const size_t conv_per = (size_t) 3 * kSsmConvDim;
    const size_t state_per = (size_t) kSsmHeads * kSsmHeadDim * kSsmState;
    if (!(conv_state_ = alloc<float>((size_t) nm * conv_per, err)) ||
        !(ssm_state_ = alloc<float>((size_t) nm * state_per, err)))
        return false;
    cudaMemsetAsync(conv_state_, 0, (size_t) nm * conv_per * 4, s_);
    cudaMemsetAsync(ssm_state_, 0, (size_t) nm * state_per * 4, s_);
    const size_t kv_per = (size_t) m_.max_ctx_ * kAttnKv * kAttnDim;
    uint16_t* kb = alloc<uint16_t>((size_t) na * kv_per, err);
    uint16_t* vb = alloc<uint16_t>((size_t) na * kv_per, err);
    if (!kb || !vb) return false;
    kc_.resize((size_t) na);
    vc_.resize((size_t) na);
    for (int i = 0; i < na; ++i) {
        kc_[(size_t) i] = kb + (size_t) i * kv_per;
        vc_[(size_t) i] = vb + (size_t) i * kv_per;
    }
    const size_t T = kChunk, R = (size_t) kChunk * kTopK;
    if (!(res_ = alloc<float>(T * kHidden, err)) || !(normed_ = alloc<float>(T * kHidden, err)) ||
        !(mixer_ = alloc<float>(T * kHidden, err)) || !(proj_ = alloc<float>(T * kSsmProj, err)) ||
        !(inner_ = alloc<float>(T * kSsmInner, err)) || !(q_ = alloc<float>(T * kAttnHead * kAttnDim, err)) ||
        !(k_ = alloc<float>(T * kAttnKv * kAttnDim, err)) || !(v_ = alloc<float>(T * kAttnKv * kAttnDim, err)) ||
        !(attn_o_ = alloc<float>(T * kAttnHead * kAttnDim, err)) ||
        !(attn_scratch_ = alloc<float>(k::nope_attn_scratch_floats(), err)) ||
        !(moe_up_ = alloc<float>(R * kExpertFf, err)) || !(moe_down_ = alloc<float>(R * kHidden, err)) ||
        !(moe_up_q8_ = alloc<uint8_t>((size_t) kMmvqRows * kTopK * (kExpertFf / 32) * 36, err)) ||
        !(shared_h_ = alloc<float>(T * kSharedFf, err)) || !(shared_out_ = alloc<float>(T * kHidden, err)) ||
        !(router_logits_ = alloc<float>(T * kExperts, err)) || !(weight_ = alloc<float>(R, err)) ||
        !(sel_ = alloc<int32_t>(R, err)) || !(bounds_ = alloc<int32_t>(kExperts + 1, err)) ||
        !(row_of_ = alloc<int32_t>(R, err)) || !(src_tok_ = alloc<int32_t>(R, err)) ||
        !(expert_of_ = alloc<int32_t>(R, err)) || !(iota_ = alloc<int32_t>(R, err)) ||
        !(pairs_ = alloc<int32_t>(2 * (kChunk + 1), err)) || !(tok_ = alloc<int32_t>(T, err)) ||
        !(logits_ = alloc<float>((size_t) kDecodeRows * kVocab, err)) ||
        !(picks_ = alloc<int32_t>(kDecodeRows, err)) || !(d_pos_ = alloc<int64_t>(1, err)) ||
        !(d_bias_ = alloc<float>(kVocab, err)) || !(d_mask_ = alloc<float>(kVocab, err)) ||
        !(d_hist_ = alloc<int32_t>((size_t) kDecodeRows * kMaxHist, err)))
        return false;
    {
        const size_t scratch = kernels::row_logprobs_scratch_floats(kDecodeRows, kVocab);
        lp_buf_ = alloc<float>(scratch + (size_t) kDecodeRows * (kernels::kLogprobStride + 1), err);
        if (!lp_buf_) return false;
    }
    size_t xq_bytes = std::max({mmq::q8_bytes(kChunk, 4096), mmq::q8_bytes(kChunk, kSharedFf),
                                mmq::q8_bytes(kChunk, kHidden), mmq::q8_bytes((int64_t) R, kHidden),
                                mmq::q8_bytes((int64_t) R, kExpertFf),
                                (size_t) kernels::native_q8_1_bytes(4096, kMmvqRows)});
    if (!(xq_ = alloc<uint8_t>(xq_bytes, err)) || !(xq2_ = alloc<uint8_t>(xq_bytes, err))) return false;
    mmq::iota(iota_, (int64_t) R, s_);
    {
        std::vector<int32_t> pr(2 * (kChunk + 1));
        for (int n = 0; n <= kChunk; ++n) pr[(size_t) 2 * n] = 0, pr[(size_t) 2 * n + 1] = n;
        if (cudaMemcpyAsync(pairs_, pr.data(), pr.size() * 4, cudaMemcpyHostToDevice, s_) != cudaSuccess) {
            err = "nemotron_h_moe: uploading session tables failed";
            return false;
        }
    }
    if (cudaStreamSynchronize(s_) != cudaSuccess) {
        err = std::string("nemotron_h_moe: session setup failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void Session::reset_state() {
    // a new conversation starts from a zero recurrent state; the positional K/V cells are overwritten as they are
    // written again and each row's attention reads only 0 .. pos
    const int nm = m_.h.n_mamba;
    cudaMemsetAsync(conv_state_, 0, (size_t) nm * 3 * kSsmConvDim * sizeof(float), s_);
    cudaMemsetAsync(ssm_state_, 0, (size_t) nm * kSsmHeads * kSsmHeadDim * kSsmState * sizeof(float), s_);
}

void Session::q8(const Lin& l, const float* x, float* y, int T) {
    if (T <= kMmvqRows && kernels::native_mmvq_supported(l.type)) {
        kernels::native_quantize_q8_1(x, xq_, (int) l.cols, T, s_);
        kernels::native_mmvq(l.type, l.w, xq_, y, (int) l.cols, (int) l.rows, T, s_);
        return;
    }
    mmq::quantize(x, nullptr, xq_, l.type, l.cols, l.cols, T, s_);
    mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq_;
    p.bounds = pairs_ + 2 * T;
    p.ids = iota_;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = l.rows;
    m_.mmq_ctx->run(p, s_);
}

void Session::q8_pre(const Lin& l, float* y, int T) {
    // callers check T <= kMmvqRows and native_mmvq_supported(l.type)
    kernels::native_mmvq(l.type, l.w, xq_, y, (int) l.cols, (int) l.rows, T, s_);
}

bool Session::forward(const int32_t* tokens, int T, int64_t pos, bool want_logits, std::string& err,
                      bool device_inputs, bool device_pos) {
    if (T <= 0 || T > kChunk) {
        err = "nemotron_h_moe: bad forward row count";
        return false;
    }
    if (want_logits && T > kDecodeRows) {
        err = "nemotron_h_moe: too many rows for logits";
        return false;
    }
    if (device_pos && (T != 1 || !device_inputs)) {
        err = "nemotron_h_moe: a device position needs one device-supplied row";
        return false;
    }
    if (!device_inputs && cudaMemcpyAsync(tok_, tokens, (size_t) T * 4, cudaMemcpyHostToDevice, s_) != cudaSuccess) {
        err = "nemotron_h_moe: token upload failed";
        return false;
    }
    k::embed_gather(tok_, m_.embd_, T, kHidden, res_, s_);
    int mi = 0, ai = 0;
    for (int il = 0; il < kLayers; ++il) {
        const LayerW& L = m_.layers[(size_t) il];
        kernels::rms_norm_rows(res_, L.norm, normed_, T, kHidden, kEps, s_);
        if (L.kind == 0) {
            q8(L.m.in, normed_, proj_, T);
            k::mamba_conv(proj_, T, kSsmProj, L.m.conv_w, L.m.conv_b, conv_state_ + (size_t) mi * 3 * kSsmConvDim, s_);
            k::mamba_scan(proj_, T, kSsmProj, L.m.a, L.m.dt_bias, L.m.d,
                          ssm_state_ + (size_t) mi * kSsmHeads * kSsmHeadDim * kSsmState, inner_, s_);
            k::mamba_norm(inner_, proj_, kSsmProj, L.m.norm_w, T, s_);
            q8(L.m.out, inner_, mixer_, T);
            ++mi;
        } else if (L.kind == 1) {
            if (T <= kMmvqRows && kernels::native_mmvq_supported(L.a.q.type) &&
                kernels::native_mmvq_supported(L.a.k.type) && kernels::native_mmvq_supported(L.a.v.type)) {
                kernels::native_quantize_q8_1(normed_, xq_, kHidden, T, s_);
                q8_pre(L.a.q, q_, T);
                q8_pre(L.a.k, k_, T);
                q8_pre(L.a.v, v_, T);
            } else {
                q8(L.a.q, normed_, q_, T);
                q8(L.a.k, normed_, k_, T);
                q8(L.a.v, normed_, v_, T);
            }
            const int64_t* pd = device_pos ? d_pos_ : nullptr;
            k::kv_store(k_, v_, kc_[(size_t) ai], vc_[(size_t) ai], T, pos, s_, pd);
            k::nope_attn(q_, kc_[(size_t) ai], vc_[(size_t) ai], attn_o_, T, pos, s_, pd, attn_scratch_);
            q8(L.a.o, attn_o_, mixer_, T);
            ++ai;
        } else {
            const int R = T * kTopK;
            k::f32_matvec(L.moe.router, normed_, router_logits_, T, kHidden, kExperts, s_);
            if (T <= kMmvqRows) {
                k::moe_route_plan(router_logits_, L.moe.bias, T, kExperts, kTopK, kRoutedScale, sel_, weight_, bounds_,
                                  row_of_, src_tok_, expert_of_, s_);
            } else {
                k::moe_route(router_logits_, L.moe.bias, T, kExperts, kTopK, kRoutedScale, sel_, weight_, s_);
                k::moe_plan(sel_, T, kTopK, kExperts, bounds_, row_of_, src_tok_, expert_of_, s_);
            }
            if (T <= kMmvqRows && k::moe_gemv_supported(L.moe.up.type) && k::moe_gemv_supported(L.moe.down.type)) {
                // small windows: the active experts on the native per-row GEMV (one launch each way, expert ids read
                // on the device), the same arithmetic as the dense matvecs
                kernels::native_quantize_q8_1(normed_, xq_, kHidden, T, s_);
                k::moe_gemv(L.moe.up.type, L.moe.up.w, mmq::matrix_bytes(L.moe.up.type, kExpertFf, kHidden), expert_of_,
                            src_tok_, xq_, kHidden, kExpertFf, R, moe_up_, s_);
                k::relu2_inplace(moe_up_, (int64_t) R * kExpertFf, s_);
                for (int s0 = 0; s0 < R; s0 += 8) {   // the native q8_1 quantizer takes at most 8 columns
                    const int n = std::min(8, R - s0);
                    kernels::native_quantize_q8_1(moe_up_ + (size_t) s0 * kExpertFf,
                                                  moe_up_q8_ + (size_t) s0 * (kExpertFf / 32) * 36, kExpertFf, n, s_);
                }
                k::moe_gemv(L.moe.down.type, L.moe.down.w, mmq::matrix_bytes(L.moe.down.type, kHidden, kExpertFf),
                            expert_of_, nullptr, moe_up_q8_, kExpertFf, kHidden, R, moe_down_, s_);
                if (kernels::native_mmvq_supported(L.moe.up_shared.type) &&
                    kernels::native_mmvq_supported(L.moe.down_shared.type)) {
                    q8_pre(L.moe.up_shared, shared_h_, T);   // xq_ still holds the q8_1 of normed_
                    k::relu2_inplace(shared_h_, (int64_t) T * kSharedFf, s_);
                    kernels::native_quantize_q8_1(shared_h_, xq_, kSharedFf, T, s_);
                    q8_pre(L.moe.down_shared, shared_out_, T);
                } else {
                    q8(L.moe.up_shared, normed_, shared_h_, T);
                    k::relu2_inplace(shared_h_, (int64_t) T * kSharedFf, s_);
                    q8(L.moe.down_shared, shared_h_, shared_out_, T);
                }
            } else {
                mmq::quantize(normed_, src_tok_, xq_, L.moe.up.type, kHidden, kHidden, R, s_);
                mmq::Product pu;
                pu.w = L.moe.up.w;
                pu.type = L.moe.up.type;
                pu.w_rows = kExpertFf;
                pu.w_cols = kHidden;
                pu.expert_bytes = mmq::matrix_bytes(L.moe.up.type, kExpertFf, kHidden);
                pu.n = kExperts;
                pu.xq = xq_;
                pu.bounds = bounds_;
                pu.ids = iota_;
                pu.total_rows = R;
                pu.max_rows = R;
                pu.dst = moe_up_;
                pu.ld_dst = kExpertFf;
                m_.mmq_ctx->run(pu, s_);
                k::relu2_inplace(moe_up_, (int64_t) R * kExpertFf, s_);
                mmq::quantize(moe_up_, nullptr, xq2_, L.moe.down.type, kExpertFf, kExpertFf, R, s_);
                mmq::Product pd = pu;
                pd.w = L.moe.down.w;
                pd.type = L.moe.down.type;
                pd.w_rows = kHidden;
                pd.w_cols = kExpertFf;
                pd.expert_bytes = mmq::matrix_bytes(L.moe.down.type, kHidden, kExpertFf);
                pd.xq = xq2_;
                pd.dst = moe_down_;
                pd.ld_dst = kHidden;
                m_.mmq_ctx->run(pd, s_);
                q8(L.moe.up_shared, normed_, shared_h_, T);
                k::relu2_inplace(shared_h_, (int64_t) T * kSharedFf, s_);
                q8(L.moe.down_shared, shared_h_, shared_out_, T);
            }
            k::moe_combine(moe_down_, row_of_, weight_, shared_out_, T, kTopK, kHidden, mixer_, s_);
        }
        kernels::add_inplace(res_, mixer_, (int64_t) T * kHidden, s_);
    }
    if (want_logits) {
        kernels::rms_norm_rows(res_, m_.out_norm_, normed_, T, kHidden, kEps, s_);
        if (T == 1 && m_.head_.type == 8) {
            kernels::native_quantize_q8_1(normed_, xq_, kHidden, 1, s_);
            kernels::native_q8_0_mmvq_stream(m_.head_.w, xq_, logits_, (int) kHidden, (int) kVocab, s_);
        } else {
            q8(m_.head_, normed_, logits_, T);
        }
        last_rows_ = T;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nemotron_h_moe: a launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.pos == 0) reset_state();
    if (r.n_tokens < 1 || r.n_tokens > kDecodeRows)
        return {model::Status::Error, "nemotron_h_moe: a decode window of " + std::to_string(r.n_tokens) + " rows"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.max_ctx_)
        return {model::Status::Error, "nemotron_h_moe: the window passes the context"};
    std::string err;
    const bool want_graph = r.n_tokens == 1;
    if (want_graph && graph_state_ >= 1) {
        tok_host_ = r.tokens[0];
        pos_host_ = r.pos;
        if (cudaMemcpyAsync(tok_, &tok_host_, 4, cudaMemcpyHostToDevice, s_) != cudaSuccess ||
            cudaMemcpyAsync(d_pos_, &pos_host_, 8, cudaMemcpyHostToDevice, s_) != cudaSuccess)
            return {model::Status::Error, "nemotron_h_moe: token upload failed"};
        if (graph_state_ == 1) {
            cudaGraph_t g = nullptr;
            bool ok = cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (ok) {
                ok = forward(nullptr, 1, r.pos, true, err, true, true);
                if (cudaStreamEndCapture(s_, &g) != cudaSuccess) ok = false;
                if (ok && cudaGraphInstantiate(&graph_, g, 0) != cudaSuccess) ok = false;
                if (g) cudaGraphDestroy(g);
            }
            if (!ok) {
                (void) cudaGetLastError();
                halo::log::info("halo nemotron_h_moe", "the decode graph did not capture (%s); decoding without it",
                                  err.c_str());
                graph_state_ = -1;
                err.clear();
            } else {
                graph_state_ = 2;
            }
        }
        if (graph_state_ == 2) {
            if (cudaGraphLaunch(graph_, s_) != cudaSuccess)
                return {model::Status::Error, "nemotron_h_moe: the decode graph failed"};
        } else if (!forward(nullptr, 1, r.pos, true, err, true, true)) {
            return {model::Status::Error, err};
        }
        last_rows_ = 1;
    } else {
        if (!forward(r.tokens, r.n_tokens, r.pos, true, err)) return {model::Status::Error, err};
        if (want_graph && graph_state_ == 0) graph_state_ = 1;   // warmed up: the next one-row window captures
    }
    kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling) sp = *r.sampling;
    sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
    sampling_ = sp;
    const int T = r.n_tokens;
    const int hist_len = (T == 1 && r.history && r.history_len > 0) ? std::min(r.history_len, kMaxHist) : 0;
    if (hist_len > 0) {
        if (cudaMemcpyAsync(d_hist_, r.history, (size_t) hist_len * 4, cudaMemcpyHostToDevice, s_) != cudaSuccess)
            return {model::Status::Error, "nemotron_h_moe: history upload failed"};
    }
    kernels::sample_tokens(logits_, T, kVocab, hist_len ? d_hist_ : nullptr, hist_len, sp, picks_, s_);
    if (r.logits &&
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (T - 1) * kVocab, (size_t) kVocab * 4, cudaMemcpyDeviceToHost, s_) !=
            cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: logits copy failed"};
    if (cudaMemcpyAsync(h_picks_, picks_, (size_t) T * 4, cudaMemcpyDeviceToHost, s_) != cudaSuccess ||
        cudaStreamSynchronize(s_) != cudaSuccess)
        return {model::Status::Error, std::string("nemotron_h_moe: ") + cudaGetErrorString(cudaGetLastError())};
    if (r.row_tokens) std::copy(h_picks_, h_picks_ + T, r.row_tokens);
    if (r.next_token) *r.next_token = h_picks_[T - 1];
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.pos == 0) reset_state();
    if (r.pos < 0 || r.pos + r.n_tokens > m_.max_ctx_)
        return {model::Status::Error, "nemotron_h_moe: the prompt passes the context"};
    for (int at = 0; at < r.n_tokens;) {
        const int n = std::min(kChunk, r.n_tokens - at);
        std::string err;
        if (!forward(r.tokens + at, n, r.pos + at, false, err)) return {model::Status::Error, err};
        if (cudaStreamSynchronize(s_) != cudaSuccess)
            return {model::Status::Error, std::string("nemotron_h_moe: ") + cudaGetErrorString(cudaGetLastError())};
        at += n;
        if (r.progress) r.progress(at);
        if (at < r.n_tokens && r.stop && r.stop()) break;
    }
    return {};
}

size_t Session::running_bytes() const {
    const size_t conv = (size_t) m_.h.n_mamba * 3 * kSsmConvDim * 4;
    const size_t state = (size_t) m_.h.n_mamba * kSsmHeads * kSsmHeadDim * kSsmState * 4;
    return sizeof(int64_t) + conv + state;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& rs) {
    rs.head.resize(sizeof(int64_t));
    if (save) std::memcpy(rs.head.data(), &pos, sizeof pos);
    rs.regions.clear();
    const size_t conv = (size_t) m_.h.n_mamba * 3 * kSsmConvDim * 4;
    const size_t state = (size_t) m_.h.n_mamba * kSsmHeads * kSsmHeadDim * kSsmState * 4;
    rs.regions.push_back({conv_state_, conv});
    rs.regions.push_back({ssm_state_, state});
    rs.stream = s_;
    if (save && cudaStreamSynchronize(s_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: the stream failed before a checkpoint"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= last_rows_) return {model::Status::Error, "nemotron_h_moe: no such row"};
    if (cudaMemcpy(out, logits_ + (size_t) row * kVocab, (size_t) kVocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: the logits copy failed"};
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (n <= 0 || row0 < 0 || row0 + n > last_rows_)
        return {model::Status::Error, "nemotron_h_moe: row_logprobs rows out of range"};
    if (top <= 0 || top > kernels::kLogprobMaxTop)
        return {model::Status::Error, "nemotron_h_moe: top out of range"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kDecodeRows, kVocab);
    int32_t* d_picks = (int32_t*) (lp_buf_ + scratch);
    float* d_out = (float*) (d_picks + kDecodeRows);
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * 4, cudaMemcpyHostToDevice, s_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: picks upload failed"};
    kernels::row_logprobs(logits_ + (size_t) row0 * kVocab, n, kVocab, d_picks, top, d_out, lp_buf_, s_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * 4, cudaMemcpyDeviceToHost, s_) !=
            cudaSuccess ||
        cudaStreamSynchronize(s_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: the logprobs kernel failed"};
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    if (cudaMemcpy(d_bias_, bias, (size_t) kVocab * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: the logit bias upload failed"};
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= last_rows_) return {model::Status::Error, "nemotron_h_moe: no such row"};
    if (cudaMemcpy(d_mask_, bias, (size_t) kVocab * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: the mask upload failed"};
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = d_mask_;
    sp.counter += (uint64_t) row;
    sp.n_drawn = 0;
    kernels::sample_tokens(logits_ + (size_t) row * kVocab, 1, kVocab, nullptr, 0, sp, picks_, s_);
    if (cudaMemcpyAsync(h_picks_, picks_, 4, cudaMemcpyDeviceToHost, s_) != cudaSuccess ||
        cudaStreamSynchronize(s_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h_moe: the masked draw failed"};
    token = h_picks_[0];
    return {};
}

model::Result Model::make_session(std::unique_ptr<model::ModelSession>& out) {
    auto s = std::make_unique<Session>(*this);
    std::string err;
    if (!s->init(err)) return {model::Status::Error, err};
    out = std::move(s);
    return {};
}

}  // namespace

std::unique_ptr<model::LoadedModel> load_model(const model::LoadRequest& req, std::string& err) {
    auto m = std::make_unique<Model>();
    if (!m->load(req, err)) return nullptr;
    return m;
}

}  // namespace halo::models::nemotron_h
