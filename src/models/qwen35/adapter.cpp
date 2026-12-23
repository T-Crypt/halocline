// src/models/qwen35/adapter.cpp - the Qwen3.5-family dense hybrid (Qwen3.8-27B): registers the architecture, reads its
// pack into the shared dense stack and hands out its sessions.
#include "models/qwen35/adapter.hpp"

#include "halo/core/diag.hpp"
#include "halo/core/load_progress.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/start_refusal.hpp"
#include "halo/model/flags.hpp"
#include "halo/model/rope_flags.hpp"
#include "halo/program/memory_plan.hpp"
#include "halo/program/options.hpp"
#include "halo/log.hpp"
#include "halo/platform/file.hpp"
#include "halo/platform/memory.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/prefill/moe_mmq.hpp"
#include "halo/program/qwen_forms.hpp"
#include "models/qwen35/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <optional>

namespace halo::models::qwen35 {
namespace {

// the pack's DFlash 2 block drafter's shape (qwen35.dflash.* metadata)
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, std::string& err) {
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
    const auto f = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (float) v->num() : 0.0f; };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    if (const MetaValue* t = gg.get("qwen35.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    if (d.block < 2 || d.block > 8 || d.target_layers.empty() || u("conv_kernel") != 2 || d.n_kv <= 0 ||
        (d.head_dim != 128 && d.head_dim != 256) || d.top_k > 20 || H % d.conv_group) {
        err = halo::core::refuse_settings("qwen35: the pack's block drafter has a shape the engine does not run");
        return false;
    }
    for (int l = 0; l < u("block_count"); ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}


// The device bytes a weight takes: its payload in its card's weight block, 256-byte aligned (load_weights carves every
// tensor from one allocation per card, so the planner counts exactly what the load takes).
// A GGUF's Q8_0 ssm_alpha / ssm_beta go up as BF16 (q8_pair_as_bf16), two bytes a value.
uint64_t weight_bytes(const TensorInfo& t) {
    const bool gate_q8 = t.type == (uint32_t) kTypeQ8_0 && (t.name.ends_with(".ssm_alpha.weight") || t.name.ends_with(".ssm_beta.weight"));
    const uint64_t payload = gate_q8 ? (uint64_t) t.elements() * 2 : tensor_payload_bytes(t);
    return (payload + 255) & ~(uint64_t) 255;
}

// Whether the load places tensor `name` on a card: the layers [lo, hi), and with lo == 0 the head and the drafter in use.
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")) ||
                       (o.drafter == dense::Drafter::Mtp && name.starts_with("mtp.")));
}

// The KV format a --kv value names; `empty` is the model's default, fp16.
bool kv_format(const std::string& kv, dense::KvFormat& out) {
    if (kv.empty() || kv == "fp16") out = dense::KvFormat::Fp16;
    else if (kv == "int8") out = dense::KvFormat::Int8;
    else if (kv == "k8v4") out = dense::KvFormat::K8V4;
    else if (kv == "q4_0") out = dense::KvFormat::Q4;
    else return false;
    return true;
}

// The dense stack's options for a run of these flags (the drafter the pack carries, when drafting).
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, bool vision, const std::string& kv,
                           int64_t kv_resident, const std::string& mtp_kv, int64_t mtp_window, const std::string& draft_vocab) {
    const auto has = [&](const char* name) {
        for (const TensorInfo& t : gg.tensors())
            if (t.name == name) return true;
        return false;
    };
    const bool block = draft && has("dflash.fc.0.weight"), mtp = draft && !block && has("mtp.fc.weight");
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft;
    o.drafter = block ? dense::Drafter::Block : mtp ? dense::Drafter::Mtp : dense::Drafter::None;
    o.vision = vision;
    kv_format(kv, o.kv);
    o.kv_resident = kv_resident;
    o.mtp_format = dense::KvFormat::Fp16;
    dense::mtp_kv_format(mtp_kv, o.mtp_format);   // an unknown value was refused with finish_flags; it keeps fp16
    o.mtp_window = mtp ? mtp_window : 0;
    o.draft_vocab = draft_vocab;   // the load refuses it without the MTP drafter, so a dropped flag cannot pass as a run
    o.arch = "qwen35";
    return o;
}

class Loaded final : public model::LoadedModel {
public:
    ~Loaded() override {
        model_.reset();
        for (auto& [dev, b] : blocks_) cudaFree(b.base);
        if (draft_rows_) cudaFree(draft_rows_);
        if (draft_map_) cudaFree(draft_map_);
        if (embd_) cudaFreeHost(embd_);
        if (embd_dev_) cudaFree(embd_dev_);
        if (fd_ >= 0) platform::close_fd(fd_);
    }

    const model::ModelDesc& desc() const override { return desc_; }

    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override {
        std::string err;
        out = dense::make_session(*model_, err);
        if (!out) return {model::Status::Error, err};
        return {};
    }

    bool load(const model::LoadRequest& req, std::string& err) {
        const std::string& path = req.paths.front();
        const GgufFile gg(path);
        desc_ = describe_meta(gg);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) {
            err = halo::core::refuse_settings(err);
            return false;
        }
        // the rope scaling of the run (rope_flags.hpp): the model's own base and trained context, the pack's keys, the flags
        g.rope.scaling.freq_base = g.rope.theta;
        g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 262144);
        if (!model::resolve_rope_scaling(req.rope, model::rope_keys(gg, "qwen35"), req.max_context, "halo qwen35", g.rope.scaling,
                                         err)) {
            err = halo::core::refuse_settings("qwen35: " + err);
            return false;
        }
        g.rope.theta = (float) g.rope.scaling.freq_base;
        // the longest context: the trained one, or as far as the scaling stretches it
        const int64_t longest = g.rope.scaling.type == kernels::RopeScalingType::None
                                    ? g.context_length
                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
        if (longest > 0 && req.max_context > longest) {
            err = halo::core::refuse_settings("qwen35: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
                  std::to_string((long long) longest) +
                  (g.rope.scaling.type == kernels::RopeScalingType::None ? " (--rope-scaling yarn --rope-scale F extends it)"
                                                                         : " with this rope scaling"));
            return false;
        }
        for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
        dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.vision, req.kv, req.kv_resident,
                                       req.mtp_kv, req.mtp_window, req.draft_vocab);
        const bool want_block = o.drafter == dense::Drafter::Block, want_mtp = o.drafter == dense::Drafter::Mtp;
        dense::BlockDrafter bd_meta;
        if (want_block && !block_meta(gg, bd_meta, g.n_embd, err)) return false;
        fd_ = platform::open_fd_utf8(path);
        if (fd_ < 0) {
            err = "cannot open " + path;
            return false;
        }
        uint64_t total = 0;
        for (const TensorInfo& t : gg.tensors())
            if (!t.name.starts_with("mtp.")) total += tensor_payload_bytes(t);
        core::LoadProgress::announce_total(total);
        core::LoadProgress::plan(core::LoadProgress::cuda(0), total);
        core::LoadProgress progress(core::LoadProgress::cuda(0), total);
        progress_ = &progress;
        if (!reserve_block(gg, o, 0, g.n_layers, err)) return false;   // the weights in one block on the card
        dense::Weights w;
        const int H = g.n_embd;
        // the token embedding stays in page-locked host memory in the pack's type (BF16, or a GGUF quant as the GGUF stores
        // it); the kernels read and dequantize the rows they need
        const auto te_it = tensors_.find("token_embd.weight");
        const int te_type = te_it == tensors_.end() ? kTypeBf16 : (int) te_it->second.type;
        if (!kernels::embed_type_supported(te_type)) {
            err = halo::core::refuse_settings(std::string("qwen35: token_embd.weight is ") + ggml_type_name((uint32_t) te_type) + ", which the embedding kernel does not read");
            return false;
        }
        const TensorInfo* te = need(gg, "token_embd.weight", te_type, (int64_t) H * g.n_vocab, err);
        if (!te) return false;
        if (kernels::iq_row_bytes(te_type, H) * (uint64_t) g.n_vocab != tensor_payload_bytes(*te)) {
            err = "qwen35: token_embd.weight's rows are not whole blocks of its type";
            return false;
        }
        const uint64_t te_bytes = tensor_payload_bytes(*te);
        uint64_t pin_room = 0;
        std::string pin_why;
        bool pin_try = platform::pin_budget_allows(te_bytes, pin_room, pin_why);
        bool embd_pinned = false;
        if (pin_try && cudaHostAlloc(&embd_, te_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            embd_pinned = true;
        } else {
            const cudaError_t e = cudaGetLastError();
            if (pin_try) pin_why = e == cudaSuccess ? "cudaHostAlloc failed" : cudaGetErrorString(e);
            embd_ = nullptr;
        }
        void* dev_embd = nullptr;
        if (embd_pinned) {
            if (!platform::pread_all(fd_, embd_, te_bytes, gg.data_start() + te->offset)) {
                err = "short read of token_embd.weight";
                return false;
            }
            progress.add(te_bytes);
            cudaHostGetDevicePointer(&dev_embd, embd_, 0);
        } else {
            // pageable fallback: the embedding kernels (iq_embed_rows) read the table as a device pointer, so a
            // pageable buffer has no device address; the table is kept in VRAM instead, as NativeEmbed does
            const halo::platform::PinVerdict pv = halo::platform::pin_verdict("token embedding", te_bytes, 0, pin_room, pin_why);
            if (!pv.line.empty()) halo::log::warn("halo", "%s", pv.line.c_str());
            if (cudaMalloc(&embd_dev_, (size_t) te_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "qwen35: token embedding: pinned allocation refused and the " +
                      std::to_string((unsigned long long) (te_bytes >> 20)) + " MiB VRAM fallback failed";
                return false;
            }
            constexpr uint64_t kChunk = 64ull << 20;
            staging_.resize((size_t) std::min<uint64_t>(te_bytes, kChunk));
            for (uint64_t off = 0; off < te_bytes; off += kChunk) {
                const uint64_t n = std::min<uint64_t>(kChunk, te_bytes - off);
                if (!platform::pread_all(fd_, staging_.data(), n, gg.data_start() + te->offset + off) ||
                    cudaMemcpy((uint8_t*) embd_dev_ + off, staging_.data(), (size_t) n, cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "qwen35: reading token_embd.weight failed";
                    return false;
                }
                progress.add(n);
            }
            dev_embd = embd_dev_;
        }
        w.embd = dev_embd;
        w.embd_type = te_type;
        w.embd_row_bytes = kernels::iq_row_bytes(te_type, H);
        w.out_norm = floats(gg, "output_norm.weight", H, err);
        if (!w.out_norm || !linear(gg, "output", g.n_vocab, H, w.head, err)) return false;
        // --draft-vocab: the drafter's head over the tokens the file ranks, its rows gathered from the head as stored.
        // Opt-in: without the flag the drafter scores the full head exactly as before.
        if (!o.draft_vocab.empty()) {
            if (o.drafter != dense::Drafter::Mtp) {
                err = halo::core::refuse_settings("qwen35: --draft-vocab needs the pack's MTP drafter (--spec 2..16)");
                return false;
            }
            std::vector<int32_t> ids;
            if (!dense::read_draft_vocab(o.draft_vocab, g.n_vocab, ids, err)) {
                err = halo::core::refuse_settings("qwen35: " + err);
                return false;
            }
            const uint64_t rows = dense::draft_head_bytes(w.head, (int64_t) ids.size());
            if (!dense::gather_draft_head(w.head, ids, nullptr, w.draft_head, w.draft_map, err)) {
                err = halo::core::refuse_settings("qwen35: " + err);
                return false;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = std::string("qwen35: gathering the draft head failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            draft_rows_ = const_cast<void*>(w.draft_head.w);
            draft_map_ = const_cast<int32_t*>(w.draft_map);
            o.draft_vocab_rows = (int64_t) ids.size();
            dev_bytes_ += rows + (uint64_t) ids.size() * sizeof(int32_t);
            halo::log::info("halo qwen35", "draft head: %zu of %d tokens, rows gathered as stored (%.1f MiB)",
                              ids.size(), g.n_vocab, (double) (rows + (uint64_t) ids.size() * sizeof(int32_t)) / 1048576.0);
        }
        const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L;
            L.kind = g.kinds[(size_t) il];
            if (!layer(gg, g, il, L, err)) return false;
            w.layers.push_back(L);
        }
        if (want_block && !block_drafter(gg, w.dflash, H, err)) return false;
        if (want_mtp) {   // the pack's drafter layer, for --spec
            dense::Mtp& d = w.mtp;
            dense::Layer& L = d.layer;
            L.kind = dense::Mixer::Attention;
            d.norm_e = floats(gg, "mtp.pre_fc_norm_embedding.weight", H, err);
            d.norm_h = floats(gg, "mtp.pre_fc_norm_hidden.weight", H, err);
            d.norm = floats(gg, "mtp.norm.weight", H, err);
            L.attn_norm = floats(gg, "mtp.attn_norm.weight", H, err);
            L.ffn_norm = floats(gg, "mtp.post_attention_norm.weight", H, err);
            L.q_norm = floats(gg, "mtp.attn_q_norm.weight", g.head_dim, err);
            L.k_norm = floats(gg, "mtp.attn_k_norm.weight", g.head_dim, err);
            if (!d.norm_e || !d.norm_h || !d.norm || !L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
                !linear(gg, "mtp.fc", H, 2 * H, d.fc, err) || !linear(gg, "mtp.attn_q", 2 * AQ, H, L.q, err) ||
                !linear(gg, "mtp.attn_k", KV, H, L.k, err) || !linear(gg, "mtp.attn_v", KV, H, L.v, err) ||
                !linear(gg, "mtp.attn_output", H, AQ, L.o, err) || !linear(gg, "mtp.ffn_gate", g.n_ff, H, L.gate, err) ||
                !linear(gg, "mtp.ffn_up", g.n_ff, H, L.up, err) || !linear(gg, "mtp.ffn_down", H, g.n_ff, L.down, err))
                return false;
            d.present = true;
        }
        progress.finish();
        progress_ = nullptr;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        halo::log::info("halo qwen35", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in page-locked RAM; "
                          "%.2f GiB free", n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) tensor_payload_bytes(*te) / 1073741824.0,
                          (double) free_b / 1073741824.0);
        o.host_embedding_bytes = tensor_payload_bytes(*te);
        o.gpu_weight_bytes = dev_bytes_;
        if (o.vision) {
            core::ModelFile file;
            core::ModelSources srcs;
            if (!file.open(path, err)) return false;
            core::model_sources(file, srcs);
            o.mmproj = srcs.vision;
        }
        const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.kv, o.kv_resident, dense::scratch_paths(w),
                                                    o.drafter) +
                                (uint64_t) o.sessions * dense::session_bytes(g, o.max_context, o.drafter == dense::Drafter::Mtp, o.kv,
                                                                             o.kv_resident, o.mtp_format, o.mtp_window,
                                                                             o.draft_vocab_rows);
        if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv, o.kv_resident))
            halo::log::info("halo qwen35", "K/V streaming: %lld of %lld cells per attention layer in VRAM, %.2f GiB in page-locked "
                              "RAM per slot", (long long) dense::resident_cells(o.max_context, o.kv_resident), (long long) o.max_context,
                              (double) host_b / 1073741824.0);
        const uint64_t reserve = (uint64_t) std::max(req.vram_reserve_mib, 0) << 20;
        if (need_b + reserve + (512ull << 20) > free_b) {
            err = halo::core::refuse_settings("qwen35: " + std::to_string((long long) o.sessions) + " session(s) of " + std::to_string((long long) o.max_context) +
                  " cells need " + std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --parallel");
            return false;
        }
        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        return true;
    }

private:
    // layer il's weights (on the current device)
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd;
        const int C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, AQ = g.n_head * g.head_dim;
        const int KV = g.n_kv * g.head_dim;
        const std::string p = "blk." + std::to_string(il) + ".";
        L.kind = g.kinds[(size_t) il];
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        if (!L.attn_norm || !L.ffn_norm) return false;
        if (L.kind == dense::Mixer::Gdn) {
            if (!linear(gg, p + "attn_qkv", C, H, L.qkv, err) || !linear(gg, p + "attn_gate", VD, H, L.z, err) ||
                !linear(gg, p + "ssm_out", H, VD, L.out, err))
                return false;
            L.w_ab = bf16_pair(gg, p + "ssm_alpha.weight", p + "ssm_beta.weight", (int64_t) HV * H, err);
            L.dt = floats(gg, p + "ssm_dt.bias", HV, err);
            L.ssm_a = floats(gg, p + "ssm_a", HV, err);
            L.conv = floats(gg, p + "ssm_conv1d.weight", (int64_t) C * g.gdn_conv, err);
            L.gamma = floats(gg, p + "ssm_norm.weight", g.gdn_state, err);
            if (!L.w_ab || !L.dt || !L.ssm_a || !L.conv || !L.gamma) return false;
        } else {
            if (!linear(gg, p + "attn_q", 2 * AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err))
                return false;
            L.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
            L.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
            if (!L.q_norm || !L.k_norm) return false;
        }
        if (!linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
            return false;
        return true;
    }

    // the pack's DFlash 2 block drafter (dflash.* tensors, qwen35.dflash.* metadata)
    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, std::string& err) {
        if (!block_meta(gg, d, H, err)) return false;
        d.layers.clear();
        d.present = false;
        const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
        const int layers = u("block_count"), ff = u("feed_forward_length");
        const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim, conv = 2 * 2 * (H / d.conv_group);
        for (size_t j = 0; j < d.target_layers.size(); ++j) {
            d.fc.emplace_back();
            if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
        }
        d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
        d.norm = floats(gg, "dflash.norm.weight", H, err);
        if (!d.hidden_norm || !d.norm) return false;
        for (int l = 0; l < layers; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            dense::BlockDrafter::Layer L;
            L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
            L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
            L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
            L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
            L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
            if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm || !L.base_a || !L.base_f ||
                !linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
                !linear(gg, p + "ffn_gate", ff, H, L.gate, err) || !linear(gg, p + "ffn_up", ff, H, L.up, err) ||
                !linear(gg, p + "ffn_down", H, ff, L.down, err) || !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                return false;
            d.layers.push_back(L);
        }
        d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
        d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
        d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
        if (!d.sel_h || !d.pred || !d.succ) return false;
        d.present = true;
        return true;
    }

    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
        return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
    }

    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
        (void) gg;
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = halo::core::refuse_settings("qwen35: the pack has no " + name);
            return nullptr;
        }
        const TensorInfo* t = &it->second;
        if ((int) t->type != type || (int64_t) t->elements() != elems) {
            err = halo::core::refuse_settings("qwen35: " + name + " is not the expected type and size");
            return nullptr;
        }
        return t;
    }

    // One allocation on the current device for the tensors the load places there (on_card's), carved by take().
    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors())
            if (on_card(t.name, o, lo, hi)) bytes += weight_bytes(t);
        int dev = 0;
        cudaGetDevice(&dev);
        Block& b = blocks_[dev];
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            blocks_.erase(dev);
            err = "qwen35: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights on CUDA" +
                  std::to_string(dev);
            return false;
        }
        b.size = bytes;
        return true;
    }
    // `bytes` of the current device's block (256-byte aligned)
    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        int dev = 0;
        cudaGetDevice(&dev);
        const auto it = blocks_.find(dev);
        const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
        if (it == blocks_.end() || it->second.used + need > it->second.size) {
            err = halo::core::refuse_settings("qwen35: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev));
            return nullptr;
        }
        void* d = it->second.base + it->second.used;
        it->second.used += need;
        ++n_tensors_;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        void* d = take(tensor_payload_bytes(t), t.name, err);
        if (!d) return nullptr;
        constexpr uint64_t kChunk = 64ull << 20;
        staging_.resize((size_t) std::min<uint64_t>(tensor_payload_bytes(t), kChunk));
        for (uint64_t off = 0; off < tensor_payload_bytes(t); off += kChunk) {
            const uint64_t n = std::min<uint64_t>(kChunk, tensor_payload_bytes(t) - off);
            if (!platform::pread_all(fd_, staging_.data(), n, gg.data_start() + t.offset + off) ||
                cudaMemcpy((char*) d + off, staging_.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "qwen35: reading " + t.name + " failed";
                return nullptr;
            }
            if (progress_) progress_->add(n);
        }
        dev_bytes_ += tensor_payload_bytes(t);
        return d;
    }

    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
        return t ? (const float*) upload(gg, *t, err) : nullptr;
    }

    // two BF16 tensors in one buffer, the first then the second
    const uint16_t* bf16_pair(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err) {
        auto ia = tensors_.find(a);
        if (ia != tensors_.end() && ia->second.type == (uint32_t) kTypeQ8_0) return q8_pair_as_bf16(gg, a, b, elems, err);
        const TensorInfo* ta = need(gg, a, kTypeBf16, elems, err);
        const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, elems, err) : nullptr;
        if (!tb) return nullptr;
        void* d = take(tensor_payload_bytes(*ta) + tensor_payload_bytes(*tb), a, err);
        if (!d) return nullptr;
        uint64_t at = 0;
        for (const TensorInfo* t : {ta, tb}) {
            staging_.resize((size_t) tensor_payload_bytes(*t));
            if (!platform::pread_all(fd_, staging_.data(), tensor_payload_bytes(*t), gg.data_start() + t->offset) ||
                cudaMemcpy((char*) d + at, staging_.data(), tensor_payload_bytes(*t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "qwen35: reading " + t->name + " failed";
                return nullptr;
            }
            at += tensor_payload_bytes(*t);
            if (progress_) progress_->add(tensor_payload_bytes(*t));
        }
        dev_bytes_ += at;
        return (const uint16_t*) d;
    }

    // bf16_pair of two Q8_0 tensors (a GGUF's ssm_alpha and ssm_beta): each value d q as ggml dequantizes it (fp32), rounded
    // to BF16 (nearest, ties to even) for the gating kernels, which read BF16 rows. The one rounding a GGUF pack's load
    // makes: 2 x 48 x 5,120 values a GDN layer, recorded in docs/roadmap.md (D2).
    const uint16_t* q8_pair_as_bf16(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err) {
        if (elems % 32 != 0) {
            err = halo::core::refuse_settings("qwen35: " + a + " is not whole Q8_0 blocks");
            return nullptr;
        }
        const TensorInfo* ta = need(gg, a, kTypeQ8_0, elems, err);
        const TensorInfo* tb = ta ? need(gg, b, kTypeQ8_0, elems, err) : nullptr;
        if (!tb) return nullptr;
        std::vector<uint16_t> out((size_t) elems * 2);
        size_t o = 0;
        for (const TensorInfo* t : {ta, tb}) {
            staging_.resize((size_t) tensor_payload_bytes(*t));
            if (!platform::pread_all(fd_, staging_.data(), tensor_payload_bytes(*t), gg.data_start() + t->offset)) {
                err = "qwen35: reading " + t->name + " failed";
                return nullptr;
            }
            for (int64_t blk = 0; blk < elems / 32; ++blk) {   // block_q8_0: fp16 d, then 32 int8
                const uint8_t* q = staging_.data() + blk * 34;
                uint16_t hbits;
                std::memcpy(&hbits, q, 2);
                const float d = half_to_float(hbits);
                for (int j = 0; j < 32; ++j) out[o++] = float_to_bf16_rne(d * (float) (int8_t) q[2 + j]);
            }
            if (progress_) progress_->add(tensor_payload_bytes(*t));
        }
        void* d = take(out.size() * 2, a, err);
        if (!d) return nullptr;
        if (cudaMemcpy(d, out.data(), out.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "qwen35: uploading " + a + " failed";
            return nullptr;
        }
        dev_bytes_ += out.size() * 2;
        return (const uint16_t*) d;
    }
    static float half_to_float(uint16_t h) {
        const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
        uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
        if (exp == 0) {
            if (man == 0) bits = sign;
            else {   // subnormal: normalise
                exp = 127 - 15 + 1;
                while (!(man & 0x400)) { man <<= 1; --exp; }
                bits = sign | (exp << 23) | ((man & 0x3ff) << 13);
            }
        } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
        else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    static uint16_t float_to_bf16_rne(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    }

    // `<base>.weight` (a GGUF quant on MMQ, NVFP4_PLANES or F8_E4M3, rows x cols) and, for the last two, its tensor scale `<base>.scale`
    // (F32 [1]; the F8 head's may be F32 [rows], a scale per row)
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        auto it = tensors_.find(base + ".weight");
        if (it == tensors_.end()) {
            err = halo::core::refuse_settings("qwen35: the pack has no " + base + ".weight");
            return false;
        }
        const int type = (int) it->second.type;
        if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) {
            err = halo::core::refuse_settings(err);
            return false;
        }
        if (gguf_block_values(it->second.type) && !prefill::mmq::fits(type, rows)) {
            err = halo::core::refuse_settings("qwen35: " + base + ".weight: MMQ has no " + ggml_type_name(it->second.type) + " tile for " + std::to_string(rows) +
                  " rows on this card");
            return false;
        }
        const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
        if (!t || (int64_t) t->shape[0] != cols) {
            if (err.empty()) err = halo::core::refuse_settings("qwen35: " + base + ".weight has the wrong shape");
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload(gg, *t, err);
        if (!l.w) return false;
        if (type == kTypeNvfp4Planes || type == kTypeF8) {
            auto sc = tensors_.find(base + ".scale");
            if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows && rows > 1) {
                l.row_scales = floats(gg, base + ".scale", rows, err);
                return l.row_scales != nullptr;
            }
            l.scale = floats(gg, base + ".scale", 1, err);
            if (!l.scale) return false;
        }
        return true;
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;        // per CUDA device: its weights, one allocation
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;   ///< the VRAM fallback table when the pinned host allocation was refused
    void* draft_rows_ = nullptr;     // --draft-vocab: the gathered draft head, and its row -> token id map
    int32_t* draft_map_ = nullptr;
    int fd_ = -1;
    std::vector<uint8_t> staging_;
    core::LoadProgress* progress_ = nullptr;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "qwen35"; }
    std::string validate(const GgufFile& g) const override { return halo::core::refuse_settings(validate_meta(g)); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // --gpu-plan's memory section: the load's sizing and its fit check from the pack's tensor table alone (no weight
    // byte is read, nothing is allocated).  Sections: the weights on the card by kind, the token embedding in pinned
    // host RAM, one session's KV and state at the asked context, the shared scratch (window, chunk, streaming stage),
    // the 512 MiB the check keeps for graph capture and runtime slack, and the reserve the start keeps free.
    bool plan_memory(const program::CommonOptions& co, const std::string& path, uint64_t free_bytes,
                     program::MemoryProfile& out, std::string& err) const override {
        const GgufFile gg(path);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) return false;
        dense::Options o = run_options(gg, co.max_context, 1, co.spec, co.spec >= 2, co.vision, co.kv, co.kv_resident,
                                       co.mtp_kv, co.mtp_window, co.draft_vocab);
        if (!o.draft_vocab.empty() && o.drafter == dense::Drafter::Mtp) {
            std::vector<int32_t> ids;
            if (!dense::read_draft_vocab(o.draft_vocab, g.n_vocab, ids, err)) return false;
            o.draft_vocab_rows = (int64_t) ids.size();
        }
        // the scratch paths the pack's on-card tensors run (dense::scratch_paths without loading the weights)
        dense::ScratchPaths paths{false, false};
        uint64_t layers = 0, head = 0, drafter = 0, host = 0;
        int head_type = -1;
        for (const TensorInfo& t : gg.tensors()) {
            if (t.name == "token_embd.weight") { host += tensor_payload_bytes(t); continue; }
            if (!on_card(t.name, o, 0, g.n_layers)) continue;
            const uint64_t b = weight_bytes(t);
            if (t.name.starts_with("blk.")) layers += b;
            else if (t.name.starts_with("output")) { head += b; head_type = (int) t.type; }
            else drafter += b;
            if (t.type == kTypeF8 || t.type == kTypeNvfp4Planes) paths.has_wg = true;
            if (t.type == kTypeNvfp4Planes) paths.has_fp4 = true;
        }
        if (o.drafter == dense::Drafter::Block) paths.has_wg = paths.has_fp4 = true;
        if (o.draft_vocab_rows > 0 && head_type >= 0) {
            const uint64_t row = kernels::iq_row_bytes(head_type, (int) g.n_embd);
            drafter += row * (uint64_t) o.draft_vocab_rows + (uint64_t) o.draft_vocab_rows * 4;   // gathered head + row map
        }
        const uint64_t shared = dense::shared_bytes(g, o.max_context, o.kv, o.kv_resident, paths, o.drafter);
        const uint64_t capture = 512ull << 20;   // the constant term of shared_bytes
        const uint64_t reserve_margin = 512ull << 20;   // the check's slack on top of the reserve
        out = {};
        out.arch = arch();
        out.model = model_name();
        out.kv_format = co.kv;
        out.context = o.max_context;
        out.weights = {{"layers", layers}, {"head", head}, {"drafter", drafter}};
        out.host_weights = host;
        out.kv = (uint64_t) o.sessions * dense::session_bytes(g, o.max_context, o.drafter == dense::Drafter::Mtp, o.kv,
                                                             o.kv_resident, o.mtp_format, o.mtp_window, o.draft_vocab_rows);
        out.sparse = false;
        out.dense = layers + head + drafter;
        out.scratch = shared > capture ? shared - capture : 0;
        out.capture = capture;
        out.reserve = ((uint64_t) std::max(co.vram_reserve_mib, 0) << 20) + reserve_margin;
        out.free_bytes = free_bytes;
        return true;
    }

    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        if (req.paths.empty()) return {model::Status::Error, "qwen35: no model path"};
        auto m = std::make_unique<Loaded>();
        std::string err;
        if (!m->load(req, err)) return {model::Status::Error, err};
        out = std::move(m);
        return {};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (model::parse_rope_flag(a, args, o.rope)) {}
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else if (a == "--mtp-kv") o.mtp_kv = args.next("--mtp-kv");
        else if (a == "--mtp-window") o.mtp_window = std::atoll(args.next("--mtp-window"));
        else if (a == "--long-context") o.long_context = true;
        else if (a == "--draft-vocab") o.draft_vocab = args.next("--draft-vocab");
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--draft-costs") o.draft_costs = args.next("--draft-costs");
        else if (a == "--draft-log") halo::core::diagnostics().draft_log = args.next("--draft-log");
        else if (a == "--profile") halo::core::diagnostics().profile = true;
        else return false;
        return true;
    }

    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode); the default
    // is 8, the window every dense measurement and both llama-swap entries run, and the sparse path's default
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? kDefaultSpec : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.draft_costs != "measured" && o.draft_costs != "fixed") {
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings("--draft-costs must be measured or fixed").c_str());
            return 2;
        }
        // --long-context: the 262K profile. The cache is the one choice it makes outright (a different --kv is refused,
        // not silently replaced); the context and the drafter's ring are defaults that a given flag keeps.
        if (o.long_context) {
            if (!o.kv.empty() && o.kv != "q4_0") {
                char why[256];
                std::snprintf(why, sizeof why, "--long-context is the rotated 4-bit cache (--kv q4_0): drop --kv %s, or "
                              "drop --long-context to keep it", o.kv.c_str());
                halo::log::error("halo qwen35", "%s", halo::core::refuse_settings(why).c_str());
                return 2;
            }
            o.kv = "q4_0";
            if (!o.max_context_given) o.max_context = kLongContext;
            // the engine's own report of a flag that costs quality: the start warns, --serve reports it (INFO lossy=)
            o.lossy.push_back({"--long-context", "--long-context stores K and V as rotated 4-bit blocks"});
        }
        dense::KvFormat fmt = dense::KvFormat::Fp16;
        if (!kv_format(o.kv, fmt)) {
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings("--kv " + o.kv + ": fp16 (the default), int8, k8v4 or q4_0").c_str());
            return 2;
        }
        // neither 4-bit form has a streamed layout: a cell's blocks are not a byte range that maps one-to-one onto
        // fp16's rows
        if ((fmt == dense::KvFormat::K8V4 || fmt == dense::KvFormat::Q4) && o.kv_resident > 0 && o.kv_resident < o.max_context) {
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings("--kv " + o.kv + " does not support --kv-resident streaming").c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "halo qwen35")) return code;
        if (o.kv_resident < 0) {
            char why[128];
            std::snprintf(why, sizeof why, "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                          (long long) o.kv_resident);
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings(why).c_str());
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            char why[64];
            std::snprintf(why, sizeof why, "--spec %d: 0 (off) to 16", o.spec);
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings(why).c_str());
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? kDefaultSpec : 0;
        // the drafter's own cache flags, against the drafter this run will load
        const dense::Drafter kind = o.spec >= 2 ? drafter_kind(o.model) : dense::Drafter::None;
        if (o.long_context) {
            // with a drafter, its cache is the int8 ring over the last 32K cells: 262,144 fits only so (53 MiB to spare
            // on UD-Q4_K_XL with --vision cpu, W22); without one there is nothing to set
            if (kind != dense::Drafter::None) {
                if (o.mtp_kv.empty()) o.mtp_kv = "int8";
                if (o.mtp_window == 0) o.mtp_window = kLongContextDraftWindow;
            }
            halo::log::info("halo qwen35", "--long-context: --kv q4_0 --max-context %lld%s%s%s (rotated 4-bit K and V; the "
                            "default formats score closer to BF16, docs/precision/qwen38-27b.md)",
                            (long long) o.max_context, kind != dense::Drafter::None ? " --mtp-kv " : "",
                            kind != dense::Drafter::None ? o.mtp_kv.c_str() : "",
                            kind != dense::Drafter::None ? (" --mtp-window " + std::to_string((long long) o.mtp_window)).c_str() : "");
        }
        if (const std::string why = dense::mtp_option_error(!o.mtp_kv.empty(), o.mtp_kv, o.mtp_window, kind); !why.empty()) {
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings(why).c_str());
            return 2;
        }
        if (const std::string why = dense::draft_vocab_option_error(!o.draft_vocab.empty(), kind); !why.empty()) {
            halo::log::error("halo qwen35", "%s", halo::core::refuse_settings(why).c_str());
            return 2;
        }
        if (o.spec >= 2 && !has_drafter(o.model)) {
            halo::log::warn("halo qwen35", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kDefaultSpec = 8;   // the sweep that picked 8: evals/2026-11-17/halocline-kv-kld
    static constexpr int64_t kLongContext = 262144;            // --long-context: the model's native context
    static constexpr int64_t kLongContextDraftWindow = 32768;  // and the drafter's ring (W22's fit)
    static bool has_drafter(const std::string& path) { return drafter_kind(path) != dense::Drafter::None; }
    static dense::Drafter drafter_kind(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return dense::Drafter::None;
        const core::Json* t = file.meta().get("tensors");
        if (t == nullptr) return dense::Drafter::None;
        // the one run_options picks when a pack carries both
        if (t->get("dflash.fc.0.weight") != nullptr) return dense::Drafter::Block;
        return t->get("mtp.fc.weight") != nullptr ? dense::Drafter::Mtp : dense::Drafter::None;
    }
    const char* model_name() const override { return "Qwen3.8-27B"; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace halo::models::qwen35
