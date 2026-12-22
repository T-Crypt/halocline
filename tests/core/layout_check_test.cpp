// check_all over a synthetic weight table (host only): the canonical shapes pass; a wrong dimension, a wrong
// engine form, a missing tensor and a tensor of the wrong layer family each fail with a message naming it.  A dense
// geometry (no routed experts, the 27B's widths) takes ffn_gate / ffn_up / ffn_down and no router or shared expert.
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/models/qwen4exp/kernels/q80_proxy.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"
#include "models/qwen4exp/prefill/layout.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/models/qwen4exp/kernels/ngram.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace halo::core {

struct WeightTableFixture {
    static void put(WeightTable& t, const std::string& name, int64_t ne0, int64_t ne1, WeightKind kind) {
        WeightRef r;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        r.kind = kind;
        r.bytes = (uint64_t) r.elements * (kind == WeightKind::Bf16InF32 ? 2u : 4u);
        t.table_[name] = r;
    }
    static void erase(WeightTable& t, const std::string& name) { t.table_.erase(name); }
    static WeightRef* row(WeightTable& t, const std::string& name) { return &t.table_.at(name); }
};

}  // namespace halo::core

using namespace halo::core;

static void build(WeightTable& t, const ModelGeometry& g) {
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool qsa = is_qsa_layer(g, l);
        const std::string p = "blk." + std::to_string(l) + ".";
        auto m = [&](const char* s, int64_t a, int64_t b) { WeightTableFixture::put(t, p + s, a, b, WeightKind::Verbatim); };
        auto v = [&](const char* s, int64_t n, WeightKind k) { WeightTableFixture::put(t, p + s, n, 1, k); };
        m("hc_attn_down.weight", g.hc_dim(), g.hc_lr);
        m("hc_attn_up.weight", g.hc_lr, g.hc_dim());
        m("hc_attn_inject.weight", g.hc_dim(), g.hc);
        m("hc_ffn_down.weight", g.hc_dim(), g.hc_lr);
        m("hc_ffn_up.weight", g.hc_lr, g.hc_dim());
        m("hc_ffn_inject.weight", g.hc_dim(), g.hc);
        if (g.n_expert > 0) {
            m("ffn_gate_inp.weight", g.n_embd, g.n_expert);
            m("ffn_gate_shexp.weight", g.n_embd, g.n_ff);
            m("ffn_up_shexp.weight", g.n_embd, g.n_ff);
            m("ffn_down_shexp.weight", g.n_ff, g.n_embd);
            v("ffn_gate_inp_shexp.weight", g.n_embd, WeightKind::Bf16InF32);
        } else {
            m("ffn_gate.weight", g.n_embd, g.n_ff);
            m("ffn_up.weight", g.n_embd, g.n_ff);
            m("ffn_down.weight", g.n_ff, g.n_embd);
        }
        v("hc_attn_norm.weight", g.hc_dim(), WeightKind::F32);
        v("hc_ffn_norm.weight", g.hc_dim(), WeightKind::F32);
        if (qsa) {
            m("attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim);
            m("attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim);
            m("attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim);
            m("attn_output.weight", g.n_head * g.head_dim, g.n_embd);
            m("indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim);
            m("indexer.k_proj.weight", g.n_embd, g.idx_key_dim);
            v("attn_q_norm.weight", g.head_dim, WeightKind::F32);
            v("attn_k_norm.weight", g.head_dim, WeightKind::F32);
            v("indexer.q_norm.weight", g.idx_key_dim, WeightKind::F32);
            v("indexer.k_norm.weight", g.idx_key_dim, WeightKind::F32);
        } else {
            m("attn_qkv.weight", g.n_embd, g.ssm_conv_channels);
            m("attn_gate.weight", g.n_embd, g.ssm_value_dim);
            m("ssm_out.weight", g.ssm_value_dim, g.n_embd);
            m("ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels);
            m("ssm_alpha.weight", g.n_embd, g.ssm_v_heads);
            m("ssm_beta.weight", g.n_embd, g.ssm_v_heads);
            v("ssm_a", g.ssm_v_heads, WeightKind::F32);
            v("ssm_dt.bias", g.ssm_v_heads, WeightKind::F32);
            v("ssm_norm.weight", g.ssm_state_size, WeightKind::F32);
        }
    }
}

int main() {
    const ModelGeometry g;
    auto check = [](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "layout_check_test: %s\n", what); std::exit(1); }
    };
    std::string err;

    WeightTable t;
    build(t, g);
    check(check_all(t, g, err), "the canonical table was refused");

    // a PLE-off pack: the session layout omits the PLE history rows, and a PLE pack keeps them
    const uint64_t with_ple = session_bytes(g, 128, 10, 0, -1);
    const uint64_t no_ple = session_bytes(g, 128, 10, 0, -1, true);
    check(with_ple - no_ple == (uint64_t) halo::kernels::NG_HIST * halo::kernels::ple_hc_dim() * sizeof(float),
          "optional PLE does not reserve the PLE history bytes");

    // one wrong dimension in a QSA layer's projection
    WeightRef* r = WeightTableFixture::row(t, "blk.7.attn_k.weight");
    r->ne1 += 1;
    check(!check_all(t, g, err), "a wrong dimension passed");
    check(err.find("blk.7.attn_k.weight") != std::string::npos && err.find("ne1") != std::string::npos,
          "the message does not name the tensor and axis");
    r->ne1 -= 1;
    check(check_all(t, g, err), "the restored table was refused");

    // a 1-D tensor in the wrong engine form
    r = WeightTableFixture::row(t, "blk.0.ffn_gate_inp_shexp.weight");
    r->kind = WeightKind::F32;
    check(!check_all(t, g, err) && err.find("ffn_gate_inp_shexp") != std::string::npos, "a wrong form passed");
    r->kind = WeightKind::Bf16InF32;

    // a missing tensor
    WeightRef saved = *WeightTableFixture::row(t, "blk.20.ssm_a");
    WeightTableFixture::erase(t, "blk.20.ssm_a");
    check(!check_all(t, g, err) && err.find("blk.20.ssm_a") != std::string::npos, "a missing tensor passed");
    WeightTableFixture::put(t, "blk.20.ssm_a", saved.ne0, saved.ne1, saved.kind);
    check(check_all(t, g, err), "the restored table was refused");

    // a geometry that disagrees with the pack
    ModelGeometry other = g;
    other.n_ff = 512;
    check(!check_all(t, other, err), "a different geometry passed");

    // the dense line: the 27B's predicted widths (docs/qwen4-27b.md), no routed experts
    ModelGeometry q27;
    q27.n_embd = 5120; q27.n_layers = 64; q27.hc = 4; q27.hc_lr = 640;
    q27.n_expert = 0; q27.n_expert_used = 0; q27.n_ff = 17408;
    q27.n_head = 24; q27.n_head_kv = 4; q27.ssm_v_heads = 48; q27.ssm_value_dim = 6144;
    q27.ssm_conv_channels = 2 * q27.ssm_state_size * q27.ssm_k_heads + q27.ssm_value_dim;
    WeightTable d;
    build(d, q27);
    check(check_all(d, q27, err), "the dense table was refused");
    ModelGeometry routed = q27;
    routed.n_expert = 256; routed.n_expert_used = 8;
    check(!check_all(d, routed, err) && err.find("blk.0.ffn_gate_inp.weight") != std::string::npos,
          "a dense table passed a routed-expert geometry");
    check(!check_all(t, q27, err) && err.find("blk.0.") != std::string::npos, "a routed-expert table passed the dense geometry");
    saved = *WeightTableFixture::row(d, "blk.9.ffn_down.weight");
    WeightTableFixture::erase(d, "blk.9.ffn_down.weight");
    check(!check_all(d, q27, err) && err.find("blk.9.ffn_down.weight") != std::string::npos,
          "a dense layer without ffn_down passed");
    WeightTableFixture::put(d, "blk.9.ffn_down.weight", saved.ne0, saved.ne1, saved.kind);
    WeightTableFixture::row(d, "blk.3.ffn_up.weight")->ne1 = 17407;
    check(!check_all(d, q27, err) && err.find("blk.3.ffn_up.weight") != std::string::npos && err.find("ne1") != std::string::npos,
          "a dense FFN of the wrong width passed");

    // the prefill gr_write_norm_rs kernel holds ceil(n_embd / 256) values per thread in registers: the bound is a
    // compile-time kernel selection, and this checks every built shape picks a bound that covers its width.
    for (const int64_t n : {int64_t{2048}, int64_t{2560}, int64_t{5120}}) {
        const int per = halo::prefill::gr_write_norm_rs_per(n);
        if (per * 256 < n) {
            std::fprintf(stderr, "layout_check_test: gr_write_norm_rs bound %d does not cover n_embd %lld\n", per,
                         (long long) n);
            return 1;
        }
    }
    check(halo::prefill::gr_write_norm_rs_per(2048) == halo::prefill::kGrWriteNormRsPer &&
              halo::prefill::gr_write_norm_rs_per(2560) == halo::prefill::kGrWriteNormRsPer &&
              halo::prefill::gr_write_norm_rs_per(5120) == halo::prefill::kGrWriteNormRsPerWide,
          "gr_write_norm_rs does not select the bound for every built shape");
    // Prompt-side QSA K/V buffers follow the pack's geometry: 2 x 256 for Flash-Next/A3B, 4 x 256 for the 27B.
    // qsa_set_bytes counts Kc and Vc (T x n_head_kv x head_dim floats each); from 2 to 4 KV heads adds exactly
    // two head rows per token to each of K and V.
    {
        halo::prefill::detail::set_dims(q27);
        halo::kernels::QsaShapes s = halo::kernels::qsa_real_shapes();
        s.n_head = q27.n_head; s.n_head_kv = q27.n_head_kv; s.head_dim = q27.head_dim;
        s.idx_n_head = q27.idx_q_heads; s.idx_dim = q27.idx_key_dim;
        check(s.head_dim == 256 && s.n_head_kv == 4, "the 27B QSA shape is not 4 KV heads x 256");
        const uint64_t four = halo::prefill::detail::qsa_set_bytes(16, 256, 16, 256, 32, s);
        s.n_head_kv = 2;
        const uint64_t two = halo::prefill::detail::qsa_set_bytes(16, 256, 16, 256, 32, s);
        const uint64_t want = 2ull * 16 * (4 - 2) * 256 * 4;
        check(four > two && four - two == want, "qsa_set_bytes does not size Kc/Vc for 4 KV heads");
    }
    // The dense drafter's CPU file check: a dense MTP index carries ffn_gate/up/down at N x n_ff (or the HF
    // mlp.gate_proj/up_proj/down_proj names), with no experts section; plan_bytes rejects a missing or wrong FFN.
    {
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "layout_check_mtp_dense";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::filesystem::path dense_path = dir / "dense.bin", index_path = dir / "dense.index";
        {
            std::ofstream f(dense_path, std::ios::binary);
            std::string zeros(4096, '\0');
            f.write(zeros.data(), (std::streamsize) zeros.size());
        }
        const std::string base =
            "fc_embedding.weight q8_0 5120 5120 0 4096\n"
            "fc_hidden.weight q8_0 5120 5120 0 0\n"
            "self_attn.q_proj.weight q8_0 12288 5120 0 0\n"
            "self_attn.k_proj.weight q8_0 1024 5120 0 0\n"
            "self_attn.v_proj.weight q8_0 1024 5120 0 0\n"
            "self_attn.o_proj.weight q8_0 5120 6144 0 0\n";
        const std::string dense_ffn =
            "ffn_gate.weight q8_0 17408 5120 0 0\n"
            "ffn_up.weight q8_0 17408 5120 0 0\n"
            "ffn_down.weight q8_0 5120 17408 0 0\n";
        auto try_plan = [&](const std::string& index, uint64_t& out, std::string& err) {
            std::ofstream f(index_path, std::ios::binary | std::ios::trunc);
            f << index;
            f.close();
            halo::core::MtpFiles files;
            files.dense = halo::core::FileRange(dense_path.string());
            files.index = halo::core::FileRange(index_path.string());
            return halo::core::MtpDrafter::plan_bytes(files, q27, out, err);
        };
        uint64_t bytes = 0;
        std::string mtp_err;
        check(try_plan(base + dense_ffn, bytes, mtp_err) && bytes == 4096,
              "a dense drafter index passed plan_bytes with the wrong size");
        const std::string hf =
            "mlp.gate_proj.weight q8_0 17408 5120 0 0\n"
            "mlp.up_proj.weight q8_0 17408 5120 0 0\n"
            "mlp.down_proj.weight q8_0 5120 17408 0 0\n";
        check(try_plan(base + hf, bytes, mtp_err) && bytes == 4096,
              "the HF dense FFN names passed plan_bytes without the dense size");
        check(!try_plan(base + "ffn_gate.weight q8_0 17408 5120 0 0\nffn_up.weight q8_0 17408 5120 0 0\n",
                        bytes, mtp_err) && mtp_err.find("ffn_down.weight") != std::string::npos,
              "a dense drafter without ffn_down passed plan_bytes");
        std::string wrong = base + dense_ffn;
        const std::string upname = "ffn_up.weight q8_0 17408 5120 0 0";
        wrong.replace(wrong.find(upname), upname.size(), "ffn_up.weight q8_0 17407 5120 0 0");
        check(!try_plan(wrong, bytes, mtp_err) && mtp_err.find("ffn_up.weight") != std::string::npos,
              "a dense drafter with a wrong FFN width passed plan_bytes");
        std::filesystem::remove_all(dir, ec);
    }
    // The draft head's 2-bit copy is sized by the head format: a Q8_0 head at 5120 has 160 blocks per row
    // (q80_proxy_bytes), twice the Q5_K/Q6_K row's 40 uint4 (q5k_proxy_bytes); sizing it with the latter overruns it.
    {
        const int64_t cap = 1024;
        const uint64_t q5 = halo::core::MtpDrafter::proxy_bytes(13, cap, 5120);
        const uint64_t q8 = halo::core::MtpDrafter::proxy_bytes(8, cap, 5120);
        const uint64_t q80 = halo::kernels::q80_proxy_bytes(cap, 5120);
        check(q8 == q80 && q8 == 2 * q5,
              "the Q8_0 draft head proxy at 5120 is not sized by q80_proxy_bytes");
    }
    // The dense 27B prompt path's buffer layout at the full geometry (5120 x 4 KV heads, dense FFN 17408):
    // bytes_needed / layout_fits must count and carve the same buffers without a device.
    {
        halo::core::SessionState ss;
        halo::core::QsaState q0;
        q0.max_cells = 4096;
        q0.n_pages = 1024;
        q0.n_slots = 1024;
        q0.kv_mode = 0;
        ss.qsa_states = &q0;
        ss.k = 0;
        uint64_t used = 0, cap = 0;
        const bool fits = halo::prefill::Prefill::layout_fits(q27, ss, 16, false, &used, &cap);
        check(fits && used <= cap && used > 0, "the dense 27B prefill layout does not fit its own count");
    }
    std::puts("layout_check_test: passed");
}
