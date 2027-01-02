#include "run.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"

namespace halo::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
    const auto state = [&](const Segment& part) {
        return part.session->gdn_state + (size_t) (gdn_index - part.session->gdn_ord0) * gdn_floats;
    };
    int64_t row = 0;
    for (const auto& part : parts) {
        float* conv = state(part) + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        gdn_conv(conv, m.qkv + row * C, (const float*) wc->data, m.hbuf + row * C, part.rows, m.cs);
        row += part.rows;
    }
    // Finish every convolution before reusing the packed QKV input as recurrence scratch.
    row = 0;
    for (const auto& part : parts) {
        gdn_recurrence(state(part), m.hbuf + row * C, m.gate + row * HV, m.beta + row * HV,
                       m.z + row * ZV, (const float*) wnm->data, EPS, m.qkv, m.y, m.y_h + row * ZV, part.rows, m.cs);
        row += part.rows;
    }
    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
    ++gdn_index;
    return true;
}

}  // namespace halo::prefill
