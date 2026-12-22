#include "run.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"

namespace halo::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd) {
    // the shared expert and its scalar gate
    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

// A dense layer's FFN (the 27B: ffn_gate, ffn_up, ffn_down at n_ff): the shared expert's projections without its
// scalar gate, straight into the block output the MoE combine would write.  No router, no expert stream.
bool Prefill::Run::Chunk::dense_ffn(const core::LayerView& v) {
    const core::WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                          *wd = need(v, "ffn_down.weight", err);
    if (!wg || !wu || !wd) return false;
    if (!native_proj(m.gemm, wg, m.mixed_h, m.sgate, T, v.name("ffn_gate.weight"), err)) return false;
    if (!native_proj(m.gemm, wu, m.mixed_h, m.sup, T, v.name("ffn_up.weight"), err)) return false;
    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
    return native_proj(m.gemm, wd, m.sh_h, m.bo, T, v.name("ffn_down.weight"), err);
}

}  // namespace halo::prefill
