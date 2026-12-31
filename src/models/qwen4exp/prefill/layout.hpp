#pragma once

#include "common.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/kv_stream.hpp"
#include "halo/models/qwen4exp/kernels/kv_q4.hpp"
#include "halo/models/qwen4exp/decode/native_head.hpp"
#include "halo/models/qwen4exp/kernels/verify_kernels.hpp"
#include "halo/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include <vector>

namespace halo::prefill::detail {

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; return nullptr; }
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

// Keep the gated query, GDN QKV and PLE key whole. They bound all other projections on both supported shapes.
inline int64_t gemm_scratch_elems(const core::ModelGeometry& g) {
    return g.n_embd * std::max({2 * g.n_head * g.head_dim, g.ssm_conv_channels, g.hc_dim()});
}
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// Which layers' experts go through MMQ (both weight types covered; the Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.
constexpr int MMQ_GROUP = 16;                  // maximum experts per product group, which can span several gathers
static_assert(STAGE >= 2 * MMQ_GROUP, "the staging ring holds two groups");
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// A group buffer's down part ends in MMQ_GROUP 16-byte slots after its zeroed tail: each NVFP4 expert's FP32 scale
// tail {s_gate, s_up, s_down, 0}, gathered with it and applied in mmq::swiglu.
constexpr size_t MMQ_SCALES = (size_t) MMQ_GROUP * 16;
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
};

constexpr size_t al256(size_t v) { return (v + 255) & ~(size_t) 255; }

// Dense projections finish before the MMQ gather on the compute stream. The last down product
// finishes before the next dense projection. Neither path shares the cuBLAS workspace with these weights.
struct WeightScratch {
    uint16_t* dense;
    uint8_t* gu;
    uint8_t* down;
};

inline WeightScratch take_weights(Alloc& o, size_t elems, const MmqPlan& mp, bool& ok) {
    const size_t offset = al256(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    const size_t group = mp.any ? offset + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES : 0;
    auto* base = o.take<uint8_t>(std::max(elems * sizeof(uint16_t), group), ok);
    return {reinterpret_cast<uint16_t*>(base), mp.any ? base : nullptr, mp.any && base ? base + offset : nullptr};
}

const MmqPlan& mmq_plan();
float* grp_scales(uint8_t* grp_d);
void take_stage(Alloc& o, const core::SessionState& ss, const halo::kernels::QsaShapes& s,
                halo::kernels::KvHostPools& st, bool& ok);
halo::kernels::QsaAttnPools pools_of(const halo::kernels::KvHostPools& h, const int32_t* table);
uint64_t gdn_qkv_bytes(size_t T);
uint64_t gdn_set_bytes(size_t T);
uint64_t hc_set_bytes(size_t T);
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const halo::kernels::QsaShapes& s);
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused);
bool fused_layout(size_t T, bool src);
/// An NVFP4 pack's prompt experts take the MMQ path (int8 tiles from the pack's NVFP4 blocks, mmq_nvfp4.cu) for every
/// chunk size: the FP4 block-scaled tensor-core path (sm_120a only) was removed with the other Blackwell-only code.
size_t group_rows_cap(size_t T);
// The identity row table's length: Stream-K fixup reads a full tile of ids past the last row.
size_t identity_entries(size_t T);

}  // namespace halo::prefill::detail
