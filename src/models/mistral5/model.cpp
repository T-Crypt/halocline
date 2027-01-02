// src/models/mistral5/model.cpp - Mistral 5 Nano (95B-A7B-Preview) text sessions in Halocline.
#include "model.hpp"
#include "vision.hpp"
#include <immintrin.h>

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/diag.hpp"
#include "halo/core/conversation_cache.hpp"
#include "halo/core/elastic_arena.hpp"
#include "halo/core/expert_cache.hpp"
#include "halo/core/expert_stage.hpp"
#include "halo/core/expert_source.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/pcie_probe.hpp"
#include "halo/core/ram_load.hpp"
#include "halo/core/progress.hpp"
#include "halo/core/telemetry_shm.hpp"
#include "halo/core/telemetry_writer.hpp"
#include "halo/core/vmm.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/cpu/cpu_quota.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/models/mistral5/iq_native_m5.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/models/mistral5/cvec_m5.hpp"
#include "halo/models/mistral5/cvec_loader_m5.hpp"
#include "halo/kernels/elementwise.hpp"
#include "halo/models/mistral5/expert_fetch_m5.hpp"
#include "halo/kernels/head_rows.hpp"
#include "halo/kernels/logprobs.hpp"
#include "halo/kernels/sampler.hpp"
#include "halo/models/mistral5/sampler_m5.hpp"
#include "halo/log.hpp"
#include "halo/models/mistral5/bf16x.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/host_kv.hpp"
#include "halo/models/mistral5/kv_union.hpp"
#include "halo/models/mistral5/options.hpp"
#include "halo/platform/file.hpp"
#include "halo/platform/cpu.hpp"
#include "halo/platform/mapped_file.hpp"
#include "halo/platform/memory.hpp"
#include "halo/program/auto_plan.hpp"
#include "halo/program/host_rates.hpp"
#include "halo/program/probe_rates.hpp"
#include "halo/models/mistral5/prefill_m5.hpp"
#include "halo/ggml/ggml.h"
#include "draft_vocab.hpp"
#include "expert_group.hpp"
#include "expert_stage.hpp"
#include "cpu_expert.hpp"
#include "graph_plan.hpp"
#include "logits_view.hpp"
#include "mxfp8_pack.hpp"
#include "parked_cells.hpp"
#include "sparse_bypass.hpp"
#include "expert_slot_cache.hpp"
#include "state_slots.hpp"
#include "reset_extents.hpp"
#include "telemetry_view.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <system_error>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace halo::models::mistral5 {
namespace hk = ::halo::kernels;
namespace m5k = ::halo::mistral5::kernels;
namespace f8 = fp8;
namespace hkv = halo::models::mistral5::host_kv;
namespace mmq = ::halo::mistral5::mmq;
using model::Result;
namespace {

constexpr int kH = 3072;
constexpr int kVocab = 262144;
constexpr int kBlocks = 40;
constexpr int kGdpLayers = 32;
constexpr int kSparseLayers = 8;
constexpr int kExpertLayers = kMoeLayers + 1;  // target MoE layers, then the MTP layer (ordinal 28)
constexpr int kMtpLayer = kMoeLayers;
constexpr int kSwapSpares = 64;
constexpr int kMaxRows = 8;      // decode/spec window rows and old-path capacity
constexpr int kMinPrefillRows = 256;   // smallest automatic prefill block
constexpr int kMaxPrefillRows = 16384;   // largest prompt block
constexpr int kMoePrefillTaskRows = 96;
constexpr int kMoePrefillTaskMax = 640;
constexpr int kLayerMajorSpanTokens = 65536;
constexpr int kMinHistoryRows = 4;  // below the measured crossover, use the single-row projections (MTP-HISTORY.md)
constexpr int kMaxWindow = 8;    // the 1-token anchor plus up to a 7-token MTP drafter
constexpr int64_t kMtpWindowSlack = 15;
constexpr int64_t kMtpRingMin = 32;
constexpr int64_t kDefaultDraftRows = 32768;  // the draft head's leading rows: all specials plus the most frequent Tekken ranks
constexpr int kDenseLayers = 4;
constexpr int kMoeLatent = 768;
constexpr int kMoeHidden = 4096;

constexpr size_t kExpertWorkspace = (2 * kMoeLatent * kMoeHidden + kGroupEntries * kMoeHidden) * sizeof(uint16_t);
constexpr size_t kBlasWorkspace = 32ull << 20;
constexpr int64_t kInternalElasticSegmentBytes = 64ll << 20;
constexpr int kDenseHidden = 12288;
constexpr size_t kQ8WeightBytes = (size_t) kH * (size_t) kDenseHidden / 32u * 34u;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kGdpHeads = 24;
constexpr int kGdpK = 128;
constexpr int kGdpV = 64;
constexpr int kHouse = 3;
constexpr int kConvCh = 16896;  // 3072 + 9216 + 4608
constexpr int kSparseHeads = 16;
constexpr int kSparseHeadDim = 256;
constexpr int kAttnMaxSplits = 8;
constexpr int kSparseTopK = 2048;
static_assert(kAttnMaxSplits * kSparseHeadDim == kSparseTopK && kMaxWindow == 8 && kSparseHeads == 16);
constexpr int kKvRecentCells = 4096;
static_assert((kKvRecentCells & (kKvRecentCells - 1)) == 0, "the recent KV ring uses a power-of-two mask");
constexpr int kMaxScoreBatch = 256;  // prefill indexer rows per score/selection pass
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr float kEps = 1e-5f;
constexpr float kIdxEps = 1e-6f;
constexpr float kIdxScale = 0.044194173824159216f;  // 128^-0.5 * 4^-0.5
constexpr float kRoutedScale = 3.16f;
constexpr float kMaxForget = 0.1f;
constexpr uint64_t kBlobBytes = 3342336;
static_assert(kBlobBytes % 16 == 0, "the PCIe staging kernel copies 16-byte words");
constexpr int kPciePlanSlots = 64;
constexpr int kNativeBatchRows = kMaxWindow;
constexpr int kNativeGroupedRows = 512;  // prompt blocks that use the grouped small-group path
constexpr int kNativeGroupedCols = 4096;
constexpr size_t kQ8_1BlockBytes = 36;

struct NativeExpertFormat {
    bool mxfp4 = false;
    int w1_type = -1;
    int w2_type = -1;
    uint64_t w1_bytes = 0;
    uint64_t w2_bytes = 0;
    uint64_t blob_bytes = 0;
};

struct NativeWeight {
    int type = -1;
    int n_in = 0;
    int n_out = 0;
    uint64_t bytes = 0;
};

enum class PcieWindow { Off, Verify, Batch };
constexpr const char* kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// The cells a windowed drafter's ring holds: its window, the slack one pass writes before it reads, and at least
// one sweep chunk. Zero when the window reaches the context or the ring would not save cells.
int64_t mtp_ring_cap(int64_t max_context, int64_t window) {
    if (window <= 0 || max_context <= 0 || window >= max_context) return 0;
    const int64_t cells = std::max(kMtpRingMin, window + kMtpWindowSlack);
    return cells < max_context ? cells : 0;
}

// Use more independent query rows at short contexts while keeping score storage bounded.
int score_rows(int64_t max_ctx) {
    return (int) std::clamp<int64_t>((8 << 20) / max_ctx, 16, 128);
}
constexpr bool use_topk_workspace(int rows, int64_t width) {
    return rows <= kMaxWindow ? width >= 16384 : width > 65536;
}

constexpr size_t kArenaAlign = 256;
inline size_t align_arena(size_t n) { return (n + kArenaAlign - 1) / kArenaAlign * kArenaAlign; }

// Keep the staged FP8 KV rows in L2 while attention reads them.
void set_l2_persisting_window(cudaStream_t stream, void* base, size_t bytes) {
    if (base == nullptr || bytes == 0) return;
    int dev = 0;
    int max_persist = 0, max_window = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess ||
        max_persist <= 0 || max_window <= 0) {
        (void) cudaGetLastError();
        return;
    }
    const size_t window = std::min(bytes, (size_t) max_window);
    if (window == 0) return;
    const size_t set_aside = std::min(window, (size_t) max_persist);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base;
    attr.accessPolicyWindow.num_bytes = window;
    attr.accessPolicyWindow.hitRatio = window <= set_aside ? 1.0f : (float) set_aside / (float) window;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess)
        (void) cudaGetLastError();
}

void prepare_q8_mmq() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (!mmq::built() || !mmq::fits(GGML_TYPE_Q8_0, 128)) return;
        mmq::load(GGML_TYPE_Q8_0, 128);
        mmq::load(GGML_TYPE_Q8_0, 24);
    });
}

void prepare_native_mmq(const std::unordered_map<const uint16_t*, NativeWeight>& weights) {
    static std::mutex mu;
    static std::vector<std::pair<int, bool>> loaded;
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& item : weights) {
        const NativeWeight& l = item.second;
        const bool fallback = l.n_out % 128 != 0;
        const auto key = std::make_pair(l.type, fallback);
        if (std::find(loaded.begin(), loaded.end(), key) != loaded.end()) continue;
        mmq::load(l.type, l.n_out);
        loaded.push_back(key);
    }
}

// One row arena is either the permanent decode set (kMaxRows rows) or the prefill set mapped into the borrowed
// elastic region.  The layout is bump-carved in this order, and row_arena_bytes() counts the same order.
struct RowArena {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    uint16_t *streams = nullptr, *input_rows = nullptr, *tc_x16 = nullptr, *tc_xlo16 = nullptr;
    float *norm = nullptr, *shortcut = nullptr, *update = nullptr, *hid = nullptr;
    float *moe_latent_in = nullptr, *moe_latent_out = nullptr, *latent = nullptr, *router_logits = nullptr;
    float *a = nullptr, *b = nullptr, *gdp_gate = nullptr, *decay = nullptr, *beta = nullptr;
    float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr, *qconv = nullptr, *kconv = nullptr, *vconv = nullptr;
    float *gdp_raw = nullptr, *gdp_gated = nullptr;
    float *sa_q = nullptr, *sa_k = nullptr, *sa_v = nullptr, *sa_attn = nullptr;
    float *idx_qin = nullptr, *idx_q = nullptr, *idx_kraw = nullptr, *idx_k = nullptr, *idx_w = nullptr;
    float* expert_partials = nullptr;
    int32_t *router_ids_dev = nullptr, *pick_dev = nullptr;
    float* expert_w_dev = nullptr;
    uint64_t* expert_ptrs_dev = nullptr;
    int32_t* group_rows_dev = nullptr;
    uint64_t* group_blob_dev = nullptr;
    uint8_t* idx_q8 = nullptr;
    float* idx_w8 = nullptr;
    uint16_t *kv_stage_k = nullptr, *kv_stage_v = nullptr;
    uint8_t* kv_stage_fp8 = nullptr;
    uint8_t* q8_act = nullptr;
    uint8_t* native_act = nullptr;
    size_t native_act_bytes = 0;
    uint16_t* moe_scratch = nullptr;
};

struct RowBump {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t used = 0;
    bool ok = true;

    template <class T>
    T* take(size_t count) {
        used = align_arena(used);
        const size_t bytes = count * sizeof(T);
        if (base != nullptr && (bytes > cap || used > cap - bytes)) {
            ok = false;
            return nullptr;
        }
        T* p = base != nullptr ? reinterpret_cast<T*>(base + used) : nullptr;
        used += bytes;
        return p;
    }
};

void layout_row_arena(RowBump& b, int rows, bool kv_fp8, bool native_trunk, bool q8_prompt, int64_t stage_cells,
                      RowArena* out, bool with_tensor_scratch = false) {
    const size_t R = (size_t) rows;
    RowArena tmp;
    tmp.base = b.base;
    tmp.streams = b.take<uint16_t>(R * 3 * kH);
    tmp.input_rows = b.take<uint16_t>(R * kH);
    tmp.norm = b.take<float>(R * kH);
    tmp.shortcut = b.take<float>(R * kH);
    tmp.update = b.take<float>(R * kH);
    const size_t b_bytes = R * kConvCh * sizeof(float);
    const size_t dots_bytes = (size_t) kIdxHeads * (size_t) (8u << 20) * sizeof(float);
    constexpr int kTcSplitCols = 2 * kH;
    const size_t split_bytes = R * kTcSplitCols * sizeof(uint16_t);
    const size_t act_bytes = R * kDenseHidden * sizeof(uint16_t);
    const bool alias_tail = b_bytes >= dots_bytes &&
                            b_bytes - dots_bytes >= std::max(act_bytes, 2 * split_bytes);
    if (!alias_tail) tmp.hid = b.take<float>(R * kH);
    tmp.moe_latent_in = b.take<float>(R * kMoeLatent);
    tmp.moe_latent_out = b.take<float>(R * kMoeLatent);
    tmp.latent = b.take<float>(R * kMoeLatent);
    tmp.router_logits = b.take<float>(R * kExperts);
    tmp.a = b.take<float>(R * kConvCh);
    tmp.b = b.take<float>(R * kConvCh);
    tmp.gdp_gate = b.take<float>(R * 1536);
    tmp.decay = b.take<float>(R * 24);
    tmp.beta = b.take<float>(R * 72);
    tmp.router_ids_dev = b.take<int32_t>(R * kTopK);
    tmp.pick_dev = b.take<int32_t>(R);
    tmp.expert_w_dev = b.take<float>(R * kTopK);
    tmp.expert_ptrs_dev = b.take<uint64_t>(R * kTopK);
    tmp.group_rows_dev = b.take<int32_t>(3 * R * kTopK);
    tmp.group_blob_dev = b.take<uint64_t>(R * kTopK);
    if (kv_fp8) {
        tmp.idx_q8 = b.take<uint8_t>(R * 512);
        tmp.idx_w8 = b.take<float>(R * 4);
    }
    if (alias_tail) {
        uint8_t* tail = reinterpret_cast<uint8_t*>(tmp.b) + dots_bytes;
        tmp.hid = reinterpret_cast<float*>(tail);
        tmp.tc_x16 = reinterpret_cast<uint16_t*>(tail);
        tmp.tc_xlo16 = reinterpret_cast<uint16_t*>(tail + split_bytes);
    } else {
        tmp.tc_x16 = b.take<uint16_t>(R * kDenseHidden);
        tmp.tc_xlo16 = b.take<uint16_t>(R * kTcSplitCols);
    }
    if (native_trunk) {
        tmp.native_act_bytes = mmq::q8_bytes((int64_t) R, (int64_t) kDenseHidden);
        tmp.native_act = b.take<uint8_t>(tmp.native_act_bytes);
    }
    tmp.expert_partials = b.take<float>(R * kTopK * kMoeLatent);
    if (with_tensor_scratch)
        tmp.moe_scratch = b.take<uint16_t>(
            std::max((kExpertWorkspace + sizeof(uint16_t) - 1) / sizeof(uint16_t),
                     (size_t) R * 2 * (size_t) kMoeLatent));
    else
        tmp.moe_scratch = b.take<uint16_t>((size_t) R * 2 * (size_t) kMoeLatent);
    if (stage_cells > 0) {
        if (kv_fp8) {
            tmp.kv_stage_fp8 = b.take<uint8_t>((size_t) stage_cells * f8::kKvRowBytes);
        } else {
            tmp.kv_stage_k = b.take<uint16_t>((size_t) stage_cells * kSparseHeadDim);
            tmp.kv_stage_v = b.take<uint16_t>((size_t) stage_cells * kSparseHeadDim);
        }
    }
    if (q8_prompt && with_tensor_scratch && R >= 1024) {
        const size_t q8_act_bytes = mmq::q8_bytes((int64_t) R, kNativeGroupedCols);
        if (alias_tail && b_bytes - dots_bytes - act_bytes >= q8_act_bytes) {
            if (tmp.b != nullptr)
                tmp.q8_act = reinterpret_cast<uint8_t*>(tmp.b) + dots_bytes + act_bytes;
        } else {
            tmp.q8_act = b.take<uint8_t>(q8_act_bytes);
        }
    }
    if (tmp.a != nullptr) {
        tmp.qraw = tmp.a;
        tmp.kraw = tmp.qraw + R * 3072;
        tmp.vraw = tmp.kraw + R * 9216;
        tmp.qconv = tmp.b;
        tmp.kconv = tmp.qconv + R * 3072;
        tmp.vconv = tmp.kconv + R * 9216;
        tmp.gdp_raw = tmp.a;
        tmp.gdp_gated = tmp.gdp_raw + R * 1536;
        tmp.sa_q = tmp.a;
        tmp.sa_k = tmp.sa_q + R * 4096;
        tmp.sa_v = tmp.sa_k + R * 256;
        tmp.sa_attn = tmp.sa_v + R * 256;
        tmp.idx_qin = tmp.sa_attn + R * 4096;
        tmp.idx_q = tmp.idx_qin + R * kH;
        tmp.idx_kraw = tmp.idx_q + R * 512;
        tmp.idx_k = tmp.idx_kraw + R * 128;
        tmp.idx_w = tmp.idx_k + R * 128;
    }
    if (out != nullptr) *out = tmp;
}

size_t row_arena_bytes(int rows, bool kv_fp8, bool native_trunk) {
    RowBump b;
    layout_row_arena(b, rows, kv_fp8, native_trunk, false, 0, nullptr, false);
    return align_arena(b.used);
}

size_t prefill_scratch_vram_bytes(int rows, int64_t stage_cells, bool kv_fp8, bool native_trunk, bool q8_prompt) {
    RowBump b;
    layout_row_arena(b, rows, kv_fp8, native_trunk, q8_prompt, stage_cells, nullptr, true);
    return align_arena(b.used);
}

inline size_t elastic_round(uint64_t bytes, uint64_t gran) {
    return (size_t) ((bytes + gran - 1) / gran * gran);
}

size_t indexer_floor_bytes(int64_t max_ctx, int64_t floor_cells, bool kv_fp8, uint64_t gran) {
    const int64_t cells = std::min<int64_t>(std::max<int64_t>(floor_cells, 0), max_ctx);
    const uint64_t row = kv_fp8 ? (uint64_t) f8::kIndexerRowBytes : (uint64_t) kIdxDim * 2;
    return (size_t) kSparseLayers * elastic_round((uint64_t) cells * row, gran);
}

size_t indexer_max_bytes(int64_t max_ctx, bool kv_fp8, uint64_t gran) {
    const uint64_t row = kv_fp8 ? (uint64_t) f8::kIndexerRowBytes : (uint64_t) kIdxDim * 2;
    return (size_t) kSparseLayers * elastic_round((uint64_t) max_ctx * row, gran);
}

// Fixed session VRAM (everything except the borrowed prefill block): the permanent decode row arena,
// KV/indexer caches (the indexer only its elastic floor), running state, logits, scores, MTP buffers and
// the permanent expert scratch blobs.
int64_t kv_recent_window(int64_t max_ctx, int64_t kv_resident, bool streamed) {
    if (!streamed) return 0;
    return max_ctx - kv_resident >= kKvRecentCells ? (int64_t) kKvRecentCells : 0;
}

size_t session_fixed_vram_bytes(int64_t max_ctx, bool draft, bool kv_fp8, int64_t kv_resident,
                                int64_t mtp_window, int64_t indexer_floor_cells, uint64_t gran, bool native_trunk) {
    const bool streamed = kv_resident > 0 && kv_resident < max_ctx;
    const int64_t ring = kv_recent_window(max_ctx, kv_resident, streamed);
    const int64_t kv_dev_cells = streamed ? kv_resident + ring : max_ctx;
    size_t n = (size_t) kH * 4                                         // tail_
             + (size_t) kTopK * kMoeHidden * 4                         // expert_h_
             + (size_t) kMaxRows * kVocab * 4                          // logits_
             + (size_t) kMaxWindow * kSparseHeads * kAttnMaxSplits * (kSparseHeadDim + 2) * 4  // attention splits
             + 4                                                        // pick_zero_
             + (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4     // gdp_state_
             + (size_t) kGdpLayers * 3 * kConvCh * 4                   // conv_state_
             + row_arena_bytes(kMaxRows, kv_fp8, native_trunk);       // permanent decode rows
    if (kv_fp8) {
        n += (size_t) kSparseLayers * (size_t) kv_dev_cells * (size_t) f8::kKvRowBytes;
    } else {
        n += (size_t) kSparseLayers * (size_t) kv_dev_cells * ((size_t) kSparseHeadDim * 2 * 2);
    }
    if (ring > 0) n += (size_t) kSparseLayers * (size_t) ring * sizeof(int32_t);
    n += indexer_floor_bytes(max_ctx, indexer_floor_cells, kv_fp8, gran);
    if (draft) {
        const int64_t ring = mtp_ring_cap(max_ctx, mtp_window);
        const int64_t mtp_cells = ring > 0 ? ring : max_ctx;
        const bool mtp_streamed = streamed && ring == 0;
        const int64_t mtp_dev_cells = mtp_streamed ? kv_resident : mtp_cells;
        n += (size_t) mtp_dev_cells * kSparseHeadDim * 2 * 2;         // mtp_kv_cache_
        n += kv_fp8 ? (size_t) mtp_cells * (size_t) f8::kIndexerRowBytes : (size_t) mtp_cells * kIdxDim * 2;
        n += (size_t) 15 * kH * 4                                     // mtp_embed_, cat(2), x, normed, normed_ffn,
                                                                      // attn_out, res, routed_in, shared, routed_up,
                                                                      // chain0, chain1, final_pre, idx_qin
           + (size_t) 4 * 4096 * 4                                    // mtp_a_, mtp_b_, mtp_q_, mtp_attn_
           + (size_t) (256 + 256 + 512 + 128 + 128 + 4) * 4
           + (size_t) 3 * kMoeLatent * 4
           + (size_t) kTopK * kMoeHidden * 4
           + (size_t) (kExperts + kVocab) * 4
           + (size_t) kMaxWindow * hk::kLogprobStride * 4
           + (size_t) hk::row_logprobs_scratch_floats(1, kVocab) * 4;
    }
    return n;
}

// The model-wide run lock permits one scratch allocation across all sessions.
size_t shared_scratch_vram_bytes(int64_t max_ctx, bool kv_fp8, bool draft, bool streamed, bool mx_trunk,
                                 uint64_t expert_slot_bytes) {
    size_t n = (size_t) score_rows(max_ctx) * (size_t) max_ctx * 4
             + (size_t) kMaxScoreBatch * kSparseTopK * 4
             + (size_t) std::max(kTopK, kGroupScratchBlobs) * (size_t) expert_slot_bytes
             + (size_t) kGroupEntries * kMoeHidden * 4
             + kernels::indexer_topk_workspace_bytes()
             + kernels::gdp_scan_tc_scratch_bytes()
             + kQ8WeightBytes
             + kBlasWorkspace;
    if (streamed) {
        n += hkv::scratch_bytes(kv_fp8, draft, kSparseTopK, kSparseHeadDim, f8::kKvRowBytes, kMaxWindow, kMaxWindow);
        n += kernels::kv_union_workspace_bytes() + (size_t) kMaxWindow * kSparseTopK * sizeof(int32_t);
    }
    if (mx_trunk) n += (size_t) kDenseHidden * kH * 2;
    return n;
}

uint64_t cache_slot_cost(uint64_t bytes) { return ((bytes + 255) / 256) * 256; }

struct LayeredCachePlan {
    int slots = 0;
    std::vector<int32_t> layer_slots;
    uint64_t bytes = 0;
};

bool layered_cache_geometry(int slots, const std::vector<uint64_t>& layer_bytes, LayeredCachePlan& plan) {
    plan = {};
    if (slots <= 0) return true;
    const int n_layers = (int) layer_bytes.size();
    if (n_layers <= 0 || n_layers > kExpertLayers) return false;
    const bool draft = n_layers > kMoeLayers;
    if (n_layers != (draft ? kExpertLayers : kMoeLayers)) return false;
    const std::vector<int> offsets = expert_slot_offsets(slots, kExperts, kTopK, draft, 64);
    if ((int) offsets.size() != n_layers + 1 || offsets.back() != slots) return false;
    plan.layer_slots.resize((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) {
        const int n = offsets[(size_t) l + 1] - offsets[(size_t) l];
        if (n < 0 || n > kExperts) return false;
        const uint64_t cap = cache_slot_cost(layer_bytes[(size_t) l]);
        if (n > 0 && cap > (std::numeric_limits<uint64_t>::max() - plan.bytes) / (uint64_t) n) return false;
        plan.layer_slots[(size_t) l] = n;
        plan.bytes += (uint64_t) n * cap;
    }
    plan.slots = slots;
    return true;
}

LayeredCachePlan plan_layered_cache(int max_slots, uint64_t budget, const std::vector<uint64_t>& layer_bytes) {
    LayeredCachePlan out;
    if (max_slots <= 0 || layer_bytes.empty()) return out;
    const int cap = std::min(max_slots, (int) layer_bytes.size() * kExperts);
    for (int slots = 1; slots <= cap; ++slots) {
        LayeredCachePlan p;
        if (layered_cache_geometry(slots, layer_bytes, p) && p.bytes <= budget) out = std::move(p);
    }
    return out;
}

int verify_state_slots(int spec) { return std::clamp(spec, 1, kMaxWindow); }

size_t verify_state_bytes(int slots) {
    if (slots <= 0) return 0;
    return (size_t) slots * ((size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK +
                             (size_t) kGdpLayers * 3 * kConvCh) * sizeof(float);
}

// The driver and graph floor after every session and the shared expert cache have taken their memory.
size_t session_plan_reserve_bytes(int sessions) {
    return ((size_t) 700 + (size_t) 64 * (size_t) std::max(sessions - 1, 0)) << 20;
}

struct CpuWaitGuard {
    CpuExpertPool* pool = nullptr;
    ~CpuWaitGuard() { if (pool != nullptr) pool->wait(); }
};


// Opt-in (--profile) phase profiler.  Every phase instance records a CUDA event pair
// around its kernels and a host steady_clock span around the enqueueing code; finish_block syncs once
// (profiling only) and accumulates GPU and host-wall milliseconds per phase and layer bucket.
enum ProfPhase : int {
    kProfIndexer = 0,
    kProfSparseAttn,
    kProfGdp,
    kProfWide,
    kProfProj,
    kProfMoe,
    kProfHead,
    kProfHost,
    kProfPhaseCount
};
enum ProfBucket : int {
    kProfBucketCommon = 0,
    kProfBucketGdp,
    kProfBucketSparse,
    kProfBucketDense,
    kProfBucketMoe,
    kProfBucketHead,
    kProfBucketCount
};

const char* prof_phase_name(int p) {
    static const char* names[kProfPhaseCount] = {"a_indexer", "b_attn", "c_gdp", "d_wide",
                                                 "e_proj",    "f_moe",  "g_head", "h_host"};
    return p >= 0 && p < kProfPhaseCount ? names[p] : "?";
}
const char* prof_bucket_name(int b) {
    static const char* names[kProfBucketCount] = {"common", "gdp", "sparse", "dense", "moe", "head"};
    return b >= 0 && b < kProfBucketCount ? names[b] : "?";
}

struct MistralProfiler {
    struct Slot {
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        int phase = 0;
        int bucket = 0;
        double wall_ms = 0.0;
    };
    std::vector<Slot> slots;
    int block_n = 0;
    int active = -1;
    std::chrono::steady_clock::time_point wall_start;
    double gpu_ms[kProfPhaseCount][kProfBucketCount]{};
    double wall_ms[kProfPhaseCount][kProfBucketCount]{};
    uint64_t count[kProfPhaseCount][kProfBucketCount]{};
    double block_gpu_ms[kProfPhaseCount]{};
    double block_wall_ms[kProfPhaseCount]{};
    double total_wall_ms = 0.0, total_gpu_ms = 0.0, total_host_gap_ms = 0.0;
    double total_sync_ms = 0.0, total_router_wait_ms = 0.0, block_router_wait_ms = 0.0;
    uint64_t blocks = 0, rows = 0;

    void begin_block() {
        block_n = 0;
        active = -1;
        block_router_wait_ms = 0.0;
        for (int p = 0; p < kProfPhaseCount; ++p) {
            block_gpu_ms[p] = 0.0;
            block_wall_ms[p] = 0.0;
        }
    }
    void begin_phase(cudaStream_t stream, int phase, int bucket) {
        if (active >= 0) return;
        if ((int) slots.size() <= block_n) {
            Slot ns;
            if (cudaEventCreate(&ns.start) != cudaSuccess || cudaEventCreate(&ns.end) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            slots.push_back(ns);
        }
        Slot& sl = slots[(size_t) block_n];
        sl.phase = phase;
        sl.bucket = bucket;
        sl.wall_ms = 0.0;
        if (cudaEventRecord(sl.start, stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        active = block_n;
        wall_start = std::chrono::steady_clock::now();
    }
    void end_phase(cudaStream_t stream) {
        if (active < 0) return;
        Slot& sl = slots[(size_t) active];
        const auto now = std::chrono::steady_clock::now();
        sl.wall_ms = std::chrono::duration<double, std::milli>(now - wall_start).count();
        if (cudaEventRecord(sl.end, stream) != cudaSuccess) {
            (void) cudaGetLastError();
            active = -1;
            return;
        }
        active = -1;
        ++block_n;
    }
    void add_router_wait(double ms) { block_router_wait_ms += ms; }
    void finish_block(cudaStream_t stream, int T, double wall_total_ms, bool log_block) {
        active = -1;
        const auto sync0 = std::chrono::steady_clock::now();
        const bool sync_ok = cudaStreamSynchronize(stream) == cudaSuccess;
        if (!sync_ok) (void) cudaGetLastError();
        const double sync_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sync0).count();
        double block_gpu = 0.0;
        for (int i = 0; i < block_n; ++i) {
            Slot& sl = slots[(size_t) i];
            float ev_ms = 0.0f;
            if (cudaEventElapsedTime(&ev_ms, sl.start, sl.end) != cudaSuccess) {
                (void) cudaGetLastError();
                ev_ms = 0.0f;
            }
            const double ms = (double) ev_ms;
            gpu_ms[sl.phase][sl.bucket] += ms;
            wall_ms[sl.phase][sl.bucket] += sl.wall_ms;
            ++count[sl.phase][sl.bucket];
            block_gpu_ms[sl.phase] += ms;
            block_wall_ms[sl.phase] += sl.wall_ms;
            block_gpu += ms;
        }
        const double host_gap = std::max(0.0, wall_total_ms - block_gpu);
        total_wall_ms += wall_total_ms;
        total_gpu_ms += block_gpu;
        total_host_gap_ms += host_gap;
        total_sync_ms += sync_ms;
        total_router_wait_ms += block_router_wait_ms;
        ++blocks;
        rows += (uint64_t) T;
        if (log_block) {
            halo::log::raw("mistral5 profile block: rows=%d wall=%.1f gpu=%.1f host_gap=%.1f sync=%.1f router_wait=%.1f\n",
                           T, wall_total_ms, block_gpu, host_gap, sync_ms, block_router_wait_ms);
            for (int p = 0; p < kProfHead + 1; ++p) {
                halo::log::raw("  %-10s gpu=%.2f wall=%.2f\n", prof_phase_name(p), block_gpu_ms[p], block_wall_ms[p]);
            }
        }
    }
    void print_summary() const {
        if (blocks == 0) return;
        double phase_gpu[kProfPhaseCount]{}, phase_wall[kProfPhaseCount]{};
        double bucket_gpu[kProfBucketCount]{}, bucket_wall[kProfBucketCount]{};
        for (int p = 0; p < kProfPhaseCount; ++p)
            for (int b = 0; b < kProfBucketCount; ++b) {
                phase_gpu[p] += gpu_ms[p][b];
                phase_wall[p] += wall_ms[p][b];
                bucket_gpu[b] += gpu_ms[p][b];
                bucket_wall[b] += wall_ms[p][b];
            }
        halo::log::raw("mistral5 profile total: blocks=%llu rows=%llu wall=%.1f gpu=%.1f host_gap=%.1f sync=%.1f "
                       "router_wait=%.1f\n",
                       (unsigned long long) blocks, (unsigned long long) rows, total_wall_ms, total_gpu_ms,
                       total_host_gap_ms, total_sync_ms, total_router_wait_ms);
        halo::log::raw("  phase gpu ms:");
        for (int p = 0; p < kProfHead + 1; ++p) halo::log::raw(" %s=%.1f", prof_phase_name(p), phase_gpu[p]);
        halo::log::raw(" h_host=%.1f\n", total_host_gap_ms);
        halo::log::raw("  phase wall ms:");
        for (int p = 0; p < kProfHead + 1; ++p) halo::log::raw(" %s=%.1f", prof_phase_name(p), phase_wall[p]);
        halo::log::raw("\n");
        halo::log::raw("  bucket gpu ms:");
        for (int b = 0; b < kProfBucketCount; ++b)
            halo::log::raw(" %s=%.1f(%.1f wall)", prof_bucket_name(b), bucket_gpu[b], bucket_wall[b]);
        halo::log::raw("\n");
        halo::log::raw("  cells gpu ms:");
        for (int p = 0; p < kProfHead + 1; ++p)
            for (int b = 0; b < kProfBucketCount; ++b)
                if (count[p][b] > 0)
                    halo::log::raw(" %s/%s=%.1f[%llu, %.1f wall]", prof_phase_name(p), prof_bucket_name(b),
                                   gpu_ms[p][b], (unsigned long long) count[p][b], wall_ms[p][b]);
        halo::log::raw("\n");
    }
    void shutdown() {
        for (Slot& sl : slots) {
            if (sl.start) cudaEventDestroy(sl.start);
            if (sl.end) cudaEventDestroy(sl.end);
        }
        slots.clear();
    }
};

struct LayerW {
    int mixer_kind = 0;  // 0 GDP, 1 sparse MQA
    int ffn_kind = 0;    // 0 none, 1 dense, 2 MoE
    int moe_index = -1;
    int sparse_index = -1;
    int gdp_index = -1;

    const uint16_t *attn_norm = nullptr, *attn_read = nullptr, *attn_write = nullptr, *attn_ret = nullptr;

    const uint16_t *gdp_wq = nullptr, *gdp_wk = nullptr, *gdp_wv = nullptr, *gdp_wo_gate = nullptr, *gdp_wo = nullptr;
    const uint16_t *gdp_qconv = nullptr, *gdp_kconv = nullptr, *gdp_vconv = nullptr;
    const uint16_t *gdp_wdecay = nullptr, *gdp_wbeta = nullptr, *gdp_alog = nullptr, *gdp_dtbias = nullptr,
                   *gdp_onorm = nullptr;

    const uint16_t *sa_wq = nullptr, *sa_wk = nullptr, *sa_wv = nullptr, *sa_wo = nullptr;
    const uint16_t *idx_qin_w = nullptr, *idx_qin_b = nullptr, *idx_wqb = nullptr, *idx_wk = nullptr,
                   *idx_wproj = nullptr, *idx_kn_w = nullptr, *idx_kn_b = nullptr;

    const uint16_t *ffn_norm = nullptr, *ffn_read = nullptr, *ffn_write = nullptr, *ffn_ret = nullptr;
    const uint16_t *dense_w1 = nullptr, *dense_w2 = nullptr;
    const uint16_t *moe_gate = nullptr, *moe_down = nullptr, *moe_up = nullptr, *moe_rnorm = nullptr;
    const uint16_t *moe_shared_w1 = nullptr, *moe_shared_w2 = nullptr;
    const uint16_t *shortcut_read = nullptr, *shortcut_norm = nullptr;
    const float* router_bias = nullptr;
    std::vector<float> router_bias_host;
};

class Session;

struct MtpW {
    const uint16_t *norm_e = nullptr, *norm_h = nullptr, *linear = nullptr;
    const uint16_t *attn_norm = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const uint16_t *idx_qin_w = nullptr, *idx_qin_b = nullptr, *idx_wqb = nullptr, *idx_wk = nullptr, *idx_wproj = nullptr,
                   *idx_kn_w = nullptr, *idx_kn_b = nullptr;
    const uint16_t *ffn_norm = nullptr, *shortcut_norm = nullptr;
    const uint16_t *gate = nullptr, *down = nullptr, *up = nullptr, *rnorm = nullptr;
    const uint16_t *shared_w1 = nullptr, *shared_w2 = nullptr, *norm = nullptr;
    const float* router_bias = nullptr;
    std::vector<float> router_bias_host;
};

}  // namespace

struct Model {
    std::string path;
    uint8_t* weights_base = nullptr;
    uint64_t weights_bytes = 0;
    int sessions = 1;
    bool plan_ready = false;
    std::atomic<uint64_t> logits_generation{0};
    int planned_prefill_rows = 0;
    int planned_cache_slots = 0;
    int planned_cache_layers = kMoeLayers;
    int64_t indexer_floor_cells = 0;
    uint64_t planned_elastic_tail_bytes = 0;
    int requested_expert_cache = 0;
    int vram_reserve_mib = 0;
    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;
    int64_t prefill_rows_requested = 0;
    int64_t prefill_auto_max = 16384;
    double prefill_cpu_share = 0.70;
    bool prefill_cpu_share_given = false;
    bool prefill_tc = false;
    int moe_terms = 1;
    bool prefill_auto_rows = false;
    bool no_pool = false;
    bool cache_ready = false;
    core::ExpertCache expert_cache;
    int64_t free_floor_bytes_ = 0;
    struct SharedScratch {
        bool ready = false;
        size_t score_floats = 0;
        std::vector<void*> device, pinned;
        float* scores = nullptr;
        int32_t* idx_dev = nullptr;
        uint8_t* expert_blobs = nullptr;
        float* group_h = nullptr;
        float* gdp_slots = nullptr;
        float* conv_slots = nullptr;
        Session* verify_owners[kMaxWindow]{};
        void* blas_workspace = nullptr;
        void* gdp_tc_scratch = nullptr;
        void* topk_ws = nullptr;
        uint8_t* q8_weight = nullptr;
        uint8_t* kv_scratch_fp8 = nullptr;
        uint16_t *kv_scratch_k = nullptr, *kv_scratch_v = nullptr;
        int32_t* gather_ids = nullptr;
        uint8_t* kv_union_ws = nullptr;
        int32_t* kv_union_remap = nullptr;
        uint16_t* tc_weight16 = nullptr;
        uint16_t* host_rows = nullptr;
        uint64_t* host_ptrs = nullptr;
        int32_t *router_ids_host = nullptr, *group_rows_host = nullptr;
        uint64_t* group_blob_host = nullptr;
        unsigned long long* pcie_src_dev = nullptr;
        int32_t* pcie_n_dev = nullptr;
        unsigned long long* pcie_src_host = nullptr;
        int32_t* pcie_n_host = nullptr;
        std::vector<cudaEvent_t> pcie_events;
        std::vector<uint8_t> pcie_used;
        uint32_t pcie_next = 0;
        float *cpu_x_host = nullptr, *cpu_partial_host = nullptr;
    };
    SharedScratch shared;
    struct MtpBatch {
        bool ready = false;
        float *embed = nullptr, *h_in = nullptr, *cat = nullptr, *x = nullptr, *normed = nullptr,
              *normed_ffn = nullptr, *attn_out = nullptr, *res = nullptr, *shared = nullptr,
              *final_pre = nullptr, *chain0 = nullptr, *chain1 = nullptr, *hid_tmp = nullptr, *routed_in = nullptr;
        float *q = nullptr, *attn = nullptr, *k = nullptr, *v = nullptr, *idx_qin = nullptr,
              *idx_q = nullptr, *idx_kraw = nullptr, *idx_k = nullptr, *idx_w = nullptr;
        float *a = nullptr, *b = nullptr, *logits = nullptr;
    };
    MtpBatch mtp_batch;
    std::vector<int32_t> slot_expert;
    std::vector<int32_t> slot_layer;
    std::vector<uint64_t> slot_stamp, expert_heat;
    std::vector<float> expert_usage;
    struct AdaptSwapPlan {
        AdaptCandidate c;
        AdaptVictim v;
        uint8_t* dst;
        const uint8_t* src;
        uint64_t old_off = 0;
        bool save_old = false;
    };
    std::vector<AdaptCandidate> adapt_cand_buf;
    AdaptVictims adapt_victim_buf;
    std::vector<AdaptSwapPlan> adapt_plan_buf;
    int adapt_every = 4;
    int adapt_swaps = 16;
    float adapt_decay = 0.7f;
    float adapt_target_single = 0.85f;
    float adapt_target_multi = 0.90f;
    float adapt_hit_rate_ema = 1.0f;
    bool adapt_rate_seen = false;
    int64_t adapt_rate_hits = 0;
    int64_t adapt_rate_lookups = 0;
    bool adapt_multi = false;
    bool adapt_rate_measuring = false;
    int adapt_swaps_left_ = 0;
    int64_t adapt_rounds_ = 0;
    int64_t adapt_swaps_total_ = 0;
    double adapt_host_ms = 0.0;
    double adapt_finish_ms = 0.0;
    bool adapt_round_active_ = false;
    int swap_spares = kSwapSpares;
    bool adapt_enabled() const { return adapt_every > 0 && adapt_swaps > 0; }
    bool adapt_promote_allowed() const {
        if (!adapt_enabled() || !adapt_round_active_) return false;
        const float target = adapt_multi ? adapt_target_multi : adapt_target_single;
        return !adapt_rate_seen || adapt_hit_rate_ema < target;
    }
    void prepare_adapt_round(bool decode, int, bool multi) {
        adapt_swaps_left_ = 0;
        adapt_round_active_ = false;
        adapt_rate_hits = 0;
        adapt_rate_lookups = 0;
        adapt_multi = multi;
        adapt_rate_measuring = decode;
        if (!decode || !adapt_enabled()) return;
        ++adapt_rounds_;
        if (adapt_rounds_ % adapt_every != 0) return;
        adapt_round_active_ = true;
        adapt_swaps_left_ = adapt_swaps;
        if (adapt_promote_allowed()) queue_proactive_swaps();
    }
    void finish_adapt_round() {
        if (adapt_rate_measuring && adapt_rate_lookups > 0) {
            const float rate = (float) ((double) adapt_rate_hits / (double) adapt_rate_lookups);
            adapt_hit_rate_ema = adapt_rate_seen ? 0.5f * adapt_hit_rate_ema + 0.5f * rate : rate;
            adapt_rate_seen = true;
        }
        if (adapt_round_active_ && !expert_usage.empty())
            for (float& u : expert_usage) u *= adapt_decay;
        adapt_round_active_ = false;
        adapt_rate_measuring = false;
        adapt_swaps_left_ = 0;
    }
    void queue_proactive_swaps();
    struct RefillJob {
        uint8_t* dst = nullptr;
        const uint8_t* src = nullptr;
        uint64_t bytes = 0;
    };
    struct AdaptJob {
        int32_t layer = -1;
        int32_t expert = -1;
        int32_t slot = -1;
        int32_t old_layer = -1;
        int32_t old_expert = -1;
        uint64_t old_off = 0;
        bool save_old = false;
        bool release_new = false;
    };
    struct PlacementSlot {
        int32_t slot = -1;
        int32_t layer = -1;
        int32_t expert = -1;
    };
    std::vector<PlacementSlot> initial_placement;
    std::vector<int32_t> initial_slot_order;
    bool initial_placement_ready = false;
    // Unbacked slots retain their layer. An empty slot has no expert to copy on regrowth.
    std::vector<core::ExpertHomePlace> vram_evicted;
    std::vector<core::ExpertHomePlace> vrefill_pending;  ///< copies in flight into mapped slots marked kPendingExpertSlot
    std::vector<AdaptJob> adapt_jobs_;
    cudaStream_t adapt_stream_ = nullptr;
    cudaStream_t refill_stream_ = nullptr;
    std::thread refill_thread_;
    std::atomic<bool> refill_done_{true};
    int refill_ok_count_ = 0;
    std::string refill_error_;
    uint64_t use_clock = 0;
    std::unique_ptr<CpuExpertPool> cpu_pool;
    std::mutex run_mu;
    // Console glass-box telemetry page (/dev/shm/halo-telem-<port>).  Fixed-size state is published into a
    // mutex-guarded snapshot under run_mu: the decode thread at a decode boundary and the idle sampler under
    // run_mu try_lock (so a viewer joining while idle sees current state).  Both use try_lock on the snapshot
    // mutex and skip when busy, never waiting; the sampler reads live model state only while holding run_mu.
    // With no viewer: one relaxed viewer_ns load.
    halo::core::TelemWriter telem_{};
    std::mutex telem_snap_mu_;
    TelemSnapshot telem_snap_{};
    TelemSnapshot telem_read_{};
    std::array<uint8_t, (size_t) kTelemCells> telem_start_{};
    uint64_t telem_last_capture_ns_ = 0;
    bool telem_hook_ = false;
    void telem_fill_start_mask();
    void telem_init();
    void telem_close();
    void telem_poll();
    void telem_capture_snapshot(bool force);
    std::map<std::string, TensorInfo> infos;
    std::map<std::string, const void*> ptrs;
    std::optional<GgufFile> mapped_weights;  // owns the file-backed token rows
    // The shared file/RAM expert source used by the Mistral5 cache and the QFN resident tiers.
    mutable core::FileExpertSource expert_source;
    bool resident_requested = false;
    bool resident_pin = false;
    bool resident_soft = false;
    bool resident_checked = false;
    bool colmajor_down_ = false;
    bool native_experts = false;
    bool target_plan_supported = true;
    std::vector<NativeExpertFormat> native_layers;
    std::vector<uint64_t> expert_blob_sizes_;
    uint64_t expert_slot_bytes_ = kBlobBytes;
    uint64_t resident_budget = 0;
    uint64_t resident_headroom = 8ull << 30;
    std::string expert_profile_path;
    std::vector<std::pair<int32_t, int32_t>> profile_ranked;
    bool profile_loaded = false;
    std::string profile_error;
    std::string cvec_summary = "0";
    std::vector<LayerW> layers;
    const uint16_t* host_embeddings = nullptr;
    std::vector<uint16_t> host_embedding_copy;
    const uint16_t* out_head = nullptr;
    const uint16_t* final_norm = nullptr;
    const uint16_t* final_read = nullptr;
    int expert_layers = kExpertLayers;
    MtpW mtp;
    bool mtp_present = false;
    int32_t* draft_map = nullptr;
    std::vector<int32_t> draft_ids;
    int64_t draft_rows = 0;
    uint16_t* mtp_draft_embed_host = nullptr;
    const uint16_t* mtp_draft_embed_dev = nullptr;
    bool mtp_draft_embed_tried = false;
    std::unique_ptr<vision::Encoder> vision;
    // Runtime BF16X trunk weights keyed by their opaque weight pointer (the packed block array).
    std::unordered_map<const uint16_t*, kernels::Bf16xWeight> bf16x;
    // Source-quantized trunk matrices kept in their GGUF bytes and read directly by iq_mmvq / MMQ.
    std::unordered_map<const uint16_t*, NativeWeight> native_weights;
    int runtime_bf16x = 0;
    double pcie_frac = core::kPcieFracBase;
    double pcie_gbps = 0.0;
    double ram_gbps = 0.0;
    int pcie_num = 0;
    uint64_t bf16x_source_bytes = 0, bf16x_packed_bytes = 0, bf16x_table_bytes = 0;
    bool host_embedding_compressed = false;
    bf16x::HostTensor host_embedding_bf16x;
    // MXFP8 trunk matrices: the handle returned by mat() is the E4M3 code pointer, mapped to its UE8M0 scales.
    mutable std::unordered_map<const uint16_t*, const uint8_t*> mx_scales;
    // BF16+BF16-scale pack matrices quantized to MXFP8 at load: name -> UE8M0 scale bytes in VRAM.
    std::unordered_map<std::string, const uint8_t*> runtime_mx_scales;

    int64_t expert_blob_bytes(int64_t layer) const {
        if (layer >= 0 && (size_t) layer < expert_blob_sizes_.size())
            return (int64_t) expert_blob_sizes_[(size_t) layer];
        return (int64_t) expert_slot_bytes_;
    }

    const NativeWeight* native_weight(const uint16_t* w) const {
        auto it = native_weights.find(w);
        return it == native_weights.end() ? nullptr : &it->second;
    }

    bool native_layer(int64_t layer) const {
        return native_experts && layer >= 0 && (size_t) layer < native_layers.size() &&
               !native_layers[(size_t) layer].mxfp4;
    }

    bool prepare_resident_experts(int planned_layers, std::string& err);
    bool enable_colmajor_down(std::string& err);
    bool load_expert_profile(std::string& err);
    bool prefill_profile_cache(std::string& err);
    bool lease_expert_vram(int64_t bytes, std::string& err);
    bool shrink_expert_cache(int64_t keep_bytes, std::string& err);
    size_t release_resident_homes();
    bool grow_expert_cache_to_free(std::string& err, bool lazy_refill = false);
    bool admit_exchanged_slot(int64_t new_layer, int32_t slot, int64_t new_expert, int64_t old_layer,
                              int64_t old_expert, bool& copied, cudaStream_t stream, cudaStream_t copy_stream,
                              cudaEvent_t slots_done, bool old_must_sync, bool& queued) {
        copied = false;
        queued = false;
        if (expert_cache.slot_capacity(slot) < expert_blob_bytes(new_layer)) return false;
        uint8_t* dev_slot = expert_cache.device_slot(slot);
        if (dev_slot == nullptr) return false;
        const bool can_exchange = expert_source.complement_ready() && vrefill_pending.empty();
        const bool old_resident =
            old_layer >= 0 && old_expert >= 0 && expert_source.has_resident(old_layer, old_expert);
        const bool new_resident = can_exchange && expert_source.has_resident(new_layer, new_expert);
        if (new_resident) {
            // Resolve the incoming bytes before touching the slot or the RAM homes.
            const uint8_t* host = expert_source.blob(new_layer, new_expert);
            if (host == nullptr) {
                (void) cudaGetLastError();
                return false;
            }
            bool saved_old = old_resident;
            bool landed_old = false;
            if (old_layer >= 0 && old_expert >= 0 && !old_resident) {
                uint64_t off = 0;
                uint8_t* spare = expert_source.spare_take(old_layer, off);
                if (spare != nullptr) {
                    const uint64_t old_bytes = (uint64_t) expert_blob_bytes(old_layer);
                    bool ok = true;
                    if (old_must_sync) {
                        ok = cudaStreamSynchronize(stream) == cudaSuccess &&
                             cudaMemcpy(spare, dev_slot, (size_t) old_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
                    } else {
                        ok = cudaStreamWaitEvent(copy_stream, slots_done, 0) == cudaSuccess &&
                             cudaMemcpyAsync(spare, dev_slot, (size_t) old_bytes, cudaMemcpyDeviceToHost,
                                             copy_stream) == cudaSuccess;
                        if (ok) queued = true;
                    }
                    if (!ok) {
                        (void) cudaGetLastError();
                        expert_source.spare_return(old_layer, off);
                        return false;
                    }
                    if (!expert_source.spare_land(old_layer, old_expert, off)) {
                        // The copy may still be writing into `spare`; wait before returning the place.
                        if (!old_must_sync) (void) cudaStreamSynchronize(copy_stream);
                        expert_source.spare_return(old_layer, off);
                        return false;
                    }
                    landed_old = true;
                    saved_old = true;
                }
            }
            if (saved_old) {
                bool ok = true;
                const uint64_t new_bytes = (uint64_t) expert_blob_bytes(new_layer);
                if (old_must_sync) {
                    ok = cudaStreamSynchronize(stream) == cudaSuccess &&
                         cudaMemcpy(dev_slot, host, (size_t) new_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
                } else {
                    if (old_resident)
                        ok = cudaStreamWaitEvent(copy_stream, slots_done, 0) == cudaSuccess;
                    if (ok)
                        ok = cudaMemcpyAsync(dev_slot, host, (size_t) new_bytes, cudaMemcpyHostToDevice, copy_stream) ==
                             cudaSuccess;
                }
                if (!ok) {
                    (void) cudaGetLastError();
                    if (landed_old && !old_resident) {
                        if (!old_must_sync) (void) cudaStreamSynchronize(copy_stream);
                        (void) expert_source.spare_release(old_layer, old_expert);
                    }
                    return false;
                }
                if (!old_must_sync) queued = true;
                // The slot now holds the incoming expert, so publish it below even if the redundant
                // RAM place cannot be released. Leaving a duplicate copy is safe; an unmapped slot is not.
                if (expert_source.has_resident(new_layer, new_expert))
                    (void) expert_source.spare_release(new_layer, new_expert);
                copied = true;
            }
        }
        if (old_layer >= 0 && old_expert >= 0) expert_cache.evict(old_layer, old_expert);
        if (!expert_cache.place_global(new_layer, slot, new_expert)) {
            if ((size_t) slot < slot_expert.size()) {
                slot_expert[(size_t) slot] = -1;
                slot_layer[(size_t) slot] = -1;
            }
            return false;
        }
        if ((size_t) slot < slot_layer.size()) slot_layer[(size_t) slot] = (int32_t) new_layer;
        return true;
    }
    bool refill_evicted_slots(std::string& err);
    bool refill_evicted_slots_async(std::string& err);
    bool finish_pending_refills(std::string& err);
    bool poll_pending_refills(std::string& err);
    bool finish_adapt_swaps(std::string& err, bool wait);
    int layer_owned_slots(int64_t layer) const {
        int n = 0;
        for (size_t s = 0; s < slot_expert.size(); ++s)
            if (slot_layer[s] == (int32_t) layer && slot_expert[s] != kPendingExpertSlot) ++n;
        return n;
    }
    bool pending_expert(int64_t layer, int64_t expert) const {
        for (const auto& ev : vrefill_pending)
            if (ev.layer == layer && ev.expert == expert) return true;
        return pending_adapt_expert(layer, expert);
    }
    bool pending_adapt_expert(int64_t layer, int64_t expert) const {
        // An evicted expert whose copy to RAM is in flight must not be admitted again either: a second save
        // would collide at landing and the first slot would be overwritten under the pending copy.
        for (const AdaptJob& job : adapt_jobs_)
            if ((job.layer == layer && job.expert == expert) ||
                (job.old_layer == layer && job.old_expert == expert))
                return true;
        return false;
    }
    size_t reserve_bytes(int sessions) const {
        if (vram_reserve_mib > 0)
            return ((size_t) vram_reserve_mib + (size_t) 64 * (size_t) std::max(sessions - 1, 0)) << 20;
        return session_plan_reserve_bytes(sessions);
    }

    ~Model() {
        telem_close();
        if (refill_thread_.joinable()) refill_thread_.join();
        if (refill_stream_ != nullptr) {
            (void) cudaStreamSynchronize(refill_stream_);
            cudaStreamDestroy(refill_stream_);
        }
        if (adapt_stream_ != nullptr) {
            (void) cudaStreamSynchronize(adapt_stream_);
            cudaStreamDestroy(adapt_stream_);
        }
        for (cudaEvent_t e : shared.pcie_events)
            if (e != nullptr) cudaEventDestroy(e);
        for (void* p : shared.device) if (p != nullptr) cudaFree(p);
        for (void* p : shared.pinned) if (p != nullptr) cudaFreeHost(p);
        if (draft_map != nullptr) cudaFree(draft_map);
        if (weights_base != nullptr) {
            cudaFree(weights_base);
            weights_base = nullptr;
        }
    }

    const void* raw(const std::string& name) const {
        auto it = ptrs.find(name);
        if (it == ptrs.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        return it->second;
    }

    void copy_embedding(int32_t token, uint16_t* dst) const {
        if (host_embedding_compressed) {
            bf16x::decode_row_host(host_embedding_bf16x, token, dst);
            return;
        }
        std::memcpy(dst, host_embeddings + (size_t) token * (size_t) kH, (size_t) kH * sizeof(uint16_t));
    }

    const uint16_t* bf16(const std::string& name, int64_t elements = 0) const {
        if (runtime_mx_scales.count(name) != 0)
            throw std::runtime_error("mistral5: " + name + " is an MXFP8 runtime matrix");
        auto it = infos.find(name);
        if (it == infos.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        const TensorInfo& t = it->second;
        if (t.type != 30) throw std::runtime_error("mistral5: " + name + " is not BF16");
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        return (const uint16_t*) ptrs.at(name);
    }

    // A projection weight: BF16 (as stored) or MXFP8 block-32 (type 44 codes + type 24 UE8M0 scale tensor).
    // For MXFP8 the returned pointer is an opaque handle (the code pointer) that proj() recognises.
    const uint16_t* mat(const std::string& name, int64_t elements = 0) const {
        auto it = infos.find(name);
        if (it == infos.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        const TensorInfo& t = it->second;
        if (t.type != 30 && t.type != 44 && halo::kernels::iq_supported((int) t.type)) {
            if (elements > 0 && (int64_t) t.elements() != elements)
                throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) +
                                         " values, expected " + std::to_string(elements));
            return reinterpret_cast<const uint16_t*>(ptrs.at(name));
        }
        if (t.type != 44) {
            auto rx = runtime_mx_scales.find(name);
            if (rx == runtime_mx_scales.end()) return bf16(name, elements);
            if (elements > 0 && (int64_t) t.elements() != elements)
                throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) +
                                         " values, expected " + std::to_string(elements));
            const uint16_t* codes = reinterpret_cast<const uint16_t*>(ptrs.at(name));
            mx_scales[codes] = rx->second;
            return codes;
        }
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        if (t.shape.size() != 2 || t.elements() % 32 != 0)
            throw std::runtime_error("mistral5: " + name + " is not an MXFP8 block-32 matrix");
        std::string qn;
        if (!mxfp8_qscale_name(name, qn))
            throw std::runtime_error("mistral5: MXFP8 tensor " + name + " is not a .weight");
        auto qi = infos.find(qn);
        if (qi == infos.end() || !mxfp8_pair_ok(t, qi->second))
            throw std::runtime_error("mistral5: " + name + " has no matching UE8M0 scale tensor " + qn);
        const uint8_t* codes = (const uint8_t*) ptrs.at(name);
        mx_scales[reinterpret_cast<const uint16_t*>(codes)] = (const uint8_t*) ptrs.at(qn);
        return reinterpret_cast<const uint16_t*>(codes);
    }

    const float* f32(const std::string& name, int64_t elements = 0) const {
        auto it = infos.find(name);
        if (it == infos.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        const TensorInfo& t = it->second;
        if (t.type != 0) throw std::runtime_error("mistral5: " + name + " is not F32");
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        return (const float*) ptrs.at(name);
    }

    const uint8_t* expert_blob(int moe_index, int expert) const {
        if (moe_index < 0 || moe_index >= expert_layers || expert < 0 || expert >= kExperts)
            throw std::runtime_error("mistral5: expert index out of range");
        const uint8_t* blob = expert_source.blob(moe_index, expert);
        if (blob == nullptr) throw std::runtime_error("mistral5: experts section is too short");
        return blob;
    }
};

static Model* g_m5_telem_model = nullptr;
static void m5_telem_progress_hook() {
    if (g_m5_telem_model != nullptr) g_m5_telem_model->telem_poll();
}

void Model::telem_fill_start_mask() {
    telem_start_.fill(0);
    const int layers = std::min(expert_layers, kTelemMaxLayers);
    for (size_t s = 0; s < slot_expert.size() && s < slot_layer.size(); ++s) {
        const int32_t l = slot_layer[s];
        const int32_t e = slot_expert[s];
        if (l < 0 || l >= layers || e < 0 || e >= kExperts) continue;
        if (!expert_cache.valid() || !expert_cache.slot_backed((int32_t) s)) continue;
        if (expert_cache.slot_of(l, e) != (int32_t) s) continue;
        telem_start_[(size_t) l * kTelemExperts + (size_t) e] = 1;
    }
}

void Model::telem_capture_snapshot(bool force) {
    halo::core::HaloTelemShm* page = telem_.page();
    if (page == nullptr) return;
    uint64_t now = 0;
    if (!force) {
        const uint64_t v = halo::core::telem_viewer_load(page->header);
        if (v == 0) return;   // the one relaxed load with no viewer
        now = halo::core::telem_now_ns();
        if (now < v || now - v > halo::core::kHaloTelemViewerMaxAgeNs) return;
        if (telem_last_capture_ns_ != 0 && now - telem_last_capture_ns_ < 50000000ull) return;
        telem_last_capture_ns_ = now;
    }
    std::unique_lock<std::mutex> lk(telem_snap_mu_, std::try_to_lock);
    if (!lk.owns_lock()) return;   // the sampler holds the snapshot: skip, never wait for it
    const int layers = std::clamp(expert_layers, 0, kTelemMaxLayers);
    TelemSnapshot& sn = telem_snap_;
    sn.res.fill(-1);
    sn.at_start.fill(-1);
    sn.usage.fill(0.0f);
    sn.ram.fill(0);
    sn.inflight.fill(0);
    sn.inflight_count = 0;
    sn.n_layers = (uint16_t) layers;
    sn.n_experts = (uint16_t) kExperts;
    sn.n_routed = (uint16_t) kTopK;
    sn.mtp_layer = layers > kMtpLayer ? (uint16_t) kMtpLayer : kTelemNoMtpLayer;
    sn.slots_live = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, expert_cache.slots()), 65535);
    sn.slots_full = (uint16_t) std::min<int64_t>(std::max<int64_t>(0, expert_cache.full_slots()), 65535);
    uint32_t inflight_slots = 0;
    for (size_t s = 0; s < slot_expert.size(); ++s) {
        const int32_t l = s < slot_layer.size() ? slot_layer[s] : -1;
        const int32_t e = slot_expert[s];
        if (e == kPendingExpertSlot) ++inflight_slots;
        if (l < 0 || l >= layers || e < 0 || e >= kExperts) continue;
        if (!expert_cache.valid() || !expert_cache.slot_backed((int32_t) s)) continue;
        (void) telem_record_slot(sn, l, e, (int32_t) s, expert_cache.slot_of(l, e));
    }
    sn.slots_inflight = (uint16_t) std::min<uint32_t>(inflight_slots, 65535);
    for (const AdaptJob& j : adapt_jobs_)
        telem_add_swap_inflight(sn, j.layer, j.expert, j.old_layer, j.old_expert, j.save_old);
    for (const auto& ev : vrefill_pending) telem_add_inflight(sn, ev.layer, ev.expert);
    const bool valid_cache = expert_cache.valid();
    sn.arena_reserved_bytes = valid_cache ? expert_cache.reserved_bytes() : 0;
    sn.arena_mapped_bytes = valid_cache ? expert_cache.mapped_bytes() : 0;
    sn.arena_full_bytes = valid_cache ? expert_cache.full_bytes() : 0;
    const bool segmented = valid_cache && expert_cache.segmented();
    sn.arena_head_bytes = valid_cache ? (segmented ? expert_cache.head_end_bytes() : sn.arena_mapped_bytes) : 0;
    sn.arena_elastic_bytes = valid_cache ? expert_cache.elastic_bytes() : 0;
    sn.arena_tail_expert_bytes =
        segmented ? std::max<int64_t>(0, sn.arena_mapped_bytes - sn.arena_head_bytes) : 0;
    sn.ram_pinned_bytes = (int64_t) expert_source.resident_bytes();
    sn.guard_reserve_bytes = std::max<int64_t>(0, (int64_t) vram_reserve_mib) << 20;
    const size_t cells = (size_t) layers * (size_t) kExperts;
    for (size_t i = 0; i < cells; ++i) {
        const int l = (int) (i / (size_t) kExperts);
        const int e = (int) (i % (size_t) kExperts);
        if (i < expert_usage.size()) sn.usage[i] = expert_usage[i];
        sn.ram[i] = expert_source.has_resident(l, e) ? 1 : 0;
        sn.at_start[i] = telem_start_[i] ? 1 : -1;
    }
    for (size_t i = cells; i < (size_t) kTelemCells; ++i) sn.at_start[i] = -1;
}

void Model::telem_init() {
    if (telem_.active()) return;
    if (!telem_.open("HALO_TELEM_PORT")) return;
    telem_hook_ = true;
    g_m5_telem_model = this;
    halo::core::progress_hook_fn().store(&m5_telem_progress_hook, std::memory_order_release);
    telem_capture_snapshot(true);   // initial state before the sampler thread starts
    telem_.start([this] {
        {
            std::unique_lock<std::mutex> lk(run_mu, std::try_to_lock);
            if (lk.owns_lock()) telem_capture_snapshot(false);
        }
        telem_poll();
    });
}

void Model::telem_close() {
    if (!telem_.active()) return;
    telem_.close();
    if (telem_hook_) {
        halo::core::progress_hook_fn().store(nullptr, std::memory_order_release);
        if (g_m5_telem_model == this) g_m5_telem_model = nullptr;
        telem_hook_ = false;
    }
}

void Model::telem_poll() {
    halo::core::HaloTelemShm* page = telem_.page();
    if (page == nullptr) return;
    uint64_t now = 0;
    if (!telem_.begin_pack(now)) return;
    TelemSnapshot& rd = telem_read_;
    {
        std::lock_guard<std::mutex> lk(telem_snap_mu_);
        rd = telem_snap_;
    }
    TelemRuntime rt{};
    const halo::core::Progress& pr = halo::core::progress();
    const char* where = pr.where.load(std::memory_order_relaxed);
    if (where != nullptr) std::strncpy(rt.stage, where, sizeof(rt.stage) - 1);
    rt.stage_detail = pr.detail.load(std::memory_order_relaxed);
    rt.stage_chunk = pr.chunk.load(std::memory_order_relaxed);
    rt.stage_ticks = pr.ticks.load(std::memory_order_relaxed);
    rt.stage_beats = pr.beats.load(std::memory_order_relaxed);
    const int64_t since_ms = pr.since_ms.load(std::memory_order_relaxed);
    rt.stage_age_ms = since_ms > 0 ? std::max<int64_t>(0, halo::core::progress_now_ms() - since_ms) : -1;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        rt.vram_total_bytes = (int64_t) total_b;
        rt.vram_used_bytes = (int64_t) (total_b - free_b);
    }
    telem_pack_snapshot(*page, rd, rt);
    telem_.end_pack(now);
}


namespace {

bool skipped_weight(const std::string& n) {
    static const char* const skips[] = {"vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm"};
    for (const char* s : skips)
        if (n.rfind(s, 0) == 0) return true;
    if (n.find(".qscale_weight") != std::string::npos) return true;
    if (n.find("image_tokens_fake_quantizer") != std::string::npos) return true;
    if (n.find(".experts.") != std::string::npos) return true;
    if (n.rfind("mtp_layers.0.experts.", 0) == 0) return true;
    return false;
}

bool is_mtp_weight(const std::string& n) {
    return n.rfind("mtp_", 0) == 0;
}

}  // namespace

bool Model::load_expert_profile(std::string& err) {
    if (profile_loaded) {
        if (!profile_error.empty()) {
            err = profile_error;
            return false;
        }
        return true;
    }
    profile_loaded = true;
    if (expert_profile_path.empty()) return true;
    std::string last;
    const int64_t layers[] = {kExpertLayers, kMoeLayers};
    for (const int64_t n_layers : layers) {
        if (n_layers <= 0) continue;
        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        std::string e;
        if (core::read_expert_profile(core::FileRange(expert_profile_path), n_layers, kExperts, ranked, slots, e)) {
            profile_ranked = std::move(ranked);
            return true;
        }
        last = e;
        if (n_layers == kMoeLayers) break;
    }
    profile_error = "mistral5: " + last;
    err = profile_error;
    return false;
}

bool Model::prefill_profile_cache(std::string& err) {
    if (!load_expert_profile(err)) return false;
    // Without a profile, the resident RAM plan still leaves the planned VRAM set out of RAM: fill it by router bias, or
    // each of these experts is read from the file at its first use.
    if (!expert_cache.valid() || (profile_ranked.empty() && !resident_requested)) return true;
    std::vector<uint8_t> seen((size_t) std::max(planned_cache_layers, 0) * kExperts, 0);
    std::vector<int> remaining((size_t) planned_cache_layers, 0);
    for (int l = 0; l < planned_cache_layers; ++l) {
        int64_t lo = 0, hi = 0;
        if (expert_cache.valid()) expert_cache.layer_slot_range(l, lo, hi);
        remaining[(size_t) l] = (int) std::clamp<int64_t>(hi - lo, 0, kExperts);
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<int32_t> slots;
    pairs.reserve(profile_ranked.size());
    slots.reserve(profile_ranked.size());
    for (const auto& pr : profile_ranked) {
        const int l = pr.first, e = pr.second;
        if (l < 0 || l >= planned_cache_layers || e < 0 || e >= kExperts) continue;
        const size_t index = (size_t) l * kExperts + (size_t) e;
        if (seen[index]) continue;
        seen[index] = 1;
        const int32_t slot = expert_cache.admit(l, e);
        if (slot == core::kNotResident) continue;
        pairs.push_back({l, e});
        slots.push_back(slot);
        if (remaining[(size_t) l] > 0) --remaining[(size_t) l];
    }
    bool unfilled = false;
    for (int n : remaining) unfilled = unfilled || n > 0;
    if (unfilled) {
        std::vector<const float*> bias((size_t) planned_cache_layers, nullptr);
        for (const LayerW& b : layers)
            if (b.ffn_kind == 2 && b.moe_index >= 0 && b.moe_index < planned_cache_layers &&
                (int) b.router_bias_host.size() == kExperts)
                bias[(size_t) b.moe_index] = b.router_bias_host.data();
        if (planned_cache_layers > kMtpLayer && (int) mtp.router_bias_host.size() == kExperts)
            bias[(size_t) kMtpLayer] = mtp.router_bias_host.data();
        std::vector<std::pair<int32_t, int32_t>> rest;
        rest.reserve((size_t) planned_cache_layers * kExperts);
        for (int l = 0; l < planned_cache_layers; ++l)
            for (int e = 0; e < kExperts; ++e)
                if (!seen[(size_t) l * kExperts + (size_t) e]) rest.push_back({l, e});
        std::sort(rest.begin(), rest.end(), [&](const std::pair<int32_t, int32_t>& a,
                                                const std::pair<int32_t, int32_t>& b) {
            const float ba = bias[(size_t) a.first] ? bias[(size_t) a.first][a.second] : 0.0f;
            const float bb = bias[(size_t) b.first] ? bias[(size_t) b.first][b.second] : 0.0f;
            if (ba != bb) return ba > bb;
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        for (const auto& pr : rest) {
            if (remaining[(size_t) pr.first] <= 0) continue;
            const int32_t slot = expert_cache.admit(pr.first, pr.second);
            if (slot == core::kNotResident) continue;
            pairs.push_back(pr);
            slots.push_back(slot);
            --remaining[(size_t) pr.first];
        }
    }
    if (pairs.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    std::string ferr;
    if (native_experts) {
        for (size_t i = 0; i < pairs.size(); ++i) {
            const uint8_t* blob = expert_source.blob(pairs[i].first, pairs[i].second);
            if (blob == nullptr ||
                !expert_cache.fill_slot_blocking(slots[i], blob, ferr,
                                                 expert_blob_bytes(pairs[i].first))) {
                err = "mistral5: profile fill failed: " + ferr;
                return false;
            }
        }
    } else if (!core::fill_cache_slots_uniform(expert_source, expert_cache, 0, pairs.data(), slots.data(),
                                               (int64_t) pairs.size(), kBlobBytes, nullptr, ferr)) {
        err = "mistral5: profile fill failed: " + ferr;
        return false;
    }
    const int32_t first_slot = expert_cache.slot_of(pairs[0].first, pairs[0].second);
    const uint8_t* first_blob = expert_source.blob(pairs[0].first, pairs[0].second);
    if (first_slot < 0 || first_blob == nullptr ||
        !expert_cache.verify_slot(first_slot, first_blob, ferr, expert_blob_bytes(pairs[0].first))) {
        err = "mistral5: profile fill verification failed: " + ferr;
        return false;
    }
    for (size_t i = 0; i < pairs.size(); ++i) {
        slot_expert[(size_t) slots[i]] = pairs[i].second;
        slot_layer[(size_t) slots[i]] = pairs[i].first;
        slot_stamp[(size_t) slots[i]] = ++use_clock;
    }
    const uint64_t base_heat = (uint64_t) profile_ranked.size();
    for (size_t i = 0; i < profile_ranked.size(); ++i) {
        const int l = profile_ranked[i].first, e = profile_ranked[i].second;
        if (l < 0 || l >= planned_cache_layers || e < 0 || e >= kExperts) continue;
        const size_t index = (size_t) l * kExperts + (size_t) e;
        const uint64_t score = base_heat > i ? base_heat - i : 1;
        if (expert_heat[index] < score) expert_heat[index] = score;
    }
    halo::log::info("halo mistral5", "profile: pre-filled %zu slots in %.1f s; slot verified",
                    pairs.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool Model::prepare_resident_experts(int planned_layers, std::string& err) {
    if (resident_checked) return true;
    resident_checked = true;
    if (!resident_requested) return true;
    const int n_layers = std::min(planned_layers, expert_layers);
    if (n_layers <= 0) {
        err = "mistral5: resident expert plan has no VRAM cache geometry";
        return false;
    }
    std::vector<const float*> bias((size_t) n_layers, nullptr);
    for (const LayerW& b : layers) {
        if (b.ffn_kind == 2 && b.moe_index >= 0 && b.moe_index < n_layers &&
            (int) b.router_bias_host.size() == kExperts)
            bias[(size_t) b.moe_index] = b.router_bias_host.data();
    }
    if (n_layers > kMtpLayer && (int) mtp.router_bias_host.size() == kExperts)
        bias[(size_t) kMtpLayer] = mtp.router_bias_host.data();
    auto hotter = [&](std::pair<int32_t, int32_t> a, std::pair<int32_t, int32_t> b) {
        const float ba = bias[(size_t) a.first] ? bias[(size_t) a.first][a.second] : 0.0f;
        const float bb = bias[(size_t) b.first] ? bias[(size_t) b.first][b.second] : 0.0f;
        if (ba != bb) return ba > bb;
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    };
    std::vector<std::pair<int32_t, int32_t>> order;
    order.reserve((size_t) n_layers * kExperts);
    std::vector<uint8_t> seen((size_t) n_layers * kExperts, 0);
    if (!expert_profile_path.empty()) {
        if (!load_expert_profile(err)) return false;
        for (const auto& pr : profile_ranked) {
            const int l = pr.first, e = pr.second;
            if (l < 0 || l >= n_layers || e < 0 || e >= kExperts) continue;
            const size_t index = (size_t) l * kExperts + (size_t) e;
            if (seen[index]) continue;
            seen[index] = 1;
            order.push_back({l, e});
        }
    }
    std::vector<std::pair<int32_t, int32_t>> rest;
    rest.reserve((size_t) n_layers * kExperts - order.size());
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < kExperts; ++e)
            if (!seen[(size_t) l * kExperts + (size_t) e]) rest.push_back({l, e});
    std::sort(rest.begin(), rest.end(), hotter);
    order.insert(order.end(), rest.begin(), rest.end());
    std::vector<int> remaining((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        if (expert_cache.valid()) expert_cache.layer_slot_range(l, lo, hi);
        remaining[(size_t) l] = (int) std::clamp<int64_t>(hi - lo, 0, kExperts);
    }
    std::vector<std::pair<int32_t, int32_t>> primary;
    primary.reserve((size_t) n_layers * kExperts);
    for (const auto& pr : order) {
        int& cap = remaining[(size_t) pr.first];
        if (cap <= 0) continue;
        primary.push_back(pr);
        --cap;
    }
    std::vector<std::pair<int32_t, int32_t>> additional;
    for (int l = n_layers; l < expert_layers; ++l)
        for (int e = 0; e < kExperts; ++e) additional.push_back({l, e});
    platform::HostMemory hm;
    if (!platform::host_available_memory(hm) || hm.available == 0) {
        err = "mistral5: cannot determine available RAM for the resident expert copy";
        return false;
    }
    uint64_t complement_bytes = 0;
    if (native_experts) {
        uint64_t all_expert_bytes = 0;
        for (int l = 0; l < expert_layers; ++l)
            all_expert_bytes += (uint64_t) kExperts * (uint64_t) expert_blob_bytes(l);
        uint64_t primary_bytes = 0;
        for (const auto& pr : primary) primary_bytes += (uint64_t) expert_blob_bytes(pr.first);
        complement_bytes = all_expert_bytes - primary_bytes;
    } else {
        complement_bytes = ((uint64_t) n_layers * kExperts - primary.size()) * (uint64_t) kBlobBytes;
    }
    core::FileCache fc;
    fc.layer_bytes = (uint64_t) kExperts * (native_experts ? expert_slot_bytes_ : kBlobBytes);
    fc.prompt_file_bytes = platform::kPromptFileReadBytes;
    const core::ResidentRamRoom ram =
        core::resident_ram_room(hm.available, resident_headroom, resident_pin, complement_bytes, fc);
    const uint64_t headroom = ram.headroom;
    const uint64_t room = ram.room;
    auto gib_text = [](uint64_t bytes) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.2f", (double) bytes / 1073741824.0);
        return std::string(buf);
    };
    if (resident_budget > 0 && resident_budget > room) {
        err = "mistral5: --resident-budget-gib " + gib_text(resident_budget) + " too high: " +
              gib_text(hm.available) + " GiB free, " + gib_text(headroom) +
              " GiB reserve and file cache; max " + gib_text(room);
        return false;
    }
    {
        const uint64_t budget = resident_budget > 0 ? resident_budget : room;
        if (ram.available > 0 && complement_bytes > std::min(complement_bytes, budget)) {
            halo::log::info("halo mistral5",
                            "RAM floor %.1f GiB (%.1f file cache) of %.1f GiB free, %.1f GiB experts on SSD, "
                            "RAM copy <= %.1f GiB",
                            (double) (hm.available - room) / 1073741824.0,
                            (double) ram.cache_keep / 1073741824.0, (double) hm.available / 1073741824.0,
                            (double) (complement_bytes - std::min(complement_bytes, budget)) / 1073741824.0,
                            (double) std::min(budget, room) / 1073741824.0);
        }
    }
    std::string whole_err;
    swap_spares = adapt_enabled() ? std::clamp(adapt_swaps + 16, kSwapSpares, 512) : kSwapSpares;
    expert_source.set_spares(swap_spares);
    bool ok = expert_source.pin_cache_complement_pairs(
        primary, {}, err, resident_pin, additional, -1, headroom, resident_budget, &order);
    if (!ok && resident_soft) {
        whole_err = err;
        ok = expert_source.pin_cache_complement_pairs(
            primary, {}, err, resident_pin, additional, -1, headroom,
            core::FileExpertSource::kResidentWhatFits, &order);
        if (ok)
            halo::log::warn("halo mistral5",
                            "the whole complement does not fit in RAM (%s); the hottest %.2f GiB are kept in RAM",
                            whole_err.c_str(), (double) expert_source.resident_bytes() / 1073741824.0);
        else
            err = whole_err + "; " + err;
    }
    if (!ok) {
        if (resident_budget > 0) {
            halo::log::warn("halo mistral5", "the RAM budget (--resident-budget-gib) cannot be kept (%s)",
                            err.c_str());
            return true;
        }
        if (resident_soft) {
            halo::log::warn("halo mistral5", "the resident RAM mode does not fit (%s); experts stay mapped",
                            err.c_str());
            return true;
        }
        err = "mistral5: " + err;
        return false;
    }
    expert_source.set_homes_reserve(256ull << 20);
    platform::watch_resident_ram(true, expert_source.resident_bytes());
    halo::log::info("halo mistral5", "resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU cache",
                    (double) expert_source.resident_bytes() / 1073741824.0,
                    expert_source.complement_pinned() ? "page-locked" :
                    expert_source.locked_bytes() > 0 ? "locked" : "pageable",
                    (long long) expert_cache.resident());
    halo::log::info("halo mistral5", "expert swap spares: %lld free places",
                    (long long) expert_source.spares_free());
    return true;
}

bool Model::enable_colmajor_down(std::string& err) {
    if (colmajor_down_) return true;
    if (native_experts) return true;
    if (!cpu_expert_usable() || !cpu_pool || !cpu_pool->usable()) return true;
    if (planned_cache_layers <= 0 || !expert_cache.valid() ||
        slot_expert.size() != slot_layer.size())
        return true;
    std::vector<uint8_t*> ram, gpu;
    ram.reserve((size_t) planned_cache_layers * kExperts);
    gpu.reserve(slot_expert.size());
    for (int l = 0; l < planned_cache_layers; ++l) {
        int64_t lo = 0, hi = 0;
        expert_cache.layer_slot_range(l, lo, hi);
        if (hi <= lo) return true;
        for (int e = 0; e < kExperts; ++e) {
            const int32_t slot = expert_cache.slot_of(l, e);
            const bool on_gpu = slot >= 0 && (size_t) slot < slot_expert.size() &&
                                slot_expert[(size_t) slot] == e && slot_layer[(size_t) slot] == l &&
                                expert_cache.slot_backed(slot);
            if (on_gpu) {
                uint8_t* ptr = expert_cache.device_slot(slot);
                if (ptr == nullptr) return true;
                gpu.push_back(ptr);
                continue;
            }
            if (!expert_source.has_resident(l, e)) return true;
            const uint8_t* ptr = expert_source.resident_blob(l, e);
            if (ptr == nullptr) return true;
            ram.push_back(const_cast<uint8_t*>(ptr));
        }
    }
    if (gpu.size() + ram.size() != (size_t) planned_cache_layers * kExperts) return true;
    constexpr size_t kHalfBlob = (size_t) kBlobBytes / 2;
    cudaStream_t stream = nullptr;
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, kHalfBlob) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        if (tmp != nullptr) cudaFree(tmp);
        if (stream != nullptr) cudaStreamDestroy(stream);
        halo::log::warn("halo mistral5", "column-major W_down disabled: no scratch stream");
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint8_t* ptr : gpu) {
        kernels::mxfp4_permute_down_colmajor_dev(ptr + kHalfBlob, tmp, stream);
        if (cudaMemcpyAsync(ptr + kHalfBlob, tmp, kHalfBlob, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = std::string("mistral5: column-major W_down GPU copy failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            cudaFree(tmp);
            cudaStreamDestroy(stream);
            return false;
        }
    }
    const cudaError_t sync = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    cudaStreamDestroy(stream);
    if (sync != cudaSuccess) {
        err = std::string("mistral5: column-major W_down GPU conversion failed: ") + cudaGetErrorString(sync);
        return false;
    }
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int nthreads = (int) std::min<unsigned>(16, hw);
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve((size_t) nthreads);
    for (int t = 0; t < nthreads; ++t)
        workers.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < ram.size();)
                mxfp4_permute_down_colmajor_host(ram[i]);
        });
    for (std::thread& t : workers) t.join();
    cpu_pool->set_colmajor_down(true);
    colmajor_down_ = true;
    halo::log::info("halo mistral5",
                    "column-major W_down: %zu GPU slots, %zu RAM experts converted in %.2f s",
                    gpu.size(), ram.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// Give back tail segments of the segmented expert cache until `bytes` more VRAM is free above the reserve.
bool Model::shrink_expert_cache(int64_t keep_bytes, std::string& err) {
    const int64_t live = expert_cache.slots_after_shrink(keep_bytes);
    std::vector<core::ExpertHomePlace> places;
    std::vector<uint8_t> had_home;
    std::map<uint64_t, size_t> demand;
    for (int l = 0; l < planned_cache_layers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            const int32_t slot = expert_cache.slot_of(l, e);
            if (slot < 0 || expert_cache.slot_backed_within(slot, live)) continue;
            places.push_back({l, e, slot});
            had_home.push_back(expert_source.has_resident(l, e) ? 1 : 0);
            if (!had_home.back()) ++demand[expert_blob_bytes(l)];
        }
    // A later shrink can remove a retained slot. Keep its RAM copy unless another expert needs that place now.
    if (expert_source.homes_bytes() && !demand.empty()) {
        for (auto& [size, count] : demand) count -= std::min(count, expert_source.free_home_places(size));
        for (int l = 0; l < planned_cache_layers; ++l) {
            auto it = demand.find(expert_blob_bytes(l));
            if (it == demand.end()) continue;
            for (int e = 0; e < kExperts && it->second; ++e) {
                const int32_t slot = expert_cache.slot_of(l, e);
                if (slot >= 0 && expert_cache.slot_backed_within(slot, live) && expert_source.home_release(l, e))
                    --it->second;
            }
        }
    }
    size_t moved = 0;
    const auto bytes = [this](int32_t layer) { return (uint64_t) expert_blob_bytes(layer); };
    if (!core::home_experts(expert_source, expert_cache, places, bytes, &moved, err)) {
        err = "mistral5: " + err;
        return false;
    }
    if (moved > 0)
        halo::log::info("halo mistral5", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", moved,
                        (double) expert_source.homes_bytes() / 1048576.0);
    // shrink retires the forward mapping even on a partial unmap. Only the snapshot still names those slots.
    const bool shrunk = expert_cache.shrink(keep_bytes, err);
    for (size_t i = 0; i < places.size(); ++i) {
        const auto& p = places[i];
        if (expert_cache.slot_backed(p.slot)) {
            if (!had_home[i]) expert_source.home_release(p.layer, p.expert);
            continue;
        }
        vram_evicted.push_back(p);
        slot_expert[(size_t) p.slot] = -1;
        slot_layer[(size_t) p.slot] = -1;
    }
    for (size_t s = 0; s < slot_layer.size(); ++s) {
        if (slot_expert[s] != -1 || slot_layer[s] < 0 || expert_cache.slot_backed((int32_t) s)) continue;
        vram_evicted.push_back({slot_layer[s], -1, (int32_t) s});
        slot_layer[s] = -1;
    }
    if (!shrunk) {
        (void) expert_source.homes_reclaim();
        err = "mistral5: " + err;
    }
    return shrunk;
}

size_t Model::release_resident_homes() {
    if (!expert_source.complement_ready() || expert_source.homes_bytes() == 0) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    size_t released = 0;
    for (int l = 0; l < planned_cache_layers; ++l)
        for (int e = 0; e < kExperts; ++e)
            if (expert_cache.slot_of(l, e) >= 0 && expert_source.home_release(l, e)) ++released;
    const uint64_t freed = expert_source.homes_reclaim() + expert_source.homes_compact();
    if (released > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        halo::log::info("halo mistral5", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept (%0.1f ms)",
                        released, (double) freed / 1048576.0, (double) expert_source.homes_bytes() / 1048576.0, ms);
    }
    return released;
}

bool Model::lease_expert_vram(int64_t bytes, std::string& err) {
    if (bytes <= 0) return true;
    const int64_t want_free =
        free_floor_bytes_ > 0 ? free_floor_bytes_ : (int64_t) reserve_bytes(std::max(sessions, 1));
    bool settled = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mistral5: cannot read free VRAM";
            return false;
        }
        const int64_t deficit = bytes + want_free - (int64_t) free_b;
        if (deficit <= 0) return true;
        if (!settled) {
            if (!finish_pending_refills(err)) return false;
            settled = true;
        }
        if (!expert_cache.valid() || !expert_cache.segmented()) {
            err = "mistral5: the elastic scratch/indexer needs a segmented expert cache";
            return false;
        }
        const int64_t mapped = expert_cache.mapped_bytes();
        const int64_t floor_slots = std::min<int64_t>(expert_cache.full_slots(), 128);
        const int64_t floor_bytes = expert_cache.bytes_of(floor_slots);
        int64_t keep = mapped - deficit;
        const int64_t step = (int64_t) std::max<uint64_t>(core::vmm::granularity(), 1);
        while (keep > floor_bytes && expert_cache.slots_after_shrink(keep) >= expert_cache.slots())
            keep -= step;
        if (keep < floor_bytes) keep = floor_bytes;
        if (keep >= mapped) {
            err = "mistral5: the expert cache floor leaves too little VRAM for borrowed buffers";
            return false;
        }
        if (!shrink_expert_cache(keep, err)) return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    err = "mistral5: borrowed buffers need " + std::to_string((bytes + 1048575) >> 20) +
          " MiB above the reserve, " +
          std::to_string((int64_t) free_b > want_free ? ((int64_t) free_b - want_free) >> 20 : 0) +
          " MiB available";
    return false;
}

bool Model::grow_expert_cache_to_free(std::string& err, bool lazy_refill) {
    if (!expert_cache.valid() || !expert_cache.segmented()) return true;
    if (!finish_pending_refills(err)) return false;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mistral5: cannot read free VRAM";
        return false;
    }
    const int64_t want_free =
        free_floor_bytes_ > 0 ? free_floor_bytes_ : (int64_t) reserve_bytes(std::max(sessions, 1));
    const int64_t mapped = expert_cache.mapped_bytes();
    const int64_t room = (int64_t) free_b - want_free;
    if (mapped < expert_cache.full_bytes() && room > 0) {
        std::string gerr;
        if (!expert_cache.grow(mapped + room, gerr) && expert_cache.mapped_bytes() == mapped && !lazy_refill) return true;
    }
    if (lazy_refill) {
        // A later admission can move the expert. Only the slot's layer survives a lazy refill.
        size_t keep = 0;
        for (const auto& ev : vram_evicted) {
            if (!expert_cache.slot_backed(ev.slot)) {
                vram_evicted[keep++] = {ev.layer, -1, ev.slot};
            } else if (slot_expert[(size_t) ev.slot] == -1) {
                slot_layer[(size_t) ev.slot] = ev.layer;
            }
        }
        vram_evicted.resize(keep);
        return true;
    }
    return refill_evicted_slots(err);
}

void Model::queue_proactive_swaps() {
    if (adapt_stream_ == nullptr || expert_usage.empty() || adapt_swaps_left_ <= 0) return;
    const int cache_layers = std::min(planned_cache_layers, (int) (expert_usage.size() / kExperts));
    using Cand = AdaptCandidate;
    using Victim = AdaptVictim;
    using SwapPlan = AdaptSwapPlan;
    std::vector<Cand>& cand = adapt_cand_buf;
    cand.clear();
    const size_t cand_cap = (size_t) cache_layers * 16;
    if (cand.capacity() < cand_cap) cand.reserve(cand_cap);
    float max_cand_usage = 0.f;
    for (int l = 0; l < cache_layers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const float u = expert_usage[(size_t) l * kExperts + (size_t) e];
            if (u < kAdaptCandidateMin) continue;
            if (expert_cache.slot_of(l, e) >= 0) continue;
            if (pending_expert(l, e)) continue;
            cand.push_back({u, l, e});
            if (u > max_cand_usage) max_cand_usage = u;
        }
    }
    if (cand.empty()) return;
    float margin = kAdaptMargin;
    const float hit_target = adapt_multi ? adapt_target_multi : adapt_target_single;
    if (adapt_rate_seen && adapt_hit_rate_ema + 0.03f < hit_target) margin = 0.5f;
    auto& vict = adapt_victim_buf;
    vict.clear();
    int draft_slots = 0;
    for (size_t s = 0; s < slot_expert.size(); ++s) {
        const int32_t l = slot_layer[s];
        const int32_t e = slot_expert[s];
        if (l == kMtpLayer && e >= 0) ++draft_slots;
        if (l < 0 || l >= cache_layers || e < 0 || e >= kExperts) continue;
        if (!expert_cache.slot_backed((int32_t) s)) continue;
        if (expert_cache.slot_of(l, e) != (int32_t) s) continue;
        if (pending_adapt_expert(l, e)) continue;
        const float u = expert_usage[(size_t) l * kExperts + (size_t) e];
        if (max_cand_usage < u + margin) continue;
        vict.add({u, slot_stamp[s], (int32_t) s, l, e});
    }
    // A round normally consumes only the heads of both queues.
    std::make_heap(cand.begin(), cand.end());
    vict.prepare();
    const int draft_victim_budget = std::max(0, draft_slots - 32);
    std::vector<SwapPlan>& plans = adapt_plan_buf;
    plans.clear();
    if (plans.capacity() < (size_t) adapt_swaps) plans.reserve((size_t) adapt_swaps);
    int draft_evictions = 0;
    while (!cand.empty() && adapt_swaps_left_ > 0) {
        const Cand c = cand.front();
        std::pop_heap(cand.begin(), cand.end());
        cand.pop_back();
        Victim v;
        if (!vict.take(c, margin, draft_evictions >= draft_victim_budget ? kMtpLayer : -1, v)) continue;
        if (expert_cache.slot_capacity(v.slot) < expert_blob_bytes(c.layer)) continue;
        const uint8_t* src = expert_source.blob(c.layer, c.expert);
        uint8_t* dst = expert_cache.device_slot(v.slot);
        if (src == nullptr || dst == nullptr) continue;
        const bool old_resident = expert_source.has_resident(v.layer, v.expert);
        SwapPlan p{c, v, dst, src};
        if (!old_resident) {
            uint8_t* spare = expert_source.spare_take(v.layer, p.old_off);
            if (spare == nullptr) continue;
            if (cudaMemcpyAsync(spare, dst, (size_t) expert_blob_bytes(v.layer), cudaMemcpyDeviceToHost,
                                adapt_stream_) !=
                cudaSuccess) {
                (void) cudaGetLastError();
                expert_source.spare_return(v.layer, p.old_off);
                continue;
            }
            p.save_old = true;
        }
        plans.push_back(p);
        if (v.layer == kMtpLayer) ++draft_evictions;
        --adapt_swaps_left_;
        ++adapt_swaps_total_;
    }
    if (plans.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    for (const SwapPlan& p : plans) {
        if (cudaMemcpyAsync(p.dst, p.src, (size_t) expert_blob_bytes(p.c.layer), cudaMemcpyHostToDevice,
                            adapt_stream_) != cudaSuccess) {
            (void) cudaStreamSynchronize(adapt_stream_);
            (void) cudaGetLastError();
            if (p.save_old) expert_source.spare_return(p.v.layer, p.old_off);
            continue;
        }
        // Once the upload is queued, the old mapping is invalid even if completion later fails.
        expert_cache.evict(p.v.layer, p.v.expert);
        slot_expert[(size_t) p.v.slot] = kPendingExpertSlot;
        slot_layer[(size_t) p.v.slot] = p.c.layer;
        const bool release_new = expert_source.has_resident(p.c.layer, p.c.expert);
        adapt_jobs_.push_back({p.c.layer, p.c.expert, p.v.slot, p.v.layer, p.v.expert, p.old_off, p.save_old, release_new});
    }
    adapt_host_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool Model::finish_adapt_swaps(std::string& err, bool wait) {
    if (adapt_jobs_.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (adapt_stream_ == nullptr) {
        adapt_jobs_.clear();
        err = "mistral5: adaptive expert swap stream is missing";
        return false;
    }
    // Only adaptive transfers use this stream. Its tail covers every outstanding job.
    const cudaError_t synced = wait ? cudaStreamSynchronize(adapt_stream_) : cudaStreamQuery(adapt_stream_);
    if (!wait && synced == cudaErrorNotReady) {
        (void) cudaGetLastError();
        return true;
    }
    if (synced != cudaSuccess) {
        if (!wait) (void) cudaStreamSynchronize(adapt_stream_);
        for (const AdaptJob& job : adapt_jobs_) {
            if (job.save_old) expert_source.spare_return(job.old_layer, job.old_off);
            if (job.slot >= 0 && (size_t) job.slot < slot_expert.size() &&
                slot_expert[(size_t) job.slot] == kPendingExpertSlot) {
                slot_expert[(size_t) job.slot] = -1;
                slot_layer[(size_t) job.slot] = -1;
            }
        }
        adapt_jobs_.clear();
        err = std::string("mistral5: adaptive expert swap copy failed: ") + cudaGetErrorString(synced);
        (void) cudaGetLastError();
        return false;
    }
    bool ok = true;
    std::string detail;
    for (const AdaptJob& job : adapt_jobs_) {
        if (job.save_old && job.old_layer >= 0 && job.old_expert >= 0) {
            if (expert_source.has_resident(job.old_layer, job.old_expert)) {
                // A second save for one expert means the slot table is inconsistent again. Neither place can
                // be trusted, so drop both and let later reads use the file, then fail loudly.
                const bool discarded = expert_source.spare_release(job.old_layer, job.old_expert);
                expert_source.spare_return(job.old_layer, job.old_off);
                detail = discarded ? "a duplicate save for an evicted expert"
                                   : "a duplicate save and the RAM place could not be discarded";
                ok = false;
            } else if (!expert_source.spare_land(job.old_layer, job.old_expert, job.old_off)) {
                expert_source.spare_return(job.old_layer, job.old_off);
                detail = "cannot keep an evicted expert in RAM";
                ok = false;
            }
        }
        if (!expert_cache.place_global(job.layer, job.slot, job.expert)) {
            if (job.slot >= 0 && (size_t) job.slot < slot_expert.size() &&
                slot_expert[(size_t) job.slot] == kPendingExpertSlot) {
                slot_expert[(size_t) job.slot] = -1;
                slot_layer[(size_t) job.slot] = -1;
            }
            detail = "cannot place an incoming expert";
            ok = false;
            continue;
        }
        if (expert_source.has_resident(job.layer, job.expert) &&
            !expert_source.spare_release(job.layer, job.expert)) {
            detail = "cannot release an incoming expert's RAM place";
            ok = false;
        }
        if (job.slot >= 0 && (size_t) job.slot < slot_expert.size()) {
            slot_expert[(size_t) job.slot] = job.expert;
            slot_layer[(size_t) job.slot] = job.layer;
            slot_stamp[(size_t) job.slot] = ++use_clock;
        }
    }
    adapt_jobs_.clear();
    adapt_finish_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        err = "mistral5: adaptive expert swap failed: " + detail;
        return false;
    }
    return true;
}

bool Model::finish_pending_refills(std::string& err) {
    if (!finish_adapt_swaps(err, true)) return false;
    if (vrefill_pending.empty()) return true;
    if (refill_thread_.joinable()) refill_thread_.join();
    if (refill_stream_ != nullptr && cudaStreamSynchronize(refill_stream_) != cudaSuccess) {
        refill_error_ = cudaGetErrorString(cudaGetLastError());
        (void) cudaGetLastError();
    }
    const std::string refill_err = refill_error_;
    const int ok_count = refill_ok_count_;
    bool ok = refill_err.empty();
    for (size_t i = 0; i < vrefill_pending.size(); ++i) {
        const auto& ev = vrefill_pending[i];
        if (ev.slot < 0 || (size_t) ev.slot >= slot_expert.size() ||
            slot_expert[(size_t) ev.slot] != kPendingExpertSlot)
            continue;
        if (!ok || (int) i >= ok_count) {
            slot_expert[(size_t) ev.slot] = -1;
            slot_layer[(size_t) ev.slot] = -1;
            continue;
        }
        if (!expert_cache.place_global(ev.layer, ev.slot, ev.expert)) {
            slot_expert[(size_t) ev.slot] = -1;
            slot_layer[(size_t) ev.slot] = -1;
            ok = false;
            continue;
        }
        slot_expert[(size_t) ev.slot] = ev.expert;
        slot_layer[(size_t) ev.slot] = ev.layer;
        slot_stamp[(size_t) ev.slot] = ++use_clock;
    }
    vrefill_pending.clear();
    refill_error_.clear();
    if (!refill_err.empty()) {
        err = "mistral5: refilling the expert cache failed: " + refill_err;
        return false;
    }
    if (!ok) {
        err = "mistral5: refilling the expert cache failed: cannot place an expert";
        return false;
    }
    return true;
}

bool Model::poll_pending_refills(std::string& err) {
    if (!finish_adapt_swaps(err, false)) return false;
    if (vrefill_pending.empty()) return true;
    if (!refill_done_.load(std::memory_order_acquire)) return true;
    return finish_pending_refills(err);
}

bool Model::refill_evicted_slots_async(std::string& err) {
    if (vram_evicted.empty()) return true;
    if (!finish_pending_refills(err)) return false;
    if (refill_stream_ == nullptr &&
        cudaStreamCreateWithFlags(&refill_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mistral5: refilling the expert cache failed: cannot create a copy stream";
        return false;
    }
    std::vector<core::ExpertHomePlace> keep;
    std::vector<RefillJob> jobs;
    jobs.reserve(vram_evicted.size());
    for (const auto& ev : vram_evicted) {
        if (!expert_cache.slot_backed(ev.slot)) {
            keep.push_back(ev);
            continue;
        }
        if (ev.slot < 0 || (size_t) ev.slot >= slot_expert.size() || slot_expert[(size_t) ev.slot] != -1) continue;
        if (ev.expert < 0 || expert_cache.slot_of(ev.layer, ev.expert) >= 0) {
            slot_layer[(size_t) ev.slot] = ev.layer;
            continue;
        }
        const uint8_t* blob = expert_source.blob(ev.layer, ev.expert);
        if (blob == nullptr) {
            err = "mistral5: refilling the expert cache failed: an expert has no RAM copy";
            for (const auto& p : vrefill_pending) {
                if ((size_t) p.slot < slot_expert.size() && slot_expert[(size_t) p.slot] == kPendingExpertSlot) {
                    slot_expert[(size_t) p.slot] = -1;
                    slot_layer[(size_t) p.slot] = -1;
                }
            }
            vrefill_pending.clear();
            return false;
        }
        uint8_t* dst = expert_cache.device_slot(ev.slot);
        if (dst == nullptr) {
            err = "mistral5: refilling the expert cache failed: an expert slot is not backed";
            for (const auto& p : vrefill_pending) {
                if ((size_t) p.slot < slot_expert.size() && slot_expert[(size_t) p.slot] == kPendingExpertSlot) {
                    slot_expert[(size_t) p.slot] = -1;
                    slot_layer[(size_t) p.slot] = -1;
                }
            }
            vrefill_pending.clear();
            return false;
        }
        slot_expert[(size_t) ev.slot] = kPendingExpertSlot;
        slot_layer[(size_t) ev.slot] = ev.layer;
        vrefill_pending.push_back(ev);
        jobs.push_back({dst, blob, (uint64_t) expert_blob_bytes(ev.layer)});
    }
    vram_evicted.swap(keep);
    if (jobs.empty()) return true;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mistral5: refilling the expert cache failed: cannot read the CUDA device";
        return false;
    }
    refill_done_.store(false, std::memory_order_release);
    refill_ok_count_ = 0;
    refill_error_.clear();
    try {
        refill_thread_ = std::thread([this, device, jobs = std::move(jobs)]() {
            (void) cudaSetDevice(device);
            int ok = 0;
            std::string ferr;
            for (const RefillJob& job : jobs) {
                const cudaError_t e =
                    cudaMemcpyAsync(job.dst, job.src, (size_t) job.bytes, cudaMemcpyHostToDevice, refill_stream_);
                if (e != cudaSuccess) {
                    ferr = cudaGetErrorString(e);
                    (void) cudaGetLastError();
                    break;
                }
                ++ok;
            }
            if (ferr.empty()) {
                const cudaError_t e = cudaStreamSynchronize(refill_stream_);
                if (e != cudaSuccess) {
                    ferr = cudaGetErrorString(e);
                    (void) cudaGetLastError();
                }
            }
            refill_ok_count_ = ok;
            refill_error_ = std::move(ferr);
            refill_done_.store(true, std::memory_order_release);
        });
    } catch (const std::system_error& e) {
        for (const auto& p : vrefill_pending) {
            if ((size_t) p.slot < slot_expert.size() && slot_expert[(size_t) p.slot] == kPendingExpertSlot) {
                slot_expert[(size_t) p.slot] = -1;
                slot_layer[(size_t) p.slot] = -1;
            }
        }
        vrefill_pending.clear();
        refill_done_.store(true, std::memory_order_release);
        err = std::string("mistral5: refilling the expert cache failed: ") + e.what();
        return false;
    }
    return true;
}

bool Model::refill_evicted_slots(std::string& err) {
    if (!refill_evicted_slots_async(err)) return false;
    return finish_pending_refills(err);
}

namespace {

std::vector<LayerW> load_layers(const Model& m) {
    std::vector<LayerW> out;
    const std::string pat = kPattern;
    int sub = 0, moe = 0, sparse = 0, gdp = 0;
    while (sub < (int) pat.size()) {
        LayerW b;
        const char mixer = pat[(size_t) sub];
        const std::string p = "layers." + std::to_string(sub) + ".";
        b.attn_norm = m.bf16(p + "attention_norm.weight", kH);
        b.attn_read = m.bf16(p + "attention_connection.reader.read_logit", 3);
        b.attn_write = m.bf16(p + "attention_connection.writer.write_logit", 3);
        b.attn_ret = m.bf16(p + "attention_connection.writer.discount.retention_logit", 3);
        if (mixer == 'M') {
            b.mixer_kind = 0;
            b.gdp_index = gdp++;
            b.gdp_wq = m.mat(p + "attention.wq.weight", (int64_t) kH * kH);
            b.gdp_wk = m.mat(p + "attention.wk.weight", (int64_t) 24 * 3 * 128 * kH);
            b.gdp_wv = m.mat(p + "attention.wv.weight", (int64_t) 24 * 3 * 64 * kH);
            b.gdp_wo_gate = m.mat(p + "attention.wo_gate.weight", (int64_t) 1536 * kH);
            b.gdp_wo = m.mat(p + "attention.wo.weight", (int64_t) kH * 1536);
            b.gdp_qconv = m.bf16(p + "attention.q_conv1d.weight", (int64_t) 3072 * 4);
            b.gdp_kconv = m.bf16(p + "attention.k_conv1d.weight", (int64_t) 9216 * 4);
            b.gdp_vconv = m.bf16(p + "attention.v_conv1d.weight", (int64_t) 4608 * 4);
            b.gdp_wdecay = m.mat(p + "attention.w_decay.weight", 24LL * kH);
            b.gdp_wbeta = m.mat(p + "attention.w_beta.weight", 72LL * kH);
            b.gdp_alog = m.bf16(p + "attention.decay.A_log", 24);
            b.gdp_dtbias = m.bf16(p + "attention.decay.dt_bias", 24);
            b.gdp_onorm = m.bf16(p + "attention.o_norm.weight", 1536);
        } else if (mixer == '*') {
            b.mixer_kind = 1;
            b.sparse_index = sparse++;
            b.sa_wq = m.mat(p + "attention.wq.weight", (int64_t) 4096 * kH);
            b.sa_wk = m.mat(p + "attention.wk.weight", (int64_t) 256 * kH);
            b.sa_wv = m.mat(p + "attention.wv.weight", (int64_t) 256 * kH);
            b.sa_wo = m.mat(p + "attention.wo.weight", (int64_t) kH * 4096);
            b.idx_qin_w = m.bf16(p + "attention.indexer.q_input_norm.weight", kH);
            b.idx_qin_b = m.bf16(p + "attention.indexer.q_input_norm.bias", kH);
            b.idx_wqb = m.mat(p + "attention.indexer.wq_b.weight", (int64_t) 512 * kH);
            b.idx_wk = m.mat(p + "attention.indexer.wk.weight", (int64_t) 128 * kH);
            b.idx_wproj = m.bf16(p + "attention.indexer.weights_proj.weight", 4LL * kH);
            b.idx_kn_w = m.bf16(p + "attention.indexer.k_norm.weight", 128);
            b.idx_kn_b = m.bf16(p + "attention.indexer.k_norm.bias", 128);
        } else {
            throw std::runtime_error("mistral5: bad pattern symbol");
        }
        if (sub + 1 < (int) pat.size() && (pat[(size_t) sub + 1] == '-' || pat[(size_t) sub + 1] == 'E')) {
            const bool moe_ffn = pat[(size_t) sub + 1] == 'E';
            const std::string fp = moe_ffn ? p : "layers." + std::to_string(sub + 1) + ".";
            b.ffn_norm = m.bf16(fp + "ffn_norm.weight", kH);
            b.ffn_read = m.bf16(fp + "ffn_connection.reader.read_logit", 3);
            b.ffn_write = m.bf16(fp + "ffn_connection.writer.write_logit", 3);
            b.ffn_ret = m.bf16(fp + "ffn_connection.writer.discount.retention_logit", 3);
            if (moe_ffn) {
                b.ffn_kind = 2;
                b.moe_index = moe++;
                b.shortcut_read = m.bf16(fp + "shortcut_moe_reader.read_logit", 3);
                b.shortcut_norm = m.bf16(fp + "shortcut_moe_pre_norm.weight", kH);
                b.moe_gate = m.mat(fp + "gate.weight", (int64_t) kExperts * kH);
                b.router_bias = m.f32(fp + "router_biases", kExperts);
                b.router_bias_host.resize(kExperts);
                b.moe_down = m.mat(fp + "routed_expert_down_proj.weight", (int64_t) kMoeLatent * kH);
                b.moe_up = m.mat(fp + "routed_expert_up_proj.weight", (int64_t) kH * kMoeLatent);
                b.moe_rnorm = m.bf16(fp + "routed_expert_norm.weight", kMoeLatent);
                b.moe_shared_w1 = m.mat(fp + "shared_experts.w1.weight", (int64_t) kMoeHidden * kH);
                b.moe_shared_w2 = m.mat(fp + "shared_experts.w2.weight", (int64_t) kH * kMoeHidden);
            } else {
                b.ffn_kind = 1;
                b.dense_w1 = m.mat(fp + "ffn.ffn.w1.weight", (int64_t) kDenseHidden * kH);
                b.dense_w2 = m.mat(fp + "ffn.ffn.w2.weight", (int64_t) kH * kDenseHidden);
            }
            sub += 2;
        } else {
            sub += 1;
        }
        out.push_back(b);
    }
    if ((int) out.size() != kBlocks || gdp != kGdpLayers || sparse != kSparseLayers || moe != kMoeLayers) {
        throw std::runtime_error("mistral5: the layer pattern does not match the model geometry");
    }
    return out;
}

bool has_bf16(const Model& m, const std::string& name, int64_t elements) {
    auto it = m.infos.find(name);
    return it != m.infos.end() && it->second.type == 30 && (int64_t) it->second.elements() == elements;
}

bool has_f32(const Model& m, const std::string& name, int64_t elements) {
    auto it = m.infos.find(name);
    return it != m.infos.end() && it->second.type == 0 && (int64_t) it->second.elements() == elements;
}

// A trunk projection weight for m.mat(): BF16 as stored, or an MXFP8 type 44 code tensor with its type 24 scale.
bool has_mat(const Model& m, const std::string& name, int64_t elements) {
    auto it = m.infos.find(name);
    if (it == m.infos.end()) return false;
    const TensorInfo& t = it->second;
    if (t.type == 30) return (int64_t) t.elements() == elements;
    if (t.type != 44 && halo::kernels::iq_supported((int) t.type)) {
        if (elements > 0 && (int64_t) t.elements() != elements) return false;
        if (t.shape.size() != 2 || t.shape[0] == 0 || t.shape[1] == 0 ||
            t.shape[0] > (uint64_t) std::numeric_limits<int>::max() ||
            t.shape[1] > (uint64_t) std::numeric_limits<int>::max())
            return false;
        return halo::kernels::iq_row_bytes((int) t.type, (int64_t) t.shape[0]) * t.shape[1] ==
               tensor_payload_bytes(t);
    }
    if (t.type != 44 || (elements > 0 && (int64_t) t.elements() != elements)) return false;
    if (t.shape.size() != 2 || t.elements() % 32 != 0) return false;
    std::string qn;
    if (!mxfp8_qscale_name(name, qn)) return false;
    auto qi = m.infos.find(qn);
    return qi != m.infos.end() && mxfp8_pair_ok(t, qi->second);
}

void load_mtp_weights(Model& m) {
    const char* names[] = {"mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight",
                           "mtp_layers.0.attention_norm.weight", "mtp_layers.0.attention.wq.weight",
                           "mtp_layers.0.attention.wk.weight", "mtp_layers.0.attention.wv.weight",
                           "mtp_layers.0.attention.wo.weight", "mtp_layers.0.attention.indexer.q_input_norm.weight",
                           "mtp_layers.0.attention.indexer.q_input_norm.bias", "mtp_layers.0.attention.indexer.wq_b.weight",
                           "mtp_layers.0.attention.indexer.wk.weight", "mtp_layers.0.attention.indexer.weights_proj.weight",
                           "mtp_layers.0.attention.indexer.k_norm.weight", "mtp_layers.0.attention.indexer.k_norm.bias",
                           "mtp_layers.0.ffn_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight",
                           "mtp_layers.0.gate.weight", "mtp_layers.0.routed_expert_down_proj.weight",
                           "mtp_layers.0.routed_expert_norm.weight", "mtp_layers.0.routed_expert_up_proj.weight",
                           "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w2.weight",
                           "mtp_norm.weight"};
    for (const char* n : names)
        if (m.infos.find(n) == m.infos.end()) return;
    if (!has_f32(m, "mtp_layers.0.router_biases", kExperts)) return;
    const int64_t H = kH;
    if (!has_bf16(m, "mtp_norm_e.weight", H) || !has_bf16(m, "mtp_norm_h.weight", H) ||
        !has_mat(m, "mtp_linear.weight", H * 2 * H) || !has_bf16(m, "mtp_layers.0.attention_norm.weight", H) ||
        !has_mat(m, "mtp_layers.0.attention.wq.weight", (int64_t) 4096 * H) ||
        !has_mat(m, "mtp_layers.0.attention.wk.weight", (int64_t) 256 * H) ||
        !has_mat(m, "mtp_layers.0.attention.wv.weight", (int64_t) 256 * H) ||
        !has_mat(m, "mtp_layers.0.attention.wo.weight", H * (int64_t) 4096) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.q_input_norm.weight", H) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.q_input_norm.bias", H) ||
        !has_mat(m, "mtp_layers.0.attention.indexer.wq_b.weight", (int64_t) 512 * H) ||
        !has_mat(m, "mtp_layers.0.attention.indexer.wk.weight", (int64_t) 128 * H) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.weights_proj.weight", 4LL * H) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.k_norm.weight", 128) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.k_norm.bias", 128) ||
        !has_bf16(m, "mtp_layers.0.ffn_norm.weight", H) || !has_bf16(m, "mtp_layers.0.shortcut_moe_pre_norm.weight", H) ||
        !has_bf16(m, "mtp_layers.0.gate.weight", (int64_t) kExperts * H) ||
        !has_mat(m, "mtp_layers.0.routed_expert_down_proj.weight", (int64_t) kMoeLatent * H) ||
        !has_bf16(m, "mtp_layers.0.routed_expert_norm.weight", kMoeLatent) ||
        !has_mat(m, "mtp_layers.0.routed_expert_up_proj.weight", (int64_t) H * kMoeLatent) ||
        !has_mat(m, "mtp_layers.0.shared_experts.w1.weight", (int64_t) kMoeHidden * H) ||
        !has_mat(m, "mtp_layers.0.shared_experts.w2.weight", (int64_t) H * kMoeHidden) ||
        !has_bf16(m, "mtp_norm.weight", H))
        return;
    MtpW& d = m.mtp;
    d.norm_e = m.bf16("mtp_norm_e.weight");
    d.norm_h = m.bf16("mtp_norm_h.weight");
    d.linear = m.mat("mtp_linear.weight");
    d.attn_norm = m.bf16("mtp_layers.0.attention_norm.weight");
    d.wq = m.mat("mtp_layers.0.attention.wq.weight");
    d.wk = m.mat("mtp_layers.0.attention.wk.weight");
    d.wv = m.mat("mtp_layers.0.attention.wv.weight");
    d.wo = m.mat("mtp_layers.0.attention.wo.weight");
    d.idx_qin_w = m.bf16("mtp_layers.0.attention.indexer.q_input_norm.weight");
    d.idx_qin_b = m.bf16("mtp_layers.0.attention.indexer.q_input_norm.bias");
    d.idx_wqb = m.mat("mtp_layers.0.attention.indexer.wq_b.weight");
    d.idx_wk = m.mat("mtp_layers.0.attention.indexer.wk.weight");
    d.idx_wproj = m.bf16("mtp_layers.0.attention.indexer.weights_proj.weight");
    d.idx_kn_w = m.bf16("mtp_layers.0.attention.indexer.k_norm.weight");
    d.idx_kn_b = m.bf16("mtp_layers.0.attention.indexer.k_norm.bias");
    d.ffn_norm = m.bf16("mtp_layers.0.ffn_norm.weight");
    d.shortcut_norm = m.bf16("mtp_layers.0.shortcut_moe_pre_norm.weight");
    d.gate = m.bf16("mtp_layers.0.gate.weight");
    d.router_bias = m.f32("mtp_layers.0.router_biases");
    d.down = m.mat("mtp_layers.0.routed_expert_down_proj.weight");
    d.up = m.mat("mtp_layers.0.routed_expert_up_proj.weight");
    d.rnorm = m.bf16("mtp_layers.0.routed_expert_norm.weight");
    d.shared_w1 = m.mat("mtp_layers.0.shared_experts.w1.weight");
    d.shared_w2 = m.mat("mtp_layers.0.shared_experts.w2.weight");
    d.norm = m.bf16("mtp_norm.weight");
    m.mtp_present = true;
}

std::shared_ptr<Model> build_model(const std::string& path, const model::LoadRequest& req, const LoadOptions& options,
                                   std::string& err) {
    auto m = std::make_shared<Model>();
    m->path = path;
    m->sessions = std::max(req.sessions, 1);
    m->runtime_bf16x = options.runtime_bf16x;
    m->moe_terms = options.moe_terms;
    m->resident_requested = req.resident_cpu_experts;
    m->resident_pin = req.resident_pin;
    m->resident_soft = req.resident_soft;
    m->resident_budget = req.resident_budget;
    m->resident_headroom = req.resident_headroom;
    m->expert_profile_path = req.expert_profile;
    m->no_pool = req.no_pool;
    m->expert_layers = req.draft ? kExpertLayers : kMoeLayers;
    m->requested_expert_cache = req.expert_cache > 0 ? req.expert_cache : 0;
    m->vram_reserve_mib = req.vram_reserve_mib;
    m->vram_elastic = req.vram_elastic;
    m->vram_segment_mib = req.vram_segment_mib;
    m->prefill_rows_requested =
        req.prefill_given && !req.prefill_auto ? std::clamp<int64_t>(req.prefill_chunk, 8, 16384) : 0;
    m->prefill_auto_max =
        req.prefill_given && req.prefill_auto ? std::clamp<int64_t>(req.prefill_auto_max, 8, 16384) : 16384;
    m->prefill_cpu_share = req.prefill_cpu_share_given ? req.prefill_cpu_share : 0.70;
    m->prefill_cpu_share_given = req.prefill_cpu_share_given;
    m->prefill_tc = options.prefill_tc;
    m->adapt_every = std::max(0, req.adapt_every);
    m->adapt_swaps = std::max(0, req.adapt_swaps);
    m->adapt_decay = std::clamp(req.adapt_decay, 0.001f, 1.0f);
    int pool_workers = req.pool_workers;
    if (pool_workers <= 0) {
        const auto topo = halo::platform::detect_cpu_topology(true, req.pool_affinity);
        halo::program::AutoInputs in;
        in.worker_cores = (int) topo.worker_cores.size();
        in.p_cores = topo.p_cores;
        in.e_cores = topo.e_cores;
        in.hybrid = topo.is_hybrid;
        in.cpu_quota = halo::kernels::cpu::cgroup_cpu_quota();
        const auto affinity = req.pool_affinity == halo::platform::CpuAffinity::All
                                  ? halo::program::AutoAffinity::All
                                  : req.pool_affinity == halo::platform::CpuAffinity::PCores
                                        ? halo::program::AutoAffinity::PCores
                                        : halo::program::AutoAffinity::Auto;
        pool_workers = halo::program::auto_pool_workers(in, affinity);
    }
    m->cpu_pool = std::make_unique<CpuExpertPool>(pool_workers, !req.no_pool);
    core::ModelFile mf;
    if (!mf.open(path, err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        err = "mistral5: " + err;
        return nullptr;
    }
    {
        std::vector<uint64_t> layer_bytes;
        uint64_t max_blob = 0;
        if (const core::Json* ne = mf.meta().get("native_experts")) {
            if (!ne->is_array() || ne->items.size() != ne->count ||
                ne->items.size() < (size_t) m->expert_layers || ne->items.size() > (size_t) kExpertLayers) {
                err = "mistral5: meta.native_experts must list the target layers and optional MTP layer";
                return nullptr;
            }
            m->native_layers.resize(ne->items.size());
            layer_bytes.resize((size_t) m->expert_layers);
            for (size_t i = 0; i < ne->items.size(); ++i) {
                const core::Json& item = ne->items[i];
                const core::Json* fmt = item.get("format");
                if (!item.is_object() || fmt == nullptr || !fmt->is_string()) {
                    err = "mistral5: meta.native_experts entry " + std::to_string(i) + " is malformed";
                    return nullptr;
                }
                if (fmt->s == "mxfp4_e2m1_ue8m0") {
                    const core::Json* bb = item.get("blob_bytes");
                    if (i != (size_t) kMtpLayer || bb == nullptr || bb->type != core::Json::Type::Int ||
                        bb->neg || bb->u64() != kBlobBytes) {
                        err = "mistral5: meta.native_experts MTP entry is malformed";
                        return nullptr;
                    }
                    m->native_layers[i] = {true, -1, -1, 0, 0, kBlobBytes};
                    if (i < (size_t) m->expert_layers) {
                        layer_bytes[i] = kBlobBytes;
                        max_blob = std::max(max_blob, layer_bytes[i]);
                    }
                    continue;
                }
                if (fmt->s != "native_gguf_iq" || i >= (size_t) kMoeLayers) {
                    err = "mistral5: meta.native_experts entry " + std::to_string(i) + " has an invalid format";
                    return nullptr;
                }
                const core::Json* w1t = item.get("w1_type_id");
                const core::Json* w2t = item.get("w2_type_id");
                const core::Json* w1b = item.get("w1_bytes");
                const core::Json* w2b = item.get("w2_bytes");
                if (w1t == nullptr || w2t == nullptr || w1b == nullptr || w2b == nullptr ||
                    w1t->type != core::Json::Type::Int || w2t->type != core::Json::Type::Int ||
                    w1b->type != core::Json::Type::Int || w2b->type != core::Json::Type::Int ||
                    w1b->neg || w2b->neg) {
                    err = "mistral5: meta.native_experts entry " + std::to_string(i) + " is malformed";
                    return nullptr;
                }
                const int64_t w1_type = w1t->i64(), w2_type = w2t->i64();
                const uint64_t w1_bytes = w1b->u64(), w2_bytes = w2b->u64();
                if (w1_type < 0 || w2_type < 0 || w1_type > std::numeric_limits<int>::max() ||
                    w2_type > std::numeric_limits<int>::max() ||
                    !halo::kernels::iq_supported((int) w1_type) ||
                    !halo::kernels::iq_supported((int) w2_type) || w1_bytes == 0 || w2_bytes == 0 ||
                    w1_bytes > std::numeric_limits<uint64_t>::max() - w2_bytes) {
                    err = "mistral5: meta.native_experts entry " + std::to_string(i) + " has an invalid type or size";
                    return nullptr;
                }
                const uint64_t w1_want =
                    (uint64_t) halo::kernels::iq_row_bytes((int) w1_type, kMoeLatent) * (uint64_t) kMoeHidden;
                const uint64_t w2_want =
                    (uint64_t) halo::kernels::iq_row_bytes((int) w2_type, kMoeHidden) * (uint64_t) kMoeLatent;
                if (w1_bytes != w1_want || w2_bytes != w2_want) {
                    err = "mistral5: meta.native_experts entry " + std::to_string(i) +
                          " does not match the model's expert geometry";
                    return nullptr;
                }
                m->native_layers[i] = {false, (int) w1_type, (int) w2_type, w1_bytes, w2_bytes, w1_bytes + w2_bytes};
                m->target_plan_supported &= m5k::iq_native_device_plan_supported((int) w1_type, (int) w2_type);
                if (i < (size_t) m->expert_layers) {
                    layer_bytes[i] = w1_bytes + w2_bytes;
                    max_blob = std::max(max_blob, layer_bytes[i]);
                }
            }
            m->native_experts = true;
            m->expert_slot_bytes_ = max_blob;
        } else {
            layer_bytes.assign((size_t) m->expert_layers, kBlobBytes);
            m->expert_slot_bytes_ = kBlobBytes;
        }
        m->expert_blob_sizes_ = std::move(layer_bytes);
        m->adapt_victim_buf.configure(m->expert_blob_sizes_);
    }
    const core::ModelFile::Section* es = mf.find("experts");
    if (es == nullptr) {
        err = "mistral5: the pack has no experts section";
        return nullptr;
    }
    uint64_t experts_want = 0;
    for (uint64_t b : m->expert_blob_sizes_) experts_want += b * (uint64_t) kExperts;
    if (es->bytes < experts_want) {
        err = "mistral5: the experts section is too short";
        return nullptr;
    }
    core::FileRange experts_range = mf.range("experts");
    experts_range.bytes = experts_want;
    const bool opened = m->native_experts
                            ? m->expert_source.open_layers(experts_range, m->expert_layers, kExperts,
                                                           m->expert_blob_sizes_, err)
                            : m->expert_source.open_uniform(experts_range, m->expert_layers, kExperts, kBlobBytes, err);
    if (!opened) {
        err = "mistral5: " + err;
        return nullptr;
    }
    const auto& gg = m->mapped_weights.emplace(path);
    // MXFP8 trunk: type 44 .weight tensors carry a companion type 24 .qscale_weight UE8M0 tensor.
    std::map<std::string, uint32_t> gtypes;
    std::unordered_map<std::string, const TensorInfo*> gtensors;
    for (const TensorInfo& t : gg.tensors()) {
        gtypes[t.name] = t.type;
        gtensors[t.name] = &t;
    }
    for (const TensorInfo& t : gg.tensors()) {
        if (t.type != 44) continue;
        std::string qn;
        auto qi = mxfp8_qscale_name(t.name, qn) ? gtensors.find(qn) : gtensors.end();
        if (qi == gtensors.end() || !mxfp8_pair_ok(t, *qi->second)) {
            err = "mistral5: MXFP8 tensor " + t.name + " has no valid block-32 scale tensor";
            return nullptr;
        }
    }
    for (const TensorInfo& t : gg.tensors()) {
        if (!req.draft && is_mtp_weight(t.name)) continue;
        if (t.type == 44) {
            // kept with its scales below
        } else if (t.type == 24) {
            std::string wn;
            if (!mxfp8_weight_name(t.name, wn)) continue;
            if (gtypes.count(wn) == 0 || gtypes[wn] != 44) continue;   // a plain BF16/F32 pack: skip
        } else if (skipped_weight(t.name)) {
            continue;
        }
        m->infos[t.name] = t;
    }
    std::map<std::string, TensorInfo> quantized_trunk;
    for (const auto& [name, t] : m->infos) {
        if (t.type == 30 || t.type == 0 || t.type == 44 || t.type == 24) continue;
        if (name == "tok_embeddings.weight") {
            err = "mistral5: a quantized token embedding is not supported";
            return nullptr;
        }
        int block_elems = 0, block_bytes = 0;
        if (!halo::kernels::iq_supported((int) t.type) || !block_geometry(t.type, block_elems, block_bytes) ||
            t.shape.size() != 2 || t.shape[0] == 0 || t.shape[1] == 0 ||
            t.shape[0] > (uint64_t) std::numeric_limits<int>::max() ||
            t.shape[1] > (uint64_t) std::numeric_limits<int>::max() ||
            t.shape[0] % (uint64_t) block_elems != 0) {
            err = "mistral5: source-quantized trunk tensor " + name + " has an unsupported type or shape";
            return nullptr;
        }
        if (t.shape[0] % 256 != 0) {
            err = "mistral5: source-quantized trunk tensor " + name + " width is not a multiple of 256";
            return nullptr;
        }
        const uint64_t bytes = tensor_payload_bytes(t);
        if (bytes == 0 || halo::kernels::iq_row_bytes((int) t.type, (int64_t) t.shape[0]) * t.shape[1] != bytes) {
            err = "mistral5: source-quantized trunk tensor " + name + " has inconsistent byte geometry";
            return nullptr;
        }
        if (!mmq::built() || !mmq::supported((int) t.type) || !mmq::fits((int) t.type, (int64_t) t.shape[1])) {
            err = "mistral5: no MMQ kernel for source-quantized trunk tensor " + name;
            return nullptr;
        }
        quantized_trunk.emplace(name, t);
    }
    struct RuntimeMxSrc {
        const TensorInfo* qscale = nullptr;
        int n_in = 0;
        int n_out = 0;
        uint64_t codes_off = 0;
        uint64_t scale_off = 0;
    };
    std::map<std::string, RuntimeMxSrc> runtime_mx_src;
    uint64_t max_mx_wbytes = 0, max_mx_qbytes = 0;
    if (options.runtime_mxfp8) {
        for (const auto& [name, t] : m->infos) {
            if (t.type != 30) continue;
            std::string qn;
            if (!mxfp8_qscale_name(name, qn)) continue;
            auto qi = gtensors.find(qn);
            if (qi == gtensors.end() || qi->second->type != 0) continue;
            const TensorInfo& qt = *qi->second;
            if (t.shape.size() != 2 || qt.shape.size() != 2 || t.elements() <= 0 || (t.elements() % 32) != 0 ||
                (int64_t) qt.elements() * 32 != (int64_t) t.elements()) {
                err = "mistral5: MXFP8 pair " + name + " has an invalid block-32 qscale";
                return nullptr;
            }
            RuntimeMxSrc src;
            src.qscale = &qt;
            if (qt.shape[0] * 32 == t.shape[0] && qt.shape[1] == t.shape[1]) {
                src.n_in = (int) t.shape[0];
                src.n_out = (int) t.shape[1];
            } else if (qt.shape[1] * 32 == t.shape[1] && qt.shape[0] == t.shape[0]) {
                src.n_in = (int) t.shape[1];
                src.n_out = (int) t.shape[0];
            } else {
                err = "mistral5: MXFP8 pair " + name + " has mismatched tensor shapes";
                return nullptr;
            }
            max_mx_wbytes = std::max<uint64_t>(max_mx_wbytes, (uint64_t) t.elements() * 2);
            max_mx_qbytes = std::max<uint64_t>(max_mx_qbytes, (uint64_t) qt.elements() * 4);
            runtime_mx_src.emplace(name, src);
        }
    }
    if (options.runtime_mxfp8 && options.runtime_bf16x != 0) {
        err = "mistral5: --trunk selects one runtime trunk format";
        return nullptr;
    }
    const bool want_bf16x = options.runtime_bf16x != 0;
    const bool bf16x_lossless = options.runtime_bf16x == 2;
    std::map<std::string, bf16x::HostTensor> bf16x_built;
    if (want_bf16x) {
        for (auto& [name, t] : m->infos) {
            if (name == "tok_embeddings.weight" || quantized_trunk.count(name) != 0) continue;
            if (t.type != 30 || t.shape.size() != 2 || t.shape[0] <= 0 || (t.shape[0] % 32) != 0) continue;
            bf16x::HostTensor ht;
            std::string e;
            bf16x::encode_host_device(reinterpret_cast<const uint16_t*>(gg.tensor_data(t)),
                                      (int64_t) t.shape[0], (int64_t) t.shape[1], bf16x_lossless, ht, e);
            if (!e.empty()) {
                err = "mistral5: " + e;
                return nullptr;
            }
            m->bf16x_source_bytes += (uint64_t) t.elements() * 2;
            m->bf16x_packed_bytes += ht.blocks.size();
            m->bf16x_table_bytes += ht.row_off.size() * sizeof(uint32_t) + ht.entries.size() * sizeof(uint16_t);
            bf16x_built.emplace(name, std::move(ht));
        }
        auto emb = m->infos.find("tok_embeddings.weight");
        if (emb != m->infos.end() && emb->second.type == 30 && emb->second.shape.size() == 2 &&
            emb->second.shape[0] > 0 && (emb->second.shape[0] % 32) == 0) {
            std::string e;
            bf16x::encode_host(reinterpret_cast<const uint16_t*>(gg.tensor_data(emb->second)),
                               (int64_t) emb->second.shape[0], (int64_t) emb->second.shape[1], bf16x_lossless,
                               m->host_embedding_bf16x, e);
            if (!e.empty()) {
                err = "mistral5: " + e;
                return nullptr;
            }
            m->host_embedding_compressed = true;
            m->bf16x_source_bytes += (uint64_t) emb->second.elements() * 2;
            m->bf16x_packed_bytes += m->host_embedding_bf16x.blocks.size();
            m->bf16x_table_bytes += m->host_embedding_bf16x.row_off.size() * sizeof(uint32_t) +
                                    m->host_embedding_bf16x.entries.size() * sizeof(uint16_t);
        }
    }
    struct Bf16xPlacement {
        uint64_t packed_off = 0, row_off_off = 0, entries_off = 0;
    };
    std::map<std::string, Bf16xPlacement> bf16x_place;
    uint64_t total = 0;
    for (const auto& [name, t] : m->infos) {
        const bool mx_pair = t.type == 44 || (t.type == 24 && name.size() >= 14 &&
                                              name.compare(name.size() - 14, 14, ".qscale_weight") == 0);
        if (t.type != 30 && t.type != 0 && !mx_pair && quantized_trunk.count(name) == 0) {
            err = "mistral5: unsupported kept tensor type for " + name;
            return nullptr;
        }
        const uint64_t bytes = tensor_payload_bytes(t);
        if (bytes == 0) {
            err = "mistral5: bad tensor shape for " + name;
            return nullptr;
        }
        if (name == "tok_embeddings.weight") {
            if (m->host_embedding_compressed) {
                m->ptrs[name] = nullptr;
                continue;
            }
            if (t.offset > gg.file_size() - gg.data_start() || bytes > gg.file_size() - gg.data_start() - t.offset) {
                err = "mistral5: input embeddings extend past the pack";
                return nullptr;
            }
            m->ptrs[name] = gg.tensor_data(t);
            continue;
        }
        auto bx = bf16x_built.find(name);
        if (bx != bf16x_built.end()) {
            total = (total + 255) & ~uint64_t(255);
            Bf16xPlacement place;
            place.packed_off = total;
            total += bx->second.blocks.size();
            if (bf16x_lossless) {
                total = (total + 255) & ~uint64_t(255);
                place.row_off_off = total;
                total += bx->second.row_off.size() * sizeof(uint32_t);
                total = (total + 255) & ~uint64_t(255);
                place.entries_off = total;
                total += bx->second.entries.size() * sizeof(uint16_t);
            }
            bf16x_place.emplace(name, place);
            m->ptrs[name] = nullptr;
            continue;
        }
        auto rx = runtime_mx_src.find(name);
        if (rx != runtime_mx_src.end()) {
            total = (total + 255) & ~uint64_t(255);
            rx->second.codes_off = total;
            total += (uint64_t) t.elements();
            total = (total + 255) & ~uint64_t(255);
            rx->second.scale_off = total;
            total += (uint64_t) t.elements() / 32;
            m->ptrs[name] = nullptr;
            continue;
        }
        total = (total + 255) & ~uint64_t(255);
        m->ptrs[name] = nullptr;  // filled below
        total += bytes;
    }
    if (total == 0) {
        err = "mistral5: no weights in the pack";
        return nullptr;
    }
    total += 256;   // tail padding for unaligned 4-byte BF16X block loads
    if (cudaMalloc((void**) &m->weights_base, total) != cudaSuccess) {
        err = std::string("mistral5: out of device memory for ") + std::to_string(total >> 20) + " MiB of weights: " +
              cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    m->weights_bytes = total;
    uint8_t* mx_weight_stage = nullptr;
    uint8_t* mx_qscale_stage = nullptr;
    if (max_mx_wbytes > 0) {
        if (cudaMalloc((void**) &mx_weight_stage, max_mx_wbytes) != cudaSuccess ||
            cudaMalloc((void**) &mx_qscale_stage, max_mx_qbytes) != cudaSuccess) {
            if (mx_weight_stage != nullptr) cudaFree(mx_weight_stage);
            if (mx_qscale_stage != nullptr) cudaFree(mx_qscale_stage);
            cudaFree(m->weights_base);
            m->weights_base = nullptr;
            err = std::string("mistral5: out of device memory for MXFP8 conversion staging");
            return nullptr;
        }
    }
    const auto free_mx_stage = [&]() {
        if (mx_weight_stage != nullptr) cudaFree(mx_weight_stage);
        if (mx_qscale_stage != nullptr) cudaFree(mx_qscale_stage);
        mx_weight_stage = nullptr;
        mx_qscale_stage = nullptr;
    };
    uint64_t at = 0;
    for (auto& [name, t] : m->infos) {
        if (name == "tok_embeddings.weight") continue;
        at = (at + 255) & ~uint64_t(255);
        m->ptrs[name] = m->weights_base + at;
        const uint64_t bytes = tensor_payload_bytes(t);
        auto bx = bf16x_built.find(name);
        if (bx != bf16x_built.end()) {
            const Bf16xPlacement& place = bf16x_place.at(name);
            const bf16x::HostTensor& ht = bx->second;
            uint8_t* packed = m->weights_base + place.packed_off;
            if (cudaMemcpy(packed, ht.blocks.data(), ht.blocks.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                free_mx_stage();
                err = "mistral5: uploading " + name + " BF16X blocks failed: " + cudaGetErrorString(cudaGetLastError());
                return nullptr;
            }
            kernels::Bf16xWeight view;
            view.blocks = packed;
            view.row_blocks = (int) ht.row_blocks;
            view.lossless = ht.lossless;
            if (ht.lossless) {
                auto* row_off = reinterpret_cast<uint32_t*>(m->weights_base + place.row_off_off);
                auto* entries = reinterpret_cast<uint16_t*>(m->weights_base + place.entries_off);
                if (cudaMemcpy(row_off, ht.row_off.data(), ht.row_off.size() * sizeof(uint32_t),
                               cudaMemcpyHostToDevice) != cudaSuccess ||
                    (!ht.entries.empty() &&
                     cudaMemcpy(entries, ht.entries.data(), ht.entries.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice) != cudaSuccess)) {
                    free_mx_stage();
                    err = "mistral5: uploading " + name + " BF16X overflow table failed: " +
                          cudaGetErrorString(cudaGetLastError());
                    return nullptr;
                }
                view.row_off = row_off;
                view.entries = entries;
            }
            const uint16_t* key = reinterpret_cast<const uint16_t*>(packed);
            m->bf16x.emplace(key, view);
            m->ptrs[name] = packed;
            at = place.packed_off + ht.blocks.size();
            if (ht.lossless) at = place.entries_off + ht.entries.size() * sizeof(uint16_t);
            continue;
        }
        auto rx = runtime_mx_src.find(name);
        if (rx != runtime_mx_src.end()) {
            uint8_t* codes = m->weights_base + rx->second.codes_off;
            uint8_t* scales = m->weights_base + rx->second.scale_off;
            const uint64_t wbytes = (uint64_t) t.elements() * 2;
            const uint64_t sbytes = (uint64_t) t.elements() / 32;
            const uint32_t* qh = reinterpret_cast<const uint32_t*>(gg.tensor_data(*rx->second.qscale));
            for (uint64_t i = 0; i < sbytes; ++i) {
                const uint32_t bits = qh[i];
                const uint32_t exp = (bits >> 23) & 0xffu;
                if ((bits & 0x807fffffu) != 0 || exp < 1 || exp > 254) {
                    free_mx_stage();
                    err = "mistral5: " + name + " qscale is not a positive power of two";
                    return nullptr;
                }
            }
            if (cudaMemcpy(mx_weight_stage, gg.tensor_data(t), wbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(mx_qscale_stage, qh, sbytes * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                free_mx_stage();
                err = "mistral5: uploading " + name + " for MXFP8 conversion failed";
                return nullptr;
            }
            kernels::mxfp8_quantize_bf16(reinterpret_cast<const uint16_t*>(mx_weight_stage),
                                         reinterpret_cast<const uint32_t*>(mx_qscale_stage), codes, scales,
                                         rx->second.n_in, rx->second.n_out, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                free_mx_stage();
                err = "mistral5: MXFP8 conversion of " + name + " failed";
                return nullptr;
            }
            m->runtime_mx_scales[name] = scales;
            m->ptrs[name] = codes;
            at = rx->second.scale_off + sbytes;
            continue;
        }
        if (cudaMemcpy(m->weights_base + at, gg.tensor_data(t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            free_mx_stage();
            err = "mistral5: uploading " + name + " failed: " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        at += bytes;
    }
    free_mx_stage();
    bf16x_built.clear();
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mistral5: weight upload failed: ") + cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    m->native_weights.reserve(quantized_trunk.size());
    for (const auto& [name, t] : quantized_trunk) {
        const auto* ptr = reinterpret_cast<const uint16_t*>(m->ptrs.at(name));
        if (!m->native_weights.emplace(ptr, NativeWeight{(int) t.type, (int) t.shape[0], (int) t.shape[1],
                                                         tensor_payload_bytes(t)})
                 .second) {
            err = "mistral5: duplicate native weight address for " + name;
            return nullptr;
        }
    }
    try {
        {
            if (m->host_embedding_compressed) {
                m->host_embeddings = nullptr;
            } else {
                const uint16_t* mapped_embeddings = m->bf16("tok_embeddings.weight", (int64_t) kVocab * kH);
                const size_t embedding_values = (size_t) kVocab * (size_t) kH;
                try {
                    m->host_embedding_copy.assign(mapped_embeddings, mapped_embeddings + embedding_values);
                } catch (const std::exception& e) {
                    err = std::string("mistral5: caching host embeddings failed: ") + e.what();
                    return nullptr;
                }
                m->host_embeddings = m->host_embedding_copy.data();
            }
        }
        m->out_head = m->mat("output.weight", (int64_t) kVocab * kH);
        m->final_norm = m->bf16("norm.weight", kH);
        m->final_read = m->bf16("wide_residual_readout.read_logit", 3);
        m->layers = load_layers(*m);
        if (req.draft) load_mtp_weights(*m);
        for (LayerW& b : m->layers) {
            if (b.ffn_kind == 2) {
                if (cudaMemcpy(b.router_bias_host.data(), b.router_bias, (size_t) kExperts * sizeof(float), cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    err = std::string("mistral5: reading router biases failed: ") + cudaGetErrorString(cudaGetLastError());
                    return nullptr;
                }
            }
        }
        if (m->mtp_present) {
            m->mtp.router_bias_host.resize(kExperts);
            if (cudaMemcpy(m->mtp.router_bias_host.data(), m->mtp.router_bias, (size_t) kExperts * sizeof(float),
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = std::string("mistral5: reading the MTP router biases failed: ") + cudaGetErrorString(cudaGetLastError());
                return nullptr;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
    if (m->runtime_bf16x != 0) {
        const uint64_t out_bytes = m->bf16x_packed_bytes + m->bf16x_table_bytes;
        halo::log::info("halo mistral5",
                        "BF16X%s: %.2f GiB source -> %.2f GiB blocks + %.2f GiB tables = %.2f GiB (%.2f bpw)",
                        m->runtime_bf16x == 2 ? " lossless" : " near-lossless",
                        (double) m->bf16x_source_bytes / 1073741824.0,
                        (double) m->bf16x_packed_bytes / 1073741824.0,
                        (double) m->bf16x_table_bytes / 1073741824.0, (double) out_bytes / 1073741824.0,
                        m->bf16x_source_bytes ? 8.0 * (double) out_bytes / (double) (m->bf16x_source_bytes / 2) : 0.0);
    }
    {
        std::string samples;
        const double bw = core::probe_pcie_h2d_gbps(&samples);
        m->pcie_gbps = bw > 0.0 ? bw : 0.0;
        m->pcie_frac = core::pcie_frac_for_gbps(bw, core::kPcieFracBase);
        m->pcie_num = core::pcie_num_for_frac(m->pcie_frac);
        if (bw > 0.0) {
            halo::log::info("halo mistral5",
                            "PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac %.2f (default %.2f)", bw,
                            samples.c_str(), m->pcie_frac, core::kPcieFracBase);
        } else {
            halo::log::warn("halo mistral5", "PCIe probe failed -> pcie_frac default %.2f",
                            m->pcie_frac);
        }
    }
    {
        m->ram_gbps = halo::program::measure_ram_read_gbps();
        if (m->ram_gbps > 0.0)
            halo::log::info("halo mistral5", "host RAM read: %.1f GB/s (the CPU expert pool's batch stage rate)",
                            m->ram_gbps);
        else
            halo::log::warn("halo mistral5", "host RAM read not measured; the batch stage uses 45 GB/s");
    }
    return m;
}

// ------------------------------- session -------------------------------

struct Tok {
    int32_t id;
    float p;
};

class Session final : public model::ModelSession, public core::ConversationCellReuse {
public:
    Session(std::shared_ptr<Model> m, int64_t max_context, int spec, int64_t mtp_window, bool draft, bool kv_fp8,
            int64_t kv_resident, bool no_gdp_graphs, const std::string& sparse_force, bool diag_mistral_timing,
            bool layer_major)
        : m_(std::move(m)), max_ctx_(max_context), mtp_window_(mtp_window),
          mtp_cells_(draft ? [&] { const int64_t ring = mtp_ring_cap(max_context, mtp_window);
                                   return ring > 0 ? ring : max_context; }()
                            : max_context),
          spec_(spec), kv_fp8_(kv_fp8), kv_resident_(kv_resident),
          dirty_target_(max_ctx_), dirty_drafter_(mtp_cells_), sparse_force_flag_(sparse_force),
          diag_mistral_timing_(diag_mistral_timing), layer_major_(layer_major) {
        // --diag-no-gdp-graphs: the direct arm for the eval; the session never captures or replays.
        if (no_gdp_graphs) {
            graph_poisoned_ = true;
            mtp_graph_poisoned_ = true;
        }
        draft_ = draft && m_->mtp_present;
        profile_ = halo::core::diagnostics().profile;
        if (profile_) halo::log::info("halo mistral5", "profiling enabled (--profile); each block syncs for event timing");
    }
    ~Session() override {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        for (auto& owner : m_->shared.verify_owners)
            if (owner == this) owner = nullptr;
        stop_dev_service();
        // Graph execs first: they bake pointers into every owned buffer. Then the buffers, then the stream, so
        // no queued kernel can reference a freed buffer (branches/halo-mistral/GDP-GRAPH.md).
        disable_graphs();
        for (cudaGraphExec_t& g : mtp_graphs_) {
            if (g != nullptr) cudaGraphExecDestroy(g);
            g = nullptr;
        }
        for (cudaGraphExec_t& g : mtp_graphs_small_) {
            if (g != nullptr) cudaGraphExecDestroy(g);
            g = nullptr;
        }
        if (lm_streams_ != nullptr) {
            (void) cudaFree(lm_streams_);
            lm_streams_ = nullptr;
        }
        if (lm_layer_buf_ != nullptr) {
            (void) cudaFree(lm_layer_buf_);
            lm_layer_buf_ = nullptr;
        }
        if (lm_layer_free_ != nullptr) (void) cudaEventDestroy(lm_layer_free_);
        for (int b = 0; b < 8; ++b)
            if (lm_chunk_done_[b] != nullptr) (void) cudaEventDestroy(lm_chunk_done_[b]);
        if (profile_) {
            profiler_.print_summary();
            profiler_.shutdown();
        }
        if (diag_mistral_timing_ && timing_tokens_ > 0) {
            const double n = (double) timing_tokens_;
            halo::log::raw("mistral5 timing: tokens=%.0f total=%.1f ms/tok | sparse_sync=%.1f router_sync=%.1f "
                           "launch/other=%.1f\n",
                           n, timing_total_ms_ / n, timing_sparse_sync_ms_ / n, timing_router_sync_ms_ / n,
                           (timing_total_ms_ - timing_sparse_sync_ms_ - timing_router_sync_ms_) / n);
        }
        if (diag_mistral_timing_ && scratch_uploads_ > 0) {
            halo::log::info("halo mistral5", "scratch reuse: uploads=%.0f bytes=%.1f MiB rebinds=%.0f",
                            (double) scratch_uploads_, (double) scratch_bytes_ / 1048576.0,
                            (double) scratch_rebinds_);
        }
        if (diag_mistral_timing_ && m_->adapt_enabled()) {
            halo::log::info("halo mistral5",
                            "adaptive tier: %lld rounds, %lld cross-layer swaps; expert cache hits %lld/%lld; "
                            "copy queue %.1f ms, finish %.1f ms",
                            (long long) m_->adapt_rounds_, (long long) m_->adapt_swaps_total_,
                            (long long) hits_, (long long) lookups_, m_->adapt_host_ms, m_->adapt_finish_ms);
        } else if (diag_mistral_timing_ && lookups_ > 0) {
            halo::log::info("halo mistral5", "expert cache hits %lld/%lld", (long long) hits_,
                            (long long) lookups_);
        }
        if (moe_handle_) cublasDestroy(moe_handle_);
        if (moe_done_) cudaEventDestroy(moe_done_);
        if (moe_slots_done_) cudaEventDestroy(moe_slots_done_);
        if (moe_stream_) cudaStreamDestroy(moe_stream_);
        if (tc_handle_) {
            cublasDestroy(tc_handle_);
            tc_handle_ = nullptr;
        }
        stage_.reset();
        if (stream_ != nullptr) (void) cudaStreamSynchronize(stream_);
        if (kv_stage_stream_ != nullptr) (void) cudaStreamSynchronize(kv_stage_stream_);
        if (restore_stream_ != nullptr) (void) cudaStreamSynchronize(restore_stream_);
        if (restore_src_ready_ != nullptr) cudaEventDestroy(restore_src_ready_);
        if (restore_done_ != nullptr) cudaEventDestroy(restore_done_);
        if (restore_stream_ != nullptr) cudaStreamDestroy(restore_stream_);
        if (kv_stage_ready_ != nullptr) cudaEventDestroy(kv_stage_ready_);
        if (kv_store_done_ != nullptr) cudaEventDestroy(kv_store_done_);
        if (kv_stage_free_ != nullptr) cudaEventDestroy(kv_stage_free_);
        if (kv_stage_stream_ != nullptr) cudaStreamDestroy(kv_stage_stream_);
        for (auto event : upload_done_) if (event) cudaEventDestroy(event);
        if (scratch_done_) cudaEventDestroy(scratch_done_);
        if (uploads_ready_) cudaEventDestroy(uploads_ready_);
        if (upload_stream_) (void) cudaStreamSynchronize(upload_stream_);
        if (upload_stream_) cudaStreamDestroy(upload_stream_);
        if (router_event_) cudaEventDestroy(router_event_);
        if (restore_start_) cudaEventDestroy(restore_start_);
        if (restore_end_) cudaEventDestroy(restore_end_);
        if (batch_done_) cudaEventDestroy(batch_done_);
        if (decode_setup_done_) cudaEventDestroy(decode_setup_done_);
        if (cpu_stream_) {
            (void) cudaStreamSynchronize(cpu_stream_);
            cudaStreamDestroy(cpu_stream_);
        }
        for (void* p : owned_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool kv_streamed() const { return kv_resident_ > 0 && kv_resident_ < max_ctx_; }
    int64_t target_ring_cells() const { return kv_recent_window(max_ctx_, kv_resident_, kv_streamed()); }
    int64_t kv_dev_cells() const { return kv_streamed() ? kv_resident_ + target_ring_cells() : max_ctx_; }
    int32_t* target_tags(int si) {
        return target_ring_cells() > 0 ? kv_ring_tags_ + (size_t) si * (size_t) target_ring_cells() : nullptr;
    }
    int attn_splits(int rows) const {
        if (rows < 1 || rows >= kMaxWindow) return 1;
        return std::clamp(128 / (rows * kSparseHeads), 1, kAttnMaxSplits);
    }
    void sparse_attn_fp8_dispatch(const float* q, const uint8_t* cache, int64_t stride, const int32_t* idx,
                                  int k_base, int rows, float* out) {
        const int splits = attn_splits(rows);
        if (splits <= 1) {
            kernels::sparse_attn_fp8_batch(q, cache, stride, idx, k_base, rows, kSparseHeads, 1.0f / 16.0f, out,
                                           stream_);
        } else {
            kernels::sparse_attn_fp8_split(q, cache, stride, idx, k_base, rows, kSparseHeads, 1.0f / 16.0f,
                                           attn_split_out_, attn_split_m_, attn_split_l_, splits, out, stream_);
        }
    }
    bool mtp_ringed() const { return mtp_cells_ != max_ctx_; }
    bool mtp_streamed() const { return draft_ && kv_streamed() && !mtp_ringed(); }
    uint64_t idx_row_bytes() const {
        return kv_fp8_ ? (uint64_t) f8::kIndexerRowBytes : (uint64_t) kIdxDim * 2;
    }
    int64_t idx_floor_cells() const {
        const int64_t f = m_->indexer_floor_cells > 0 ? m_->indexer_floor_cells
                                                       : (m_->sessions > 1 ? 4096 : 32768);
        return std::min<int64_t>(max_ctx_, std::max<int64_t>(f, 1));
    }
    uint16_t* ik_base(int si) {
        return reinterpret_cast<uint16_t*>(idx_arena_.array((size_t) si));
    }
    uint8_t* ik_base8(int si) { return idx_arena_.array((size_t) si); }
    uint8_t* target_dev8(int si) {
        return kv_cache_fp8_ + (size_t) si * (size_t) kv_dev_cells() * (size_t) f8::kKvRowBytes;
    }
    uint16_t* target_dev_k(int si) {
        return kv_cache_ + (size_t) si * (size_t) kv_dev_cells() * (size_t) kSparseHeadDim * 2;
    }
    uint16_t* target_dev_v(int si) {
        return target_dev_k(si) + (size_t) kv_dev_cells() * (size_t) kSparseHeadDim;
    }
    uint16_t* mtp_dev_v() {
        return mtp_kv_cache_ + (size_t) (mtp_streamed() ? kv_resident_ : mtp_cells_) * (size_t) kSparseHeadDim;
    }

    bool ensure_indexer_cells(int64_t cells, std::string& err) {
        cells = std::clamp<int64_t>(cells, 0, max_ctx_);
        if (cells <= idx_cells_) return true;
        if (!idx_arena_.valid()) {
            err = "mistral5: the elastic indexer arena is not open";
            return false;
        }
        const uint64_t bytes = (uint64_t) cells * idx_row_bytes();
        const uint64_t grow = idx_arena_.grow_bytes_for(bytes);
        const int64_t had = idx_cells_;
        if (grow > 0 && !m_->lease_expert_vram((int64_t) grow, err)) return false;
        if (!idx_arena_.map(bytes, true, err)) {
            err = "mistral5: elastic indexer: " + err;
            std::string regrow;
            (void) m_->grow_expert_cache_to_free(regrow);
            return false;
        }
        idx_cells_ = cells;
        if (grow > 0)
            halo::log::info("halo mistral5", "elastic indexer: %lld -> %lld cells backed (+%.1f MiB)",
                            (long long) had, (long long) cells, (double) grow / 1048576.0);
        return true;
    }

    bool release_indexer_to_floor(std::string& err) {
        const int64_t keep = idx_floor_cells();
        if (!idx_arena_.valid() || idx_cells_ <= keep) return true;
        const int64_t had = idx_cells_;
        if (!idx_arena_.unmap((uint64_t) keep * idx_row_bytes(), err)) {
            const int64_t backed = (int64_t) (idx_arena_.mapped_bytes() / (uint64_t) idx_row_bytes());
            idx_cells_ = std::min(idx_cells_, std::max<int64_t>(0, backed));
            err = "mistral5: elastic indexer: " + err;
            return false;
        }
        idx_cells_ = keep;
        halo::log::info("halo mistral5", "elastic indexer: %lld -> %lld cells backed", (long long) had,
                        (long long) keep);
        return m_->grow_expert_cache_to_free(err);
    }

    void use_rows(const RowArena& a) {
        streams_ = a.streams;
        input_rows_ = a.input_rows;
        norm_ = a.norm;
        shortcut_ = a.shortcut;
        update_ = a.update;
        hid_ = a.hid;
        moe_latent_in_ = a.moe_latent_in;
        moe_latent_out_ = a.moe_latent_out;
        latent_ = a.latent;
        router_logits_ = a.router_logits;
        a_ = a.a;
        b_ = a.b;
        gdp_gate_ = a.gdp_gate;
        decay_ = a.decay;
        beta_ = a.beta;
        qraw_ = a.qraw;
        kraw_ = a.kraw;
        vraw_ = a.vraw;
        qconv_ = a.qconv;
        kconv_ = a.kconv;
        vconv_ = a.vconv;
        gdp_raw_ = a.gdp_raw;
        gdp_gated_ = a.gdp_gated;
        sa_q_ = a.sa_q;
        sa_k_ = a.sa_k;
        sa_v_ = a.sa_v;
        sa_attn_ = a.sa_attn;
        idx_qin_ = a.idx_qin;
        idx_q_ = a.idx_q;
        idx_kraw_ = a.idx_kraw;
        idx_k_ = a.idx_k;
        idx_w_ = a.idx_w;
        expert_partials_ = a.expert_partials;
        router_ids_dev_ = a.router_ids_dev;
        pick_dev_ = a.pick_dev;
        expert_w_dev_ = a.expert_w_dev;
        expert_ptrs_dev_ = a.expert_ptrs_dev;
        group_rows_dev_ = a.group_rows_dev;
        group_blob_dev_ = a.group_blob_dev;
        idx_q8_ = a.idx_q8;
        idx_w8_ = a.idx_w8;
        tc_x16_ = a.tc_x16;
        tc_xlo16_ = a.tc_xlo16;
        q8_act_ = a.q8_act;
        native_act_ = a.native_act;
        native_act_bytes_ = a.native_act_bytes;
        q8_act_valid_ = false;
        q8_act_x_ = nullptr;
        native_act_valid_ = false;
        native_act_x_ = nullptr;
        native_mmq_valid_ = false;
        native_mmq_x_ = nullptr;
        kv_stage_k_ = a.kv_stage_k;
        kv_stage_v_ = a.kv_stage_v;
        kv_stage_fp8_ = a.kv_stage_fp8;
        moe_scratch_ = a.moe_scratch;
    }

    bool map_prefill_scratch(int rows, int64_t stage_cells, std::string& err) {
        if (rows <= kMaxRows) return true;
        stage_cells = std::clamp<int64_t>(stage_cells, 0, max_ctx_);
        const bool native_trunk = !m_->native_weights.empty();
        const bool q8_prompt = q8_prefill_ && q8_supported_;
        if (prefill_mapped_ && prefill_rows_mapped_ >= rows) {
            if (prefill_stage_cells_mapped_ >= stage_cells) return true;
            // A longer key buffer moves the values and any following scratch, even without a new mapping.
            rows = prefill_rows_mapped_;
        } else if (prefill_mapped_ && !unmap_prefill_scratch(err)) {
            return false;
        }
        const size_t need = prefill_scratch_vram_bytes(rows, stage_cells, kv_fp8_, native_trunk, q8_prompt);
        if (!m_->lease_expert_vram((int64_t) prefill_region_.grow_bytes_for(need), err)) return false;
        if (!prefill_region_.map(need, false, err)) {
            err = "mistral5: prefill scratch: " + err;
            std::string regrow;
            (void) m_->grow_expert_cache_to_free(regrow);
            return false;
        }
        RowBump b;
        b.base = prefill_region_.array(0);
        b.cap = need;
        layout_row_arena(b, rows, kv_fp8_, native_trunk, q8_prompt, stage_cells, &prefill_rows_layout_, true);
        if (!b.ok || align_arena(b.used) > need) {
            err = "mistral5: prefill scratch layout does not fit the borrowed region";
            std::string ignore;
            (void) prefill_region_.unmap(0, ignore);
            (void) m_->grow_expert_cache_to_free(ignore);
            return false;
        }
        prefill_mapped_ = true;
        prefill_rows_mapped_ = rows;
        prefill_stage_cells_mapped_ = stage_cells;
        return true;
    }

    int prompt_block_rows(int n_tokens, int64_t stage_cells) const {
        if (!prefill_auto_rows_ || n_tokens <= kMaxRows) return std::min(prefill_rows_, n_tokens);
        static const int candidates[] = {kMaxPrefillRows, 8192, 4096, 2048, 1024, 512, kMinPrefillRows};
        const bool native_trunk = !m_->native_weights.empty();
        const bool q8_prompt = q8_prefill_ && q8_supported_;
        int best = std::min(prefill_rows_, n_tokens);
        double best_cost = std::numeric_limits<double>::max();
        auto consider = [&](int cand) {
            if (cand <= 0 || cand > prefill_rows_ || cand > n_tokens) return;
            const int blocks = (n_tokens + cand - 1) / cand;
            const double scratch_mib =
                (double) prefill_scratch_vram_bytes(cand, stage_cells, kv_fp8_, native_trunk, q8_prompt) / 1048576.0;
            const double cost = blocks * 300.0 + scratch_mib * 0.35;
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        };
        for (int cand : candidates) consider(cand);
        // A single exact-width block avoids a second window's expert reloads when the cost model prefers it.
        consider(std::min(prefill_rows_, n_tokens));
        return best;
    }

    bool map_prompt_scratch(int rows, int64_t stage_cells, int& block_rows, std::string& err) {
        for (;;) {
            if (rows <= kMaxRows) {
                block_rows = rows;
                return true;
            }
            if (map_prefill_scratch(rows, stage_cells, err)) {
                block_rows = std::min(rows, prefill_rows_mapped_);
                return true;
            }
            if (rows <= kMinPrefillRows) return false;
            rows = std::max(rows / 2, kMinPrefillRows);
        }
    }

    bool unmap_prefill_scratch(std::string& err) {
        if (!prefill_mapped_) return true;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = std::string("mistral5: prefill scratch sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!prefill_region_.unmap(0, err)) {
            prefill_mapped_ = false;
            prefill_rows_mapped_ = 0;
            prefill_stage_cells_mapped_ = 0;
            use_rows(decode_rows_);
            err = "mistral5: prefill scratch: " + err;
            return false;
        }
        prefill_mapped_ = false;
        prefill_rows_mapped_ = 0;
        prefill_stage_cells_mapped_ = 0;
        use_rows(decode_rows_);
        return m_->grow_expert_cache_to_free(err, true);
    }

    static void store_target_kv_bf16_into(Session& s, int si, int64_t pos, int T, const float* k, const float* v,
                                          cudaStream_t st) {
        using namespace kernels;
        uint16_t* dk = s.target_dev_k(si);
        uint16_t* dv = s.target_dev_v(si);
        if (!s.kv_streamed()) {
            store_sparse_kv_rows(dk, dv, (int) pos, k, v, kSparseHeadDim, T, st);
            return;
        }
        const int64_t ring_cells = s.target_ring_cells();
        if (store_sparse_kv_bf16_rows_ring(
                dk, dv, s.kv_host_k_[(size_t) si], s.kv_host_v_[(size_t) si], (int) s.kv_resident_, (int) ring_cells,
                ring_cells > 0 ? s.target_tags(si) : nullptr, pos, T, k, v, st))
            return;
        const int64_t end = pos + T;
        if (pos < s.kv_resident_) {
            const int64_t n = std::min<int64_t>(end, s.kv_resident_) - pos;
            store_sparse_kv_rows(dk, dv, (int) pos, k, v, kSparseHeadDim, (int) n, st);
        }
        if (end > s.kv_resident_) {
            const int64_t p0 = std::max<int64_t>(pos, s.kv_resident_);
            const int64_t t0 = p0 - pos;
            const int64_t n = end - p0;
            store_sparse_kv_rows(s.kv_host_k_[(size_t) si], s.kv_host_v_[(size_t) si], (int) (p0 - s.kv_resident_),
                                 k + (size_t) t0 * kSparseHeadDim, v + (size_t) t0 * kSparseHeadDim, kSparseHeadDim,
                                 (int) n, st);
            const int64_t ring = s.target_ring_cells();
            if (ring > 0) {
                const int64_t ring_start = std::max<int64_t>(p0, end - ring);
                uint16_t* rk = dk + (size_t) s.kv_resident_ * kSparseHeadDim;
                uint16_t* rv = dv + (size_t) s.kv_resident_ * kSparseHeadDim;
                int64_t off = ring_start;
                while (off < end) {
                    const int64_t slot = off & (ring - 1);
                    const int64_t chunk = std::min<int64_t>(end - off, ring - slot);
                    store_sparse_kv_rows(rk, rv, (int) slot, k + (size_t) (off - pos) * kSparseHeadDim,
                                         v + (size_t) (off - pos) * kSparseHeadDim, kSparseHeadDim, (int) chunk, st);
                    off += chunk;
                }
                kernels::kv_ring_tag_rows(s.target_tags(si), (int) (ring - 1), ring_start,
                                          (int) (end - ring_start), st);
            }
        }
    }

    static void store_target_kv_fp8_into(Session& s, int si, int64_t pos, int T, const float* k, const float* v,
                                         cudaStream_t st) {
        using namespace kernels;
        const int64_t keep = s.kv_streamed() ? s.kv_resident_ : s.max_ctx_;
        const uint8_t* host = s.kv_streamed() ? s.kv_host_fp8_[(size_t) si] : nullptr;
        const int64_t ring = s.target_ring_cells();
        store_sparse_kv_fp8_rows_ring(s.target_dev8(si), host, keep, (int) ring, s.target_tags(si), pos, T, k, v, st);
    }

    struct DevServiceRun {
        Session* owner = nullptr;
        ~DevServiceRun() { if (owner != nullptr) owner->abort_dev_service(); }
        bool start(Session* session, int T) {
            if (!session->start_dev_service(T)) return false;
            owner = session;
            return true;
        }
        bool wait_ok() {
            if (owner == nullptr) return false;
            const bool ok = owner->finish_dev_service();
            owner = nullptr;
            return ok;
        }
    };

    void dev_service_loop() {
        for (;;) {
            int T = 0;
            {
                std::unique_lock<std::mutex> lk(dev_svc_mu_);
                dev_svc_cv_.wait(lk, [&] { return dev_svc_quit_ || dev_svc_has_job_; });
                if (dev_svc_quit_ && !dev_svc_has_job_) return;
                T = dev_svc_T_;
                dev_svc_has_job_ = false;
            }
            bool ok = false;
            std::string err;
            if (!dev_svc_cancel_.load(std::memory_order_acquire)) {
                try {
                    ok = serve_dev_moe_layers(T, 0, kMoeLayers, &dev_svc_cancel_, err);
                } catch (const std::exception& ex) {
                    err = ex.what();
                } catch (...) {
                    err = "unknown CPU service exception";
                }
            }
            {
                std::lock_guard<std::mutex> lk(dev_svc_mu_);
                dev_svc_ok_ = ok;
                dev_svc_err_ = std::move(err);
                dev_svc_done_ = true;
                dev_svc_active_ = false;
            }
            dev_svc_cv_.notify_all();
        }
    }

    bool start_dev_service(int T) {
        if (!dev_svc_thread_.joinable()) {
            try {
                dev_svc_thread_ = std::thread([this]() { dev_service_loop(); });
            } catch (const std::exception& ex) {
                dev_svc_err_ = ex.what();
                return false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(dev_svc_mu_);
            dev_svc_T_ = T;
            dev_svc_cancel_.store(false, std::memory_order_release);
            dev_svc_ok_ = false;
            dev_svc_err_.clear();
            dev_svc_done_ = false;
            dev_svc_active_ = true;
            dev_svc_has_job_ = true;
        }
        dev_svc_cv_.notify_one();
        return true;
    }

    bool finish_dev_service() {
        std::unique_lock<std::mutex> lk(dev_svc_mu_);
        dev_svc_cv_.wait(lk, [&] { return dev_svc_done_; });
        return dev_svc_ok_;
    }

    void abort_dev_service() {
        dev_svc_cancel_.store(true, std::memory_order_release);
        if (m_->native_experts) (void) cudaStreamSynchronize(moe_stream_);
        std::unique_lock<std::mutex> lk(dev_svc_mu_);
        dev_svc_cv_.wait(lk, [&] { return !dev_svc_active_; });
    }

    void stop_dev_service() {
        if (!dev_svc_thread_.joinable()) return;
        dev_svc_cancel_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(dev_svc_mu_);
            dev_svc_quit_ = true;
        }
        dev_svc_cv_.notify_all();
        dev_svc_thread_.join();
    }

    struct BatchSeg {
        Session* s = nullptr;
        const int32_t* tokens = nullptr;
        int64_t pos = 0;
        int row0 = 0;
        int rows = 0;
        bool skip = false;
        bool save_rows = false;
    };

    void sparse_score_slice(const LayerW& b, const BatchSeg& seg, float* scores, int64_t pitch,
                            kernels::Fp8ScoreBatch* batch) {
        using namespace kernels;
        Session& own = *seg.s;
        const int row0 = seg.row0, rows = seg.rows;
        const int64_t pos = seg.pos;
        const int si = b.sparse_index;
        const float* kslice = sa_k_ + (size_t) row0 * kSparseHeadDim;
        const float* vslice = sa_v_ + (size_t) row0 * kSparseHeadDim;
        own.dirty_target_.raise(pos + rows);
        own.reuse_state_.mark_target_rows(pos);
        if (own.kv_fp8_) {
            store_target_kv_fp8_into(own, si, pos, rows, kslice, vslice, stream_);
            uint8_t* ik8 = own.ik_base8(si);
            store_indexer_k_norm_fp8_rows(ik8, pos, rows, idx_kraw_ + (size_t) row0 * kIdxDim, b.idx_kn_w,
                                          b.idx_kn_b, kIdxEps, f8::kIndexerAmaxFloor, stream_);
        } else {
            store_target_kv_bf16_into(own, si, pos, rows, kslice, vslice, stream_);
            store_indexer_k_rows(own.ik_base(si), (int) pos, idx_k_ + (size_t) row0 * kIdxDim, kIdxDim, rows,
                                 stream_);
        }
        if (seg.skip) return;
        const int n = (int) pos + 1;
        if (own.kv_fp8_) {
            const auto* q = idx_q8_ + (size_t) row0 * 512;
            const auto* w = idx_w8_ + (size_t) row0 * 4;
            if (batch)
                batch->row[row0] = {own.ik_base8(si), n};
            else if (rows == 1)
                indexer_scores_fp8(q, w, own.ik_base8(si), n, kIdxHeads, kIdxDim, scores, stream_);
            else
                indexer_scores_fp8_rows(q, w, 512, 4, own.ik_base8(si), n, 1, rows, kIdxHeads, kIdxDim, scores, pitch,
                                        stream_);
        } else {
            const auto* q = idx_q_ + (size_t) row0 * 512;
            const auto* w = idx_w_ + (size_t) row0 * 4;
            if (rows == 1)
                indexer_scores(q, w, kIdxScale, own.ik_base(si), n, kIdxHeads, kIdxDim, scores, stream_);
            else
                indexer_scores_rows(q, w, 512, 4, kIdxScale, own.ik_base(si), n, 1, rows, kIdxHeads, kIdxDim, scores,
                                    pitch, stream_);
        }
    }

    bool sparse_mixer_slice(int si, const BatchSeg& seg, kernels::SparseBatch& batch, kernels::SparseFp8Batch* fp8_batch,
                            kernels::Fp8GatherBatch& gathers, int& count) {
        using namespace kernels;
        Session& own = *seg.s;
        const int row0 = seg.row0, rows = seg.rows;
        const int64_t pos = seg.pos;
        const int nk_base = std::min(kSparseTopK, (int) pos + 1);
        constexpr int64_t stride = (int64_t) kSparseTopK * kSparseHeadDim;
        const size_t first = (size_t) row0 * kSparseTopK;
        auto record = [&](const uint16_t* keys, const uint16_t* values, const int32_t* ids, int64_t pitch = 0) {
            for (int r = 0; r < rows; ++r)
                batch.row[row0 + r] = {keys + r * pitch, values + r * pitch, ids ? ids + r * kSparseTopK : nullptr,
                                       std::min(nk_base + r, kSparseTopK)};
        };
        if (seg.skip) {
            const int max_nk = std::min(kSparseTopK, (int) pos + rows);
            if (own.kv_streamed() && max_nk > (int) own.kv_resident_) {
                auto* keys = kv_scratch_k_ + first * kSparseHeadDim;
                auto* values = kv_scratch_v_ + first * kSparseHeadDim;
                gather_kv_rows_bf16_split(own.target_dev_k(si), own.target_dev_v(si),
                                          own.kv_host_k_[(size_t) si], own.kv_host_v_[(size_t) si],
                                          (int) own.kv_resident_, nullptr, max_nk, keys, values, stream_);
                record(keys, values, nullptr);
            } else {
                record(own.target_dev_k(si), own.target_dev_v(si), nullptr);
            }
            return true;
        }
        const int32_t* ids = idx_dev_ + first;
        if (own.kv_fp8_) {
            const uint8_t* cache = own.target_dev8(si);
            const int32_t* selected = ids;
            int64_t pitch = 0;
            if (own.kv_streamed() && pos + rows > own.kv_resident_) {
                auto* scratch = kv_scratch_fp8_ + first * f8::kKvRowBytes;
                if (rows > 1) {
                    auto* remap = kv_union_remap_ + first;
                    if (!gather_kv_rows_fp8_split_batch_ring_union(
                            cache, own.kv_host_fp8_[(size_t) si], (int) own.kv_resident_, (int) own.target_ring_cells(),
                            own.target_tags(si), ids, nk_base, nullptr, rows, scratch, remap, kv_union_ws_, stream_))
                        return false;
                    selected = remap;
                } else {
                    if (fp8_batch) {
                        gathers.row[count++] = {cache, own.kv_host_fp8_[(size_t) si], own.target_tags(si), ids, scratch,
                                                nk_base};
                    } else {
                        gather_kv_rows_fp8_split_batch_ring(cache, own.kv_host_fp8_[(size_t) si], (int) own.kv_resident_,
                                                            (int) own.target_ring_cells(), own.target_tags(si), ids,
                                                            nk_base, 1, scratch, kSparseTopK * f8::kKvRowBytes, stream_);
                    }
                    selected = gather_ids_;
                }
                cache = scratch;
            }
            if (fp8_batch) {
                for (int r = 0; r < rows; ++r)
                    fp8_batch->row[row0 + r] = {cache + r * pitch, selected + r * kSparseTopK,
                                                std::min(nk_base + r, kSparseTopK)};
            } else {
                const size_t off = (size_t) row0 * kSparseHeads * kSparseHeadDim;
                sparse_attn_fp8_dispatch(sa_q_ + off, cache, pitch, selected, nk_base, rows, sa_attn_ + off);
            }
        } else if (own.kv_streamed() && pos + rows > own.kv_resident_) {
            // Keep each session's gather and remap live until the combined grid reads them.
            auto* keys = kv_scratch_k_ + first * kSparseHeadDim;
            auto* values = kv_scratch_v_ + first * kSparseHeadDim;
            const auto* hk = own.kv_host_k_[(size_t) si];
            const auto* hv = own.kv_host_v_[(size_t) si];
            if (rows > 1) {
                auto* remap = kv_union_remap_ + first;
                if (!gather_kv_rows_bf16_split_batch_ring_union(
                        own.target_dev_k(si), own.target_dev_v(si), hk, hv, (int) own.kv_resident_,
                        (int) own.target_ring_cells(), own.target_tags(si), ids, nk_base, nullptr, rows,
                        keys, values, remap, kv_union_ws_, stream_))
                    return false;
                record(keys, values, remap);
            } else {
                gather_kv_rows_bf16_split_batch_ring(own.target_dev_k(si), own.target_dev_v(si), hk, hv,
                                                     (int) own.kv_resident_, (int) own.target_ring_cells(),
                                                     own.target_tags(si), ids, nk_base, rows, keys, values, stride, stream_);
                record(keys, values, nullptr);
            }
        } else {
            record(own.target_dev_k(si), own.target_dev_v(si), ids);
        }
        return true;
    }

    bool forward_rows_batch(BatchSeg* segs, int nseg, int total, bool need_logits, bool need_hidden) {
        const Model& m = *m_;
        using namespace kernels;
        if (nseg < 2 || total < 1 || total > kMaxRows || total > prefill_rows_) return false;
        m_->logits_generation.fetch_add(1, std::memory_order_release);
        batch_logits_ = nullptr;
        batch_logits_rows_ = 0;
        batch_logits_gen_ = 0;
        for (int i = 0; i < nseg; ++i)
            if (!segs[i].s->wait_restore_on(stream_)) return false;
        m_->prepare_adapt_round(true, total, true);
        DevServiceRun svc;
        const bool dev_tail = dev_tail_target_eligible(total);
        if (dev_tail && (!ensure_dev_moe_slot_ptrs() || !upload_dev_res(0, kMoeLayers))) return false;
        use_rows(decode_rows_);
        std::chrono::steady_clock::time_point prof_wall0;
        if (profile_) {
            prof_wall0 = std::chrono::steady_clock::now();
            profiler_.begin_block();
        }
        int fp8_splits = kv_fp8_ ? attn_splits(segs[0].rows) : 0;
        int64_t pitch = 0;
        TopkBatch selection{};
        for (int i = 0; i < nseg; ++i) {
            BatchSeg& sg = segs[i];
            if (sg.row0 < 0 || sg.rows < 1 || sg.row0 + sg.rows > total) return false;
            if (fp8_splits != 0 && attn_splits(sg.rows) != fp8_splits) fp8_splits = 0;
            for (int t = 0; t < sg.rows; ++t) {
                if ((unsigned) sg.tokens[t] >= kVocab) return false;
                m_->copy_embedding(sg.tokens[t], host_rows_ + (size_t) (sg.row0 + t) * kH);
            }
            sg.skip = !sg.s->kv_fp8_ &&
                      (sg.s->sparse_force_ == SparseForceMode::Bypass ||
                       (sg.s->sparse_force_ == SparseForceMode::Auto &&
                        skip_sparse_selection(sg.pos, sg.rows, kSparseTopK)));
            if (!sg.skip) pitch = std::max(pitch, sg.pos + sg.rows);
        }
        const bool any_select = pitch > 0;
        for (int i = 0; i < nseg; ++i) {
            const BatchSeg& sg = segs[i];
            if (sg.skip) continue;
            for (int r = 0; r < sg.rows; ++r)
                selection.row[sg.row0 + r] = {scores_ + (sg.row0 + r) * pitch, (int) sg.pos + r + 1};
        }
        pbegin(kProfWide, kProfBucketCommon);
        if (cudaMemcpyAsync(input_rows_, host_rows_, (size_t) total * kH * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        wide_init(input_rows_, kH, total, streams_, stream_);
        pend();
        const bool steer = m5k::cvec().loaded();
        const size_t wide_q8_bytes = (size_t) total * (size_t) (kH / 32) * kQ8_1BlockBytes;
        const bool fuse_wide_q8 = total <= 8 && native_act_ != nullptr && wide_q8_bytes <= native_act_bytes_;
        auto mark_wide_q8 = [&](const float* dst) {
            if (fuse_wide_q8) {
                mark_native_q8(dst, kH, total);
            } else {
                native_act_valid_ = false;
            }
        };
        if (dev_tail) {
            if (!svc.start(this, total)) return false;
        }
        const auto capacity = dev_tail ? TargetCapacity{} : target_capacity(m.slot_layer, m.slot_expert);
        bool norm_ready = false;
        bool shortcut_ready = false;
        for (size_t li = 0; li < m.layers.size(); ++li) {
            const LayerW& b = m.layers[li];
            const ProfBucket attn_bucket = b.mixer_kind == 0 ? kProfBucketGdp : kProfBucketSparse;
            auto wide_write_read_next = [&](const uint16_t* write_logit, const uint16_t* ret_logit,
                                            const float* add) {
                const LayerW& next = m.layers[li + 1];
                if (next.ffn_kind == 2) {
                    wide_write_read(streams_, update_, write_logit, ret_logit, kH, total, kMaxForget, add,
                                    next.attn_read, next.attn_norm, kEps, norm_, stream_, nullptr,
                                    next.shortcut_read, next.shortcut_norm, shortcut_,
                                    fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(norm_);
                    invalidate_tc_split(shortcut_);
                    mark_wide_q8(shortcut_);
                    shortcut_ready = true;
                } else {
                    wide_write_read(streams_, update_, write_logit, ret_logit, kH, total, kMaxForget, add,
                                    next.attn_read, next.attn_norm, kEps, norm_, stream_,
                                    fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(norm_);
                    mark_wide_q8(norm_);
                }
                norm_ready = true;
            };
            if (!norm_ready) {
                pbegin(kProfWide, attn_bucket);
                wide_read_rms(streams_, b.attn_read, b.attn_norm, kH, total, kEps, norm_, stream_,
                              fuse_wide_q8 ? native_act_ : nullptr);
                invalidate_tc_split(norm_);
                mark_wide_q8(norm_);
                pend();
            }
            norm_ready = false;
            const bool moe = b.ffn_kind == 2;
            if (moe) {
                if (!shortcut_ready) {
                    pbegin(kProfWide, kProfBucketMoe);
                    wide_read_rms(streams_, b.shortcut_read, b.shortcut_norm, kH, total, kEps, shortcut_, stream_,
                                  fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(shortcut_);
                    mark_wide_q8(shortcut_);
                    pend();
                }
                shortcut_ready = false;
                pbegin(kProfProj, kProfBucketMoe);
                const uint16_t* moe_w[2] = {b.moe_down, b.moe_gate};
                float* moe_y[2] = {moe_latent_in_, router_logits_};
                const int moe_out[2] = {kMoeLatent, kExperts};
                if (!proj_batch(moe_w, moe_y, moe_out, 2, shortcut_, kH, total)) return false;
                pend();
                pbegin(kProfMoe, kProfBucketMoe);
                router_topk(router_logits_, b.router_bias, total, kExperts, kTopK, router_ids_dev_, expert_w_dev_,
                            stream_);
                if (dev_tail) {
                    if (!publish_dev_moe_layer(b.moe_index, total, b.moe_index + 1, moe_latent_in_)) return false;
                } else if (!publish_host_router(b.moe_index, total)) return false;
                pend();
            }
            if (b.mixer_kind == 0) {
                pbegin(kProfProj, kProfBucketGdp);
                if (total <= 8 && !hk::bf16_tc_on()) {
                    if (!gdp_window({{b.gdp_wq, b.gdp_wk, b.gdp_wv, b.gdp_wo_gate, b.gdp_wdecay, b.gdp_wbeta},
                                     {qraw_, kraw_, vraw_, gdp_gate_, decay_, beta_}}, norm_, total))
                        return false;
                } else {
                    if (!proj(b.gdp_wq, norm_, qraw_, kH, 3072, total)) return false;
                    if (!proj(b.gdp_wk, norm_, kraw_, kH, 9216, total)) return false;
                    if (!proj(b.gdp_wv, norm_, vraw_, kH, 4608, total)) return false;
                    if (!proj(b.gdp_wo_gate, norm_, gdp_gate_, kH, 1536, total)) return false;
                    if (!proj(b.gdp_wdecay, norm_, decay_, kH, 24, total)) return false;
                    if (!proj(b.gdp_wbeta, norm_, beta_, kH, 72, total)) return false;
                }
                pend();
                pbegin(kProfGdp, kProfBucketGdp);
                kernels::GdpBatchSeg batch[kMaxRows];
                for (int i = 0; i < nseg; ++i) {
                    Session& own = *segs[i].s;
                    const int row0 = segs[i].row0;
                    kernels::GdpBatchSeg& d = batch[i];
                    float* hist = own.conv_state_ + (size_t) b.gdp_index * 3 * kConvCh;
                    d.qraw = qraw_ + (size_t) row0 * 3072;
                    d.kraw = kraw_ + (size_t) row0 * 9216;
                    d.vraw = vraw_ + (size_t) row0 * 4608;
                    d.qhist = hist;
                    d.khist = hist + 3 * 3072;
                    d.vhist = hist + 3 * 3072 + 3 * 9216;
                    d.qconv = qconv_ + (size_t) row0 * 3072;
                    d.kconv = kconv_ + (size_t) row0 * 9216;
                    d.vconv = vconv_ + (size_t) row0 * 4608;
                    d.conv_slot = segs[i].save_rows
                                      ? own.conv_slots_ + (size_t) own.state_slot_base_ * own.conv_total_floats()
                                      : nullptr;
                    d.conv_slot_stride = segs[i].save_rows ? own.conv_total_floats() : 0;
                    d.gate = gdp_gate_ + (size_t) row0 * 1536;
                    d.decay = decay_ + (size_t) row0 * 24;
                    d.beta = beta_ + (size_t) row0 * 72;
                    d.raw = nullptr;
                    d.gated = gdp_gated_ + (size_t) row0 * 1536;
                    d.gated_q8 = fuse_wide_q8 ? native_act_ + (size_t) row0 * (1536 / 32) * kQ8_1BlockBytes : nullptr;
                    d.state = own.gdp_state_ + (size_t) b.gdp_index * kGdpHeads * kGdpV * kGdpK;
                    d.gdp_slot = segs[i].save_rows
                                     ? own.gdp_slots_ + (size_t) own.state_slot_base_ * own.gdp_total_floats()
                                     : nullptr;
                    d.gdp_slot_stride = segs[i].save_rows ? own.gdp_total_floats() : 0;
                    d.rows = segs[i].rows;
                }
                conv4_silu_qkv_batch(batch, nseg, b.gdp_qconv, b.gdp_kconv, b.gdp_vconv,
                                     b.gdp_index, stream_);
                gdp_recurrence_batch(batch, nseg, b.gdp_alog, b.gdp_dtbias, b.gdp_index, b.gdp_onorm, kEps, stream_);
                pend();
                pbegin(kProfProj, kProfBucketGdp);
                invalidate_tc_split(gdp_gated_);
                if (fuse_wide_q8) mark_native_q8(gdp_gated_, 1536, total);
                if (!proj(b.gdp_wo, gdp_gated_, update_, 1536, kH, total)) return false;
                pend();
            } else {
                pbegin(kProfProj, kProfBucketSparse);
                const uint16_t* sa_w[5] = {b.sa_wq, b.sa_wk, b.sa_wv, b.idx_wk, b.idx_wproj};
                float* sa_y[5] = {sa_q_, sa_k_, sa_v_, idx_kraw_, idx_w_};
                const int sa_out[5] = {4096, 256, 256, 128, 4};
                if (!proj_batch(sa_w, sa_y, sa_out, any_select ? 5 : 4, norm_, kH, total)) return false;
                if (any_select) {
                    invalidate_tc_split(idx_qin_);
                    layernorm_rows(norm_, b.idx_qin_w, b.idx_qin_b, kH, total, kIdxEps, idx_qin_, stream_,
                                   fuse_wide_q8 ? native_act_ : nullptr);
                    if (fuse_wide_q8)
                        mark_native_q8(idx_qin_, kH, total);
                    else
                        native_act_valid_ = false;
                    if (!proj(b.idx_wqb, idx_qin_, idx_q_, kH, 512, total)) return false;
                }
                if (kv_fp8_) {
                    quantize_indexer_q_fp8(idx_q_, idx_w_, total, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor,
                                           idx_q8_, idx_w8_, stream_);
                } else {
                    layernorm_rows(idx_kraw_, b.idx_kn_w, b.idx_kn_b, kIdxDim, total, kIdxEps, idx_k_, stream_);
                }
                pend();
                pbegin(kProfSparseAttn, kProfBucketSparse);
                Fp8ScoreBatch fp8_scores{};
                const bool singletons = kv_fp8_ && total == nseg;
                for (int i = 0; i < nseg; ++i)
                    sparse_score_slice(b, segs[i], scores_ + segs[i].row0 * pitch, pitch,
                                       singletons ? &fp8_scores : nullptr);
                if (singletons)
                    indexer_scores_fp8_sessions(idx_q8_, idx_w8_, fp8_scores, total, scores_, pitch, stream_);
                if (any_select)
                    indexer_topk_sessions(selection, total, kSparseTopK, idx_dev_,
                                          use_topk_workspace(total, pitch) ? topk_ws_ : nullptr, stream_);
                SparseBatch batch{};
                SparseFp8Batch batch8{};
                Fp8GatherBatch gathers{};
                int gather_count = 0;
                for (int i = 0; i < nseg; ++i)
                    if (!sparse_mixer_slice(b.sparse_index, segs[i], batch, fp8_splits > 1 ? &batch8 : nullptr,
                                            gathers, gather_count))
                        return false;
                if (gather_count)
                    gather_kv_fp8_sessions(gathers, gather_count, (int) kv_resident_, (int) target_ring_cells(), stream_);
                if (fp8_splits > 1)
                    sparse_attn_fp8_sessions(sa_q_, batch8, total, kSparseHeads, 1.0f / 16.0f, attn_split_out_,
                                             attn_split_m_, attn_split_l_, fp8_splits, sa_attn_, stream_);
                else if (!kv_fp8_)
                    sparse_attn_batch(sa_q_, batch, total, kSparseHeads, 1.0f / 16.0f, sa_attn_, stream_, attn_split_out_);
                pend();
                pbegin(kProfProj, kProfBucketSparse);
                invalidate_tc_split(sa_attn_);
                if (!proj(b.sa_wo, sa_attn_, update_, 4096, kH, total)) return false;
                pend();
            }
            pbegin(kProfWide, attn_bucket);
            if (b.ffn_kind != 0) {
                wide_write_read(streams_, update_, b.attn_write, b.attn_ret, kH, total, kMaxForget, nullptr,
                                b.ffn_read, b.ffn_norm, kEps, norm_, stream_, fuse_wide_q8 ? native_act_ : nullptr);
                invalidate_tc_split(norm_);
                mark_wide_q8(norm_);
            } else if (!steer && li + 1 < m.layers.size()) {
                wide_write_read_next(b.attn_write, b.attn_ret, nullptr);
            } else {
                wide_write(streams_, update_, b.attn_write, b.attn_ret, kH, total, kMaxForget, nullptr, stream_);
            }
            pend();
            if (b.ffn_kind != 0) {
                if (b.ffn_kind == 1) {
                    pbegin(kProfProj, kProfBucketDense);
                    invalidate_tc_split(b_);
                    if (m_->mx_scales.find(b.dense_w1) == m_->mx_scales.end()) {
                        dec_proj_relu2(b.dense_w1, norm_, b_, kH, kDenseHidden, total, stream_);
                    } else {
                        if (!proj(b.dense_w1, norm_, a_, kH, kDenseHidden, total)) return false;
                        clamped_relu2(a_, total * kDenseHidden, b_, stream_);
                    }
                    if (!proj(b.dense_w2, b_, update_, kDenseHidden, kH, total)) return false;
                    pend();
                    pbegin(kProfWide, kProfBucketDense);
                    if (!steer && li + 1 < m.layers.size()) {
                        wide_write_read_next(b.ffn_write, b.ffn_ret, nullptr);
                    } else {
                        wide_write(streams_, update_, b.ffn_write, b.ffn_ret, kH, total, kMaxForget, nullptr,
                                   stream_);
                    }
                    pend();
                } else {
                    pbegin(kProfProj, kProfBucketMoe);
                    invalidate_tc_split(b_);
                    if (m_->mx_scales.find(b.moe_shared_w1) == m_->mx_scales.end()) {
                        dec_proj_relu2(b.moe_shared_w1, norm_, b_, kH, kMoeHidden, total, stream_);
                    } else {
                        if (!proj(b.moe_shared_w1, norm_, a_, kH, kMoeHidden, total)) return false;
                        clamped_relu2(a_, total * kMoeHidden, b_, stream_);
                    }
                    if (!proj(b.moe_shared_w2, b_, update_, kMoeHidden, kH, total)) return false;
                    pend();
                    const int layer = b.moe_index;
                    pbegin(kProfMoe, kProfBucketMoe);
                    if (dev_tail) {
                        if (!finish_dev_moe_layer(layer, total, layer + 1, moe_latent_in_, moe_latent_out_))
                            return false;
                    } else {
                        const auto tr = std::chrono::steady_clock::now();
                        if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
                        const double rwait =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                        timing_router_sync_ms_ += rwait;
                        if (profile_) profiler_.add_router_wait(rwait);
                        const int layer_slot_count = capacity[layer];
                        if (m_->native_experts || use_grouped_moe(layer_slot_count, total) ||
                            (total == 1 && cpu_assist_ && layer_slot_count > 0)) {
                            if (!run_grouped_moe(layer, total, layer_slot_count, PcieWindow::Batch)) return false;
                        } else {
                            for (int t = 0; t < total; ++t) {
                                if (!prepare_experts(layer, router_ids_host_ + (size_t) t * kTopK, t)) return false;
                                if (!run_routed_ffn(layer, t, moe_latent_in_ + (size_t) t * kMoeLatent, expert_h_,
                                                    moe_latent_out_ + (size_t) t * kMoeLatent))
                                    return false;
                            }
                        }
                    }
                    pend();
                    pbegin(kProfProj, kProfBucketMoe);
                    const size_t latent_q8_bytes = (size_t) total * (kMoeLatent / 32) * kQ8_1BlockBytes;
                    const bool fuse_latent_q8 =
                        total <= 8 && native_act_ != nullptr && latent_q8_bytes <= native_act_bytes_;
                    invalidate_tc_split(latent_);
                    rmsnorm_rows(moe_latent_out_, b.moe_rnorm, kMoeLatent, total, kEps, latent_, stream_,
                                 fuse_latent_q8 ? native_act_ : nullptr);
                    if (fuse_latent_q8) {
                        mark_native_q8(latent_, kMoeLatent, total);
                    } else {
                        native_act_valid_ = false;
                    }
                    if (!proj(b.moe_up, latent_, shortcut_, kMoeLatent, kH, total)) return false;
                    pend();
                    pbegin(kProfWide, kProfBucketMoe);
                    if (!steer && li + 1 < m.layers.size()) {
                        wide_write_read_next(b.ffn_write, b.ffn_ret, shortcut_);
                    } else {
                        wide_write(streams_, update_, b.ffn_write, b.ffn_ret, kH, total, kMaxForget, shortcut_,
                                   stream_);
                    }
                    pend();
                }
            }
            if (steer)
                m5k::cvec_apply_bf16(streams_, (int64_t) li, total, kH, kHouse, 3 * kH, stream_);
        }
        if (need_logits || need_hidden) {
            pbegin(kProfWide, kProfBucketHead);
            wide_read_rms(streams_, m.final_read, m.final_norm, kH, total, kEps, hid_, stream_);
            invalidate_tc_split(hid_);
            round_bf16_inplace(hid_, (int64_t) total * kH, stream_);
            pend();
            pbegin(kProfHead, kProfBucketHead);
            if (need_logits) dec_proj(m.out_head, hid_, logits_, kH, kVocab, total, stream_);
            pend();
        }
        if (profile_) {
            const double wall_total =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_wall0).count();
            profiler_.finish_block((cudaStream_t) stream_, total, wall_total, false);
        }
        if (dev_tail) {
            if (!svc.wait_ok()) {
                halo::log::error("halo mistral5", "device-planned MoE tail failed: %s", dev_svc_err_.c_str());
                return false;
            }
            if (!apply_dev_moe_mailbox_stats(0, kMoeLayers, total * kTopK)) return false;
        }
        m_->finish_adapt_round();
        m_->telem_capture_snapshot(false);
        ++timing_tokens_;
        return true;
    }

    void store_mtp_kv_cell(int64_t cell, const float* k, const float* v) {
        using namespace kernels;
        if (mtp_streamed() && cell >= kv_resident_) {
            store_sparse_kv(mtp_host_k_, mtp_host_v_, (int) (cell - kv_resident_), k, v, kSparseHeadDim, stream_);
        } else {
            const int slot = mtp_streamed() ? (int) cell : mtp_slot(cell);
            store_sparse_kv(mtp_kv_cache_, mtp_dev_v(), slot, k, v, kSparseHeadDim, stream_);
        }
    }

    void store_mtp_kv_rows(int64_t pos, int T, const float* k, const float* v) {
        using namespace kernels;
        if (mtp_ringed()) {
            int64_t off = 0;
            while (off < T) {
                const int64_t slot = (pos + off) % mtp_cells_;
                const int64_t chunk = std::min<int64_t>(T - off, mtp_cells_ - slot);
                store_sparse_kv_rows(mtp_kv_cache_, mtp_dev_v(), (int) slot,
                                     k + (size_t) off * kSparseHeadDim, v + (size_t) off * kSparseHeadDim,
                                     kSparseHeadDim, (int) chunk, stream_);
                off += chunk;
            }
            return;
        }
        if (!mtp_streamed()) {
            store_sparse_kv_rows(mtp_kv_cache_, mtp_dev_v(), (int) pos, k, v, kSparseHeadDim, T, stream_);
            return;
        }
        const int64_t end = pos + T;
        if (pos < kv_resident_) {
            const int64_t n = std::min<int64_t>(end, kv_resident_) - pos;
            store_sparse_kv_rows(mtp_kv_cache_, mtp_dev_v(), (int) pos, k, v, kSparseHeadDim, (int) n, stream_);
        }
        if (end > kv_resident_) {
            const int64_t p0 = std::max<int64_t>(pos, kv_resident_);
            const int64_t t0 = p0 - pos;
            const int64_t n = end - p0;
            store_sparse_kv_rows(mtp_host_k_, mtp_host_v_, (int) (p0 - kv_resident_),
                                 k + (size_t) t0 * kSparseHeadDim, v + (size_t) t0 * kSparseHeadDim, kSparseHeadDim,
                                 (int) n, stream_);
        }
    }

    bool ensure_expert_cache(std::string& err) {
        if (m_->cache_ready) return true;
        const int ns = std::max(1, m_->sessions);
        const int cache_layers = m_->planned_cache_layers;
        if (m_->vram_elastic) m_->expert_cache.set_segment_bytes(m_->vram_segment_mib << 20);
        else if (m_->planned_elastic_tail_bytes > 0)
            m_->expert_cache.set_segment_bytes(kInternalElasticSegmentBytes);
        const size_t reserve = m_->reserve_bytes(ns);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            free_b = 0;
        }
        std::vector<uint64_t> layer_bytes((size_t) std::max(0, cache_layers));
        for (int l = 0; l < cache_layers; ++l) layer_bytes[(size_t) l] = (uint64_t) m_->expert_blob_bytes(l);
        const uint64_t cache_budget = free_b > reserve ? (uint64_t) (free_b - reserve) : 0;
        int max_slots = cache_layers * kExperts;
        if (m_->planned_cache_slots >= 0) max_slots = std::min(max_slots, m_->planned_cache_slots);
        const LayeredCachePlan cache_plan = plan_layered_cache(max_slots, cache_budget, layer_bytes);
        const bool cache_draft = cache_layers > kMoeLayers;
        if (cache_plan.slots > 0) {
            std::vector<int64_t> layer_sizes_i64((size_t) cache_layers);
            for (int l = 0; l < cache_layers; ++l) layer_sizes_i64[(size_t) l] = m_->expert_blob_bytes(l);
            if (!m_->expert_cache.open_layered_sized(cache_plan.layer_slots, layer_sizes_i64, kExperts, err)) {
                err = "mistral5: " + err;
                return false;
            }
            m_->slot_expert.assign((size_t) cache_plan.slots, -1);
            m_->slot_layer.assign((size_t) cache_plan.slots, -1);
            int base = 0;
            for (int l = 0; l < cache_layers; ++l) {
                const int lo = base;
                const int hi = std::min(cache_plan.slots, lo + cache_plan.layer_slots[(size_t) l]);
                for (int s = lo; s < hi; ++s) m_->slot_layer[(size_t) s] = l;
                base = hi;
            }
            m_->slot_stamp.assign((size_t) cache_plan.slots, 0);
            m_->expert_heat.assign((size_t) cache_layers * kExperts, 0);
            m_->expert_usage.assign((size_t) cache_layers * kExperts, 0.0f);
            m_->use_clock = 0;
            halo::log::info("halo mistral5",
                            "expert cache: %d slots (%.2f GiB), first layer %d, last %d, draft %d%s",
                            cache_plan.slots, (double) cache_plan.bytes / 1073741824.0,
                            cache_plan.layer_slots[0], cache_plan.layer_slots[kMoeLayers - 1],
                            cache_draft ? cache_plan.layer_slots[kMtpLayer] : 0,
                            ns > 1 ? (", shared by " + std::to_string(ns) + " sessions").c_str() : "");
            if (m_->adapt_enabled())
                halo::log::info("halo mistral5",
                                "adaptive expert tier: a round every %d decode window(s), up to %d cross-layer swaps, "
                                "decay %.2f",
                                m_->adapt_every, m_->adapt_swaps, (double) m_->adapt_decay);
            else
                halo::log::info("halo mistral5", "adaptive expert tier: off (placement stays as loaded)");
        } else {
            m_->slot_expert.clear();
            m_->slot_layer.clear();
            m_->slot_stamp.clear();
            m_->expert_heat.assign((size_t) cache_layers * kExperts, 0);
            m_->expert_usage.assign((size_t) cache_layers * kExperts, 0.0f);
            halo::log::warn("halo mistral5", "expert cache: 0 slots (not enough VRAM for a top-k per layer)");
        }
        if (!m_->prefill_profile_cache(err) || !m_->prepare_resident_experts(m_->planned_cache_layers, err) ||
            !m_->enable_colmajor_down(err))
            return false;
        m_->initial_placement.clear();
        m_->initial_slot_order.clear();
        if (m_->expert_cache.valid()) {
            for (size_t s = 0; s < m_->slot_expert.size(); ++s) {
                const int32_t l = m_->slot_layer[s];
                const int32_t e = m_->slot_expert[s];
                if (l < 0 || e < 0 || e >= kExperts) continue;
                if (!m_->expert_cache.slot_backed((int32_t) s)) continue;
                if (m_->expert_cache.slot_of(l, e) != (int32_t) s) continue;
                m_->initial_placement.push_back({(int32_t) s, l, e});
            }
            std::vector<uint8_t> seen(m_->slot_expert.size(), 0);
            for (const auto& pr : m_->profile_ranked) {
                const int32_t slot = m_->expert_cache.slot_of(pr.first, pr.second);
                if (slot < 0 || (size_t) slot >= seen.size() || seen[(size_t) slot]) continue;
                seen[(size_t) slot] = 1;
                m_->initial_slot_order.push_back(slot);
            }
            for (size_t s = 0; s < m_->slot_expert.size(); ++s)
                if (m_->slot_expert[s] >= 0 && m_->slot_expert[s] < kExperts && !seen[s]) {
                    seen[s] = 1;
                    m_->initial_slot_order.push_back((int32_t) s);
                }
        }
        m_->initial_placement_ready = !m_->initial_placement.empty();
        {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                const int64_t reserve = (int64_t) m_->reserve_bytes(std::max(1, m_->sessions));
                m_->free_floor_bytes_ = std::min<int64_t>(reserve, (int64_t) fb);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (m_->adapt_enabled() && m_->adapt_stream_ == nullptr) {
            if (cudaStreamCreateWithFlags(&m_->adapt_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "mistral5: cannot create the adaptive expert swap stream";
                return false;
            }
        }
        m_->cache_ready = true;
        m_->telem_fill_start_mask();
        m_->telem_init();
        return true;
    }

    Result prepare() override {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        std::string e;
        if (!ensure_expert_cache(e)) return {model::Status::Error, e};
        if (draft_ && !profile_ && mtp_graphs_[2] == nullptr && mtp_graph_eligible(2, kSparseTopK))
            (void) capture_mtp_graph(2, kSparseTopK, false);
        if (draft_ && !mtp_graph_poisoned_ && mtp_graphs_[3] == nullptr && mtp_graph_eligible(3, kSparseTopK))
            (void) capture_mtp_graph(3, kSparseTopK, false);
        if (draft_ && !mtp_graph_poisoned_ && mtp_graphs_small_[2] == nullptr && mtp_graph_eligible(2, 1))
            (void) capture_mtp_graph(2, 1, true);
        if (draft_ && !mtp_graph_poisoned_ && mtp_graphs_small_[3] == nullptr && mtp_graph_eligible(3, 1))
            (void) capture_mtp_graph(3, 1, true);
        if (draft_ && !profile_ && !graph_poisoned_ && max_window() >= 2 && !prefill_mapped_ &&
            streams_ == decode_rows_.streams && !m5k::cvec().loaded() && kv_streamed() &&
            ensure_dev_moe_slot_ptrs()) {
            const int32_t dummy_tokens[kMaxWindow] = {};
            const int max_t = std::min(4, max_window());
            for (int T = 2; T <= max_t; ++T) {
                if (kv_resident_ < (int64_t) T + 1) continue;
                if (!decode_graph_eligible(T, true, true, draft_, true, nullptr, 1, dummy_tokens)) continue;
                const uint64_t key = decode_graph_key(T, true, draft_, true, true, true);
                if (decode_graphs_.count(key) != 0) continue;
                if (!forward_rows(dummy_tokens, 1, T, true, draft_, true, nullptr, true, nullptr, -1, -1, true)) {
                    (void) cudaGetLastError();
                    break;
                }
            }
        }
        return {};
    }

    bool init(std::string& err) {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mistral5: cannot create a CUDA stream";
            return false;
        }
        if (draft_ && (cudaStreamCreateWithFlags(&restore_stream_, cudaStreamNonBlocking) != cudaSuccess ||
                       cudaEventCreateWithFlags(&restore_src_ready_, cudaEventDisableTiming) != cudaSuccess ||
                       cudaEventCreateWithFlags(&restore_done_, cudaEventDisableTiming) != cudaSuccess)) {
            err = "mistral5: cannot create the state restore stream or events";
            return false;
        }
        if (kv_streamed() &&
            (cudaStreamCreateWithFlags(&kv_stage_stream_, cudaStreamNonBlocking) != cudaSuccess ||
             cudaEventCreateWithFlags(&kv_store_done_, cudaEventDisableTiming) != cudaSuccess ||
             cudaEventCreateWithFlags(&kv_stage_ready_, cudaEventDisableTiming) != cudaSuccess ||
             cudaEventCreateWithFlags(&kv_stage_free_, cudaEventDisableTiming) != cudaSuccess)) {
            err = "mistral5: cannot create the KV staging stream";
            return false;
        }
        if (cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&uploads_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&scratch_done_, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the expert upload stream or event";
            return false;
        }
        if (cudaEventCreateWithFlags(&router_event_, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the router event";
            return false;
        }
        if (cudaEventCreateWithFlags(&batch_done_, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the batch draft event";
            return false;
        }
        if (cudaEventCreateWithFlags(&decode_setup_done_, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the decode batch setup event";
            return false;
        }
        if (cudaEventCreateWithFlags(&moe_slots_done_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(moe_slots_done_, stream_) != cudaSuccess) {
            err = "mistral5: cannot create the MoE slot event";
            return false;
        }
        if (!core::diagnostics().draft_log.empty() &&
            (cudaEventCreate(&restore_start_) != cudaSuccess || cudaEventCreate(&restore_end_) != cudaSuccess)) {
            err = "mistral5: cannot create restore timing events";
            return false;
        }
        cache_layers_ = m_->expert_layers;
        int least_priority = 0, greatest_priority = 0;
        if (cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) != cudaSuccess ||
            cudaStreamCreateWithPriority(&moe_stream_, cudaStreamNonBlocking, greatest_priority) != cudaSuccess ||
            cudaEventCreateWithFlags(&moe_done_, cudaEventDisableTiming) != cudaSuccess ||
            cublasCreate(&tc_handle_) != CUBLAS_STATUS_SUCCESS ||
            cublasCreate(&moe_handle_) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(tc_handle_, stream_) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(moe_handle_, moe_stream_) != CUBLAS_STATUS_SUCCESS) {
            err = "mistral5: cannot initialize tensor prefill streams";
            return false;
        }
        moe_terms_ = m_->moe_terms;
        q8_supported_ = mmq::built() && mmq::fits(GGML_TYPE_Q8_0, 128) && mmq::fits(GGML_TYPE_Q8_0, 24);
        const bool native_trunk = !m_->native_weights.empty();
        if (q8_prefill_ && q8_supported_) prepare_q8_mmq();
        if (native_trunk) prepare_native_mmq(m_->native_weights);
        if (m_->native_experts) {
            static std::mutex native_mmq_mu;
            static std::vector<std::pair<int, int64_t>> native_mmq_loaded;
            std::lock_guard<std::mutex> lock(native_mmq_mu);
            for (const NativeExpertFormat& f : m_->native_layers) {
                if (f.mxfp4) continue;
                const std::pair<int, int64_t> needed[] = {{f.w1_type, kMoeHidden}, {f.w2_type, kMoeLatent}};
                for (const auto& item : needed) {
                    const int type = item.first;
                    const int64_t rows = item.second;
                    if (!mmq::built() || !mmq::supported(type) || !mmq::fits(type, rows)) {
                        err = "mistral5: native expert MMQ has no tile for type " + std::to_string(type) + " at " +
                              std::to_string(rows) + " rows";
                        return false;
                    }
                    if (std::find(native_mmq_loaded.begin(), native_mmq_loaded.end(), item) ==
                        native_mmq_loaded.end()) {
                        mmq::load(type, rows);
                        native_mmq_loaded.push_back(item);
                    }
                }
            }
        }
        {
            const char* prefill = m_->prefill_tc
                                      ? "single-term BF16 projections (lossy)"
                                      : (q8_prefill_ && q8_supported_ ? "split-BF16 + Q8_0 MMQ" : "split-BF16");
            halo::log::info("halo mistral5", "%s + %s MoE tensor prefill", prefill,
                            moe_terms_ == 1 ? "one-term" : "two-term");
        }
        // bf16_tc_mm rounds even a single history row. The tile keeps FP32 activations.
        batch_history_ = draft_ && !hk::bf16_tc_on();
        const bool streamed = kv_streamed();
        const bool mx_trunk = !m_->mx_scales.empty();
        const bool trunk_scratch = mx_trunk || !m_->bf16x.empty();
        std::string rows_source = "auto";
        if (!m_->plan_ready) {
            size_t free_at_start = 0, total_at_start = 0;
            if (cudaMemGetInfo(&free_at_start, &total_at_start) != cudaSuccess) {
                (void) cudaGetLastError();
                free_at_start = 0;
            }
            const int ns = std::max(1, m_->sessions);
            const uint64_t gran = std::max<uint64_t>(core::vmm::granularity(), 1);
            const int64_t floor_cells = std::min<int64_t>(max_ctx_, ns > 1 ? 4096 : 32768);
            m_->indexer_floor_cells = floor_cells;
            const size_t session_fixed = session_fixed_vram_bytes(
                max_ctx_, draft_, kv_fp8_, kv_resident_, mtp_window_, floor_cells, gran, native_trunk);
            const size_t reserve = m_->reserve_bytes(ns);
            const uint64_t max_slots = (uint64_t) cache_layers_ * kExperts;
            const bool cache_given = m_->requested_expert_cache > 0;
            const size_t idx_floor = indexer_floor_bytes(max_ctx_, floor_cells, kv_fp8_, gran);
            const size_t idx_total = indexer_max_bytes(max_ctx_, kv_fp8_, gran);
            const size_t idx_tail = idx_total > idx_floor ? idx_total - idx_floor : 0;
            const size_t shared_vram =
                shared_scratch_vram_bytes(max_ctx_, kv_fp8_, draft_, streamed, trunk_scratch, m_->expert_slot_bytes_);
            const size_t state_vram = draft_ ? verify_state_bytes(verify_state_slots(spec_)) : 0;
            const size_t fixed_total = (size_t) ns * session_fixed + shared_vram + state_vram;
            const uint64_t free_left =
                free_at_start > fixed_total + reserve ? free_at_start - fixed_total - reserve : 0;
            std::vector<uint64_t> layer_bytes((size_t) cache_layers_);
            for (int l = 0; l < cache_layers_; ++l) layer_bytes[(size_t) l] = (uint64_t) m_->expert_blob_bytes(l);
            uint64_t cache_slots = 0, cache_bytes = 0;
            if (cache_given) {
                cache_slots = std::min<uint64_t>((uint64_t) m_->requested_expert_cache, max_slots);
                LayeredCachePlan p;
                if (cache_slots > 0 && layered_cache_geometry((int) cache_slots, layer_bytes, p)) {
                    cache_bytes = p.bytes;
                } else {
                    cache_slots = 0;
                }
            } else {
                LayeredCachePlan p = plan_layered_cache((int) max_slots, free_left, layer_bytes);
                cache_slots = (uint64_t) p.slots;
                cache_bytes = p.bytes;
            }
            const uint64_t extra_free = cache_given && free_left > cache_bytes ? free_left - cache_bytes : 0;
            const uint64_t cache_floor =
                (uint64_t) std::min<uint64_t>(cache_slots, 128) * m_->expert_slot_bytes_;
            const uint64_t tail_needed = (uint64_t) ns * idx_tail;
            int64_t borrow_budget = (int64_t) extra_free;
            if (cache_bytes > cache_floor + tail_needed)
                borrow_budget += (int64_t) (cache_bytes - cache_floor - tail_needed);
            const int64_t max_stage_cells = streamed ? max_ctx_ : 0;
            const auto fits = [&](int rows) {
                return (int64_t) elastic_round(prefill_scratch_vram_bytes(rows, max_stage_cells, kv_fp8_, native_trunk,
                                                                          q8_prefill_ && q8_supported_),
                                               gran) <= borrow_budget;
            };
            int chosen = m_->prefill_rows_requested > 0 ? (int) m_->prefill_rows_requested : 0;
            if (chosen == 0) {
                chosen = kMinPrefillRows;
                const int candidates[] = {kMaxPrefillRows, 8192, 4096, 2048, 1024, 512, kMinPrefillRows};
                for (int cand : candidates) {
                    if (cand > max_ctx_) continue;
                    if (cand > m_->prefill_auto_max) continue;
                    if (fits(cand)) {
                        chosen = cand;
                        break;
                    }
                }
            }
            m_->prefill_auto_rows = m_->prefill_rows_requested <= 0;
            m_->planned_prefill_rows = chosen;
            m_->planned_cache_layers = cache_layers_;
            m_->planned_cache_slots = (int) cache_slots;
            const uint64_t max_scratch = elastic_round(
                prefill_scratch_vram_bytes(chosen, max_stage_cells, kv_fp8_, native_trunk,
                                           q8_prefill_ && q8_supported_),
                gran);
            m_->planned_elastic_tail_bytes =
                std::min<uint64_t>(cache_bytes, tail_needed + max_scratch);
            m_->plan_ready = true;
        }
        prefill_rows_ = m_->planned_prefill_rows;
        prefill_auto_rows_ = m_->prefill_auto_rows;
        if (rows_source == "auto" && m_->prefill_rows_requested > 0 &&
            prefill_rows_ == m_->prefill_rows_requested)
            rows_source = "cli";
        {
            const SparseForceMode parsed_force = parse_sparse_force(sparse_force_flag_.c_str());
            if (parsed_force == SparseForceMode::Invalid) {
                halo::log::warn("halo mistral5", "--diag-sparse-force=%s ignored (want full or bypass)",
                                sparse_force_flag_.c_str());
                sparse_force_ = SparseForceMode::Auto;
            } else if (parsed_force == SparseForceMode::Bypass && kv_fp8_) {
                halo::log::warn("halo mistral5", "--diag-sparse-force bypass is BF16 caches only: selection stays on for --kv fp8");
                sparse_force_ = SparseForceMode::Full;
            } else {
                sparse_force_ = parsed_force;
            }
            if (sparse_force_ == SparseForceMode::Full)
                halo::log::info("halo mistral5", "--diag-sparse-force full: indexer selection on every window");
            if (sparse_force_ == SparseForceMode::Bypass)
                halo::log::info("halo mistral5", "--diag-sparse-force bypass: contiguous sparse attention on every window (test mode)");
        }
        std::string alloc_err;
        auto alloc = [&](size_t bytes, void** out) -> bool {
            if (cudaMalloc(out, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            owned_.push_back(*out);
            return true;
        };
        auto pin = [&](size_t bytes, void** out) -> bool {
            if (cudaHostAlloc(out, bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            pinned_.push_back(*out);
            return true;
        };
        auto pin_mapped = [&](size_t bytes, void** out, void** host_out) -> bool {
            void* h = nullptr;
            void* d = nullptr;
            if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                if (h != nullptr) cudaFreeHost(h);
                (void) cudaGetLastError();
                alloc_err = "mistral5: cannot pin " + std::to_string((unsigned long long) (bytes >> 20)) +
                            " MiB of host RAM for --kv-resident (lower --max-context or raise --kv-resident)";
                return false;
            }
            pinned_.push_back(h);
            kv_host_bytes_ += bytes;
            *out = d;
            *host_out = h;
            return true;
        };
        auto A = [&](size_t count, size_t elem, auto& ptr) {
            void* v = nullptr;
            if (!alloc(count * elem, &v)) return false;
            ptr = static_cast<std::decay_t<decltype(ptr)>>(v);
            return true;
        };
        const size_t R = (size_t) prefill_rows_;
        bool ok = true;
        score_batch_ = score_rows(max_ctx_);
        if (m_->native_experts) {
            ok = alloc((size_t) kNativeGroupedRows * (kMoeLatent / 32) * kQ8_1BlockBytes, &nat_xq_) &&
                 alloc((size_t) kNativeBatchRows * kMoeHidden * sizeof(float), (void**) &nat_h_) &&
                 alloc((size_t) kNativeBatchRows * kMoeHidden * sizeof(float), (void**) &nat_hact_) &&
                 alloc((size_t) kGroupEntries * (kMoeHidden / 32) * kQ8_1BlockBytes, &nat_hq_);
        }
        auto salloc = [&](size_t bytes, void** out) -> bool {
            if (cudaMalloc(out, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            m_->shared.device.push_back(*out);
            return true;
        };
        auto spin_shared = [&](size_t bytes, void** out) -> bool {
            if (cudaHostAlloc(out, bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            m_->shared.pinned.push_back(*out);
            return true;
        };
        if (!m_->shared.ready) {
            auto& sh = m_->shared;
            auto SA = [&](size_t count, size_t elem, auto& ptr) {
                void* v = nullptr;
                if (!salloc(count * elem, &v)) return false;
                ptr = static_cast<std::decay_t<decltype(ptr)>>(v);
                return true;
            };
            sh.score_floats = (size_t) score_batch_ * (size_t) max_ctx_;
            ok = ok && SA(sh.score_floats, 4, sh.scores) &&
                 SA((size_t) kMaxScoreBatch * kSparseTopK, 4, sh.idx_dev) &&
                 SA((size_t) std::max(kTopK, kGroupScratchBlobs) * m_->expert_slot_bytes_, 1, sh.expert_blobs) &&
                 SA((size_t) kGroupEntries * kMoeHidden, 4, sh.group_h) &&
                 salloc(kBlasWorkspace, &sh.blas_workspace) &&
                 salloc(kernels::indexer_topk_workspace_bytes(), &sh.topk_ws) &&
                 salloc(kernels::gdp_scan_tc_scratch_bytes(), &sh.gdp_tc_scratch) &&
                 salloc(kQ8WeightBytes, (void**) &sh.q8_weight);
            if (ok && draft_)
                ok = ok &&
                     SA((size_t) verify_state_slots(spec_) * kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4,
                        sh.gdp_slots) &&
                     SA((size_t) verify_state_slots(spec_) * kGdpLayers * 3 * kConvCh, 4,
                        sh.conv_slots);
            if (ok && streamed) {
                if (kv_fp8_) {
                    ok = ok && SA((size_t) kMaxWindow * kSparseTopK * (size_t) f8::kKvRowBytes, 1,
                                  sh.kv_scratch_fp8) &&
                         SA((size_t) kMaxWindow * kSparseTopK, sizeof(int32_t), sh.gather_ids);
                    if (ok && sh.gather_ids != nullptr) {
                        std::vector<int32_t> ids((size_t) kMaxWindow * kSparseTopK);
                        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % (size_t) kSparseTopK);
                        ok = cudaMemcpy(sh.gather_ids, ids.data(), ids.size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice) == cudaSuccess;
                        if (!ok) (void) cudaGetLastError();
                    }
                }
                if (ok && (!kv_fp8_ || draft_))
                    ok = ok && SA((size_t) kMaxWindow * kSparseTopK * kSparseHeadDim, 2, sh.kv_scratch_k) &&
                         SA((size_t) kMaxWindow * kSparseTopK * kSparseHeadDim, 2, sh.kv_scratch_v);
                if (ok)
                    ok = ok && salloc(kernels::kv_union_workspace_bytes(), (void**) &sh.kv_union_ws) &&
                         SA((size_t) kMaxWindow * kSparseTopK, sizeof(int32_t), sh.kv_union_remap);
            }
            if (ok && trunk_scratch) ok = ok && SA((size_t) kDenseHidden * kH, 2, sh.tc_weight16);
            ok = ok && spin_shared(R * kH * sizeof(uint16_t), (void**) &sh.host_rows) &&
                 spin_shared((size_t) m_->expert_layers * R * kTopK * sizeof(uint64_t), (void**) &sh.host_ptrs) &&
                 spin_shared(R * kTopK * sizeof(int32_t), (void**) &sh.router_ids_host) &&
                 spin_shared((size_t) m_->expert_layers * 3 * R * kTopK * sizeof(int32_t), (void**) &sh.group_rows_host) &&
                 spin_shared((size_t) m_->expert_layers * R * kTopK * sizeof(uint64_t), (void**) &sh.group_blob_host) &&
                 SA((size_t) kPciePlanSlots * core::kPcieStageBlobs, sizeof(unsigned long long),
                    sh.pcie_src_dev) &&
                 SA((size_t) kPciePlanSlots, sizeof(int32_t), sh.pcie_n_dev) &&
                 spin_shared((size_t) kPciePlanSlots * core::kPcieStageBlobs * sizeof(unsigned long long),
                             (void**) &sh.pcie_src_host) &&
                 spin_shared((size_t) kPciePlanSlots * sizeof(int32_t), (void**) &sh.pcie_n_host);
            if (ok) {
                sh.pcie_events.assign(kPciePlanSlots, nullptr);
                sh.pcie_used.assign(kPciePlanSlots, 0);
                for (int i = 0; i < kPciePlanSlots; ++i) {
                    if (cudaEventCreateWithFlags(&sh.pcie_events[(size_t) i], cudaEventDisableTiming) != cudaSuccess) {
                        (void) cudaGetLastError();
                        ok = false;
                        break;
                    }
                }
            }
            sh.ready = ok;
        }
        {
            const auto& sh = m_->shared;
            scores_ = sh.scores;
            idx_dev_ = sh.idx_dev;
            expert_blobs_ = sh.expert_blobs;
            group_h_ = sh.group_h;
            gdp_slots_ = sh.gdp_slots;
            conv_slots_ = sh.conv_slots;
            kv_scratch_fp8_ = sh.kv_scratch_fp8;
            kv_scratch_k_ = sh.kv_scratch_k;
            kv_scratch_v_ = sh.kv_scratch_v;
            gather_ids_ = sh.gather_ids;
            kv_union_ws_ = sh.kv_union_ws;
            kv_union_remap_ = sh.kv_union_remap;
            tc_weight16_ = sh.tc_weight16;
            host_rows_ = sh.host_rows;
            host_ptrs_ = sh.host_ptrs;
            router_ids_host_ = sh.router_ids_host;
            group_rows_host_ = sh.group_rows_host;
            group_blob_host_ = sh.group_blob_host;
            q8_weight_ = sh.q8_weight;
            if (kv_scratch_fp8_ != nullptr)
                set_l2_persisting_window(stream_, kv_scratch_fp8_,
                                         (size_t) kMaxWindow * kSparseTopK * (size_t) f8::kKvRowBytes);
        }
        static_assert(kConvCh == 3072 + 9216 + 4608 && kConvCh >= kDenseHidden && kConvCh >= kTopK * kMoeLatent);
        static_assert(kConvCh >= 4096 + 256 + 256 + 4096 + kH + 512 + 128 + 128 + 4);
        ok = ok && A(kH, 4, tail_) && A((size_t) kTopK * kMoeHidden, 4, expert_h_);
        if (ok) {
            ok = cudaMalloc(&logits_, (size_t) kMaxRows * kVocab * sizeof(float)) == cudaSuccess;
            if (ok) logits_owner_.reset(logits_, cudaFree);
            else (void) cudaGetLastError();
        }
        ok = ok && A(1, 4, pick_zero_);
        {
            const size_t split_heads = (size_t) kMaxWindow * (size_t) kSparseHeads * (size_t) kAttnMaxSplits;
            ok = ok && A(split_heads * (size_t) kSparseHeadDim, 4, attn_split_out_) &&
                 A(split_heads, 4, attn_split_m_) && A(split_heads, 4, attn_split_l_);
        }
        ok = ok && A((size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4, gdp_state_);
        ok = ok && A((size_t) kGdpLayers * 3 * kConvCh, 4, conv_state_);
        if (streamed) {
            const size_t tail_cells = (size_t) (max_ctx_ - kv_resident_);
            if (kv_fp8_) {
                ok = ok && A((size_t) kSparseLayers * (size_t) kv_dev_cells(), f8::kKvRowBytes, kv_cache_fp8_);
                kv_host_fp8_.assign(kSparseLayers, nullptr);
                kv_host_fp8_h_.assign(kSparseLayers, nullptr);
                for (int si = 0; si < kSparseLayers && ok; ++si)
                    ok = pin_mapped(tail_cells * (size_t) f8::kKvRowBytes, (void**) &kv_host_fp8_[(size_t) si],
                                    (void**) &kv_host_fp8_h_[(size_t) si]);
            } else {
                ok = ok && A((size_t) kSparseLayers * (size_t) kv_dev_cells() * 2 * kSparseHeadDim, 2, kv_cache_);
                kv_host_k_.assign(kSparseLayers, nullptr);
                kv_host_v_.assign(kSparseLayers, nullptr);
                kv_host_k_h_.assign(kSparseLayers, nullptr);
                kv_host_v_h_.assign(kSparseLayers, nullptr);
                for (int si = 0; si < kSparseLayers && ok; ++si)
                    ok = pin_mapped(tail_cells * kSparseHeadDim * sizeof(uint16_t), (void**) &kv_host_k_[(size_t) si],
                                    (void**) &kv_host_k_h_[(size_t) si]) &&
                         pin_mapped(tail_cells * kSparseHeadDim * sizeof(uint16_t), (void**) &kv_host_v_[(size_t) si],
                                    (void**) &kv_host_v_h_[(size_t) si]);
            }
            if (ok && target_ring_cells() > 0)
                ok = ok && A((size_t) kSparseLayers * (size_t) target_ring_cells(), sizeof(int32_t), kv_ring_tags_);
        } else {
            if (kv_fp8_) {
                ok = ok && A((size_t) kSparseLayers * (size_t) max_ctx_, f8::kKvRowBytes, kv_cache_fp8_);
            } else {
                ok = ok && A((size_t) kSparseLayers * (size_t) max_ctx_ * 2 * kSparseHeadDim, 2, kv_cache_);
            }
        }
        if (ok && !idx_arena_.open(kSparseLayers, (uint64_t) max_ctx_ * idx_row_bytes(), alloc_err)) {
            ok = false;
        }
        if (ok && !ensure_indexer_cells(idx_floor_cells(), alloc_err)) ok = false;
        if (ok && !m_->native_experts) {
            ok = pin(kUploadSlots * kBlobBytes, (void**) &upload_host_);
            try {
                if (ok) stage_.emplace();
            } catch (const std::system_error& e) {
                err = std::string("mistral5: cannot start expert staging: ") + e.what();
                return false;
            }
        }
        if (ok) {
            for (auto& event : upload_done_)
                ok = ok && cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && pin(kMaxRows * sizeof(int32_t), (void**) &h_picks_);
        if (ok)
            ok = ok && A(1, sizeof(int32_t), pos_dev_) && A(1, sizeof(int32_t), npos_dev_) &&
                 pin(sizeof(int32_t), (void**) &pos_pin_) &&
                 pin((size_t) kMaxRows * kH * sizeof(uint16_t), (void**) &graph_input_host_) &&
                 pin((size_t) kH * sizeof(uint16_t), (void**) &mtp_host_row_);
        if (ok && draft_) {
            if (mtp_streamed()) {
                ok = ok && A((size_t) kv_resident_ * kSparseHeadDim * 2, 2, mtp_kv_cache_);
                const size_t tail_cells = (size_t) (max_ctx_ - kv_resident_);
                ok = ok && pin_mapped(tail_cells * kSparseHeadDim * sizeof(uint16_t), (void**) &mtp_host_k_,
                                      (void**) &mtp_host_k_h_) &&
                     pin_mapped(tail_cells * kSparseHeadDim * sizeof(uint16_t), (void**) &mtp_host_v_,
                                (void**) &mtp_host_v_h_);
            } else {
                ok = ok && A((size_t) mtp_cells_ * kSparseHeadDim * 2, 2, mtp_kv_cache_);
            }
            if (kv_fp8_)
                ok = ok && A((size_t) mtp_cells_ * (size_t) f8::kIndexerRowBytes, 1, mtp_ik_cache_fp8_);
            else
                ok = ok && A((size_t) mtp_cells_ * kIdxDim, 2, mtp_ik_cache_);
            ok = ok && A(kH, 4, mtp_embed_) && A(2 * kH, 4, mtp_cat_) && A(kH, 4, mtp_x_) && A(kH, 4, mtp_normed_) &&
                 A(kH, 4, mtp_normed_ffn_) && A(4096, 4, mtp_q_) && A(256, 4, mtp_k_) && A(256, 4, mtp_v_) &&
                 A(4096, 4, mtp_attn_) && A(kH, 4, mtp_attn_out_) && A(kH, 4, mtp_res_) && A(kH, 4, mtp_routed_in_) &&
                 A(kH, 4, mtp_shared_) && A(kH, 4, mtp_routed_up_) && A(kH, 4, mtp_chain0_) && A(kH, 4, mtp_chain1_) &&
                 A(kH, 4, mtp_final_pre_);
            ok = ok && A(kH, 4, mtp_idx_qin_) && A(512, 4, mtp_idx_q_) && A(128, 4, mtp_idx_kraw_) &&
                 A(128, 4, mtp_idx_k_) && A(4, 4, mtp_idx_w_);
            ok = ok && A(4096, 4, mtp_a_) && A(4096, 4, mtp_b_) && A(kMoeLatent, 4, mtp_latent_in_) &&
                 A(kMoeLatent, 4, mtp_expert_out_) && A(kMoeLatent, 4, mtp_latent_) &&
                 A((size_t) kTopK * kMoeHidden, 4, mtp_expert_h_) && A(kExperts, 4, mtp_router_) &&
                 A((size_t) kVocab, 4, mtp_logits_) &&
                 A((size_t) kMaxWindow * hk::kLogprobStride, 4, mtp_lp_) &&
                 A(hk::row_logprobs_scratch_floats(1, kVocab), 4, mtp_lp_scratch_);
        }
        if (ok)
            ok = cublasSetWorkspace(tc_handle_, m_->shared.blas_workspace, kBlasWorkspace) == CUBLAS_STATUS_SUCCESS;
        if (ok) {
            const bool q8_prompt = q8_prefill_ && q8_supported_;
            const size_t decode_bytes = row_arena_bytes(kMaxRows, kv_fp8_, native_trunk);
            void* raw = nullptr;
            if (!alloc(decode_bytes, &raw)) {
                ok = false;
            } else {
                RowBump rb;
                rb.base = reinterpret_cast<uint8_t*>(raw);
                rb.cap = decode_bytes;
                layout_row_arena(rb, kMaxRows, kv_fp8_, native_trunk, false, 0, &decode_rows_);
                ok = rb.ok;
                if (ok) use_rows(decode_rows_);
            }
            const size_t max_prefill =
                prefill_scratch_vram_bytes(prefill_rows_, streamed ? max_ctx_ : 0, kv_fp8_, native_trunk, q8_prompt);
            if (ok && !prefill_region_.open(1, max_prefill, alloc_err)) ok = false;
        }
        if (ok && m_->cpu_pool && m_->cpu_pool->usable()) {
            bool cpu_ok = cudaStreamCreateWithFlags(&cpu_stream_, cudaStreamNonBlocking) == cudaSuccess;
            if (cpu_ok && m_->shared.cpu_x_host == nullptr)
                cpu_ok = spin_shared((size_t) prefill_rows_ * kMoeLatent * sizeof(float),
                                     (void**) &m_->shared.cpu_x_host);
            if (cpu_ok && m_->shared.cpu_partial_host == nullptr)
                cpu_ok = spin_shared((size_t) kCpuHostEntries * kMoeLatent * sizeof(float),
                                     (void**) &m_->shared.cpu_partial_host);
            if (cpu_ok) {
                cpu_x_host_ = m_->shared.cpu_x_host;
                cpu_partial_host_ = m_->shared.cpu_partial_host;
                cpu_assist_ = true;
                {
                    const size_t mbox_bytes = sizeof(MoeLayerMailbox) * (size_t) m_->expert_layers;
                    void* mh = nullptr;
                    void* md = nullptr;
                    if (cudaHostAlloc(&mh, mbox_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                        cudaHostGetDevicePointer(&md, mh, 0) == cudaSuccess) {
                        std::memset(mh, 0, mbox_bytes);
                        pinned_.push_back(mh);
                        dev_mailboxes_h_ = static_cast<MoeLayerMailbox*>(mh);
                        dev_mailboxes_d_ = static_cast<MoeLayerMailbox*>(md);
                    } else {
                        if (mh != nullptr) cudaFreeHost(mh);
                        (void) cudaGetLastError();
                    }
                    DeviceMoeLayerPlan* plans = nullptr;
                    if (cudaMalloc((void**) &plans, sizeof(DeviceMoeLayerPlan) * (size_t) m_->expert_layers) ==
                        cudaSuccess) {
                        owned_.push_back(plans);
                        dev_plans_ = plans;
                    } else {
                        (void) cudaGetLastError();
                    }
                    int32_t* res = nullptr;
                    if (cudaMalloc((void**) &res, sizeof(int32_t) * (size_t) m_->expert_layers * (size_t) kExperts) ==
                        cudaSuccess) {
                        owned_.push_back(res);
                        dev_res_ = res;
                    } else {
                        (void) cudaGetLastError();
                    }
                    dev_tail_ = dev_mailboxes_h_ != nullptr && dev_mailboxes_d_ != nullptr && dev_plans_ != nullptr &&
                                dev_res_ != nullptr;
                    if (dev_tail_)
                        halo::log::info("halo mistral5",
                                        "device-planned MoE tail: %d layers, %.1f MiB CPU mailbox", m_->expert_layers,
                                        (double) mbox_bytes / 1048576.0);
                    else
                        halo::log::warn("halo mistral5", "device-planned MoE tail unavailable (allocations failed)");
                }
                halo::log::info("halo mistral5", "CPU expert assist: %d workers", m_->cpu_pool->workers());
            } else {
                (void) cudaGetLastError();
                halo::log::warn("halo mistral5", "CPU expert assist unavailable: pinned host buffers failed");
                if (cpu_stream_ != nullptr) {
                    cudaStreamDestroy(cpu_stream_);
                    cpu_stream_ = nullptr;
                }
            }
        }
        if (ok && m_->sessions <= 1 && !ensure_expert_cache(err)) ok = false;
        if (ok) {
            const size_t prefill_scratch =
                prefill_scratch_vram_bytes(prefill_rows_, streamed ? max_ctx_ : 0, kv_fp8_, native_trunk,
                                           q8_prefill_ && q8_supported_);
            const size_t expert_scratch =
                (size_t) std::max(kTopK, kGroupScratchBlobs) * m_->expert_slot_bytes_;
            halo::log::info("halo mistral5", "tensor-core scratch: x16 %.1f MiB, weight16 %.1f MiB",
                            (double) ((size_t) prefill_rows_ * kDenseHidden * 2) / 1048576.0,
                            (double) ((size_t) kDenseHidden * kH * 2) / 1048576.0);
            halo::log::info("halo mistral5",
                            "prefill block: %d rows (%s), group chunk %d entries, group scratch %d blobs, "
                            "borrowed prefill scratch %.1f MiB, expert scratch %.1f MiB",
                            prefill_rows_, rows_source.c_str(), kGroupEntries, kGroupScratchBlobs,
                            (double) prefill_scratch / 1048576.0, (double) expert_scratch / 1048576.0);
            const f8::CacheBytes cb = f8::cache_bytes(max_ctx_, kSparseLayers, draft_ ? 1 : 0);
            halo::log::info("halo mistral5", "KV cache: %s (%zu bytes target%s; fp8 target kv %zu + idx %zu bytes), "
                                            "indexer elastic floor %lld cells",
                            kv_fp8_ ? "fp8 528/132-byte reference rows" : "bf16 1024/256-byte rows",
                            kv_fp8_ ? cb.total_fp8_target_only() : cb.total_bf16_target_only(),
                            draft_ ? ", plus MTP" : "", cb.target_kv_fp8, cb.target_idx_fp8,
                            (long long) idx_floor_cells());
            if (streamed) {
                halo::log::info("halo mistral5",
                                "KV resident: %lld cells of each sparse layer in VRAM; %.2f GiB of target%s K/V "
                                "pinned in RAM; gather scratch %.2f MiB, borrowed stage up to %.2f MiB",
                                (long long) kv_resident_, (double) kv_host_bytes_ / 1073741824.0,
                                draft_ ? " and MTP" : "",
                                (double) hkv::scratch_bytes(kv_fp8_, draft_, kSparseTopK, kSparseHeadDim,
                                                            f8::kKvRowBytes, kMaxWindow, kMaxWindow) / 1048576.0,
                                (double) hkv::stage_bytes(max_ctx_, kv_fp8_, kSparseHeadDim, f8::kKvRowBytes) / 1048576.0);
            }
        }
        if (ok && topk_ws_ == nullptr) topk_ws_ = m_->shared.topk_ws;
        if (ok && topk_ws_ == nullptr) ok = false;
        if (!ok) {
            if (!alloc_err.empty()) {
                err = alloc_err;
                return false;
            }
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "mistral5: out of device memory for a session of " + std::to_string((long long) max_ctx_) + " cells (" +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB free); lower --max-context";
            return false;
        }
        // The start clears everything once: the marks are still zero, so every later reset clears only its rows.
        if (cudaMemsetAsync(pick_zero_, 0, sizeof(int32_t), stream_) != cudaSuccess ||
            !clear_state_gpu(max_ctx_, mtp_cells_) || cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "mistral5: clearing the session state failed";
            return false;
        }
        return true;
    }

    float last_restore_ms() const override { return restore_ms_; }

    Result decode_window(const model::DecodeRequest& r) override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        {
            std::string e;
            if (!m_->poll_pending_refills(e)) return fail(e);
        }
        const int T = r.n_tokens;
        if (T < 1 || T > max_window())
            return fail("mistral5: a window of " + std::to_string(T) + " rows (max " + std::to_string(max_window()) + ")");
        if (!r.tokens) return fail("mistral5: a decode window without tokens");
        if (r.pos < 0 || r.pos > max_ctx_ - T) return fail("mistral5: the window passes the context");
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        use_rows(decode_rows_);
        if (Result s = settle(r.pos); !s.ok()) return s;
        {
            std::string e;
            if (!ensure_indexer_cells(r.pos + T, e)) return fail(e);
        }
        const bool capture = T > 1;
        if (capture) {
            if (gdp_slots_ == nullptr || conv_slots_ == nullptr) return fail("mistral5: no state slots for a verify window");
            state_slot_base_ = 0;
        }
        hk::SamplerParams sp{};
        sp.greedy = true;
        if (r.sampling != nullptr) sp = *r.sampling;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 4096) history_len_ = 4096;
        if (history_len_ > 0) {
            const size_t need = (size_t) T * (size_t) history_len_;
            if (need > hist_cap_) {
                if (d_hist_) cudaFree(d_hist_);
                if (cudaMalloc((void**) &d_hist_, need * sizeof(int32_t)) != cudaSuccess) {
                    d_hist_ = nullptr;
                    hist_cap_ = 0;
                    return fail("mistral5: out of device memory for history");
                }
                hist_cap_ = need;
            }
        }
        if (std::string se; !reserve_wide_sampler(sp, se)) return fail(se);
        if (capture && !reserve_verify_slots()) return fail("mistral5: cannot preserve pending verification state");
        if (!forward_rows(r.tokens, r.pos, T, true, draft_, capture, nullptr, true)) return fail("mistral5: forward failed");
        last_sampling_ = sp;
        if (history_len_ > 0 &&
            cudaMemcpyAsync(d_hist_, r.history, (size_t) T * (size_t) history_len_ * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: history copy failed");
        hk::sample_tokens(logits_, T, kVocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_dev_, stream_);
        if (r.logits != nullptr) {
            if (cudaMemcpyAsync(r.logits, logits_ + (size_t) (T - 1) * kVocab, (size_t) kVocab * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("mistral5: logits copy failed");
        }
        if (cudaMemcpyAsync(h_picks_, pick_dev_, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("mistral5: sampling failed");
        if (restore_start_ && !read_restore_time()) return fail("mistral5: cannot time the decode restore");
        if (r.row_tokens != nullptr) std::copy(h_picks_, h_picks_ + T, r.row_tokens);
        if (r.next_token != nullptr) *r.next_token = h_picks_[T - 1];
        publish_window(r.pos, T);
        return {};
    }

    bool ensure_lm_workspace(int span_tokens, std::string& err) {
        const bool need_span = lm_span_cap_ < span_tokens;
        if (need_span) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                err = std::string("mistral5: layer-major sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (lm_streams_ != nullptr) {
                if (cudaFree(lm_streams_) != cudaSuccess) {
                    err = std::string("mistral5: layer-major stream free failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                lm_streams_ = nullptr;
                lm_span_cap_ = 0;
            }
        }
        const uint64_t span_bytes =
            need_span ? (uint64_t) span_tokens * 3 * (uint64_t) kH * sizeof(uint16_t) : 0;
        const uint64_t layer_bytes =
            lm_layer_buf_ == nullptr ? (uint64_t) kExperts * (uint64_t) m_->expert_slot_bytes_ : 0;
        if (span_bytes + layer_bytes == 0) return true;
        if (!m_->lease_expert_vram((int64_t) (span_bytes + layer_bytes), err)) return false;
        if (span_bytes > 0 &&
            cudaMalloc((void**) &lm_streams_, (size_t) span_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mistral5: layer-major span streams allocation failed";
            return false;
        }
        if (layer_bytes > 0 &&
            cudaMalloc((void**) &lm_layer_buf_, (size_t) layer_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (lm_streams_ != nullptr && span_bytes > 0) {
                (void) cudaFree(lm_streams_);
                lm_streams_ = nullptr;
            }
            err = "mistral5: layer-major expert buffer allocation failed";
            return false;
        }
        lm_layer_free_used_ = false;
        if (!lm_events_ready_) {
            if (cudaEventCreateWithFlags(&lm_layer_free_, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "mistral5: layer-major event allocation failed";
                return false;
            }
            for (int b = 0; b < 8; ++b) {
                if (cudaEventCreateWithFlags(&lm_chunk_done_[b], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "mistral5: layer-major chunk event allocation failed";
                    return false;
                }
            }
            lm_events_ready_ = true;
        }
        lm_span_cap_ = span_tokens;
        return true;
    }

    void release_lm_workspace() {
        lm_layer_ = -1;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) (void) cudaGetLastError();
        if (cudaStreamSynchronize(moe_stream_) != cudaSuccess) (void) cudaGetLastError();
        if (cudaStreamSynchronize(upload_stream_) != cudaSuccess) (void) cudaGetLastError();
        if (lm_streams_ != nullptr) {
            (void) cudaFree(lm_streams_);
            lm_streams_ = nullptr;
        }
        if (lm_layer_buf_ != nullptr) {
            (void) cudaFree(lm_layer_buf_);
            lm_layer_buf_ = nullptr;
        }
        lm_layer_free_used_ = false;
        lm_span_cap_ = 0;
    }

    static bool needs_wide_sampler(const hk::SamplerParams& sp) {
        return !sp.greedy && sp.temperature > 0.0f && hk::sampler_list_len(sp.top_k, kVocab) > hk::kSamplerNarrowMax;
    }

    bool reserve_wide_sampler(const hk::SamplerParams& sp, std::string& e) {
        if (needs_wide_sampler(sp) && !hk::sampler_wide_reserve(kVocab, stream_)) {
            e = "mistral5: out of device memory for the sampler";
            return false;
        }
        return true;
    }

    int prefill_batch_rows() const override {
        return layer_major_ || m_->sessions > kMaxRows ? 0 : std::min(prefill_rows_, kMaxPrefillRows);
    }

    bool prompt_history(const model::PrefillRequest& r, int64_t pos, int rows) {
        if (!draft_) return true;
        if (!mtp_enabled_) {
            mtp_history_valid_ = false;
            tail_cell_ = -1;
            return true;
        }
        const int64_t keep = (mtp_window_ > 0 ? mtp_cells_ : max_ctx_) + 64;
        return update_mtp_history(pos, rows, r.total_tokens - (pos - r.pos) - rows < keep);
    }

    Result prefill_batch(model::ModelSession* const* peers, const model::PrefillRequest* reqs, int n) override {
        if (!peers || !reqs || n < 2 || n > kMaxRows || peers[0] != this)
            return fail("mistral5: invalid prompt batch");
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        Session* ss[kMaxRows];
        int rows = 0;
        int64_t extent = 0;
        bool cold = false;
        const int cap = prefill_batch_rows();
        for (int i = 0; i < n; ++i) {
            auto* s = dynamic_cast<Session*>(peers[i]);
            if (!s || s->m_ != m_ || std::find(ss, ss + i, s) != ss + i)
                return fail("mistral5: prompt batch requires distinct sessions of one model");
            ss[i] = s;
            const auto& r = reqs[i];
            if (!r.tokens || r.n_tokens < 1 || r.n_tokens > cap - rows || r.pos < 0 || r.pos > s->max_ctx_ - r.n_tokens)
                return fail("mistral5: invalid prompt segment");
            rows += r.n_tokens;
            extent = std::max(extent, r.pos + r.n_tokens);
            cold |= r.pos == 0;
        }
        std::string e;
        if (!m_->finish_pending_refills(e)) return fail(e);
        if (cold) m_->release_resident_homes();
        for (int i = 0; i < n; ++i) {
            Session& s = *ss[i];
            const auto& r = reqs[i];
            if (r.pos == 0 && !s.reset_state()) return fail("mistral5: clearing the state failed");
            s.use_rows(s.decode_rows_);
            if (Result z = s.settle(r.pos); !z.ok()) return z;
            if (!s.ensure_indexer_cells(r.pos + r.n_tokens, e)) return fail(e);
            if (!s.wait_restore_on(stream_) || (&s != this &&
                (cudaEventRecord(s.decode_setup_done_, s.stream_) != cudaSuccess ||
                 cudaStreamWaitEvent(stream_, s.decode_setup_done_, 0) != cudaSuccess)))
                return fail("mistral5: prompt batch setup failed");
        }
        int block = 0;
        const int64_t stage_cells = kv_streamed() ? extent : 0;
        const int want_rows = prompt_block_rows(rows, stage_cells);
        if (!map_prompt_scratch(want_rows, stage_cells, block, e)) return fail(e);
        std::vector<int32_t> packed((size_t) rows);
        BatchSeg segments[kMaxRows];
        for (int first = 0, offset = 0; first < n;) {
            const int begin = first;
            int count = 0, used = 0;
            while (first < n && used < block) {
                const auto& r = reqs[first];
                const int take = std::min(block - used, r.n_tokens - offset);
                BatchSeg& part = segments[count++];
                part = {ss[first], r.tokens + offset, r.pos + offset, used, take};
                part.skip = !kv_fp8_ && (sparse_force_ == SparseForceMode::Bypass ||
                    (sparse_force_ == SparseForceMode::Auto && skip_sparse_selection(part.pos, take, kSparseTopK)));
                std::copy_n(part.tokens, take, packed.data() + used);
                used += take;
                offset += take;
                if (offset == r.n_tokens) { ++first; offset = 0; }
            }
            if (!forward_rows(packed.data(), 0, used, false, draft_, false, nullptr, false, nullptr, -1, -1, false,
                              {segments, (size_t) count})) return fail("mistral5: prompt batch forward failed");
            // History uses each owner's drafter and stream. Hand the one row arena back before its next use.
            const auto& arena = used > kMaxRows ? prefill_rows_layout_ : decode_rows_;
            for (int i = 0; draft_ && i < count; ++i) {
                const BatchSeg& part = segments[i];
                Session& s = *part.s;
                if (&s != this && (cudaEventRecord(batch_done_, stream_) != cudaSuccess ||
                                   cudaStreamWaitEvent(s.stream_, batch_done_, 0) != cudaSuccess))
                    return fail("mistral5: prompt history wait failed");
                s.tc_split_valid_ = false;
                s.use_rows(arena);
                s.input_rows_ += (size_t) part.row0 * kH;
                s.hid_ += (size_t) part.row0 * kH;
                const bool ok = s.prompt_history(reqs[begin + i], part.pos, part.rows);
                s.tc_split_valid_ = false;
                s.use_rows(s.decode_rows_);
                if (!ok || (&s != this && (cudaEventRecord(s.decode_setup_done_, s.stream_) != cudaSuccess ||
                                           cudaStreamWaitEvent(stream_, s.decode_setup_done_, 0) != cudaSuccess)))
                    return fail("mistral5: prompt history update failed");
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: prompt batch failed");
        }
        return {};
    }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        {
            std::string e;
            if (!m_->finish_pending_refills(e)) return fail(e);
        }
        if (r.pos < 0 || r.pos + r.n_tokens > max_ctx_) return fail("mistral5: the prompt passes the context");
        if (r.pos == 0) m_->release_resident_homes();
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (!prefill_mapped_) use_rows(decode_rows_);
        if (Result s = settle(r.pos); !s.ok()) return s;
        {
            std::string e;
            if (!ensure_indexer_cells(r.pos + r.n_tokens, e)) return fail(e);
        }
        int block_rows = 0;
        {
            std::string e;
            const int64_t stage_cells = kv_streamed() ? std::min(max_ctx_, r.pos + r.n_tokens) : 0;
            const int want_rows = prompt_block_rows(r.n_tokens, stage_cells);
            if (prefill_auto_rows_)
                halo::log::info("halo mistral5", "prefill prompt: %d tokens, block %d rows", r.n_tokens, want_rows);
            if (!map_prompt_scratch(want_rows, stage_cells, block_rows, e)) return fail(e);
        }
        const bool lm_wanted = !m_->native_experts && layer_major_ &&
                               r.n_tokens > 2 * block_rows;
        if (lm_wanted) {
            const int cap_tokens = std::min(r.n_tokens, kLayerMajorSpanTokens);
            std::string lm_err;
            if (ensure_lm_workspace(cap_tokens, lm_err)) {
                const size_t nlayers = m_->layers.size();
                for (int span_at = 0; span_at < r.n_tokens;) {
                    const int span_n = std::min(kLayerMajorSpanTokens, r.n_tokens - span_at);
                    const int64_t span_pos = r.pos + span_at;
                    {
                        std::string ie;
                        if (!ensure_indexer_cells(span_pos + span_n, ie)) return fail(ie);
                    }
                    for (size_t li = 0; li < nlayers; ++li) {
                        const LayerW& b = m_->layers[li];
                        if (b.ffn_kind == 2) {
                            if (lm_layer_free_used_ &&
                                cudaStreamWaitEvent(upload_stream_, lm_layer_free_, 0) != cudaSuccess)
                                return fail("mistral5: layer-major buffer wait failed");
                            lm_layer_ = b.moe_index;
                            std::fill(lm_loaded_, lm_loaded_ + kExperts, false);
                        }
                        const bool last_layer = li + 1 == nlayers;
                        for (int bo = 0; bo < span_n;) {
                            const int bn = std::min(block_rows, span_n - bo);
                            const int64_t bp = span_pos + bo;
                            std::string fe;
                            if (!ensure_indexer_cells(bp + bn, fe)) return fail(fe);
                            uint16_t* span_slice = lm_streams_ + (size_t) bo * 3 * (size_t) kH;
                            if (!forward_rows(r.tokens + span_at + bo, bp, bn, false, draft_ && last_layer, false,
                                              nullptr, false, span_slice, (int) li, (int) li + 1)) {
                                halo::log::error("halo mistral5",
                                                 "layer-major forward failed at layer %zu block off %d n %d: %s", li, bo,
                                                 bn, cudaGetErrorString(cudaGetLastError()));
                                return fail("mistral5: layer-major forward failed");
                            }
                            if (last_layer) {
                                if (draft_ && mtp_enabled_ && !stage_embeddings(r.tokens + span_at + bo, bn))
                                    return fail("mistral5: layer-major embedding restage failed");
                                if (!prompt_history(r, bp, bn)) return fail("mistral5: the drafter history failed");
                                if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                                    halo::log::error("halo mistral5",
                                                     "layer-major block sync failed at layer %zu off %d n %d: %s", li,
                                                     bo, bn, cudaGetErrorString(cudaGetLastError()));
                                    return fail("mistral5: the prompt block failed");
                                }
                                bo += bn;
                                if (r.progress) r.progress(span_at + bo);
                            } else {
                                bo += bn;
                            }
                        }
                        if (b.ffn_kind == 2) {
                            if (cudaEventRecord(lm_layer_free_, stream_) != cudaSuccess)
                                return fail("mistral5: layer-major free event failed");
                            lm_layer_free_used_ = true;
                        }
                        lm_layer_ = -1;
                    }
                    span_at += span_n;
                    if (span_at < r.n_tokens && r.stop && r.stop()) break;
                }
                return {};
            }
            halo::log::warn("halo mistral5", "layer-major prefill unavailable: %s", lm_err.c_str());
        }
        for (int at = 0; at < r.n_tokens;) {
            const int n = std::min(block_rows, r.n_tokens - at);
            const int64_t p = r.pos + at;
            std::string e;
            if (!ensure_indexer_cells(p + n, e)) return fail(e);
            if (!forward_rows(r.tokens + at, p, n, false, draft_, false)) return fail("mistral5: forward failed");
            if (!prompt_history(r, p, n)) return fail("mistral5: the drafter history failed");
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the prompt chunk failed");
            at += n;
            if (r.progress) r.progress(at);
            if (at < r.n_tokens && r.stop && r.stop()) break;
        }
        return {};
    }

    void end_prompt() override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        release_lm_workspace();
        std::string e;
        if (!unmap_prefill_scratch(e)) halo::log::warn("halo mistral5", "end_prompt: %s", e.c_str());
    }

    int max_window() const override {
        return draft_ ? std::clamp(spec_, 1, kMaxWindow) : 1;
    }
    void set_mtp_enabled(bool on) override {
        if (!draft_) return;
        mtp_drafting_ = on;
        if (on && mtp_history_valid_) mtp_enabled_ = true;
    }
    bool batch_cumulative_drafts() const override { return true; }
    bool cvec_loaded() const override { return m5k::cvec().loaded(); }
    void cvec_enable(bool on) override { m5k::cvec_set_enabled(on); }
    int batch_state_slots() const override { return draft_ ? verify_state_slots(spec_) : 0; }
    bool supports_short_read() const override { return true; }
    bool supports_periodic_checkpoints() const override { return true; }
    int64_t prefill_span_tokens() const override {
        return layer_major_ ? kLayerMajorSpanTokens : 0;
    }
    bool copy_drafts() const override { return max_window() > 1; }
    int batch_rows() const override { return kMaxRows; }

    Result decode_batch(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n) override {
        if (n == 1) return peers[0]->decode_window(reqs[0]);
        if (n < 2) return fail("mistral5: empty decode batch");
        if (n > kMaxRows) return fail("mistral5: a decode batch of " + std::to_string(n) + " sessions");
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        {
            std::string e;
            if (!m_->poll_pending_refills(e)) return fail(e);
        }
        Session* ss[kMaxRows];
        int rows = 0;
        int verify_rows = 0;
        int lead_idx = -1;
        for (int i = 0; i < n; ++i) {
            ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
            if (!ss[(size_t) i] || ss[(size_t) i]->m_.get() != m_.get())
                return fail("mistral5: a batch of sessions of another model");
            if (ss[(size_t) i] == this) lead_idx = i;
            const model::DecodeRequest& r = reqs[i];
            if (r.tokens == nullptr) return fail("mistral5: a decode window without tokens");
            if (r.n_tokens < 1 || r.n_tokens > ss[(size_t) i]->max_window())
                return fail("mistral5: a window of " + std::to_string(r.n_tokens) + " rows (max " +
                            std::to_string(ss[(size_t) i]->max_window()) + ")");
            if (r.pos < 0 || r.pos > ss[(size_t) i]->max_ctx_ - r.n_tokens)
                return fail("mistral5: the window passes the context");
            if (r.n_tokens > 1) verify_rows += r.n_tokens;
            rows += r.n_tokens;
        }
        if (lead_idx < 0) return fail("mistral5: the batch does not include this session");
        if (rows > kMaxRows) return fail("mistral5: a batch of " + std::to_string(rows) + " rows");
        if (verify_rows > batch_state_slots()) return fail("mistral5: the verify windows exceed the state slots");
        for (int i = 0; i < n; ++i) {
            Session& s = *ss[(size_t) i];
            if (s.max_ctx_ != max_ctx_ || s.kv_fp8_ != kv_fp8_ || s.kv_resident_ != kv_resident_ ||
                s.draft_ != draft_ || s.spec_ != spec_ || s.prefill_rows_ != prefill_rows_)
                return fail("mistral5: sessions in a decode batch have different configurations");
            for (int j = 0; j < i; ++j)
                if (ss[(size_t) j] == &s) return fail("mistral5: duplicate session in a decode batch");
        }
        int order[kMaxRows];
        order[0] = lead_idx;
        for (int i = 0, oi = 1; i < n; ++i)
            if (i != lead_idx) order[(size_t) oi++] = i;
        bool need_wide = false;
        for (int i = 0; i < n; ++i) {
            Session& s = *ss[(size_t) i];
            const model::DecodeRequest& r = reqs[i];
            hk::SamplerParams sp{};
            sp.greedy = true;
            if (r.sampling != nullptr) sp = *r.sampling;
            sp.logit_bias = s.bias_on_ ? s.d_bias_ : nullptr;
            s.last_sampling_ = sp;
            s.history_len_ = r.history != nullptr ? r.history_len : 0;
            if (s.history_len_ > 4096) s.history_len_ = 4096;
            if (s.history_len_ > 0) {
                const size_t need = (size_t) r.n_tokens * (size_t) s.history_len_;
                if (need > s.hist_cap_) {
                    if (s.d_hist_) cudaFree(s.d_hist_);
                    if (cudaMalloc((void**) &s.d_hist_, need * sizeof(int32_t)) != cudaSuccess) {
                        s.d_hist_ = nullptr;
                        s.hist_cap_ = 0;
                        return fail("mistral5: out of device memory for history");
                    }
                    s.hist_cap_ = need;
                }
            }
            need_wide |= needs_wide_sampler(sp);
        }
        if (need_wide && !hk::sampler_wide_reserve(kVocab, stream_))
            return fail("mistral5: out of device memory for the sampler");
        BatchSeg segs[kMaxRows];
        int row0 = 0;
        int capture_used = 0;
        for (int oi = 0; oi < n; ++oi) {
            const int i = order[(size_t) oi];
            Session& s = *ss[(size_t) i];
            const model::DecodeRequest& r = reqs[i];
            const int T = r.n_tokens;
            s.use_rows(s.decode_rows_);
            if (r.pos == 0 && !s.reset_state()) return fail("mistral5: clearing the state failed");
            if (Result z = s.settle(r.pos); !z.ok()) return z;
            {
                std::string e;
                if (!s.ensure_indexer_cells(r.pos + T, e)) return fail(e);
            }
            const bool capture = T > 1;
            if (capture) {
                s.state_slot_base_ = capture_used;
                capture_used += T;
            }
            segs[(size_t) oi].s = &s;
            segs[(size_t) oi].tokens = r.tokens;
            segs[(size_t) oi].pos = r.pos;
            segs[(size_t) oi].row0 = row0;
            segs[(size_t) oi].rows = T;
            segs[(size_t) oi].save_rows = capture;
            s.batch_logits_ = nullptr;
            s.batch_logits_rows_ = 0;
            s.batch_logits_gen_ = 0;
            row0 += T;
        }
        for (int i = 0; i < n; ++i) {
            Session& s = *ss[(size_t) i];
            if (&s == this) continue;
            const cudaError_t sync =
                cudaEventRecord(s.decode_setup_done_, s.stream_) == cudaSuccess
                    ? cudaStreamWaitEvent(stream_, s.decode_setup_done_, 0)
                    : cudaGetLastError();
            if (sync != cudaSuccess)
                return fail("mistral5: decode batch setup sync failed: " + std::string(cudaGetErrorString(sync)));
        }
        if (verify_rows && !reserve_verify_slots()) return fail("mistral5: cannot preserve pending verification state");
        if (!forward_rows_batch(segs, n, rows, true, draft_)) return fail("mistral5: batched forward failed");
        const uint64_t batch_logits_gen = m_->logits_generation.load(std::memory_order_acquire);
        const hk::SamplerParams* sampling[kMaxRows];
        for (int oi = 0; oi < n; ++oi) sampling[oi] = &segs[oi].s->last_sampling_;
        const bool sampled = rows == n && m5k::sample_independent_rows(logits_, rows, kVocab, sampling, pick_dev_, stream_);
        for (int oi = 0; oi < n; ++oi) {
            BatchSeg& sg = segs[(size_t) oi];
            Session& s = *sg.s;
            const model::DecodeRequest& r = reqs[order[(size_t) oi]];
            const int T = sg.rows;
            const float* seg_logits = logits_ + (size_t) sg.row0 * kVocab;
            if (&s != this) {
                if (draft_ && s.mtp_enabled_ && s.mtp_history_valid_ &&
                    (cudaMemcpyAsync(s.hid_, hid_ + (size_t) sg.row0 * kH, (size_t) T * kH * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                     cudaMemcpyAsync(s.input_rows_, input_rows_ + (size_t) sg.row0 * kH,
                                     (size_t) T * kH * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream_) !=
                         cudaSuccess))
                    return fail("mistral5: batched hidden copy failed");
            }
            if (s.history_len_ > 0 &&
                cudaMemcpyAsync(s.d_hist_, r.history, (size_t) T * (size_t) s.history_len_ * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("mistral5: history copy failed");
            if (!sampled)
                hk::sample_tokens(seg_logits, T, kVocab, s.history_len_ > 0 ? s.d_hist_ : nullptr, s.history_len_,
                                  s.last_sampling_, pick_dev_ + sg.row0, stream_);
            if (r.logits != nullptr &&
                cudaMemcpyAsync(r.logits, seg_logits + (size_t) (T - 1) * kVocab, (size_t) kVocab * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("mistral5: logits copy failed");
        }
        if (cudaMemcpyAsync(h_picks_, pick_dev_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost,
                            stream_) != cudaSuccess)
            return fail("mistral5: sampling copy failed");
        if (cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("mistral5: batched sampling failed: " + std::string(cudaGetErrorString(cudaGetLastError())));
        for (int oi = 0; oi < n; ++oi) {
            BatchSeg& sg = segs[(size_t) oi];
            Session& s = *sg.s;
            const model::DecodeRequest& r = reqs[order[(size_t) oi]];
            if (s.restore_start_ && !s.read_restore_time()) return fail("mistral5: cannot time the decode restore");
            const int32_t* picks = h_picks_ + sg.row0;
            if (r.row_tokens != nullptr) std::copy_n(picks, sg.rows, r.row_tokens);
            if (r.next_token != nullptr) *r.next_token = picks[sg.rows - 1];
            s.publish_window(r.pos, sg.rows);
            s.batch_logits_ = std::shared_ptr<const float>(logits_owner_, logits_ + (size_t) sg.row0 * kVocab);
            s.batch_logits_rows_ = sg.rows;
            s.batch_logits_gen_ = batch_logits_gen;
        }
        return {};
    }

    bool ensure_mtp_batch(std::string& err) {
        if (m_->mtp_batch.ready) return true;
        const int K = kMaxRows;
        auto& allocations = m_->shared.device;
        const size_t start = allocations.size();
        auto take = [&](size_t count, auto*& ptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, count * sizeof(*ptr)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            allocations.push_back(v);
            ptr = static_cast<std::decay_t<decltype(ptr)>>(v);
            return true;
        };
        auto& b = m_->mtp_batch;
        bool ok = take((size_t) K * kH, b.embed) && take((size_t) K * kH, b.h_in) &&
                  take((size_t) K * 2 * kH, b.cat) && take((size_t) K * kH, b.x) &&
                  take((size_t) K * kH, b.normed) && take((size_t) K * kH, b.normed_ffn) &&
                  take((size_t) K * kH, b.attn_out) && take((size_t) K * kH, b.res) &&
                  take((size_t) K * kH, b.shared) && take((size_t) K * kH, b.final_pre) &&
                  take((size_t) K * kH, b.chain0) && take((size_t) K * kH, b.chain1) &&
                  take((size_t) K * kH, b.hid_tmp) && take((size_t) K * 4096, b.q) &&
                  take((size_t) K * 4096, b.attn) && take((size_t) K * 256, b.k) &&
                  take((size_t) K * 256, b.v) && take((size_t) K * kH, b.idx_qin) &&
                  take((size_t) K * 512, b.idx_q) && take((size_t) K * kIdxDim, b.idx_kraw) &&
                  take((size_t) K * kIdxDim, b.idx_k) && take((size_t) K * kIdxHeads, b.idx_w) &&
                  take((size_t) K * kMoeHidden, b.a) && take((size_t) K * kMoeHidden, b.b) &&
                  take((size_t) K * kH, b.routed_in) &&
                  take((size_t) K * (size_t) m_->draft_rows, b.logits);
        if (!ok) {
            while (allocations.size() > start) {
                cudaFree(allocations.back());
                allocations.pop_back();
            }
            b = {};
            err = "mistral5: out of device memory for the batched drafter scratch";
            return false;
        }
        b.ready = true;
        return true;
    }

    Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                       const int* n, int count) override {
        if (!draft_ || !mtp_enabled_ || !mtp_drafting_ || !mtp_history_valid_ || max_window() < 2)
            return {model::Status::NotImplemented, "mistral5: the drafter is idle"};
        if (count <= 0) return fail("mistral5: empty draft batch");
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        if (count > kMaxRows) return fail("mistral5: a draft batch of " + std::to_string(count) + " sessions");
        Session* ss[kMaxRows];
        for (int i = 0; i < count; ++i) {
            ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
            if (!ss[(size_t) i] || ss[(size_t) i]->m_.get() != m_.get())
                return fail("mistral5: a draft batch of sessions of another model");
            for (int j = 0; j < i; ++j)
                if (ss[(size_t) j] == ss[(size_t) i]) return fail("mistral5: duplicate session in a draft batch");
            if (ss[(size_t) i]->max_ctx_ != max_ctx_ || ss[(size_t) i]->kv_fp8_ != kv_fp8_ ||
                ss[(size_t) i]->kv_resident_ != kv_resident_ || ss[(size_t) i]->draft_ != draft_ ||
                ss[(size_t) i]->spec_ != spec_ || ss[(size_t) i]->mtp_window_ != mtp_window_ ||
                ss[(size_t) i]->mtp_cells_ != mtp_cells_)
                return fail("mistral5: sessions in a draft batch have different configurations");
        }
        int n_use[kMaxRows];
        for (int i = 0; i < count; ++i) {
            Session& s = *ss[(size_t) i];
            if (Result r = s.settle(pos[i]); !r.ok()) return r;
            if (s.tail_cell_ != pos[i] - 1)
                return fail("mistral5: the drafter has no row before position " + std::to_string((long long) pos[i]));
            if (pos[i] < 1 || pos[i] > s.max_ctx_) return fail("mistral5: no room for a draft");
            int ni = std::clamp(n[i], 1, s.max_window() - 1);
            if (pos[i] + ni > s.max_ctx_) ni = (int) std::max<int64_t>(1, s.max_ctx_ - pos[i]);
            n_use[(size_t) i] = ni;
            const cudaError_t sync =
                cudaEventRecord(s.decode_setup_done_, s.stream_) == cudaSuccess
                    ? cudaStreamWaitEvent(stream_, s.decode_setup_done_, 0)
                    : cudaGetLastError();
            if (sync != cudaSuccess)
                return fail("mistral5: draft batch setup sync failed: " + std::string(cudaGetErrorString(sync)));
        }
        std::string serr;
        if (!ensure_mtp_batch(serr)) return fail(serr);
        use_rows(decode_rows_);
        const Model& m = *m_;
        const MtpW& d = m.mtp;
        using namespace kernels;
        auto& b = m_->mtp_batch;
        const cudaStream_t work = stream_;
        const int maxn = *std::max_element(n_use, n_use + count);
        int active[kMaxRows];
        for (int step = 0; step < maxn; ++step) {
            native_act_valid_ = false;
            int n_active = 0;
            for (int i = 0; i < count; ++i)
                if (step < n_use[(size_t) i]) active[n_active++] = i;
            const int S = n_active;
            if (S <= 0) break;
            if (step == 0) {
                int32_t toks[kMaxRows];
                for (int j = 0; j < S; ++j) toks[(size_t) j] = anchors[active[(size_t) j]];
                if (!stage_embeddings(toks, S)) return fail("mistral5: the drafter embedding failed");
                for (int j = 0; j < S; ++j) {
                    embed_row(input_rows_, j, kH, b.embed + (size_t) j * kH, work);
                    const Session& peer = *ss[(size_t) active[(size_t) j]];
                    if (cudaMemcpyAsync(b.h_in + (size_t) j * kH, peer.tail_, (size_t) kH * sizeof(float),
                                        cudaMemcpyDeviceToDevice, work) != cudaSuccess)
                        return fail("mistral5: the drafter hidden copy failed");
                }
            } else {
                const float* src_chain = ((step - 1) & 1) ? b.chain1 : b.chain0;
                int32_t row_ids[kMaxRows];
                for (int j = 0; j < S; ++j) {
                    const int si = active[(size_t) j];
                    Session& peer = *ss[(size_t) si];
                    if (cudaMemcpyAsync(b.h_in + (size_t) j * kH, src_chain + (size_t) si * kH,
                                        (size_t) kH * sizeof(float), cudaMemcpyDeviceToDevice, work) != cudaSuccess)
                        return fail("mistral5: the drafter chain copy failed");
                    if (cudaMemcpyAsync(&row_ids[(size_t) j],
                                        peer.mtp_lp_ + (size_t) (step - 1) * hk::kLogprobStride + 2,
                                        sizeof(int32_t), cudaMemcpyDeviceToHost, work) != cudaSuccess)
                        return fail("mistral5: the drafter token copy failed");
                }
                if (cudaStreamSynchronize(work) != cudaSuccess)
                    return fail("mistral5: the drafter token wait failed");
                for (int j = 0; j < S; ++j) {
                    const int32_t row = row_ids[(size_t) j];
                    if (row < 0 || row >= m.draft_rows) return fail("mistral5: draft row out of range");
                    const int32_t tok = m.draft_ids.empty() ? row : m.draft_ids[(size_t) row];
                    if ((unsigned) tok >= (unsigned) kVocab) return fail("mistral5: draft token out of range");
                    m.copy_embedding(tok, host_rows_ + (size_t) j * kH);
                }
                if (cudaMemcpyAsync(input_rows_, host_rows_, (size_t) S * kH * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, work) != cudaSuccess)
                    return fail("mistral5: the drafter embedding upload failed");
                for (int j = 0; j < S; ++j) {
                    embed_row(input_rows_ + (size_t) j * kH, 0, kH, b.embed + (size_t) j * kH, work);
                }
            }
            const size_t cat_q8_bytes = (size_t) S * (size_t) (2 * kH / 32) * kQ8_1BlockBytes;
            const bool fuse_cat_q8 = S <= 8 && native_act_ != nullptr && cat_q8_bytes <= native_act_bytes_;
            invalidate_tc_split(b.cat);
            embed_rmsnorm2_f32_rows(b.embed, b.h_in, kH, S, kEps, d.norm_e, d.norm_h, b.cat, work,
                                    fuse_cat_q8 ? native_act_ : nullptr);
            if (fuse_cat_q8)
                mark_native_q8(b.cat, 2 * kH, S);
            else
                native_act_valid_ = false;
            if (!proj(d.linear, b.cat, b.x, 2 * kH, kH, S)) return fail("mistral5: the drafter linear failed");
            const size_t norm_q8_bytes = (size_t) S * (size_t) (kH / 32) * kQ8_1BlockBytes;
            const bool fuse_norm_q8 = S <= 8 && native_act_ != nullptr && norm_q8_bytes <= native_act_bytes_;
            invalidate_tc_split(b.routed_in);
            rmsnorm_rows(b.x, d.shortcut_norm, kH, S, kEps, b.routed_in, work,
                         fuse_norm_q8 ? native_act_ : nullptr);
            if (fuse_norm_q8)
                mark_native_q8(b.routed_in, kH, S);
            else
                native_act_valid_ = false;
            const uint16_t* routed_w[2] = {d.gate, d.down};
            float* routed_y[2] = {router_logits_, moe_latent_in_};
            const int routed_out[2] = {kExperts, kMoeLatent};
            if (!proj_batch(routed_w, routed_y, routed_out, 2, b.routed_in, kH, S))
                return fail("mistral5: the drafter routed projections failed");
            router_topk(router_logits_, d.router_bias, S, kExperts, kTopK, router_ids_dev_, expert_w_dev_, work);
            if (cudaMemcpyAsync(router_ids_host_, router_ids_dev_, (size_t) S * kTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, work) != cudaSuccess)
                return fail("mistral5: the drafter router copy failed");
            invalidate_tc_split(b.normed);
            rmsnorm_rows(b.x, d.attn_norm, kH, S, kEps, b.normed, work,
                         fuse_norm_q8 ? native_act_ : nullptr);
            if (fuse_norm_q8)
                mark_native_q8(b.normed, kH, S);
            else
                native_act_valid_ = false;
            const uint16_t* draft_w[5] = {d.wq, d.wk, d.wv, d.idx_wk, d.idx_wproj};
            float* draft_y[5] = {b.q, b.k, b.v, b.idx_kraw, b.idx_w};
            const int draft_out[5] = {4096, 256, 256, kIdxDim, kIdxHeads};
            if (!proj_batch(draft_w, draft_y, draft_out, 5, b.normed, kH, S))
                return fail("mistral5: the drafter projections failed");
            const size_t idx_q8_bytes = (size_t) S * (size_t) (kH / 32) * kQ8_1BlockBytes;
            const bool fuse_idx_q8 = S <= 8 && native_act_ != nullptr && idx_q8_bytes <= native_act_bytes_;
            invalidate_tc_split(b.idx_qin);
            layernorm_rows(b.normed, d.idx_qin_w, d.idx_qin_b, kH, S, kIdxEps, b.idx_qin, work,
                           fuse_idx_q8 ? native_act_ : nullptr);
            if (fuse_idx_q8)
                mark_native_q8(b.idx_qin, kH, S);
            else
                native_act_valid_ = false;
            if (!proj(d.idx_wqb, b.idx_qin, b.idx_q, kH, 512, S))
                return fail("mistral5: the drafter indexer q failed");
            for (int j = 0; j < S; ++j) {
                Session& peer = *ss[(size_t) active[(size_t) j]];
                const int64_t cell = pos[active[(size_t) j]] - 1 + step;
                if (cell < 0 || cell >= max_ctx_) return fail("mistral5: the drafter cell is outside the context");
                const int slot = peer.mtp_slot(cell);
                peer.dirty_drafter_.raise((int64_t) slot + 1);
                if (!peer.mtp_ringed()) peer.reuse_state_.mark_drafter_rows(cell);
                const float* kj = b.k + (size_t) j * 256;
                const float* vj = b.v + (size_t) j * 256;
                if (peer.mtp_streamed() && cell >= kv_resident_)
                    store_sparse_kv(peer.mtp_host_k_, peer.mtp_host_v_, (int) (cell - kv_resident_), kj, vj,
                                    kSparseHeadDim, work);
                else {
                    const int at = peer.mtp_streamed() ? (int) cell : slot;
                    store_sparse_kv(peer.mtp_kv_cache_, peer.mtp_dev_v(), at, kj, vj, kSparseHeadDim, work);
                }
                const float* kraw = b.idx_kraw + (size_t) j * kIdxDim;
                if (kv_fp8_) {
                    store_indexer_k_norm_fp8(kraw, d.idx_kn_w, d.idx_kn_b, kIdxEps, f8::kIndexerAmaxFloor,
                                             peer.mtp_ik_cache_fp8_ + (size_t) slot * f8::kIndexerRowBytes, work);
                } else {
                    layernorm_vec(kraw, d.idx_kn_w, d.idx_kn_b, kIdxDim, kIdxEps,
                                  b.idx_k + (size_t) j * kIdxDim, work);
                    store_indexer_k(peer.mtp_ik_cache_, slot, b.idx_k + (size_t) j * kIdxDim, kIdxDim, work);
                }
                const float* qj = b.idx_q + (size_t) j * 512;
                const float* wj = b.idx_w + (size_t) j * kIdxHeads;
                const int n_pos_all = (int) cell + 1;
                const int start = peer.mtp_window_ > 0 && n_pos_all > (int) peer.mtp_window_
                                      ? n_pos_all - (int) peer.mtp_window_
                                      : 0;
                const int n_pos = n_pos_all - start;
                if (kv_fp8_)
                    quantize_indexer_q_fp8(qj, wj, 1, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor, idx_q8_, idx_w8_,
                                           work);
                const auto segment = [&](int off, int len, float* out) {
                    if (len <= 0) return;
                    if (kv_fp8_)
                        indexer_scores_fp8(idx_q8_, idx_w8_,
                                           peer.mtp_ik_cache_fp8_ + (size_t) off * f8::kIndexerRowBytes, len,
                                           kIdxHeads, kIdxDim, out, work);
                    else
                        indexer_scores(qj, wj, kIdxScale, peer.mtp_ik_cache_ + (size_t) off * kIdxDim, len,
                                       kIdxHeads, kIdxDim, out, work);
                };
                if (!peer.mtp_ringed()) {
                    segment(start, n_pos, scores_);
                } else {
                    const int slot_start = start % (int) peer.mtp_cells_;
                    const int first = std::min(n_pos, (int) peer.mtp_cells_ - slot_start);
                    segment(slot_start, first, scores_);
                    segment(0, n_pos - first, scores_ + first);
                }
                if (use_topk_workspace(1, n_pos))
                    indexer_topk_ws_host(scores_, 1, n_pos, n_pos, 0, kSparseTopK, idx_dev_, topk_ws_, work);
                else
                    indexer_topk(scores_, 1, 0, n_pos, 0, kSparseTopK, idx_dev_, work);
                const int nk = std::min(kSparseTopK, n_pos);
                const int cache_off = peer.mtp_ringed() ? 0 : start;
                if (peer.mtp_ringed())
                    indexer_add_mod(idx_dev_, nk, start % (int) peer.mtp_cells_, (int) peer.mtp_cells_, work);
                float* arow = b.attn + (size_t) j * 4096;
                if (peer.mtp_streamed()) {
                    gather_kv_rows_bf16_split(peer.mtp_kv_cache_, peer.mtp_dev_v(), peer.mtp_host_k_,
                                              peer.mtp_host_v_, (int) kv_resident_, idx_dev_, nk, kv_scratch_k_,
                                              kv_scratch_v_, work);
                    sparse_attn(b.q + (size_t) j * 4096, kv_scratch_k_, kv_scratch_v_, nullptr, nk, 1, kSparseHeads,
                                kSparseHeadDim, 1.0f / 16.0f, arow, work, 0, attn_split_out_);
                } else {
                    const uint16_t* kbase = peer.mtp_kv_cache_ + (size_t) cache_off * kSparseHeadDim;
                    const uint16_t* vbase = peer.mtp_dev_v() + (size_t) cache_off * kSparseHeadDim;
                    sparse_attn(b.q + (size_t) j * 4096, kbase, vbase, idx_dev_, nk, 1, kSparseHeads, kSparseHeadDim,
                                1.0f / 16.0f, arow, work, 0, attn_split_out_);
                }
            }
            if (!proj(d.wo, b.attn, b.attn_out, 4096, kH, S)) return fail("mistral5: the drafter wo failed");
            residual_add(b.x, b.attn_out, S * kH, b.res, work);
            invalidate_tc_split(b.normed_ffn);
            rmsnorm_rows(b.res, d.ffn_norm, kH, S, kEps, b.normed_ffn, work);
            if (m_->mx_scales.find(d.shared_w1) == m_->mx_scales.end()) {
                invalidate_tc_split(b.b);
                dec_proj_relu2(d.shared_w1, b.normed_ffn, b.b, kH, kMoeHidden, S, work);
            } else {
                if (!proj(d.shared_w1, b.normed_ffn, b.a, kH, kMoeHidden, S))
                    return fail("mistral5: the drafter shared w1 failed");
                invalidate_tc_split(b.b);
                clamped_relu2(b.a, S * kMoeHidden, b.b, work);
            }
            if (!proj(d.shared_w2, b.b, b.shared, kMoeHidden, kH, S))
                return fail("mistral5: the drafter shared w2 failed");
            if (cudaEventRecord(router_event_, work) != cudaSuccess ||
                cudaEventSynchronize(router_event_) != cudaSuccess)
                return fail("mistral5: the drafter router wait failed");
            const int mtp_capacity = layer_slots(kMtpLayer);
            if (!run_grouped_moe(kMtpLayer, S, mtp_capacity, PcieWindow::Verify))
                return fail("mistral5: the drafter routed experts failed");
            invalidate_tc_split(latent_);
            rmsnorm_rows(moe_latent_out_, d.rnorm, kMoeLatent, S, kEps, latent_, work);
            dec_proj(d.up, latent_, b.attn_out, kMoeLatent, kH, S, work);
            hk::add_inplace(b.shared, b.attn_out, S * kH, work);
            residual_add(b.res, b.shared, S * kH, b.final_pre, work);
            invalidate_tc_split(b.hid_tmp);
            rmsnorm_rows(b.final_pre, d.norm, kH, S, kEps, b.hid_tmp, work);
            draft_head_proj(b.hid_tmp, b.logits, S);
            float* dst_chain = (step & 1) ? b.chain1 : b.chain0;
            for (int j = 0; j < S; ++j) {
                Session& peer = *ss[(size_t) active[(size_t) j]];
                hk::row_logprobs(b.logits + (size_t) j * (size_t) m.draft_rows, 1, (int) m.draft_rows, pick_zero_, 1,
                                 peer.mtp_lp_ + (size_t) step * hk::kLogprobStride, peer.mtp_lp_scratch_, work);
                if (step + 1 < maxn &&
                    cudaMemcpyAsync(dst_chain + (size_t) active[(size_t) j] * kH,
                                    b.hid_tmp + (size_t) j * kH, (size_t) kH * sizeof(float),
                                    cudaMemcpyDeviceToDevice, work) != cudaSuccess)
                    return fail("mistral5: the drafter chain save failed");
            }
        }
        for (int i = 0; i < count; ++i) {
            ss[(size_t) i]->tail_cell_ = -1;
            ss[(size_t) i]->n_draft_ = n_use[(size_t) i];
        }
        if (cudaEventRecord(batch_done_, work) != cudaSuccess) return fail("mistral5: the draft batch event failed");
        for (int i = 0; i < count; ++i)
            if (ss[(size_t) i] != this &&
                cudaStreamWaitEvent(ss[(size_t) i]->stream_, batch_done_, 0) != cudaSuccess)
                return fail("mistral5: the draft batch join failed");
        return {};
    }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        if (!draft_ || !mtp_enabled_ || !mtp_drafting_ || !mtp_history_valid_ || max_window() < 2)
            return {model::Status::NotImplemented, "mistral5: the drafter is idle"};
        use_rows(decode_rows_);
        if (Result s = settle(pos); !s.ok()) return s;
        if (tail_cell_ != pos - 1) return fail("mistral5: the drafter has no row before position " + std::to_string((long long) pos));
        if (pos < 1 || pos > max_ctx_) return fail("mistral5: no room for a draft");
        n = std::clamp(n, 1, max_window() - 1);
        if (pos + n > max_ctx_) n = (int) std::max<int64_t>(1, max_ctx_ - pos);
        if (mtp_graph_eligible(n, pos)) {
            const int64_t deepest = pos + n - 1;
            const bool small_topk = !use_topk_workspace(1, mtp_window_ > 0 ? std::min(deepest, mtp_window_) : deepest);
            cudaGraphExec_t& mtp_graph = (small_topk ? mtp_graphs_small_ : mtp_graphs_)[n];
            if (mtp_graph == nullptr) (void) capture_mtp_graph(n, pos, small_topk);
            if (mtp_graph != nullptr) {
                if ((unsigned) anchor >= (unsigned) kVocab) return fail("mistral5: draft anchor token out of range");
                m_->copy_embedding(anchor, mtp_host_row_);
                if (cudaMemcpyAsync(input_rows_, mtp_host_row_, (size_t) kH * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                    stream_) != cudaSuccess)
                    return fail("mistral5: draft anchor embedding copy failed");
                *pos_pin_ = (int32_t) (pos - 1);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (cudaMemcpyAsync(pos_dev_, pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                    cudaSuccess)
                    return fail("mistral5: draft position copy failed");
                dirty_drafter_.raise(mtp_cells_);
                if (!mtp_ringed()) reuse_state_.mark_drafter_rows(pos - 1);
                if (!upload_dev_res(kMtpLayer, 1)) return fail("mistral5: draft expert pointer upload failed");
                const cudaError_t le = cudaGraphLaunch(mtp_graph, stream_);
                if (le != cudaSuccess) {
                    mtp_graph_poisoned_ = true;
                    return fail(std::string("mistral5: MTP graph launch failed: ") + cudaGetErrorString(le));
                }
                std::atomic<bool> cancel{false};
                std::string svc_err;
                if (!serve_dev_moe_repeats(1, kMtpLayer, n, mtp_svc_ids_, mtp_svc_kind_, &cancel, svc_err))
                    return fail("mistral5: device-planned MTP MoE tail failed: " + svc_err);
                if (!apply_dev_moe_stats(kMtpLayer, 1, n * kTopK, mtp_svc_ids_, mtp_svc_kind_))
                    return fail("mistral5: draft expert stats update failed");
                tail_cell_ = -1;
                n_draft_ = n;
                return {};
            }
        }
        if (dev_tail_mtp_eligible() && !upload_dev_res(kMtpLayer, 1))
            return fail("mistral5: draft expert pointer upload failed");
        for (int k = 0; k < n; ++k) {
            float* out = (k & 1) ? mtp_chain1_ : mtp_chain0_;
            const float* in = k == 0 ? tail_ : ((k & 1) ? mtp_chain0_ : mtp_chain1_);
            int32_t token = anchor;
            if (k > 0) {
                int32_t row = -1;
                if (cudaMemcpyAsync(&row, mtp_lp_ + (size_t) (k - 1) * hk::kLogprobStride + 2, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                    cudaStreamSynchronize(stream_) != cudaSuccess)
                    return fail("mistral5: the drafter token read failed");
                if (row < 0 || row >= m_->draft_rows) return fail("mistral5: draft row out of range");
                token = m_->draft_ids.empty() ? row : m_->draft_ids[(size_t) row];
            }
            float* lp = mtp_lp_ + (size_t) k * hk::kLogprobStride;
            if (!mtp_step(token, in, pos - 1 + k, out, lp)) return fail("mistral5: the drafter failed");
        }
        tail_cell_ = -1;   // cell pos - 1 holds the right pair now
        n_draft_ = n;
        return {};
    }

    Result draft_end(int32_t* ids, float* conf, int max_n, int& n) override {
        if (!draft_) return {model::Status::NotImplemented, "mistral5: no drafter is loaded"};
        n = std::min(n_draft_, max_n);
        float h[kMaxWindow * hk::kLogprobStride];
        if (cudaMemcpyAsync(h, mtp_lp_, (size_t) n_draft_ * hk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("mistral5: the drafter failed");
        if (restore_start_ && !read_restore_time()) return fail("mistral5: cannot time the draft restore");
        for (int k = 0; k < n; ++k) {
            const float* row = h + (size_t) k * hk::kLogprobStride;
            int32_t id;
            std::memcpy(&id, row + 2, sizeof id);
            if (id < 0 || id >= m_->draft_rows) return fail("mistral5: draft row out of range");
            ids[k] = m_->draft_ids.empty() ? id : m_->draft_ids[(size_t) id];
            conf[k] = std::exp(row[3]);
        }
        return {};
    }

    Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        if (d_bias_ == nullptr && cudaMalloc((void**) &d_bias_, (size_t) kVocab * sizeof(float)) != cudaSuccess)
            return fail("mistral5: out of device memory for the logit bias");
        if (cudaMemcpyAsync(d_bias_, bias, (size_t) kVocab * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: logit bias copy failed");
        return {};
    }
    const float* logits_for_rows(int row0, int n) const {
        const BatchLogitsView view{batch_logits_.get(), batch_logits_rows_, batch_logits_gen_};
        return view.resolve(logits_, kMaxRows, row0, n, kVocab,
                            m_->logits_generation.load(std::memory_order_acquire));
    }

    Result resample_row(int row, const float* bias, int32_t& token) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (row < 0 || row >= kMaxRows) return fail("mistral5: row out of range");
        const float* row_logits = logits_for_rows(row, 1);
        if (row_logits == nullptr) return fail("mistral5: logits row is no longer available");
        if (d_mask_ == nullptr && cudaMalloc((void**) &d_mask_, (size_t) kVocab * sizeof(float)) != cudaSuccess)
            return fail("mistral5: out of device memory for the mask");
        if (cudaMemcpyAsync(d_mask_, bias, (size_t) kVocab * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: mask copy failed");
        hk::SamplerParams sp = last_sampling_;
        sp.logit_bias = d_mask_;
        sp.counter += (uint64_t) row;
        sp.n_drawn = 0;
        const int32_t* hist = history_len_ > 0 ? d_hist_ + (size_t) row * (size_t) history_len_ : nullptr;
        if (std::string se; !reserve_wide_sampler(sp, se)) return fail(se);
        hk::sample_tokens(row_logits, 1, kVocab, hist, history_len_, sp, pick_dev_, stream_);
        int32_t pick = -1;
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(&pick, pick_dev_, sizeof pick, cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("mistral5: resample failed");
        token = pick;
        return {};
    }
    Result copy_logits(int row, float* out) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (row < 0 || row >= kMaxRows) return fail("mistral5: row out of range");
        const float* row_logits = logits_for_rows(row, 1);
        if (row_logits == nullptr) return fail("mistral5: logits row is no longer available");
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(out, row_logits, (size_t) kVocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("mistral5: logits copy failed");
        return {};
    }
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (n <= 0 || row0 < 0 || row0 + n > kMaxRows) return fail("mistral5: rows out of range");
        if (top < 0 || top > hk::kLogprobMaxTop) return fail("mistral5: top out of range");
        if (top == 0) return {};
        const float* logits = logits_for_rows(row0, n);
        if (logits == nullptr) return fail("mistral5: logits rows are no longer available");
        if (lp_buf_ == nullptr) {
            const size_t scratch = hk::row_logprobs_scratch_floats(kMaxRows, kVocab);
            if (cudaMalloc((void**) &lp_buf_, (scratch + (size_t) kMaxRows * hk::kLogprobStride) * sizeof(float)) != cudaSuccess)
                return fail("mistral5: out of device memory for logprobs");
            if (cudaMalloc((void**) &lp_picks_, (size_t) kMaxRows * sizeof(int32_t)) != cudaSuccess)
                return fail("mistral5: out of device memory for logprobs");
            lp_scratch_ = scratch;
        }
        float* d_out = lp_buf_ + lp_scratch_;
        if (cudaMemcpyAsync(lp_picks_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: logprobs picks copy failed");
        hk::row_logprobs(logits, n, kVocab, lp_picks_, top, d_out, lp_buf_, stream_);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * hk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                            stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("mistral5: logprobs kernel failed");
        return {};
    }
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                        model::ImageGrid& grid) override {
        if (!m_->vision) return fail("mistral5: started without --vision");
        int nx = 0, ny = 0;
        std::string e;
        if (!m_->vision->encode_image(data, bytes, rows, n_rows, nx, ny, e)) return fail("mistral5: " + e);
        grid = {nx, ny};
        return {};
    }
    bool images_spread() const override { return true; }
    Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override {
        (void) patches; (void) w; (void) h; (void) rows;
        return {model::Status::NotImplemented, "mistral5: reads no video"};
    }
    void images_done() override {
        if (m_->vision) m_->vision->release_workspace();
    }
    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        (void) grid;
        if (n_rows < 0 || pos < 0 || pos + n_rows > max_ctx_) return fail("mistral5: the image passes the context");
        if (pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (!prefill_mapped_) use_rows(decode_rows_);
        if (Result s = settle(pos); !s.ok()) return s;
        int block_rows = 0;
        {
            std::string e;
            const int64_t stage_cells = kv_streamed() ? std::min(max_ctx_, pos + n_rows) : 0;
            const int want_rows = prompt_block_rows(n_rows, stage_cells);
            if (!map_prompt_scratch(want_rows, stage_cells, block_rows, e)) return fail(e);
        }
        for (int at = 0; at < n_rows;) {
            const int n = std::min(block_rows, n_rows - at);
            const int64_t p = pos + at;
            const float* emb_rows = rows + (size_t) at * kH;
            std::string e;
            if (!ensure_indexer_cells(p + n, e)) return fail(e);
            if (!forward_rows(nullptr, p, n, false, draft_, false, emb_rows)) return fail("mistral5: forward failed");
            if (draft_ && mtp_enabled_ && !update_mtp_history_embed(emb_rows, p, n))
                return fail("mistral5: the drafter history failed");
            if (draft_ && !mtp_enabled_) {
                mtp_history_valid_ = false;
                tail_cell_ = -1;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the image chunk failed");
            at += n;
        }
        return {};
    }
    std::string vision_media_words() const override {
        // 55x55 merged tokens plus 55 row breaks for the largest 1540x1540 picture; no video
        return "media_max_tokens=3080 media_max_frames=0";
    }
    size_t running_bytes() const override {
        return 16 + (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4 + (size_t) kGdpLayers * 3 * kConvCh * 4 +
               (size_t) kH * 4;
    }
    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (save) {
            if (Result r = settle(pos); !r.ok()) return r;
            const int64_t head[2] = {pos, tail_cell_};
            s.head.assign((const uint8_t*) head, (const uint8_t*) head + sizeof head);
        } else {
            s.head.assign(16, 0);
        }
        if (!ensure_target_state()) return fail("mistral5: cannot order the running state restore");
        s.regions.clear();
        s.regions.push_back({gdp_state_, (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4});
        s.regions.push_back({conv_state_, (size_t) kGdpLayers * 3 * kConvCh * 4});
        s.regions.push_back({tail_, (size_t) kH * 4});
        s.stream = stream_;
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (!ensure_target_state()) return fail("mistral5: cannot order the running state restore");
        int64_t h[2];
        std::memcpy(h, head, sizeof h);
        if (h[0] != pos) return fail("mistral5: restoring the state failed: its head does not match the position");
        tail_cell_ = h[1];
        pend_T_ = 0;
        saved_verify_.reset();
        return {};
    }
    Result set_low_memory(bool low, int64_t& expert_slots) override {
        if (!m_->vram_elastic || !m_->expert_cache.segmented())
            return fail("mistral5: SLEEP/WAKE needs an elastic expert cache (--vram-elastic)");
        return resize_expert_cache(low ? 1024 : m_->vram_reserve_mib, expert_slots);
    }
    Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        if (!m_->vram_elastic || !m_->expert_cache.segmented())
            return fail("mistral5: VRAM needs an engine started with --vram-elastic");
        return resize_expert_cache(mib < 0 ? m_->vram_reserve_mib : mib, expert_slots);
    }
    ExpertCounts expert_counts() const override {
        ExpertCounts c;
        c.lookups = lookups_;
        c.hits = hits_;
        c.offloaded = offloaded_;
        c.files = m_->expert_source.file_reads();
        return c;
    }
    Result probe_env(halo::program::ProbeEnv& env) override {
        env.ram_blob = [this](int64_t layer, int64_t expert) {
            return m_->expert_source.resident_blob(layer, expert);
        };
        env.n_layers = m_->planned_cache_layers;
        env.n_expert = kExperts;
        env.top_k = kTopK;
        env.blob_bytes = (size_t) m_->expert_slot_bytes_;
        env.blob_format = m_->native_experts ? "native_iq" : "mxfp4";
        const bool usable = m_->cpu_pool && m_->cpu_pool->usable();
        env.host_workers = usable ? m_->cpu_pool->workers() : 0;
        env.host_active_workers = usable ? m_->cpu_pool->active_workers() : 0;
        env.set_host_workers = [this](int workers) {
            if (!m_->cpu_pool || !m_->cpu_pool->usable()) return 0;
            m_->cpu_pool->set_active_workers(workers);
            return m_->cpu_pool->active_workers();
        };
        if (usable && !m_->native_experts) {
            env.cpu_expert_median_us = [this](int entries, const uint8_t* const* blobs, size_t n_blobs) {
                return cpu_mxfp4_probe_us(*m_->cpu_pool, blobs, n_blobs, entries);
            };
        }
        const auto topo = halo::platform::detect_cpu_topology(true, halo::platform::CpuAffinity::All);
        env.p_cores = topo.p_cores;
        env.e_cores = topo.e_cores;
        env.host_hybrid = topo.is_hybrid;
        return {};
    }
    Result probe_adapt(const std::string& cmd, std::string& reply) override {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        const auto t0 = std::chrono::steady_clock::now();
        int every = m_->adapt_every;
        int swaps_n = m_->adapt_swaps;
        float decay = m_->adapt_decay;
        std::string pfile;
        std::istringstream kvs(cmd.substr(11));
        for (std::string kv; kvs >> kv;) {
            const size_t eq = kv.find('=');
            const std::string key = eq == std::string::npos ? kv : kv.substr(0, eq);
            const std::string val = eq == std::string::npos ? std::string() : kv.substr(eq + 1);
            if (key == "every" && !val.empty()) every = std::atoi(val.c_str());
            else if (key == "swaps" && !val.empty()) swaps_n = std::atoi(val.c_str());
            else if (key == "decay" && !val.empty()) decay = (float) std::atof(val.c_str());
            else if (key == "profile" && !val.empty()) pfile = val;
            else return fail("PROBE adapt: bad setting " + kv);
        }
        if (every < 1 || swaps_n < 1 || !(decay > 0.0f && decay < 1.0f))
            return fail("PROBE adapt: every and swaps must be at least 1, decay between 0 and 1");
        if (!m_->cache_ready || !m_->expert_cache.valid() || !m_->adapt_enabled())
            return fail("PROBE adapt: needs the adaptive tier on the main card (--adapt-every and --adapt-swaps above 0)");
        if (!m_->initial_placement_ready) {
            m_->initial_placement.clear();
            m_->initial_slot_order.clear();
            for (size_t s = 0; s < m_->slot_expert.size(); ++s) {
                const int32_t l = m_->slot_layer[s], e = m_->slot_expert[s];
                if (l < 0 || e < 0 || e >= kExperts) continue;
                if (!m_->expert_cache.slot_backed((int32_t) s)) continue;
                if (m_->expert_cache.slot_of(l, e) != (int32_t) s) continue;
                m_->initial_placement.push_back({(int32_t) s, l, e});
                m_->initial_slot_order.push_back((int32_t) s);
            }
            m_->initial_placement_ready = true;
        }
        if (m_->initial_placement.empty()) return fail("PROBE adapt: no expert placement to restore");
        std::vector<Model::PlacementSlot> targets = m_->initial_placement;
        std::sort(targets.begin(), targets.end(),
                  [](const Model::PlacementSlot& a, const Model::PlacementSlot& b) { return a.slot < b.slot; });
        if (!pfile.empty()) {
            std::vector<std::pair<int32_t, int32_t>> ranked;
            int64_t slots = 0;
            std::string e;
            if (!core::read_expert_profile(core::FileRange(pfile), m_->planned_cache_layers, kExperts, ranked, slots, e))
                return fail("PROBE adapt: " + e);
            if (ranked.size() < targets.size())
                return fail("PROBE adapt: the profile ranks fewer experts than the cache slots");
            if (m_->initial_slot_order.size() != targets.size())
                return fail("PROBE adapt: the initial slot order does not match the cache slots");
            for (size_t i = 0; i < targets.size(); ++i) {
                const int32_t l = ranked[i].first, e = ranked[i].second;
                if (l < 0 || l >= m_->planned_cache_layers || e < 0 || e >= kExperts)
                    return fail("PROBE adapt: the profile has an invalid layer or expert");
                targets[i].slot = m_->initial_slot_order[i];
                targets[i].layer = l;
                targets[i].expert = e;
            }
        }
        std::string fe;
        if (!m_->finish_pending_refills(fe)) return fail(fe);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            const std::string e = cudaGetErrorString(cudaGetLastError());
            return fail("PROBE adapt: " + e);
        }
        const size_t n_slots = m_->slot_expert.size();
        std::vector<int32_t> target_l(n_slots, -1), target_e(n_slots, -1);
        for (const auto& t : targets) {
            if (t.slot < 0 || (size_t) t.slot >= n_slots || !m_->expert_cache.slot_backed(t.slot))
                return fail("PROBE adapt: a target slot is not backed");
            target_l[(size_t) t.slot] = t.layer;
            target_e[(size_t) t.slot] = t.expert;
        }
        int moved = 0, kept = 0;
        for (size_t s = 0; s < n_slots; ++s) {
            if (!m_->expert_cache.slot_backed((int32_t) s)) continue;
            const int32_t want_l = target_l[s], want_e = target_e[s];
            const int32_t cur_l = m_->slot_layer[s], cur_e = m_->slot_expert[s];
            if (want_e >= 0 && cur_l == want_l && cur_e == want_e) {
                ++kept;
                continue;
            }
            if (cur_l >= 0 && cur_e >= 0 && cur_e < kExperts && m_->expert_cache.slot_of(cur_l, cur_e) == (int32_t) s)
                m_->expert_cache.evict(cur_l, cur_e);
            if (want_e < 0) {
                m_->slot_expert[s] = -1;
                m_->slot_layer[s] = -1;
                continue;
            }
            const uint8_t* src = m_->expert_source.blob(want_l, want_e);
            uint8_t* dst = m_->expert_cache.device_slot((int32_t) s);
            if (src == nullptr || dst == nullptr) return fail("PROBE adapt: an expert has no readable blob");
            if (cudaMemcpy(dst, src, (size_t) m_->expert_blob_bytes(want_l), cudaMemcpyHostToDevice) != cudaSuccess) {
                const std::string e = cudaGetErrorString(cudaGetLastError());
                return fail("PROBE adapt: " + e);
            }
            if (!m_->expert_cache.place_global(want_l, (int32_t) s, want_e))
                return fail("PROBE adapt: cannot place an expert");
            m_->slot_expert[s] = want_e;
            m_->slot_layer[s] = want_l;
            m_->slot_stamp[s] = ++m_->use_clock;
            ++moved;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            const std::string e = cudaGetErrorString(cudaGetLastError());
            return fail("PROBE adapt: " + e);
        }
        std::fill(m_->expert_usage.begin(), m_->expert_usage.end(), 0.0f);
        std::fill(m_->expert_heat.begin(), m_->expert_heat.end(), 0);
        m_->adapt_rounds_ = 0;
        m_->adapt_swaps_total_ = 0;
        m_->adapt_swaps_left_ = 0;
        m_->adapt_round_active_ = false;
        m_->adapt_rate_seen = false;
        m_->adapt_hit_rate_ema = 1.0f;
        m_->adapt_rate_hits = 0;
        m_->adapt_rate_lookups = 0;
        m_->adapt_every = every;
        m_->adapt_swaps = swaps_n;
        m_->adapt_decay = decay;
        hits_ = 0;
        lookups_ = 0;
        char buf[160];
        std::snprintf(buf, sizeof buf, "PROBE end adapt every=%d swaps=%d decay=%.3f moved=%d kept=%d ms=%.0f",
                      every, swaps_n, (double) decay, moved, kept,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        reply = buf;
        return {};
    }
    Result save_expert_profile(const std::string& path) override {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        if (!m_->cache_ready || m_->expert_heat.empty()) return fail("mistral5: no expert heat to save");
        {
            std::string e;
            if (!m_->finish_pending_refills(e)) return fail(e);
        }
        const int n_layers = std::min(m_->planned_cache_layers,
                                      (int) (m_->expert_heat.size() / kExperts));
        if (n_layers <= 0) return fail("mistral5: no expert layers to save");
        std::vector<uint8_t> resident((size_t) n_layers * kExperts, 0);
        std::vector<double> heat((size_t) n_layers * kExperts, 0.0);
        for (int l = 0; l < n_layers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                const size_t index = (size_t) l * kExperts + (size_t) e;
                resident[index] = m_->expert_cache.valid() && m_->expert_cache.slot_of(l, e) >= 0 ? 1 : 0;
                heat[index] = (double) m_->expert_heat[index];
            }
        }
        std::string e;
        const auto ranked = core::rank_learned_profile(n_layers, kExperts, resident, heat, m_->profile_ranked);
        if (!core::write_expert_profile(path, n_layers, kExperts, ranked, e))
            return fail("mistral5: expert profile save failed: " + e);
        return {};
    }
    std::string info_words() const override {
        return std::string("kv=") + (kv_fp8_ ? "fp8" : "bf16") + " gpu_weight_bytes=" + std::to_string(m_->weights_bytes) +
               " host_weight_bytes=0 host_embedding_bytes=" +
               std::to_string(m_->host_embedding_compressed
                                  ? m_->host_embedding_bf16x.blocks.size() +
                                        m_->host_embedding_bf16x.row_off.size() * sizeof(uint32_t) +
                                        m_->host_embedding_bf16x.entries.size() * sizeof(uint16_t)
                                  : (size_t) kVocab * kH * 2) +
               (draft_ ? " drafter=mtp" : "") +
               (mtp_window_ > 0 ? " mtp_window=" + std::to_string((long long) mtp_window_) : "") +
               (mtp_ringed() ? " mtp_ring=" + std::to_string((long long) mtp_cells_) : "") +
               (kv_streamed() ? " kv_resident=" + std::to_string((long long) kv_resident_) +
                                    " host_kv_bytes=" + std::to_string(kv_host_bytes_)
                              : "") +
               " cvec=" + m_->cvec_summary + " proj=bf16-tc-split";
    }
    int64_t disk_min_tokens() const override { return 8192; }

    // The committed sparse cells go with the conversation: every target sparse layer and, when loaded, the
    // drafter layer. BF16 caches store their planes and indexer rows; --kv fp8 stores one raw FP8 KV row and one
    // FP8 indexer row per cell, with the drafter's BF16 K/V rows and FP8 indexer row when both apply.
    size_t cells_bytes(int64_t positions) const override {
        if (!parks_cells() || positions < 0) return 0;
        const size_t target = kv_fp8_ ? parked::fp8_layer_bytes(positions)
                                      : parked::kv_bytes(kSparseHeadDim, positions) +
                                            parked::scale_bytes(kIdxDim, positions);
        size_t bytes = (size_t) kSparseLayers * target;
        if (draft_) {
            const size_t idx = kv_fp8_ ? (size_t) positions * (size_t) f8::kIndexerRowBytes
                                       : parked::scale_bytes(kIdxDim, positions);
            bytes += parked::kv_bytes(kSparseHeadDim, positions) + idx;
        }
        return bytes;
    }
    bool parks_cells() const override { return mtp_cells_ == max_ctx_; }

private:
    static Result fail(const std::string& s) { return {model::Status::Error, s}; }

    Result resize_expert_cache(int64_t reserve_mib, int64_t& expert_slots) {
        if (!m_->cache_ready || !m_->expert_cache.valid()) return fail("mistral5: the expert cache is not ready");
        std::lock_guard<std::mutex> lock(m_->run_mu);
        if (cudaDeviceSynchronize() != cudaSuccess)
            return fail(std::string("mistral5: VRAM: ") + cudaGetErrorString(cudaGetLastError()));
        {
            std::string e;
            if (!m_->finish_pending_refills(e)) return fail("mistral5: VRAM: " + e);
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
            return fail(std::string("mistral5: VRAM: ") + cudaGetErrorString(cudaGetLastError()));
        const int64_t want_free = reserve_mib << 20;
        const int64_t mapped = m_->expert_cache.mapped_bytes();
        const int64_t full = m_->expert_cache.full_bytes();
        std::string err;
        if ((int64_t) free_b < want_free) {
            int64_t keep = mapped - (want_free - (int64_t) free_b);
            if (keep < 0) keep = 0;
            const int64_t floor_slots = std::min<int64_t>(m_->expert_cache.full_slots(), 128);
            const int64_t floor_bytes = m_->expert_cache.bytes_of(floor_slots);
            if (keep < floor_bytes) keep = floor_bytes;
            if (!m_->shrink_expert_cache(keep, err)) return fail("mistral5: VRAM: " + err);
        } else if (mapped < full) {
            const int64_t want = mapped + ((int64_t) free_b - want_free);
            std::string grow_note;
            if (!m_->expert_cache.grow(want, err)) grow_note = " (" + err + ")";
            if (!m_->refill_evicted_slots(err)) return fail("mistral5: VRAM: " + err);
            if (!grow_note.empty()) halo::log::warn("halo serve", "VRAM grow%s", grow_note.c_str());
        }
        m_->free_floor_bytes_ = want_free;
        expert_slots = m_->expert_cache.slots();
        return {};
    }

    /// The guard's refusal for a session whose last reset did not finish: its caches may still hold a cell of the
    /// previous sequence. See `reset_state` and branches/halo-mistral/RESET-EXTENTS.md.
    static Result refuse_incomplete_reset() {
        return fail("mistral5: the session reset is incomplete, so its caches may hold stale cells; "
                    "start a new session");
    }

    static double wall_ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void pbegin(ProfPhase phase, ProfBucket bucket) {
        if (profile_) profiler_.begin_phase((cudaStream_t) stream_, (int) phase, (int) bucket);
    }
    void pend() {
        if (profile_) profiler_.end_phase((cudaStream_t) stream_);
    }

    // Zero the GDP and convolution state in full, rows [0, target_rows) of the target's sparse caches and rows
    // [0, drafter_rows) of the drafter's. Every class keeps the capacity stride it was allocated with, so a short
    // clear never reaches another layer's rows. init passes the whole capacity; a reset passes what its marks raised.
    bool clear_state_gpu(int64_t target_rows, int64_t drafter_rows) {
        CacheBuffer target_kv[3];
        int n_kv = 0;
        const int64_t kv_rows = std::min(target_rows, kv_dev_cells());
        if (kv_fp8_) {
            target_kv[n_kv++] = {kv_cache_fp8_, kSparseLayers, (size_t) kv_dev_cells() * f8::kKvRowBytes,
                                 (size_t) f8::kKvRowBytes};
        } else {
            const size_t kv_stride = (size_t) 2 * kv_dev_cells() * kSparseHeadDim * 2;
            target_kv[n_kv++] = {kv_cache_, kSparseLayers, kv_stride, (size_t) kSparseHeadDim * 2};
            target_kv[n_kv++] = {kv_cache_ + (size_t) kv_dev_cells() * kSparseHeadDim, kSparseLayers, kv_stride,
                                 (size_t) kSparseHeadDim * 2};
        }
        CacheBuffer drafter[4];
        int n_drafter = 0;
        if (draft_) {
            // Draft KV stays BF16; only its indexer rows follow --kv fp8. A windowed drafter keeps a ring.
            if (mtp_streamed()) {
                drafter[n_drafter++] = {mtp_kv_cache_, 1, 0, (size_t) kSparseHeadDim * 2};
                drafter[n_drafter++] = {mtp_dev_v(), 1, 0, (size_t) kSparseHeadDim * 2};
            } else {
                drafter[n_drafter++] = {mtp_kv_cache_, 1, (size_t) mtp_cells_ * kSparseHeadDim * 2,
                                        (size_t) kSparseHeadDim * 2};
                drafter[n_drafter++] = {mtp_dev_v(), 1,
                                        (size_t) mtp_cells_ * kSparseHeadDim * 2, (size_t) kSparseHeadDim * 2};
            }
            if (kv_fp8_)
                drafter[n_drafter++] = {mtp_ik_cache_fp8_, 1, (size_t) mtp_cells_ * f8::kIndexerRowBytes,
                                        (size_t) f8::kIndexerRowBytes};
            else
                drafter[n_drafter++] = {mtp_ik_cache_, 1, (size_t) mtp_cells_ * kIdxDim * 2, (size_t) kIdxDim * 2};
        }
        const auto enqueue = [this](void* span, size_t bytes) {
            return cudaMemsetAsync(span, 0, bytes, stream_) == cudaSuccess;
        };
        const size_t gdp_bytes = (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4;
        const size_t conv_bytes = (size_t) kGdpLayers * 3 * kConvCh * 4;
        const int64_t ring_cells = target_ring_cells();
        const bool ring_cleared =
            ring_cells <= 0 ||
            cudaMemsetAsync(kv_ring_tags_, 0xFF, (size_t) kSparseLayers * (size_t) ring_cells * sizeof(int32_t),
                            stream_) == cudaSuccess;
        if (cudaMemsetAsync(gdp_state_, 0, gdp_bytes, stream_) != cudaSuccess ||
            cudaMemsetAsync(conv_state_, 0, conv_bytes, stream_) != cudaSuccess || !ring_cleared ||
            !for_each_clear_span(target_kv, n_kv, kv_rows, enqueue))
            return false;
        const int64_t idx_rows = std::min(target_rows, idx_cells_);
        for (int si = 0; si < kSparseLayers; ++si) {
            CacheBuffer b;
            b.base = kv_fp8_ ? static_cast<void*>(ik_base8(si)) : static_cast<void*>(ik_base(si));
            b.layers = 1;
            b.row_bytes = kv_fp8_ ? (size_t) f8::kIndexerRowBytes : (size_t) kIdxDim * 2;
            if (!for_each_clear_span(&b, 1, idx_rows, enqueue)) return false;
        }
        if (mtp_streamed()) {
            if (!for_each_clear_span(drafter, 2, std::min<int64_t>(drafter_rows, kv_resident_), enqueue))
                return false;
            return for_each_clear_span(drafter + 2, n_drafter - 2, drafter_rows, enqueue);
        }
        return for_each_clear_span(drafter, n_drafter, drafter_rows, enqueue);
    }

    static core::ConversationKvShape target_shape(bool fp8) {
        core::ConversationKvShape s;
        s.heads = parked::kHeads;
        s.head_dim = kSparseHeadDim;
        s.idx_dim = kIdxDim;
        s.page_size = parked::kPageSize;
        if (fp8) {
            s.format = parked::kFormatFp8Rows;
            s.row_bytes = {(size_t) f8::kKvRowBytes, 0, (size_t) f8::kIndexerRowBytes, 0, 0};
        } else {
            s.format = parked::kFormat16Bit;
            s.row_bytes = {(size_t) kSparseHeadDim * 2, (size_t) kSparseHeadDim * 2, (size_t) kIdxDim * 2, 0, 0};
        }
        return s;
    }
    static core::ConversationKvShape drafter_shape(bool fp8) {
        core::ConversationKvShape s;
        s.format = fp8 ? parked::kFormat16BitFp8Index : parked::kFormat16Bit;
        s.heads = parked::kHeads;
        s.head_dim = kSparseHeadDim;
        s.idx_dim = kIdxDim;
        s.page_size = parked::kPageSize;
        s.row_bytes = {(size_t) kSparseHeadDim * 2, (size_t) kSparseHeadDim * 2,
                       fp8 ? (size_t) f8::kIndexerRowBytes : (size_t) kIdxDim * 2, 0, 0};
        return s;
    }

    // The committed sparse cells: one ConversationKv per sparse target layer, followed by the drafter layer when
    // loaded. The target keeps the original capacity strides in BF16; FP8 keeps one packed KV row and one indexer
    // row per cell. The drafter keeps BF16 K/V planes and its indexer row in the matching width. With retained
    // buffers (`reuse`), each layer keeps its prefix and copies only the suffix after the reusable prefix.
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        size_t ignored = 0;
        return save_cells_impl(kv, positions, nullptr, ignored);
    }

    bool capture_cells_reuse(std::vector<core::ConversationKv>& kv, int64_t positions,
                             core::ConversationKvReuse reuse, size_t& reused_bytes, std::string& error) override {
        const Result r = save_cells_impl(kv, positions, &reuse, reused_bytes);
        if (!r.ok()) {
            error = r.message;
            return false;
        }
        return true;
    }

    bool capture_cells_reuse_bytes(const core::ConversationKvReuse& reuse, int64_t positions, size_t& bytes,
                                   std::string& error) const override {
        if (!parks_cells() || positions < 0 || positions > max_ctx_ || positions > idx_cells_ ||
            !reuse_state_.matches_restore(reuse.captured_tokens)) {
            error = "mistral5: retained cells do not match this session";
            return false;
        }
        std::vector<core::ConversationKvShape> shapes;
        shapes.reserve((size_t) (kSparseLayers + (draft_ ? 1 : 0)));
        const core::ConversationKvShape target = target_shape(kv_fp8_);
        for (int si = 0; si < kSparseLayers; ++si) shapes.push_back(target);
        if (draft_) shapes.push_back(drafter_shape(kv_fp8_));
        if (!core::conversation_kv_reuse_peak(reuse, shapes, positions, bytes)) {
            error = "mistral5: retained cells do not match this session";
            return false;
        }
        return true;
    }

    Result save_cells_impl(std::vector<core::ConversationKv>& kv, int64_t positions,
                           core::ConversationKvReuse* reuse, size_t& reused_bytes) {
        reused_bytes = 0;
        if (!parks_cells()) return fail("mistral5: this cache has no parked-cell image");
        if (positions < 0 || positions > max_ctx_) return fail("mistral5: the parked cells pass the context");
        if (positions > idx_cells_) return fail("mistral5: the parked cells are past the backed indexer pages");
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the cell save sync failed");
        std::vector<core::ConversationKvShape> shapes;
        shapes.reserve((size_t) (kSparseLayers + (draft_ ? 1 : 0)));
        const core::ConversationKvShape target = target_shape(kv_fp8_);
        for (int si = 0; si < kSparseLayers; ++si) shapes.push_back(target);
        if (draft_) shapes.push_back(drafter_shape(kv_fp8_));
        bool reuse_ok = reuse != nullptr && reuse->kv.size() == shapes.size() &&
                        reuse_state_.matches_restore(reuse->captured_tokens) && reuse->unchanged_tokens > 0 &&
                        reuse->unchanged_tokens <= positions && reuse->unchanged_tokens <= reuse->captured_tokens;
        if (reuse_ok)
            for (size_t i = 0; i < shapes.size(); ++i)
                if (!core::conversation_kv_reuse_matches(reuse->kv[i], shapes[i], reuse->captured_tokens)) {
                    reuse_ok = false;
                    break;
                }
        int64_t target_keep = 0, draft_keep = 0;
        if (reuse_ok) {
            target_keep = reuse_state_.target_prefix(reuse->unchanged_tokens);
            draft_keep = reuse_state_.drafter_prefix(reuse->unchanged_tokens);
            kv = std::move(reuse->kv);
        } else {
            kv.clear();
        }
        const auto rd = [](const void* base, size_t base_off, core::ConversationBuffer& dst, size_t off,
                           size_t bytes) {
            if (bytes == 0) return true;
            if (base == nullptr) return false;
            return dst.visit(off, bytes, [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy(p, (const uint8_t*) base + (at - base_off), n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        const auto rdh = [](const void* base, size_t base_off, core::ConversationBuffer& dst, size_t off,
                            size_t bytes) {
            if (bytes == 0) return true;
            if (base == nullptr) return false;
            return dst.visit(off, bytes, [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p, (const uint8_t*) base + (at - base_off), n);
                return true;
            });
        };
        const bool streamed = kv_streamed();
        const int64_t dev_rows = streamed ? std::min<int64_t>(positions, kv_resident_) : positions;
        const bool fp8 = kv_fp8_;
        for (int si = 0; si < kSparseLayers; ++si) {
            const bool use_reuse = reuse_ok;
            if (!use_reuse) kv.emplace_back();
            core::ConversationKv& layer = kv[(size_t) si];
            const size_t row = fp8 ? (size_t) f8::kKvRowBytes : (size_t) kSparseHeadDim * 2;
            const size_t dev_bytes = (size_t) dev_rows * row;
            const int si_copy = si;
            const auto fill = [&, si_copy, dev_bytes, fp8, streamed, row](int buf, core::ConversationBuffer& dst,
                                                                           size_t off, size_t bytes) {
                if (bytes == 0) return true;
                if (fp8) {
                    if (buf == 0) {
                        const size_t n = off < dev_bytes ? std::min(bytes, dev_bytes - off) : 0;
                        if (n > 0 && !rd(target_dev8(si_copy), 0, dst, off, n)) return false;
                        if (bytes > n) {
                            if (!streamed || !rdh(kv_host_fp8_h_[(size_t) si_copy], dev_bytes, dst, off + n,
                                                  bytes - n))
                                return false;
                        }
                        return true;
                    }
                    if (buf == 2) return rd(ik_base8(si_copy), 0, dst, off, bytes);
                    return false;
                }
                if (buf == 0 || buf == 1) {
                    const void* dev =
                        buf == 0 ? (const void*) target_dev_k(si_copy) : (const void*) target_dev_v(si_copy);
                    const void* host = buf == 0 ? (const void*) kv_host_k_h_[(size_t) si_copy]
                                                : (const void*) kv_host_v_h_[(size_t) si_copy];
                    const size_t n = off < dev_bytes ? std::min(bytes, dev_bytes - off) : 0;
                    if (n > 0 && !rd(dev, 0, dst, off, n)) return false;
                    if (bytes > n) {
                        if (!streamed || !rdh(host, dev_bytes, dst, off + n, bytes - n)) return false;
                    }
                    return true;
                }
                if (buf == 2) return rd(ik_base(si_copy), 0, dst, off, bytes);
                return false;
            };
            const core::ConversationKvSave outcome = core::conversation_kv_save_layer(
                layer, use_reuse, shapes[(size_t) si], positions, target_keep, fill,
                use_reuse ? &reused_bytes : nullptr);
            if (outcome == core::ConversationKvSave::failed)
                return fail("mistral5: reading the sparse cells back failed");
        }
        if (draft_) {
            const bool use_reuse = reuse_ok;
            if (!use_reuse) kv.emplace_back();
            const size_t li = (size_t) kSparseLayers;
            core::ConversationKv& layer = kv[li];
            const bool mtp_dev = mtp_streamed();
            const int64_t mtp_rows = mtp_dev ? std::min<int64_t>(positions, kv_resident_) : positions;
            const size_t row = (size_t) kSparseHeadDim * 2;
            const size_t dev_bytes = (size_t) mtp_rows * row;
            const void* ic = fp8 ? (const void*) mtp_ik_cache_fp8_ : (const void*) mtp_ik_cache_;
            const auto fill = [&, mtp_dev, dev_bytes](int buf, core::ConversationBuffer& dst, size_t off,
                                                       size_t bytes) {
                if (bytes == 0) return true;
                if (buf == 0 || buf == 1) {
                    const void* dev = buf == 0 ? (const void*) mtp_kv_cache_ : (const void*) mtp_dev_v();
                    const void* host = buf == 0 ? (const void*) mtp_host_k_h_ : (const void*) mtp_host_v_h_;
                    const size_t n = off < dev_bytes ? std::min(bytes, dev_bytes - off) : 0;
                    if (n > 0 && !rd(dev, 0, dst, off, n)) return false;
                    if (bytes > n) {
                        if (!mtp_dev || !rdh(host, dev_bytes, dst, off + n, bytes - n)) return false;
                    }
                    return true;
                }
                if (buf == 2) return rd(ic, 0, dst, off, bytes);
                return false;
            };
            if (core::conversation_kv_save_layer(layer, use_reuse, shapes[li], positions, draft_keep, fill,
                                                 use_reuse ? &reused_bytes : nullptr) ==
                core::ConversationKvSave::failed)
                return fail("mistral5: reading the drafter cells back failed");
        }
        return {};
    }

    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        if (!parks_cells()) return fail("mistral5: this cache has no parked-cell image");
        const int expected = kSparseLayers + (draft_ ? 1 : 0);
        if ((int) kv.size() != expected)
            return fail("mistral5: a parked conversation has other caches");
        if (positions < 0 || positions > max_ctx_) return fail("mistral5: a parked conversation is longer than the context");
        // Validate the whole image before any device write, so a partial restore never happens. parked_cells.hpp
        // holds the rule the host test runs on the same fields.
        for (int si = 0; si < kSparseLayers; ++si) {
            const bool ok = kv_fp8_ ? parked::image_matches_fp8(kv[(size_t) si], kSparseHeadDim, kIdxDim, positions)
                                    : parked::image_matches(kv[(size_t) si], kSparseHeadDim, kIdxDim, positions);
            if (!ok) return fail("mistral5: a parked conversation has other caches");
        }
        if (draft_ && !parked::image_matches_drafter(kv[(size_t) kSparseLayers], kSparseHeadDim, kIdxDim, positions,
                                                     kv_fp8_))
            return fail("mistral5: a parked conversation has other caches");
        if (!ensure_target_state()) return fail("mistral5: cannot order the running state restore");
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the cell restore sync failed");
        std::string e;
        if (!ensure_indexer_cells(positions, e)) return fail(e);
        raise_dirty_bounds(positions);
        reuse_state_.reset();
        const auto up = [](void* dev, const core::ConversationBuffer& from, size_t off, size_t bytes) {
            if (bytes == 0) return true;
            return from.visit(off, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy((uint8_t*) dev + (at - off), p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        const auto uph = [](void* host, const core::ConversationBuffer& from, size_t off, size_t bytes) {
            if (bytes == 0) return true;
            if (host == nullptr) return false;
            return from.visit(off, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                std::memcpy((uint8_t*) host + (at - off), p, n);
                return true;
            });
        };
        const int64_t dev_rows = kv_streamed() ? std::min<int64_t>(positions, kv_resident_) : positions;
        const int64_t tail_rows = positions - dev_rows;
        for (int si = 0; si < kSparseLayers; ++si) {
            const core::ConversationKv& k = kv[(size_t) si];
            bool ok = false;
            if (kv_fp8_) {
                const size_t ik_bytes = (size_t) positions * (size_t) f8::kIndexerRowBytes;
                const size_t row = (size_t) f8::kKvRowBytes;
                ok = up(target_dev8(si), k.k, 0, (size_t) dev_rows * row) &&
                     uph(tail_rows > 0 ? kv_host_fp8_h_[(size_t) si] : nullptr, k.k,
                         (size_t) dev_rows * row, (size_t) tail_rows * row) &&
                     up(ik_base8(si), k.k_scale, 0, ik_bytes);
            } else {
                const size_t ik_bytes = parked::scale_bytes(kIdxDim, positions);
                const size_t row = (size_t) kSparseHeadDim * 2;
                ok = up(target_dev_k(si), k.k, 0, (size_t) dev_rows * row) &&
                     up(target_dev_v(si), k.v, 0, (size_t) dev_rows * row) &&
                     uph(tail_rows > 0 ? kv_host_k_h_[(size_t) si] : nullptr, k.k,
                         (size_t) dev_rows * row, (size_t) tail_rows * row) &&
                     uph(tail_rows > 0 ? kv_host_v_h_[(size_t) si] : nullptr, k.v,
                         (size_t) dev_rows * row, (size_t) tail_rows * row) &&
                     up(ik_base(si), k.k_scale, 0, ik_bytes);
            }
            if (!ok) return fail("mistral5: writing the sparse cells failed");
        }
        if (draft_) {
            const core::ConversationKv& k = kv[(size_t) kSparseLayers];
            const size_t plane_bytes = parked::kv_plane_bytes(kSparseHeadDim, positions);
            const size_t ik_bytes = kv_fp8_ ? (size_t) positions * (size_t) f8::kIndexerRowBytes
                                            : parked::scale_bytes(kIdxDim, positions);
            void* ic = kv_fp8_ ? (void*) mtp_ik_cache_fp8_ : (void*) mtp_ik_cache_;
            bool ok = false;
            if (mtp_streamed()) {
                const int64_t mtp_dev = std::min<int64_t>(positions, kv_resident_);
                const int64_t mtp_tail = positions - mtp_dev;
                const size_t row = (size_t) kSparseHeadDim * 2;
                ok = up(mtp_kv_cache_, k.k, 0, (size_t) mtp_dev * row) &&
                     up(mtp_dev_v(), k.v, 0, (size_t) mtp_dev * row) &&
                     uph(mtp_host_k_h_, k.k, (size_t) mtp_dev * row, (size_t) mtp_tail * row) &&
                     uph(mtp_host_v_h_, k.v, (size_t) mtp_dev * row, (size_t) mtp_tail * row) &&
                     up(ic, k.k_scale, 0, ik_bytes);
            } else {
                ok = up(mtp_kv_cache_, k.k, 0, plane_bytes) && up(mtp_dev_v(), k.v, 0, plane_bytes) &&
                     up(ic, k.k_scale, 0, ik_bytes);
            }
            if (!ok)
                return fail("mistral5: writing the drafter cells failed");
        }
        // The restored rows end at `positions`; the drafter tail starts over from there and no window stays.
        if (target_ring_cells() > 0 &&
            cudaMemsetAsync(kv_ring_tags_, 0xFF, (size_t) kSparseLayers * (size_t) target_ring_cells() * sizeof(int32_t),
                            stream_) != cudaSuccess)
            return fail("mistral5: clearing the recent KV ring tags failed");
        pend_T_ = 0;
        pend_pos_ = -1;
        saved_verify_.reset();
        reuse_state_.restored(positions);
        return {};
    }

    bool reset_state() {
        reuse_state_.reset();
        pend_T_ = 0;
        pend_pos_ = -1;
        tail_cell_ = -1;
        n_draft_ = 0;
        mtp_enabled_ = true;
        mtp_drafting_ = true;
        mtp_history_valid_ = true;
        native_mmq_valid_ = false;
        saved_verify_.reset();
        if (!ensure_target_state()) {
            reset_incomplete_ = true;
            return false;
        }
        const int64_t target_rows = dirty_target_.end();
        const int64_t drafter_rows = dirty_drafter_.end();
        if (!clear_state_gpu(target_rows, drafter_rows)) {
            reset_incomplete_ = true;
            return false;
        }
        // The marks drop to zero here and nowhere else. A queued cudaMemsetAsync can still fail, so the stream must
        // report success before the session calls these caches zeroed: a failure at this sync is an incomplete reset
        // like a failed enqueue, and both marks keep the rows they covered.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            reset_incomplete_ = true;
            return false;
        }
        {
            std::string e;
            if (!release_indexer_to_floor(e))
                halo::log::warn("halo mistral5", "reset: %s", e.c_str());
        }
        dirty_target_.cleared();
        dirty_drafter_.cleared();
        reset_incomplete_ = false;
        return true;
    }

    /// The one hook a cache restore raises its rows through (PR #142's `restore_cells`): rows written back into the
    /// sparse caches are dirty rows, and a restore touches the target layers and the drafter's. One call covers both
    /// marks, it never lowers one, and it costs nothing to call it once per restored layer.
    void raise_dirty_bounds(int64_t row_end) {
        raise_restore_marks(dirty_target_, dirty_drafter_, row_end);
    }

    size_t gdp_total_floats() const { return (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK; }
    size_t conv_total_floats() const { return (size_t) kGdpLayers * 3 * kConvCh; }

    // The state slot's copy runs on restore_stream_ so the MTP drafter can run before it lands.  Consumers that
    // read or write gdp_state_/conv_state_ on stream_ call wait_restore_on(stream_) first, or host-sync the copy
    // through finish_restore_host() when another stream's work is ordered by the host.
    bool finish_restore_host() {
        if (restore_stream_ == nullptr) {
            restore_pending_ = restore_event_live_ = restore_done_recorded_ = false;
            return true;
        }
        if (!restore_pending_ && !restore_event_live_ && !restore_done_recorded_) return true;
        if (restore_done_recorded_) {
            if (cudaEventSynchronize(restore_done_) != cudaSuccess) return false;
        } else if (cudaStreamSynchronize(restore_stream_) != cudaSuccess) {
            return false;
        }
        restore_pending_ = restore_event_live_ = restore_done_recorded_ = false;
        return true;
    }

    bool wait_restore_on(cudaStream_t consumer) {
        if (!restore_pending_) return true;
        if (restore_done_recorded_) {
            if (cudaStreamWaitEvent(consumer, restore_done_, 0) != cudaSuccess) return false;
        } else if (cudaStreamSynchronize(restore_stream_) != cudaSuccess) {
            return false;
        }
        restore_pending_ = false;
        return true;
    }

    bool ensure_target_state() { return wait_restore_on(stream_); }

    void publish_window(int64_t pos, int rows) {
        pend_pos_ = pos;
        pend_T_ = rows;
        if (rows > 1) m_->shared.verify_owners[state_slot_base_] = this;
    }

    // Normally the previous window has already settled. Only an interleaved, unresolved window needs a copy.
    bool reserve_verify_slots() {
        for (auto& owner : m_->shared.verify_owners) {
            if (!owner) continue;
            if (owner != this && !owner->finish_restore_host()) return false;
            if (owner->pend_T_ > 1) {
                const int n = owner->pend_T_ - 1;
                const size_t first = (size_t) owner->state_slot_base_ + 1;
                float* p = nullptr;
                if (cudaMalloc(&p, verify_state_bytes(n)) != cudaSuccess) return false;
                owner->saved_verify_.reset(p);
                if (cudaMemcpyAsync(p, gdp_slots_ + first * gdp_total_floats(), n * gdp_total_floats() * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                    cudaMemcpyAsync(p + n * gdp_total_floats(), conv_slots_ + first * conv_total_floats(),
                                    n * conv_total_floats() * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                    cudaStreamSynchronize(stream_) != cudaSuccess) {
                    owner->saved_verify_.reset();
                    return false;
                }
            }
            owner = nullptr;
        }
        return true;
    }

    bool slot_to_state(int slot) {
        const size_t at = saved_verify_ ? (size_t) slot - 1 : (size_t) (state_slot_base_ + slot);
        const float* gd = saved_verify_ ? saved_verify_.get() : gdp_slots_;
        const float* cv = saved_verify_ ? gd + (pend_T_ - 1) * gdp_total_floats() : conv_slots_;
        if (restore_stream_ == nullptr) {
            if (restore_start_ && cudaEventRecord(restore_start_, stream_) != cudaSuccess) return false;
            if (cudaMemcpyAsync(gdp_state_, gd + at * gdp_total_floats(), gdp_total_floats() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(conv_state_, cv + at * conv_total_floats(),
                                conv_total_floats() * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return false;
            if (restore_end_ && cudaEventRecord(restore_end_, stream_) != cudaSuccess) return false;
            return true;
        }
        if (!finish_restore_host()) return false;
        if (cudaEventRecord(restore_src_ready_, stream_) != cudaSuccess ||
            cudaStreamWaitEvent(restore_stream_, restore_src_ready_, 0) != cudaSuccess)
            return false;
        if (restore_start_ && cudaEventRecord(restore_start_, restore_stream_) != cudaSuccess) return false;
        if (cudaMemcpyAsync(gdp_state_, gd + at * gdp_total_floats(), gdp_total_floats() * sizeof(float),
                            cudaMemcpyDeviceToDevice, restore_stream_) != cudaSuccess)
            return false;
        if (cudaMemcpyAsync(conv_state_, cv + at * conv_total_floats(), conv_total_floats() * sizeof(float),
                            cudaMemcpyDeviceToDevice, restore_stream_) != cudaSuccess) {
            restore_pending_ = true;
            restore_done_recorded_ = cudaEventRecord(restore_done_, restore_stream_) == cudaSuccess;
            restore_event_live_ = restore_done_recorded_;
            return false;
        }
        if (restore_end_ && cudaEventRecord(restore_end_, restore_stream_) != cudaSuccess) {
            restore_pending_ = true;
            restore_done_recorded_ = cudaEventRecord(restore_done_, restore_stream_) == cudaSuccess;
            restore_event_live_ = restore_done_recorded_;
            return false;
        }
        restore_pending_ = true;
        restore_done_recorded_ = cudaEventRecord(restore_done_, restore_stream_) == cudaSuccess;
        restore_event_live_ = restore_done_recorded_;
        return restore_done_recorded_;
    }

    // Both callers already synchronize the stream to read picks. Do not add a barrier to the measured path.
    bool read_restore_time() {
        restore_ms_ = 0;
        if (!restore_recorded_) return true;
        if (restore_event_live_) {
            if (restore_done_recorded_) {
                if (cudaEventSynchronize(restore_done_) != cudaSuccess) return false;
            } else if (cudaStreamSynchronize(restore_stream_) != cudaSuccess) {
                return false;
            }
            restore_event_live_ = false;
            restore_pending_ = false;
        }
        if (restore_start_ == nullptr || restore_end_ == nullptr) return true;
        return cudaEventElapsedTime(&restore_ms_, restore_start_, restore_end_) == cudaSuccess;
    }

    Result settle(int64_t pos) {
        if (reset_incomplete_) return refuse_incomplete_reset();
        restore_recorded_ = false;
        if (pend_T_ <= 0) return {};
        if (pos < pend_pos_ || pos - pend_pos_ > pend_T_)
            return fail("mistral5: position " + std::to_string((long long) pos) + " is not reachable from the last window");
        const int n = (int) (pos - pend_pos_);
        if (pend_T_ > 1) {
            if (n == 0)
                return fail("mistral5: a verify window cannot commit zero rows: no pre-window state slot is saved");
            const int slot = state_restore_slot(n, pend_T_);
            if (slot >= 0) {
                if (!slot_to_state(slot)) return fail("mistral5: rolling the verify window state back failed");
                restore_recorded_ = true;
            }
        }
        if (draft_ && n > 0 && mtp_enabled_ && mtp_history_valid_) {
            if (tail_cell_ == pend_pos_ - 1 && pend_pos_ > 0) {
                if (!mtp_history_row(0, tail_, pend_pos_ - 1)) return fail("mistral5: the drafter history failed");
            }
            for (int t = 0; t + 1 < n; ++t)
                if (!mtp_history_row(t + 1, hid_ + (size_t) t * kH, pend_pos_ + t))
                    return fail("mistral5: the drafter history failed");
            if (cudaMemcpyAsync(tail_, hid_ + (size_t) (n - 1) * kH, (size_t) kH * sizeof(float), cudaMemcpyDeviceToDevice,
                                stream_) != cudaSuccess)
                return fail("mistral5: the drafter tail copy failed");
            tail_cell_ = pend_pos_ + n - 1;
        } else if (draft_ && n > 0) {
            mtp_history_valid_ = false;
            tail_cell_ = -1;
        }
        pend_T_ = 0;
        saved_verify_.reset();
        return {};
    }

    bool mtp_history_from_embed(const float* hidden, int64_t cell) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        native_act_valid_ = false;
        const size_t cat_q8_bytes = (size_t) (2 * kH / 32) * kQ8_1BlockBytes;
        const bool fuse_cat_q8 = native_act_ != nullptr && cat_q8_bytes <= native_act_bytes_;
        invalidate_tc_split(mtp_cat_);
        embed_rmsnorm2_f32_rows(mtp_embed_, hidden, kH, 1, kEps, d.norm_e, d.norm_h, mtp_cat_, stream_,
                                fuse_cat_q8 ? native_act_ : nullptr);
        if (fuse_cat_q8)
            mark_native_q8(mtp_cat_, 2 * kH, 1);
        else
            native_act_valid_ = false;
        if (!proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1)) return false;
        const size_t norm_q8_bytes = (size_t) (kH / 32) * kQ8_1BlockBytes;
        const bool fuse_norm_q8 = native_act_ != nullptr && norm_q8_bytes <= native_act_bytes_;
        invalidate_tc_split(mtp_normed_);
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_, fuse_norm_q8 ? native_act_ : nullptr, 0);
        if (fuse_norm_q8)
            mark_native_q8(mtp_normed_, kH, 1);
        else
            native_act_valid_ = false;
        const uint16_t* hist_w[3] = {d.wk, d.wv, d.idx_wk};
        float* hist_y[3] = {mtp_k_, mtp_v_, mtp_idx_kraw_};
        const int hist_out[3] = {256, 256, kIdxDim};
        if (!proj_batch(hist_w, hist_y, hist_out, 3, mtp_normed_, kH, 1)) return false;
        // The drafter's KV and indexer rows of this cell are dirty from here on: raise before the store enqueues,
        // so a store that fails to enqueue cannot hide a written row from the next reset.
        const int slot = mtp_slot(cell);
        dirty_drafter_.raise((int64_t) slot + 1);
        if (!mtp_ringed()) reuse_state_.mark_drafter_rows(cell);
        store_mtp_kv_cell(cell, mtp_k_, mtp_v_);
        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
        return true;
    }

    bool mtp_history_row_embed(const float* embed_row, const float* hidden, int64_t cell) {
        if (cell < 0 || cell >= max_ctx_) return false;
        if (cudaMemcpyAsync(mtp_embed_, embed_row, (size_t) kH * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        return mtp_history_from_embed(hidden, cell);
    }

    bool update_mtp_history_embed(const float* embed_rows, int64_t pos, int T) {
        const bool tail_pending = tail_cell_ == pos - 1 && pos > 0;
        native_act_valid_ = false;
        if (tail_pending) {
            if (!mtp_history_row_embed(embed_rows, tail_, pos - 1)) return false;
            for (int t = 0; t + 1 < T; ++t)
                if (!mtp_history_row_embed(embed_rows + (size_t) (t + 1) * kH, hid_ + (size_t) t * kH, pos + t))
                    return false;
        } else {
            for (int t = 0; t + 1 < T; ++t)
                if (!mtp_history_row_embed(embed_rows + (size_t) (t + 1) * kH, hid_ + (size_t) t * kH, pos + t))
                    return false;
        }
        if (cudaMemcpyAsync(tail_, hid_ + (size_t) (T - 1) * kH, (size_t) kH * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_) != cudaSuccess)
            return false;
        tail_cell_ = pos + T - 1;
        return true;
    }

    void invalidate_tc_split(const float* x) {
        if (tc_split_x_ == x) tc_split_valid_ = false;
        if (q8_act_x_ == x) q8_act_valid_ = false;
        if (native_act_x_ == x) native_act_valid_ = false;
        if (native_mmq_x_ == x) native_mmq_valid_ = false;
    }

    void mark_native_q8(const float* x, int n_in, int n_tok) {
        if (tc_split_x_ == x) tc_split_valid_ = false;
        if (q8_act_x_ == x) q8_act_valid_ = false;
        native_act_x_ = x;
        native_act_n_in_ = n_in;
        native_act_n_tok_ = n_tok;
        native_act_valid_ = true;
        native_mmq_valid_ = false;
    }

    const uint16_t* prepare_moe_split(const float* x, int T, void* stream) {
        if (T <= 0 || moe_scratch_ == nullptr) return nullptr;
        if (moe_terms_ == 1)
            kernels::f32_to_bf16(x, moe_scratch_, (int64_t) T * kMoeLatent, stream);
        else
            kernels::mxfp4_prefill_split2(x, moe_scratch_, T, stream);
        return moe_scratch_;
    }

    // One BF16-input tensor-core projection for the already-rounded clamped-ReLU^2 activation.
    const void* tc_prepare_weight(const uint16_t* w, int n_in, int n_out) {
        auto bx = m_->bf16x.find(w);
        if (bx != m_->bf16x.end()) {
            kernels::bf16x_to_bf16(bx->second, tc_weight16_, n_in, n_out, stream_);
            return (const void*) tc_weight16_;
        }
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end()) {
            kernels::mxfp8_to_bf16(reinterpret_cast<const uint8_t*>(w), it->second, tc_weight16_, n_in, n_out, stream_);
            return (const void*) tc_weight16_;
        }
        return (const void*) w;
    }

    bool tc_proj_bf16(const uint16_t* w, const uint16_t* x16, float* y, int n_in, int n_out, int n_tok) {
        const size_t x_elems = (size_t) n_tok * (size_t) n_in;
        const size_t w_elems = (size_t) n_in * (size_t) n_out;
        if (x_elems > (size_t) prefill_rows_ * kDenseHidden || w_elems > (size_t) kDenseHidden * kH) return false;
        tc_split_valid_ = false;
        const void* a = tc_prepare_weight(w, n_in, n_out);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            tc_handle_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n_tok, n_in, &alpha, a, CUDA_R_16BF, n_in, x16, CUDA_R_16BF,
            n_in, &beta, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            halo::log::error("halo mistral5", "tc_proj_bf16 %d x %d x %d: cuBLAS status %d", n_tok, n_in, n_out,
                            (int) st);
            return false;
        }
        return true;
    }

    bool tc_proj_fast(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        const size_t x_elems = (size_t) n_tok * (size_t) n_in;
        const size_t w_elems = (size_t) n_in * (size_t) n_out;
        if (x_elems > (size_t) prefill_rows_ * (size_t) (2 * kH) || w_elems > (size_t) kDenseHidden * kH)
            return false;
        const void* a = tc_prepare_weight(w, n_in, n_out);
        if (!(tc_split_valid_ && tc_split_x_ == x && tc_split_n_in_ == n_in && tc_split_n_tok_ == n_tok)) {
            kernels::f32_to_bf16(x, tc_x16_, (int64_t) x_elems, stream_);
            tc_split_x_ = x;
            tc_split_n_in_ = n_in;
            tc_split_n_tok_ = n_tok;
            tc_split_valid_ = true;
        }
        const float alpha = 1.f, beta = 0.f;
        const cublasStatus_t st = cublasGemmEx(
            tc_handle_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n_tok, n_in, &alpha, a, CUDA_R_16BF, n_in, tc_x16_,
            CUDA_R_16BF, n_in, &beta, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            halo::log::error("halo mistral5", "tc_proj_fast %d x %d x %d: cuBLAS status %d", n_tok, n_in, n_out,
                            (int) st);
            return false;
        }
        return true;
    }

    // Split-BF16 tensor-core projection: x is split into two BF16 terms whose sum
    // recovers FP32-level precision, and both GEMMs accumulate into FP32. Weights are exact BF16 values.
    bool tc_proj_precise(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        const size_t x_elems = (size_t) n_tok * (size_t) n_in;
        const size_t w_elems = (size_t) n_in * (size_t) n_out;
        if (x_elems > (size_t) prefill_rows_ * (size_t) (2 * kH) || w_elems > (size_t) kDenseHidden * kH)
            return false;
        const void* a = tc_prepare_weight(w, n_in, n_out);
        const float alpha = 1.f;
        auto gemm = [&](const uint16_t* x16, float beta) {
            return cublasGemmEx(tc_handle_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n_tok, n_in, &alpha, a, CUDA_R_16BF,
                                n_in, x16, CUDA_R_16BF, n_in, &beta, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        };
        if (!(tc_split_valid_ && tc_split_x_ == x && tc_split_n_in_ == n_in && tc_split_n_tok_ == n_tok)) {
            kernels::f32_to_bf16_split(x, tc_x16_, tc_xlo16_, (int64_t) x_elems, stream_);
            tc_split_x_ = x;
            tc_split_n_in_ = n_in;
            tc_split_n_tok_ = n_tok;
            tc_split_valid_ = true;
        }
        if (!gemm(tc_x16_, 0.f) || !gemm(tc_xlo16_, 1.f)) {
            halo::log::error("halo mistral5", "tc_proj_precise %d x %d x %d: cuBLAS multiply failed", n_tok, n_in,
                             n_out);
            return false;
        }
        return true;
    }

    // Decode a projection weight into the shared Q8_0 scratch (direct BF16X-to-Q8_0 when non-lossless).
    bool q8_prepare_weight(const uint16_t* w, int n_in, int n_out) {
        const auto bx = m_->bf16x.find(w);
        if (bx != m_->bf16x.end() && !bx->second.lossless) {
            kernels::bf16x_to_q8_0(bx->second, q8_weight_, n_in, n_out, stream_);
            return cudaGetLastError() == cudaSuccess;
        }
        const void* w16 = tc_prepare_weight(w, n_in, n_out);
        kernels::bf16_to_q8_0(reinterpret_cast<const uint16_t*>(w16), (int64_t) n_in * n_out, q8_weight_, stream_);
        return cudaGetLastError() == cudaSuccess;
    }

    void project_mmq(const void* w, int type, const void* xq, float* y, int n_in, int n_out, int rows, void* st) {
        if (!mmq_ctx_) mmq_ctx_ = std::make_unique<mmq::Context>();
        mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = p.ld_dst = n_out;
        p.w_cols = n_in;
        p.n = 1;
        p.xq = xq;
        p.total_rows = p.max_rows = rows;
        p.dst = y;
        mmq_ctx_->run(p, st);
    }

    bool q8_proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        if (!q8_prefill_ || !q8_supported_ || n_tok < 1024 || n_tok > prefill_rows_mapped_ || n_in <= 0 ||
            n_in > 4096 || (n_in & 255) != 0 || n_out < 128 || q8_weight_ == nullptr || q8_act_ == nullptr)
            return false;
        const size_t wbytes = (size_t) (n_in / 32) * (size_t) n_out * 34u;
        if (wbytes > kQ8WeightBytes) return false;
        if (!q8_prepare_weight(w, n_in, n_out)) return false;
        if (!(q8_act_valid_ && q8_act_x_ == x && q8_act_n_in_ == n_in && q8_act_n_tok_ == n_tok)) {
            if ((n_in & 511) == 0)
                mmq::quantize(x, nullptr, q8_act_, GGML_TYPE_Q8_0, n_in, n_in, n_tok, stream_);
            else
                mmq::quantize_exact(x, q8_act_, n_in, n_tok, stream_);
            q8_act_x_ = x;
            q8_act_n_in_ = n_in;
            q8_act_n_tok_ = n_tok;
            q8_act_valid_ = true;
        }
        project_mmq(q8_weight_, GGML_TYPE_Q8_0, q8_act_, y, n_in, n_out, n_tok, stream_);
        return true;
    }

    // Q8_0 prompt projection whose activation is already BF16 on the device (clamped ReLU^2 w2 input).
    bool q8_proj_bf16(const uint16_t* w, const uint16_t* x16, float* y, int n_in, int n_out, int n_tok) {
        if (!q8_prefill_ || !q8_supported_ || n_tok < 1024 || n_tok > prefill_rows_mapped_ || n_in <= 0 ||
            n_in > kDenseHidden || (n_in & 255) != 0 || n_out < 128 || q8_weight_ == nullptr ||
            a_ == nullptr || x16 == nullptr)
            return false;
        if ((size_t) n_in * (size_t) n_out > (size_t) kDenseHidden * kH) return false;
        const size_t wbytes = (size_t) (n_in / 32) * (size_t) n_out * 34u;
        if (wbytes > kQ8WeightBytes) return false;
        const size_t act_bytes = (size_t) n_tok * (size_t) (n_in / 128) * 144u;
        if (act_bytes > (size_t) prefill_rows_mapped_ * (size_t) kConvCh * sizeof(float)) return false;
        if (!q8_prepare_weight(w, n_in, n_out)) return false;
        uint8_t* act = reinterpret_cast<uint8_t*>(a_);
        mmq::quantize_bf16(x16, act, n_in, n_tok, stream_);
        tc_split_valid_ = false;
        project_mmq(q8_weight_, GGML_TYPE_Q8_0, act, y, n_in, n_out, n_tok, stream_);
        return true;
    }

    // A source-quantized trunk matrix stays in its GGUF bytes: iq_mmvq for a short window, MMQ for a prompt.
    bool ensure_native_act(const float* x, int n_in, int n_tok, void* st) {
        const size_t need = (size_t) n_tok * (size_t) (n_in / 32) * kQ8_1BlockBytes;
        if (n_in % 32 != 0 || need > native_act_bytes_) return false;
        if (!(native_act_valid_ && native_act_x_ == x && native_act_n_in_ == n_in && native_act_n_tok_ == n_tok)) {
            hk::quantize_q8_1_rows(x, n_tok, n_in, native_act_, st);
            native_mmq_valid_ = false;
            mark_native_q8(x, n_in, n_tok);
        }
        return true;
    }

    bool native_proj(const NativeWeight& l, const void* w, const float* x, float* y, int n_in, int n_out, int n_tok,
                     void* st, bool allow_prefix = false) {
        if (l.type < 0 || l.n_in != n_in || n_out <= 0 || n_tok <= 0 || native_act_ == nullptr ||
            (allow_prefix ? n_out > l.n_out : n_out != l.n_out))
            return false;
        if (n_tok <= 8) {
            if (!ensure_native_act(x, n_in, n_tok, st)) return false;
            const bool aligned = (((uintptr_t) w | (uintptr_t) y | (uintptr_t) native_act_) & 3u) == 0;
            if (aligned && l.type == 8 && n_in % 32 == 0) {
                if (n_tok == 1)
                    halo::kernels::native_q8_0_mmvq_stream(w, native_act_, y, n_in, n_out, st);
                else
                    halo::kernels::native_q8_0_mmvq(w, native_act_, y, n_in, n_out, n_tok, st);
            }
            else if (aligned && l.type == 12 && n_in % 256 == 0)
                halo::kernels::native_q4_k_mmvq(w, native_act_, y, n_in, n_out, n_tok, st);
            else if (aligned && l.type == 23 && n_in % 256 == 0)
                halo::kernels::native_iq4_xs_mmvq(w, native_act_, y, n_in, n_out, n_tok, st);
            else if (aligned && l.type == 13 && n_in % 256 == 0)
                halo::kernels::native_q5_k_mmvq(w, native_act_, y, n_in, n_out, n_tok, st);
            else
                hk::iq_mmvq(l.type, w, native_act_, y, n_in, n_out, n_tok, st);
            return true;
        }
        native_act_valid_ = false;
        if (!mmq::built() || !mmq::supported(l.type) || n_tok > kMaxPrefillRows ||
            n_in > kDenseHidden || (n_in & 255) != 0)
            return false;
        const size_t need = mmq::q8_bytes(n_tok, n_in);
        if (need > native_act_bytes_) return false;
        const int layout = mmq::q8_1_layout(l.type);
        if (!(native_mmq_valid_ && native_mmq_x_ == x && native_mmq_n_in_ == n_in &&
              native_mmq_n_tok_ == n_tok && native_mmq_layout_ == layout)) {
            native_mmq_valid_ = false;
            mmq::quantize(x, nullptr, native_act_, l.type, n_in, n_in, n_tok, st);
            native_mmq_x_ = x;
            native_mmq_n_in_ = n_in;
            native_mmq_n_tok_ = n_tok;
            native_mmq_layout_ = layout;
            native_mmq_valid_ = true;
        }
        project_mmq(w, l.type, native_act_, y, n_in, n_out, n_tok, st);
        return true;
    }

    void native_proj_or_fail(const NativeWeight& l, const void* w, const float* x, float* y, int n_in, int n_out,
                             int n_tok, void* st, bool allow_prefix = false) {
        if (native_proj(l, w, x, y, n_in, n_out, n_tok, st, allow_prefix)) return;
        halo::log::error("halo mistral5", "native projection failed: type %d %d x %d, %d rows", l.type, n_in, n_out,
                         n_tok);
        std::abort();
    }

    // MXFP8 projection directly from the packed E4M3 codes and UE8M0 scales; mxfp8_proj's row kernel
    // takes up to 4096 tokens per launch, so prompt blocks run in chunks.
    void mx_proj(const uint16_t* w, const uint8_t* scales, const float* x, float* y, int n_in, int n_out, int n_tok,
                 void* st) {
        constexpr int kMaxMxTokens = 4096;
        for (int t0 = 0; t0 < n_tok; t0 += kMaxMxTokens) {
            const int rows = std::min(kMaxMxTokens, n_tok - t0);
            kernels::mxfp8_proj(reinterpret_cast<const uint8_t*>(w), scales, x + (size_t) t0 * (size_t) n_in,
                                y + (size_t) t0 * (size_t) n_out, n_in, n_out, rows, st);
        }
    }

    bool proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        if (const NativeWeight* l = m_->native_weight(w))
            return native_proj(*l, w, x, y, n_in, n_out, n_tok, stream_);
        if (n_tok > 8) {
            if (q8_proj(w, x, y, n_in, n_out, n_tok)) return true;
            return m_->prefill_tc ? tc_proj_fast(w, x, y, n_in, n_out, n_tok)
                                  : tc_proj_precise(w, x, y, n_in, n_out, n_tok);
        }
        auto bx = m_->bf16x.find(w);
        if (bx != m_->bf16x.end()) {
            kernels::bf16x_proj(bx->second, x, y, n_in, n_out, n_tok, false, stream_);
            return true;
        }
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end())
            mx_proj(w, it->second, x, y, n_in, n_out, n_tok, stream_);
        else
            kernels::bf16_proj_small_rows(w, x, y, n_in, n_out, n_tok, stream_);
        return true;
    }

    bool proj_batch(const uint16_t* const* w, float* const* y, const int* n_out, int n_proj, const float* x,
                    int n_in, int n_tok) {
        if (n_proj <= 0) return true;
        if (n_tok <= 8 && n_proj <= m5k::kMmvqBatchMax) {
            bool done[m5k::kMmvqBatchMax] = {};
            if (!hk::bf16_tc_on()) {
                m5k::MmvqBatchDesc desc[m5k::kMmvqBatchMax];
                int n_native = 0;
                for (int i = 0; i < n_proj; ++i) {
                    const NativeWeight* l = m_->native_weight(w[i]);
                    if (l == nullptr) continue;
                    desc[n_native].w = w[i];
                    desc[n_native].y = y[i];
                    desc[n_native].type = l->type;
                    desc[n_native].n_out = n_out[i];
                    ++n_native;
                }
                if (n_native > 0 && ensure_native_act(x, n_in, n_tok, stream_) &&
                    m5k::iq_mmvq_batch(native_act_, n_in, n_tok, desc, n_native, stream_)) {
                    for (int i = 0; i < n_proj; ++i)
                        if (m_->native_weight(w[i]) != nullptr) done[i] = true;
                }
            }
            kernels::BF16BatchDesc bd[kernels::kBF16BatchMax];
            int map[kernels::kBF16BatchMax], nb = 0;
            for (int i = 0; i < n_proj; ++i) {
                if (done[i] || m_->native_weight(w[i]) != nullptr ||
                    m_->bf16x.find(w[i]) != m_->bf16x.end() ||
                    m_->mx_scales.find(w[i]) != m_->mx_scales.end())
                    continue;
                bd[nb].w = w[i];
                bd[nb].y = y[i];
                bd[nb].n_out = n_out[i];
                map[nb++] = i;
            }
            if (nb >= 2 && kernels::bf16_proj_batch(x, n_in, n_tok, bd, nb, stream_))
                for (int i = 0; i < nb; ++i) done[map[i]] = true;
            for (int i = 0; i < n_proj; ++i)
                if (!done[i] && !proj(w[i], x, y[i], n_in, n_out[i], n_tok)) return false;
            return true;
        }
        for (int i = 0; i < n_proj; ++i)
            if (!proj(w[i], x, y[i], n_in, n_out[i], n_tok)) return false;
        return true;
    }

    void dec_proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* st) {
        if (const NativeWeight* l = m_->native_weight(w)) {
            native_proj_or_fail(*l, w, x, y, n_in, n_out, n_tok, st);
            return;
        }
        auto bx = m_->bf16x.find(w);
        if (bx != m_->bf16x.end()) {
            kernels::bf16x_proj(bx->second, x, y, n_in, n_out, n_tok, false, st);
            return;
        }
        const auto mx = m_->mx_scales.find(w);
        if (mx != m_->mx_scales.end()) {
            mx_proj(w, mx->second, x, y, n_in, n_out, n_tok, st);
            return;
        }
        hk::bf16_proj(w, x, y, n_in, n_out, n_tok, st);
    }

    void dec_proj_relu2(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* st) {
        if (const NativeWeight* l = m_->native_weight(w)) {
            native_proj_or_fail(*l, w, x, y, n_in, n_out, n_tok, st);
            if (n_tok <= 8 && (n_out & 31) == 0) {
                const size_t need = (size_t) n_tok * (size_t) (n_out / 32) * kQ8_1BlockBytes;
                if (need <= native_act_bytes_) {
                    m5k::iq_clamped_relu2_quant(y, n_tok * n_out, y, native_act_, st);
                    mark_native_q8(y, n_out, n_tok);
                    return;
                }
            }
            kernels::clamped_relu2(y, (int) ((int64_t) n_tok * n_out), y, st);
            return;
        }
        auto bx = m_->bf16x.find(w);
        if (bx != m_->bf16x.end()) {
            kernels::bf16x_proj(bx->second, x, y, n_in, n_out, n_tok, true, st);
            return;
        }
        const auto mx = m_->mx_scales.find(w);
        if (mx != m_->mx_scales.end()) {
            mx_proj(w, mx->second, x, y, n_in, n_out, n_tok, st);
            kernels::clamped_relu2(y, (int) ((int64_t) n_tok * n_out), y, st);
            return;
        }
        kernels::bf16_proj_small_rows_relu2(w, x, y, n_in, n_out, n_tok, st);
    }

    void relu2_for_native_mmq(const uint16_t* w, float* x, int n_in, int n_tok, void* st) {
        const NativeWeight* l = m_->native_weight(w);
        if (l != nullptr && n_tok > 8 && mmq::built() && mmq::supported(l->type) && n_tok <= kMaxPrefillRows &&
            n_in <= kDenseHidden && (n_in & 255) == 0 && native_act_ != nullptr &&
            mmq::q8_bytes(n_tok, n_in) <= native_act_bytes_ &&
            mmq::clamped_relu2_quantize(x, native_act_, l->type, n_in, n_in, n_tok, st)) {
            native_act_valid_ = false;
            native_mmq_valid_ = true;
            native_mmq_x_ = x;
            native_mmq_n_in_ = n_in;
            native_mmq_n_tok_ = n_tok;
            native_mmq_layout_ = mmq::q8_1_layout(l->type);
            return;
        }
        kernels::clamped_relu2(x, (int) ((int64_t) n_tok * n_in), x, st);
    }

    void dec_proj_map_rows(const uint16_t* w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                           int n_tok, void* st) {
        if (m_->native_weight(w) != nullptr) {
            halo::log::error("halo mistral5", "native quantized output head does not support draft row mapping");
            std::abort();
        }
        auto bx = m_->bf16x.find(w);
        if (bx != m_->bf16x.end()) {
            kernels::bf16x_proj_map_rows(bx->second, map, x, y, n_in, n_out, n_tok, st);
            return;
        }
        const auto mx = m_->mx_scales.find(w);
        if (mx != m_->mx_scales.end()) {
            kernels::mxfp8_proj_map_rows(reinterpret_cast<const uint8_t*>(w), mx->second, map, x, y, n_in, n_out,
                                         n_tok, st);
            return;
        }
        kernels::bf16_proj_map_rows(w, map, x, y, n_in, n_out, n_tok, st);
    }

    bool gdp_window(const kernels::GdpProjections& raw, const float* x, int rows) {
        static constexpr int kOut[6] = {3072, 9216, 4608, 1536, 24, 72};
        bool any_native = false;
        for (int i = 0; i < 6; ++i)
            if (m_->native_weight(raw.weights[i]) != nullptr) {
                any_native = true;
                break;
            }
        if (any_native) {
            if (rows <= 8) {
                m5k::MmvqBatchDesc desc[6];
                int n_native = 0;
                for (int i = 0; i < 6; ++i) {
                    const NativeWeight* l = m_->native_weight(raw.weights[i]);
                    if (l == nullptr) continue;
                    desc[n_native].w = raw.weights[i];
                    desc[n_native].y = raw.outputs[i];
                    desc[n_native].type = l->type;
                    desc[n_native].n_out = kOut[i];
                    ++n_native;
                }
                if (n_native > 0 && ensure_native_act(x, kH, rows, stream_) &&
                    m5k::iq_mmvq_batch(native_act_, kH, rows, desc, n_native, stream_)) {
                    kernels::BF16BatchDesc bdesc[6];
                    int n_bf16 = 0;
                    bool batch_ok = rows >= 1;
                    for (int i = 0; i < 6; ++i) {
                        if (m_->native_weight(raw.weights[i]) != nullptr) continue;
                        if (m_->bf16x.find(raw.weights[i]) != m_->bf16x.end() ||
                            m_->mx_scales.find(raw.weights[i]) != m_->mx_scales.end())
                            batch_ok = false;
                        bdesc[n_bf16].w = raw.weights[i];
                        bdesc[n_bf16].y = raw.outputs[i];
                        bdesc[n_bf16].n_out = kOut[i];
                        ++n_bf16;
                    }
                    if (batch_ok && n_bf16 > 0 &&
                        kernels::bf16_proj_batch(x, kH, rows, bdesc, n_bf16, stream_))
                        return true;
                    for (int i = 0; i < 6; ++i)
                        if (m_->native_weight(raw.weights[i]) == nullptr)
                            if (!proj(raw.weights[i], x, raw.outputs[i], kH, kOut[i], rows)) return false;
                    return true;
                }
            }
            for (int i = 0; i < 6; ++i)
                if (!proj(raw.weights[i], x, raw.outputs[i], kH, kOut[i], rows)) return false;
            return true;
        }
        bool any_mx = false;
        for (int i = 0; i < 6; ++i)
            if (m_->mx_scales.find(raw.weights[i]) != m_->mx_scales.end()) {
                any_mx = true;
                break;
            }
        if (any_mx) {
            for (int i = 0; i < 6; ++i)
                if (!proj(raw.weights[i], x, raw.outputs[i], kH, kOut[i], rows)) return false;
            return true;
        }
        kernels::Bf16xGdp bx{};
        bool any = false, all = true;
        for (int i = 0; i < 6; ++i) {
            auto it = m_->bf16x.find(raw.weights[i]);
            if (it != m_->bf16x.end()) {
                bx.weights[i] = it->second;
                any = true;
            } else {
                all = false;
            }
            bx.outputs[i] = raw.outputs[i];
        }
        if (!any) {
            kernels::gdp_project_window(raw, x, rows, stream_);
            return true;
        }
        if (!all) return false;
        kernels::bf16x_gdp_project_window(bx, x, rows, stream_);
        return true;
    }

    bool upload_expert(uint8_t* dst, int layer, int expert, cudaStream_t stream) {
        const uint8_t* src = m_->expert_blob(layer, expert);
        const uint64_t bytes = (uint64_t) m_->expert_blob_bytes(layer);
        if (m_->native_experts || !stage_ || m_->expert_source.pinned(layer, expert))
            return cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
        // Stage the next mapped blob while DMA consumes the previous one. Only reuse a completed slot.
        const int i = next_upload_;
        next_upload_ = (i + 1) % kUploadSlots;
        if (cudaEventSynchronize(upload_done_[i]) != cudaSuccess) return false;
        uint8_t* buf = upload_host_ + i * kBlobBytes;
        const bool sent = stage_->upload(buf, src, [&](size_t offset, size_t size) noexcept {
            return cudaMemcpyAsync(dst + offset, buf + offset, size, cudaMemcpyHostToDevice, stream) == cudaSuccess;
        });
        return sent && cudaEventRecord(upload_done_[i], stream) == cudaSuccess;
    }

    bool run_native_expert_group(int layer, int start, int count, const uint64_t* host_blob_ptrs,
                                 const int32_t* host_rows, const int32_t* host_flush, const int32_t* rows_dev,
                                 const float* x_rows, float* partials, void* stream,
                                 const uint8_t* xq_src, int xq_src_rows, uint8_t* xq_dst, size_t xq_dst_bytes) {
        if (!m_->native_experts || layer < 0 || (size_t) layer >= m_->native_layers.size() ||
            nat_xq_ == nullptr || nat_h_ == nullptr || nat_hact_ == nullptr || nat_hq_ == nullptr ||
            group_h_ == nullptr || native_act_ == nullptr || rows_dev == nullptr)
            return false;
        const NativeExpertFormat& f = m_->native_layers[(size_t) layer];
        int max_row = -1;
        bool decode_rows = true;
        for (int r = 0; r < count; ++r) {
            const int row = host_rows[r];
            if (row < 0 || row >= prefill_rows_) return false;
            max_row = std::max(max_row, row);
            if (row >= kMaxWindow) decode_rows = false;
        }
        const bool decode_grouped = decode_rows && count <= kMaxWindow * kTopK;
        const bool prompt_grouped = !decode_rows && max_row + 1 <= kNativeGroupedRows && count <= kGroupEntries;
        const bool use_grouped = (decode_grouped || prompt_grouped) && count > 0 && group_blob_dev_ != nullptr &&
                                 nat_xq_ != nullptr && nat_hq_ != nullptr;
        int grouped_entries = count;
        bool prompt_split = false;
        if (prompt_grouped) {
            int prefix = 0, scan = 0;
            while (scan < count) {
                int next = scan + 1;
                while (next < count && host_blob_ptrs[next] == host_blob_ptrs[scan]) ++next;
                if (next - scan > kMaxWindow) break;
                prefix = next;
                scan = next;
            }
            bool tail_hot = true;
            for (int k = scan; k < count;) {
                int next = k + 1;
                while (next < count && host_blob_ptrs[next] == host_blob_ptrs[k]) ++next;
                if (next - k <= kMaxWindow) {
                    tail_hot = false;
                    break;
                }
                k = next;
            }
            prompt_split = tail_hot;
            grouped_entries = prompt_split ? prefix : count;
        } else if (!decode_grouped) {
            grouped_entries = 0;
        }
        if (use_grouped && grouped_entries > 0) {
            uint8_t* xq = static_cast<uint8_t*>(nat_xq_);
            uint8_t* hq = static_cast<uint8_t*>(nat_hq_);
            if (cudaMemcpyAsync(group_blob_dev_ + start, host_blob_ptrs, (size_t) grouped_entries * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess)
                return false;
            halo::kernels::quantize_q8_1_rows(x_rows, max_row + 1, kMoeLatent, xq, stream);
            m5k::iq_native_single_w1_grouped(
                f.w1_type, (size_t) halo::kernels::iq_row_bytes(f.w1_type, kMoeLatent), group_blob_dev_ + start,
                rows_dev, grouped_entries, max_row + 1, xq, group_h_, stream);
            m5k::iq_native_act_quant_grouped(group_h_, grouped_entries, hq, stream);
            m5k::iq_native_single_w2_grouped(
                f.w2_type, (size_t) halo::kernels::iq_row_bytes(f.w2_type, kMoeHidden), (size_t) f.w1_bytes,
                group_blob_dev_ + start, grouped_entries, hq, partials + (size_t) start * kMoeLatent, stream);
            if (grouped_entries == count) return true;
        }
        const bool compacted = prompt_grouped && prompt_split && use_grouped;
        const bool grouped_all = use_grouped;
        int i = compacted ? grouped_entries : 0;
        const bool cached_xq = xq_src != nullptr && xq_src_rows > 0 && xq_dst != nullptr && xq_dst_bytes > 0;
        uint8_t* const q8_buf = cached_xq ? xq_dst : native_act_;
        const size_t q8_avail = cached_xq ? xq_dst_bytes : native_act_bytes_;
        mmq::MatrixGroup group;
        int pending_n = 0, pending_entry = 0, pending_max = 0;
        auto flush_pending = [&]() -> bool {
            if (pending_n == 0) return true;
            if (!mmq::built() || !mmq::supported(f.w1_type) || !mmq::supported(f.w2_type) ||
                mmq::q8_bytes(pending_max, kMoeHidden) > q8_avail)
                return false;
            native_act_valid_ = false;
            native_mmq_valid_ = false;
            if (!mmq_ctx_) mmq_ctx_ = std::make_unique<mmq::Context>();
            const int rows = group.bounds[pending_n];
            // Keep the per-expert partition when the activation arena cannot hold the batch.
            const bool batch = pending_n > 1 && mmq::q8_bytes(rows, kMoeHidden) <= q8_avail;
            mmq::Product p;
            p.n = batch ? pending_n : 1;
            p.group = batch ? &group : nullptr;
            p.xq = q8_buf;
            for (int k = 0; k < pending_n; k += p.n) {
                const int at = pending_entry + group.bounds[k];
                const int n = batch ? rows : group.bounds[k + 1] - group.bounds[k];
                if (cached_xq)
                    mmq::gather_q8(xq_src, xq_src_rows, rows_dev + at, q8_buf, n, kMoeLatent, stream);
                else
                    mmq::quantize(x_rows, rows_dev + at, q8_buf, f.w1_type, kMoeLatent, kMoeLatent, n, stream);
                p.w = batch ? nullptr : group.weights[k];
                p.type = f.w1_type;
                p.w_rows = p.ld_dst = kMoeHidden;
                p.w_cols = kMoeLatent;
                p.total_rows = n;
                p.max_rows = batch ? pending_max : n;
                p.dst = group_h_;
                mmq_ctx_->run(p, stream);
                if (!mmq::clamped_relu2_quantize(group_h_, q8_buf, f.w2_type, kMoeHidden, kMoeHidden, n, stream)) {
                    kernels::clamped_relu2(group_h_, n * kMoeHidden, group_h_, stream);
                    mmq::quantize(group_h_, nullptr, q8_buf, f.w2_type, kMoeHidden, kMoeHidden, n, stream);
                }
                for (int j = k; j < k + p.n; ++j) group.weights[j] += f.w1_bytes;
                p.w = batch ? nullptr : group.weights[k];
                p.type = f.w2_type;
                p.w_rows = p.ld_dst = kMoeLatent;
                p.w_cols = kMoeHidden;
                p.dst = partials + (size_t) (start + at) * kMoeLatent;
                mmq_ctx_->run(p, stream);
            }
            pending_n = 0;
            pending_max = 0;
            return true;
        };
        while (i < count) {
            const uint64_t expert_ptr = host_blob_ptrs[i];
            int j = i + 1;
            while (j < count && host_blob_ptrs[j] == expert_ptr) ++j;
            const int n = j - i;
            if (n > kGroupEntries || count > kGroupEntries) return false;
            if (n <= kMaxWindow) {
                if (compacted) return false;
                if (grouped_all) {
                    if (!flush_pending()) return false;
                    i = j;
                    continue;
                }
                if (!flush_pending()) return false;
                m5k::quantize_q8_1_rows_indexed(x_rows, rows_dev + i, n, kMoeLatent, nat_xq_, stream);
                halo::kernels::iq_mmvq(f.w1_type, reinterpret_cast<const void*>(expert_ptr), nat_xq_, nat_h_,
                                       kMoeLatent, kMoeHidden, n, stream);
                m5k::iq_clamped_relu2_quant(nat_h_, n * kMoeHidden, nat_hact_, nat_hq_, stream);
                halo::kernels::iq_mmvq(f.w2_type,
                                       reinterpret_cast<const void*>(expert_ptr + f.w1_bytes), nat_hq_,
                                       partials + (size_t) (start + i) * kMoeLatent,
                                       kMoeHidden, kMoeLatent, n, stream);
            } else {
                if (compacted && host_flush != nullptr && host_flush[i] != 0)
                    if (!flush_pending()) return false;
                if (pending_n == mmq::kBlobGroupMax || group.bounds[pending_n] + n > kGroupEntries)
                    if (!flush_pending()) return false;
                if (pending_n == 0) pending_entry = i;
                group.weights[pending_n] = reinterpret_cast<const uint8_t*>(expert_ptr);
                group.bounds[pending_n + 1] = group.bounds[pending_n] + n;
                ++pending_n;
                pending_max = std::max(pending_max, n);
            }
            i = j;
        }
        return flush_pending();
    }

    bool join_uploads(cudaStream_t consumer) {
        return cudaEventRecord(uploads_ready_, upload_stream_) == cudaSuccess &&
               cudaStreamWaitEvent(consumer, uploads_ready_, 0) == cudaSuccess;
    }

    int layer_slots(int layer) const {
        return m_->layer_owned_slots(layer);
    }

    int32_t find_free_slot(int layer) const {
        int32_t unowned = -1;
        const int64_t need = m_->expert_blob_bytes(layer);
        for (size_t s = 0; s < m_->slot_expert.size(); ++s) {
            if (m_->slot_expert[s] != -1 || !m_->expert_cache.slot_backed((int32_t) s)) continue;
            if (m_->expert_cache.slot_capacity((int32_t) s) < need) continue;
            if (m_->slot_layer[s] == layer) return (int32_t) s;
            if (m_->slot_layer[s] == -1 && unowned < 0) unowned = (int32_t) s;
        }
        return unowned;
    }

    bool dev_tail_usable() const {
        return dev_tail_ && cpu_assist_ && m_->cache_ready && m_->expert_cache.valid() && !m_->slot_expert.empty() &&
               m_->cpu_pool && m_->cpu_pool->usable();
    }

    bool dev_tail_target_eligible(int T) const {
        return T >= 1 && T <= kMaxWindow && m_->target_plan_supported && dev_tail_usable() &&
               m_->expert_cache.resident() >= m_->expert_cache.slots();
    }

    bool dev_tail_mtp_eligible() const {
        return dev_tail_usable() && m_->expert_layers > kMtpLayer && !m_->native_layer(kMtpLayer) &&
               layer_slots(kMtpLayer) > 0;
    }

    bool ensure_dev_moe_slot_ptrs() {
        const int64_t full = m_->expert_cache.full_slots();
        if (full <= 0) return false;
        if (dev_slot_ptrs_dev_ != nullptr && dev_slot_ptrs_count_ >= full) return true;
        void* pin = nullptr;
        void* dev = nullptr;
        if (cudaHostAlloc(&pin, (size_t) full * sizeof(uint64_t), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaMalloc(&dev, (size_t) full * sizeof(uint64_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(pin);
            return false;
        }
        if (dev_slot_ptrs_dev_ != nullptr) disable_graphs();
        pinned_.push_back(pin);
        owned_.push_back(dev);
        dev_slot_ptrs_pin_ = static_cast<uint64_t*>(pin);
        dev_slot_ptrs_dev_ = static_cast<uint64_t*>(dev);
        dev_slot_ptrs_count_ = full;
        return true;
    }

    bool upload_dev_res(int reset_layer0, int reset_layers) {
        if (!ensure_dev_moe_slot_ptrs()) return false;
        const size_t need = (size_t) m_->expert_layers * (size_t) kExperts;
        if (m_->expert_cache.residency_table_size() < need) return false;
        const uint64_t address_version = m_->expert_cache.address_version();
        const uint64_t residency_version = m_->expert_cache.residency_version();
        const bool ptr_changed =
            address_version != dev_slot_ptrs_version_ || dev_res_slot_count_ != dev_slot_ptrs_count_;
        const bool res_changed = residency_version != dev_res_version_ || ptr_changed;
        const int32_t* res = m_->expert_cache.residency_table();
        if (ptr_changed) {
            for (int64_t s = 0; s < dev_slot_ptrs_count_; ++s) {
                const uint8_t* p = m_->expert_cache.slot_backed((int32_t) s)
                                       ? m_->expert_cache.device_slot((int32_t) s)
                                       : nullptr;
                dev_slot_ptrs_pin_[s] = p != nullptr ? (uint64_t) p : 0ull;
            }
        }
        for (int l = reset_layer0; l < reset_layer0 + reset_layers; ++l) {
            dev_mailboxes_h_[(size_t) l].ready = 0;
            dev_mailboxes_h_[(size_t) l].ack = 0;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (ptr_changed &&
            cudaMemcpyAsync(dev_slot_ptrs_dev_, dev_slot_ptrs_pin_,
                            (size_t) dev_slot_ptrs_count_ * sizeof(uint64_t), cudaMemcpyHostToDevice,
                            stream_) != cudaSuccess)
            return false;
        if (res_changed &&
            cudaMemcpyAsync(dev_res_, res, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        if (ptr_changed) {
            dev_slot_ptrs_version_ = address_version;
            dev_res_slot_count_ = dev_slot_ptrs_count_;
        }
        if (res_changed) dev_res_version_ = residency_version;
        return true;
    }

    bool copy_with_router(int layer, int rows) const {
        return cpu_assist_ && rows <= kMaxWindow && layer < kMoeLayers && m_->native_layer(layer);
    }

    bool publish_host_router(int layer, int rows) {
        // The shortcut is ready with the router. One event covers both copies before the mixer runs.
        if (copy_with_router(layer, rows) &&
            cudaMemcpyAsync(cpu_x_host_, moe_latent_in_, (size_t) rows * kMoeLatent * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return false;
        return cudaMemcpyAsync(router_ids_host_, router_ids_dev_, (size_t) rows * kTopK * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
               cudaEventRecord(router_event_, stream_) == cudaSuccess;
    }

    bool publish_dev_moe_layer(int layer, int T, int seq, const float* x_in) {
        if (dev_slot_ptrs_dev_ == nullptr || dev_slot_ptrs_count_ <= 0) return false;
        DeviceMoeLayerPlan* plan = dev_plans_ + layer;
        MoeLayerMailbox* mb_d = dev_mailboxes_d_ + layer;
        kernels::mxfp4_device_plan(router_ids_dev_, T, kTopK, kExperts, seq, dev_res_ + (size_t) layer * kExperts,
                                   dev_slot_ptrs_dev_, (int) dev_slot_ptrs_count_, plan, mb_d, x_in, kMoeLatent,
                                   stream_);
        if (m_->native_layer(layer)) {
            // Native scratch stays separate from the mixer and shared FFN until the combine.
            if (cudaEventRecord(router_event_, stream_) != cudaSuccess ||
                cudaStreamWaitEvent(moe_stream_, router_event_, 0) != cudaSuccess)
                return false;
            const int max_entries = T * kTopK;
            const NativeExpertFormat& f = m_->native_layers[(size_t) layer];
            halo::kernels::quantize_q8_1_rows(x_in, T, kMoeLatent, nat_xq_, moe_stream_);
            if (!m5k::iq_native_single_w1_grouped_dev(
                    f.w1_type, (size_t) halo::kernels::iq_row_bytes(f.w1_type, kMoeLatent), plan->vram_blobs,
                    plan->vram_start, plan->vram_count, plan->vram_rows, &plan->n_vram_tasks, max_entries, nat_xq_,
                    group_h_, max_entries, moe_stream_) ||
                !m5k::iq_native_act_quant_grouped_dev(group_h_, &plan->n_vram, max_entries, nat_hq_,
                                                               moe_stream_) ||
                !m5k::iq_native_single_w2_grouped_dev(
                    f.w2_type, (size_t) halo::kernels::iq_row_bytes(f.w2_type, kMoeHidden), (size_t) f.w1_bytes,
                    plan->vram_blobs, plan->vram_start, plan->vram_count, &plan->n_vram_tasks, max_entries, nat_hq_,
                    expert_partials_, max_entries, moe_stream_) ||
                cudaEventRecord(moe_done_, moe_stream_) != cudaSuccess)
                return false;
        }
        return true;
    }

    bool finish_dev_moe_layer(int layer, int T, int seq, const float* x_in, float* out) {
        DeviceMoeLayerPlan* plan = dev_plans_ + layer;
        MoeLayerMailbox* mb_d = dev_mailboxes_d_ + layer;
        if (m_->native_layer(layer)) {
            if (cudaStreamWaitEvent(stream_, moe_done_, 0) != cudaSuccess) return false;
        } else {
            const int max_entries = T * kTopK;
            uint16_t* h_act = reinterpret_cast<uint16_t*>(group_h_);
            const uint16_t* split_x = prepare_moe_split(x_in, T, stream_);
            if (!kernels::mxfp4_prefill_grouped_w1_dev(plan->vram_blobs, plan->vram_start, plan->vram_count,
                                                       plan->vram_rows, &plan->n_vram_tasks, x_in, h_act,
                                                       moe_terms_, max_entries, stream_, split_x) ||
                !kernels::mxfp4_prefill_grouped_w2_dev(plan->vram_blobs, plan->vram_start, plan->vram_count,
                                                       &plan->n_vram_tasks, h_act, expert_partials_, max_entries,
                                                       stream_, m_->colmajor_down_))
                return false;
        }
        kernels::mxfp4_expert_combine_dev_wait(plan->order, plan->kind, expert_w_dev_, expert_partials_,
                                               mb_d->partials, T, kTopK, kMoeLatent, out, &plan->n_cpu, &mb_d->ack,
                                               (uint32_t) seq, &plan->wait_release, stream_);
        return true;
    }

    bool prepare_cpu_groups(const NativeExpertFormat* native, const float* x, int rows, int entries) {
        if (native) {
            const size_t xbytes = (size_t) rows * kCpuNativeXqBytes;
            const size_t hbytes = (size_t) entries * kCpuNativeHqBytes;
            if (cpu_native_xq_work_.size() < xbytes) cpu_native_xq_work_.resize(xbytes);
            if (cpu_native_hq_work_.size() < hbytes) cpu_native_hq_work_.resize(hbytes);
            return cpu_native_quant_x(x, rows, cpu_native_xq_work_.data());
        }
        const size_t need = (size_t) entries * kMoeHidden;
        if (cpu_h_work_.size() < need) cpu_h_work_.resize(need);
        return true;
    }

    CpuGroup cpu_group(const uint8_t* blob, const int32_t* rows, int count, float* partials, int off, bool native) {
        return {blob, rows, count, partials + (size_t) off * kMoeLatent,
                native ? nullptr : cpu_h_work_.data() + (size_t) off * kMoeHidden,
                native ? cpu_native_hq_work_.data() + (size_t) off * kCpuNativeHqBytes : nullptr};
    }

    bool start_cpu_groups(const NativeExpertFormat* native, const float* x, std::span<const CpuGroup> groups,
                          CpuTiles tiles) {
        if (!native) return m_->cpu_pool->start(groups, tiles, x);
        const CpuNativeFmt fmt{native->w1_type, native->w2_type,
                               (size_t) halo::kernels::iq_row_bytes(native->w1_type, kMoeLatent),
                               (size_t) halo::kernels::iq_row_bytes(native->w2_type, kMoeHidden),
                               (size_t) native->w1_bytes, cpu_native_xq_work_.data()};
        return m_->cpu_pool->start_native(groups, tiles, fmt);
    }

    bool serve_dev_moe_one(int layer, int label, uint32_t seq, int entries, size_t base,
                           std::vector<int32_t>* ids_out, std::vector<uint8_t>* kind_out,
                           std::atomic<bool>* cancel, std::string& err) {
        MoeLayerMailbox* mb = dev_mailboxes_h_ + layer;
        const auto t0 = std::chrono::steady_clock::now();
        int spins = 0;
        while (*(volatile uint32_t*) &mb->ready < seq) {
            if (cancel->load(std::memory_order_acquire)) return false;
            if (spins++ < 4096) {
                _mm_pause();
                continue;
            }
            spins = 0;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) {
                err = "mistral5: device-planned MoE layer " + std::to_string(label) + " never became ready";
                return false;
            }
            std::this_thread::yield();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (ids_out != nullptr && kind_out != nullptr) {
            for (int i = 0; i < entries; ++i) {
                (*ids_out)[base + (size_t) i] = mb->ids[i];
                (*kind_out)[base + (size_t) i] = (uint8_t) mb->kind[i];
            }
        }
        bool failed = false;
        const NativeExpertFormat* nf = layer >= 0 && (size_t) layer < m_->native_layers.size() &&
                                               !m_->native_layers[(size_t) layer].mxfp4
                                           ? &m_->native_layers[(size_t) layer]
                                           : nullptr;
        if (mb->n_cpu > 0) {
            CpuGroup groups[kDevMoeMaxEntries];
            const int n_groups = mb->n_cpu_groups;
            const CpuTiles tiles = nf ? native_decode_tiles(nf->w1_type, nf->w2_type, n_groups, true)
                                      : (n_groups >= 8 ? CpuTiles{512, 128} : CpuTiles{256, 64});
            if (n_groups <= 0 || n_groups > entries || entries > kDevMoeMaxEntries ||
                !prepare_cpu_groups(nf, mb->x, entries / kTopK, entries)) {
                err = "mistral5: CPU expert preparation failed at layer " + std::to_string(label);
                failed = true;
            }
            for (int g = 0; !failed && g < n_groups; ++g) {
                const int e = mb->cpu_group_expert[g];
                const int off = mb->cpu_group_offset[g];
                const int count = mb->cpu_group_count[g];
                if (e < 0 || e >= kExperts || off < 0 || count <= 0 || count > entries - off) {
                    err = "mistral5: invalid device-planned CPU expert group at layer " + std::to_string(label);
                    failed = true;
                    break;
                }
                const uint8_t* blob = nullptr;
                try {
                    blob = m_->expert_blob(layer, e);
                } catch (const std::exception& ex) {
                    err = std::string("mistral5: CPU expert blob: ") + ex.what();
                    failed = true;
                    break;
                }
                groups[g] = cpu_group(blob, mb->cpu_rows + off, count, mb->partials, off, nf != nullptr);
            }
            if (!failed && !start_cpu_groups(nf, mb->x, {groups, (size_t) n_groups}, tiles)) {
                err = "mistral5: invalid CPU expert batch at layer " + std::to_string(label);
                failed = true;
            }
            if (!failed) m_->cpu_pool->wait();
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t*) &mb->ack = seq;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return !failed;
    }

    bool serve_dev_moe_layers(int T, int layer0, int layers, std::atomic<bool>* cancel, std::string& err) {
        const int entries = T * kTopK;
        for (int l = 0; l < layers; ++l) {
            if (!serve_dev_moe_one(layer0 + l, l, (uint32_t) (l + 1), entries, 0, nullptr, nullptr, cancel, err))
                return false;
        }
        return true;
    }

    bool serve_dev_moe_repeats(int T, int layer, int repeats, std::vector<int32_t>& ids_out,
                               std::vector<uint8_t>& kind_out, std::atomic<bool>* cancel, std::string& err) {
        const int entries = T * kTopK;
        const size_t total = (size_t) repeats * (size_t) entries;
        ids_out.resize(total);
        kind_out.resize(total);
        for (int r = 0; r < repeats; ++r) {
            if (!serve_dev_moe_one(layer, r, (uint32_t) (r + 1), entries, (size_t) r * (size_t) entries, &ids_out,
                                   &kind_out, cancel, err))
                return false;
        }
        return true;
    }

    template <class IdAt, class KindAt>
    void apply_dev_moe_layer_stats(int layer, int entries, IdAt id_at, KindAt kind_at, int64_t& hits,
                                   int64_t& lookups) {
        uint64_t* heat = m_->expert_heat.data() + (size_t) layer * (size_t) kExperts;
        age_expert_heat(heat, kExperts);
        float* const use = m_->adapt_enabled() && !m_->expert_usage.empty()
                               ? m_->expert_usage.data() + (size_t) layer * (size_t) kExperts
                               : nullptr;
        uint8_t seen[kExperts] = {};
        for (int i = 0; i < entries; ++i) {
            const int e = id_at(i);
            const int kind = kind_at(i);
            ++lookups;
            if (kind == 0) ++hits;
            if (e < 0 || e >= kExperts) continue;
            ++heat[e];
            if (use != nullptr) use[e] += 1.0f;
            if (kind == 0 && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                const int32_t slot = m_->expert_cache.slot_of(layer, e);
                if (slot >= 0 && (size_t) slot < m_->slot_stamp.size())
                    m_->slot_stamp[(size_t) slot] = ++m_->use_clock;
            }
        }
    }

    void credit_dev_moe_stats(int64_t hits, int64_t lookups) {
        lookups_ += lookups;
        hits_ += hits;
        if (m_->adapt_rate_measuring) {
            m_->adapt_rate_lookups += lookups;
            m_->adapt_rate_hits += hits;
        }
    }

    bool apply_dev_moe_stats(int layer0, int layers, int entries, const std::vector<int32_t>& ids,
                             const std::vector<uint8_t>& kind) {
        const size_t need = (size_t) layers * (size_t) entries;
        if (ids.size() != need || kind.size() != need) return false;
        int64_t hits = 0, lookups = 0;
        for (int l = 0; l < layers; ++l) {
            const int layer = layer0 + l;
            apply_dev_moe_layer_stats(
                layer, entries,
                [&](int i) { return ids[(size_t) l * (size_t) entries + (size_t) i]; },
                [&](int i) { return (int) kind[(size_t) l * (size_t) entries + (size_t) i]; }, hits, lookups);
        }
        credit_dev_moe_stats(hits, lookups);
        return true;
    }

    bool apply_dev_moe_mailbox_stats(int layer0, int layers, int entries) {
        if (dev_mailboxes_h_ == nullptr) return false;
        int64_t hits = 0, lookups = 0;
        for (int l = 0; l < layers; ++l) {
            const int layer = layer0 + l;
            const MoeLayerMailbox* mb = dev_mailboxes_h_ + layer;
            apply_dev_moe_layer_stats(
                layer, entries, [&](int i) { return mb->ids[i]; }, [&](int i) { return mb->kind[i]; }, hits,
                lookups);
        }
        credit_dev_moe_stats(hits, lookups);
        return true;
    }

    bool launch_grouped_task_chunk(const uint64_t* task_blob_h, const int32_t* task_start_h,
                                   const int32_t* task_rows_h, int ntasks, int chunk_start,
                                   const int32_t* token_rows_dev, cudaStream_t work,
                                   const uint16_t* split_x) {
        if (ntasks <= 0) return true;
        uint8_t* const task_base = reinterpret_cast<uint8_t*>(group_blob_dev_);
        const size_t blobs_bytes = (size_t) ntasks * sizeof(uint64_t);
        const size_t starts_bytes = (size_t) ntasks * sizeof(int32_t);
        const size_t total_bytes = blobs_bytes + 2 * starts_bytes;
        alignas(16) uint8_t packed[kMoePrefillTaskMax * (sizeof(uint64_t) + 2 * sizeof(int32_t))];
        std::memcpy(packed, task_blob_h, blobs_bytes);
        std::memcpy(packed + blobs_bytes, task_start_h, starts_bytes);
        std::memcpy(packed + blobs_bytes + starts_bytes, task_rows_h, starts_bytes);
        if (cudaMemcpyAsync(task_base, packed, total_bytes, cudaMemcpyHostToDevice, work) != cudaSuccess)
            return false;
        uint64_t* const task_blob_dev = reinterpret_cast<uint64_t*>(task_base);
        int32_t* const task_start_dev = reinterpret_cast<int32_t*>(task_base + blobs_bytes);
        int32_t* const task_rows_dev = reinterpret_cast<int32_t*>(task_base + blobs_bytes + starts_bytes);
        return kernels::mxfp4_prefill_grouped_w1(task_blob_dev, task_start_dev, task_rows_dev, ntasks,
                                                token_rows_dev + chunk_start, moe_latent_in_,
                                                reinterpret_cast<uint16_t*>(group_h_),
                                                moe_terms_, work, split_x) &&
               kernels::mxfp4_prefill_grouped_w2(
                   task_blob_dev, task_start_dev, task_rows_dev, ntasks,
                   reinterpret_cast<const uint16_t*>(group_h_),
                   expert_partials_ + (size_t) chunk_start * kMoeLatent, work, m_->colmajor_down_);
    }

    bool upload_group_plan(const ExpertGroupPlan& plan, int32_t* rows, bool indexed_w2, cudaStream_t work) {
        const int entries = plan.entries;
        int32_t* order = rows + entries;
        for (int i = 0; i < entries; ++i) {
            const auto& use = plan.uses[(size_t) i];
            rows[i] = use.row;
            order[use.row * kTopK + use.sel] = i;
        }
        if (indexed_w2) std::iota(order + entries, order + 2 * entries, 0);
        const size_t words = (size_t) entries * (indexed_w2 ? 3 : 2);
        return cudaMemcpyAsync(group_rows_dev_, rows, words * sizeof(int32_t), cudaMemcpyHostToDevice, work) == cudaSuccess;
    }

    bool run_grouped_moe_layer_major(int layer, int T, const ExpertGroupPlan& plan) {
        const int entries = plan.entries;
        update_expert_history(plan, m_->expert_heat.data() + (size_t) layer * kExperts, kExperts);
        lookups_ += entries;
        hits_ += entries;
        const size_t layer_off = (size_t) layer * (size_t) prefill_rows_ * (size_t) kTopK;
        const cudaStream_t work = moe_stream_;
        if (!upload_group_plan(plan, group_rows_host_ + 3 * layer_off, false, work)) {
            halo::log::error("halo mistral5", "layer-major group copy failed: %s", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        uint8_t all_res[kExperts];
        std::fill(all_res, all_res + kExperts, (uint8_t) 1);
        const auto chunks = chunk_expert_group_plan(plan, all_res, kExperts, kGroupEntries, kGroupScratchBlobs);
        int chunk_index = 0;
        for (const ExpertGroupChunk& ch : chunks) {
            uint64_t task_blob_h[kMoePrefillTaskMax];
            int32_t task_start_h[kMoePrefillTaskMax];
            int32_t task_rows_h[kMoePrefillTaskMax];
            int ntasks = 0;
            bool uploaded = false;
            for (int i = ch.start; i < ch.start + ch.count;) {
                const int e = plan.uses[(size_t) i].expert;
                int end = i + 1;
                while (end < ch.start + ch.count && plan.uses[(size_t) end].expert == e) ++end;
                const int32_t slot =
                    m_->expert_cache.valid() ? m_->expert_cache.slot_of(layer, e) : -1;
                const uint8_t* src = nullptr;
                if (slot >= 0 && m_->expert_cache.slot_backed(slot)) {
                    src = m_->expert_cache.device_slot(slot);
                } else {
                    uint8_t* dst = lm_layer_buf_ + (size_t) e * m_->expert_slot_bytes_;
                    if (!lm_loaded_[e]) {
                        if (!upload_expert(dst, layer, e, upload_stream_)) {
                            halo::log::error("halo mistral5", "layer-major expert upload failed");
                            return false;
                        }
                        lm_loaded_[e] = true;
                        uploaded = true;
                    }
                    src = dst;
                }
                const uint64_t ptr = (uint64_t) reinterpret_cast<uintptr_t>(src);
                for (int off = i; off < end; off += kMoePrefillTaskRows) {
                    if (ntasks >= kMoePrefillTaskMax) return false;
                    task_blob_h[ntasks] = ptr;
                    task_start_h[ntasks] = off - ch.start;
                    task_rows_h[ntasks] = std::min(kMoePrefillTaskRows, end - off);
                    ++ntasks;
                }
                i = end;
            }
            if (uploaded) {
                cudaEvent_t ev = lm_chunk_done_[chunk_index & 7];
                if (cudaEventRecord(ev, upload_stream_) != cudaSuccess ||
                    cudaStreamWaitEvent(work, ev, 0) != cudaSuccess) {
                    halo::log::error("halo mistral5", "layer-major upload event failed: %s",
                                     cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
            }
            ++chunk_index;
            if (!launch_grouped_task_chunk(task_blob_h, task_start_h, task_rows_h, ntasks, ch.start,
                                           group_rows_dev_, work, nullptr)) {
                halo::log::error("halo mistral5", "layer-major grouped chunk failed: %s",
                                 cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        kernels::mxfp4_expert_combine(group_rows_dev_ + entries, expert_w_dev_, expert_partials_, T, kTopK, kMoeLatent,
                                      moe_latent_out_, work);
        if (cudaEventRecord(moe_done_, work) != cudaSuccess ||
            cudaStreamWaitEvent(stream_, moe_done_, 0) != cudaSuccess ||
            cudaEventRecord(moe_slots_done_, work) != cudaSuccess) {
            halo::log::error("halo mistral5", "layer-major combine event failed: %s", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        return true;
    }

    // The router event retires the preceding layer before this block reuses its scratch.
    bool run_grouped_moe(int layer, int T, int capacity, PcieWindow pcie_window) {
        const bool native = m_->native_layer(layer);
        ExpertGroupPlan plan = build_expert_group_plan(router_ids_host_, T, kTopK, kExperts);
        if (!native && lm_layer_ >= 0 && lm_layer_buf_ != nullptr && lm_layer_ == layer)
            return run_grouped_moe_layer_major(layer, T, plan);
        const int entries = plan.entries;
        const size_t base_e = (size_t) layer * kExperts;
        uint64_t* heat = m_->expert_heat.data() + base_e;

        uint8_t cached[kExperts] = {};
        for (int e = 0; e < kExperts; ++e)
            cached[e] = m_->expert_cache.valid() && m_->expert_cache.slot_of(layer, e) >= 0 ? 1 : 0;
        update_expert_history(plan, heat, kExperts);
        if (m_->adapt_enabled() && !m_->expert_usage.empty()) {
            float* use = m_->expert_usage.data() + base_e;
            for (size_t g = 0; g < plan.group_expert.size(); ++g)
                use[plan.group_expert[g]] += (float) plan.group_count[g];
        }
        std::vector<uint8_t> resident =
            select_resident_experts_frozen(plan, cached, heat, kExperts, capacity);
        for (const auto& ev : m_->vrefill_pending)
            if (ev.layer == layer) resident[(size_t) ev.expert] = 0;
        for (const auto& job : m_->adapt_jobs_)
            if (job.layer == layer) resident[(size_t) job.expert] = 0;
        for (const auto& job : m_->adapt_jobs_)
            if (job.old_layer == layer && job.old_expert >= 0) resident[(size_t) job.old_expert] = 0;

        // Cache hit counters for this block (cache contents before this block's expert loads).
        for (size_t g = 0; g < plan.group_expert.size(); ++g) {
            const int e = plan.group_expert[g];
            lookups_ += plan.group_count[g];
            if (cached[e]) hits_ += plan.group_count[g];
            if (m_->adapt_rate_measuring) {
                m_->adapt_rate_lookups += plan.group_count[g];
                if (cached[e]) m_->adapt_rate_hits += plan.group_count[g];
            }
        }

        const bool pipeline = T > kMaxWindow;
        const bool tensor = !native && (T >= 512 || m_->colmajor_down_);
        const bool async_moe = !pipeline && !tensor;
        struct FreedOld {
            int32_t layer;
            int32_t expert;
        };
        std::unordered_map<int32_t, FreedOld> freed_old;
        // Only retained experts are ready. New admissions share the upload budget with streamed misses.
        for (int e = 0; e < kExperts; ++e) {
            if (cached[e] && !resident[(size_t) e]) {
                cached[e] = 0;
                const int32_t slot = m_->expert_cache.slot_of(layer, e);
                m_->expert_cache.evict(layer, e);
                if (slot >= 0 && (size_t) slot < m_->slot_expert.size()) {
                    m_->slot_expert[(size_t) slot] = -1;
                    m_->slot_layer[(size_t) slot] = (int32_t) layer;
                    freed_old[slot] = {layer, e};
                }
            }
        }
        // The router event has completed. Only the routed branch reads these inputs.
        const cudaStream_t work = (tensor || async_moe) ? moe_stream_ : stream_;

        struct CpuSpec {
            int e;
            int plan_offset;
            int count;
        };
        uint8_t cpu_expert[kExperts] = {};
        std::vector<CpuSpec> cpu_specs;
        int cpu_entries = 0;
        bool admit_queued = false;
        for (int e : plan.group_expert) {
            if (!resident[(size_t) e]) {
                continue;
            }
            int32_t slot = m_->expert_cache.slot_of(layer, e);
            if (slot < 0) {
                int32_t free_slot = find_free_slot(layer);
                int32_t old_layer = -1, old_e = -1;
                if (free_slot >= 0) {
                    if (m_->slot_layer[(size_t) free_slot] == layer) {
                        auto it = freed_old.find(free_slot);
                        if (it != freed_old.end()) {
                            old_layer = it->second.layer;
                            old_e = it->second.expert;
                            freed_old.erase(it);
                        }
                    }
                }
                if (free_slot < 0) {
                    resident[(size_t) e] = 0;
                    continue;
                }
                bool copied = false;
                if (!pipeline) {
                    // Copies wait for the previous MoE kernel on a side stream and overlap this layer's
                    // attention and shared-expert work. Only an evicted expert needed by CPU tasks copies
                    // synchronously, so its spare place is readable before the tasks start.
                    const bool old_must_sync =
                        old_e >= 0 &&
                        (old_layer != layer ? !m_->expert_source.has_resident(old_layer, old_e)
                                            : std::binary_search(plan.group_expert.begin(), plan.group_expert.end(),
                                                                 old_e));
                    bool queued = false;
                    if (!m_->admit_exchanged_slot(layer, free_slot, e, old_layer, old_e, copied, work, upload_stream_,
                                                  moe_slots_done_, old_must_sync, queued))
                        return false;
                    if (queued) admit_queued = true;
                    if (copied) cached[e] = 1;
                } else {
                    if (old_layer >= 0 && old_e >= 0) m_->expert_cache.evict(old_layer, old_e);
                    if (!m_->expert_cache.place_global(layer, free_slot, e)) return false;
                    m_->slot_layer[(size_t) free_slot] = (int32_t) layer;
                }
                slot = free_slot;
                m_->slot_expert[(size_t) slot] = e;
            }
            m_->slot_stamp[(size_t) slot] = ++m_->use_clock;
        }
        if (admit_queued) {
            // The side-stream copies must finish before this layer reads the admitted slots.
            if (cudaEventRecord(uploads_ready_, upload_stream_) != cudaSuccess ||
                cudaStreamWaitEvent(work, uploads_ready_, 0) != cudaSuccess)
                return false;
        }

        uint8_t pcie_expert[kExperts] = {};
        int pcie_slot[kExperts] = {};
        std::vector<unsigned long long> pcie_aliases;
        if (!native && pcie_window != PcieWindow::Off && m_->expert_source.pcie_layer(layer)) {
            uint8_t seen[kExperts] = {};
            std::vector<int> misses;
            misses.reserve((size_t) std::min(T * kTopK, kExperts));
            for (int i = 0; i < T * kTopK; ++i) {
                const int e = router_ids_host_[i];
                if (seen[e]) continue;
                seen[e] = 1;
                if (resident[(size_t) e] || m_->pending_expert(layer, e)) continue;
                misses.push_back(e);
            }
            int want = 0;
            if (pcie_window == PcieWindow::Batch) {
                const double pool_gbps = m_->ram_gbps > 0.0 ? m_->ram_gbps : 45.0;
                want = core::staged_experts_for((int) misses.size(), pool_gbps, m_->pcie_gbps,
                                                (int64_t) m_->expert_slot_bytes_,
                                                core::kPcieStageBlobs);
            } else if (m_->pcie_num > 0) {
                want = core::pcie_share_misses((int) misses.size(), m_->pcie_num);
            }
            want = std::min(want, core::kPcieStageBlobs);
            pcie_aliases.reserve((size_t) want);
            for (int i = (int) misses.size() - 1; i >= 0 && (int) pcie_aliases.size() < want; --i) {
                const int e = misses[(size_t) i];
                const uint8_t* alias = m_->expert_source.device_alias(layer, e);
                if (alias == nullptr || (reinterpret_cast<uintptr_t>(alias) & 15u) != 0) continue;
                pcie_expert[e] = 1;
                pcie_slot[e] = (int) pcie_aliases.size();
                pcie_aliases.push_back((unsigned long long) reinterpret_cast<uintptr_t>(alias));
            }
        }
        const int pcie_slots = (int) pcie_aliases.size();
        const int scratch_slots = kGroupScratchBlobs - pcie_slots;
        if (scratch_slots <= 0) return false;

        const NativeExpertFormat* native_fmt =
            native && layer >= 0 && (size_t) layer < m_->native_layers.size() ? &m_->native_layers[(size_t) layer]
                                                                                : nullptr;
        const bool native_cpu =
            native_fmt != nullptr && T <= kCpuMaxRows && cpu_native_iq_supported(native_fmt->w1_type, native_fmt->w2_type);
        if (cpu_assist_ && m_->cpu_pool && m_->cpu_pool->usable() && (!native || native_cpu)) {
            struct Cand {
                int e, count;
            };
            std::vector<Cand> cand;
            int n_stream = 0;
            for (size_t g = 0; g < plan.group_expert.size(); ++g) {
                const int e = plan.group_expert[g];
                const int count = plan.group_count[g];
                if (resident[(size_t) e] || pcie_expert[e]) continue;
                if (native && !m_->expert_source.has_resident(layer, e)) continue;
                if (m_->pending_expert(layer, e) &&
                    !(m_->pending_adapt_expert(layer, e) && (native || m_->expert_source.has_resident(layer, e))))
                    continue;
                if (!pipeline) {
                    // Even 80 singleton misses cost only 63.2 units. Every decode miss fits.
                    static_assert(kMaxWindow * kTopK <= kCpuHostEntries && kMaxWindow * kTopK <= kCpuMaxRows &&
                                  kMaxWindow * kTopK * (0.48 + 0.31) <= 64.0);
                    cpu_expert[e] = 1;
                    cpu_entries += count;
                    continue;
                }
                ++n_stream;
                if (count <= kCpuMaxRows) cand.push_back({e, count});
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
                return a.count != b.count ? a.count < b.count : a.e < b.e;
            });
            double share = m_->prefill_cpu_share;
            if (!m_->prefill_cpu_share_given)
                share = T <= 128 ? 1.0 : (T < 256 ? 0.6 : share);
            const int share_take = (int) std::lround((double) n_stream * share);
            const double budget = std::clamp(600.0 + 0.0933 * ((double) T - 384.0), 600.0, 1950.0);
            double used = 0.0;
            int cpu_experts = 0;
            for (const Cand& c : cand) {
                if (cpu_experts >= share_take) break;
                if (cpu_entries + c.count > kCpuHostEntries) break;
                const double cost = 0.48 + 0.31 * (double) c.count;
                if (used + cost > budget) break;
                cpu_expert[c.e] = 1;
                cpu_entries += c.count;
                ++cpu_experts;
                used += cost;
            }
        }
        std::vector<uint8_t> staged;
        if (pcie_slots) {
            staged = resident;
            for (int e = 0; e < kExperts; ++e)
                if (pcie_expert[e]) staged[(size_t) e] = 1;
        }
        const auto schedule = schedule_experts(plan, cached, pcie_slots ? staged.data() : resident.data(), heat,
                                               kExperts, pipeline, cpu_expert, scratch_slots);
        for (size_t g = 0; g < plan.group_expert.size(); ++g) {
            const int e = plan.group_expert[g];
            if (!resident[(size_t) e] && !cpu_expert[e]) {
                const int count = plan.group_count[g];
                if (lookups_ >= count) lookups_ -= count;
                offloaded_ += count;
            }
            if (!cpu_expert[e]) continue;
            cpu_specs.push_back({e, plan.group_offset[g], plan.group_count[g]});
        }
        std::sort(cpu_specs.begin(), cpu_specs.end(), [](const CpuSpec& a, const CpuSpec& b) {
            return a.count != b.count ? a.count > b.count : a.plan_offset < b.plan_offset;
        });
        std::vector<int32_t> prompt_flush;
        if (native && T > kMaxWindow && T <= kNativeGroupedRows) {
            prompt_flush.assign((size_t) entries, 0);
            struct PromptGroup {
                int begin;
                int n;
                int flush;
            };
            std::vector<PromptGroup> groups;
            std::vector<PromptGroup> ordered;
            std::vector<ExpertUse> shuffled;
            shuffled.reserve((size_t) entries);
            for (const ExpertGroupChunk& ch : schedule.chunks) {
                const int c0 = ch.start, c1 = ch.start + ch.count;
                groups.clear();
                int max_row = -1;
                bool decode_rows = true;
                for (int i = c0; i < c1;) {
                    int j = i + 1;
                    while (j < c1 && plan.uses[(size_t) j].expert == plan.uses[(size_t) i].expert) ++j;
                    groups.push_back({i, j - i, 0});
                    for (int k = i; k < j; ++k) {
                        const int r = plan.uses[(size_t) k].row;
                        max_row = std::max(max_row, r);
                        if (r >= kMaxWindow) decode_rows = false;
                    }
                    i = j;
                }
                if (decode_rows || max_row + 1 > kNativeGroupedRows || ch.count > kGroupEntries) continue;
                bool prev_hot = false;
                for (PromptGroup& g : groups) {
                    if (g.n <= kMaxWindow) {
                        prev_hot = false;
                    } else {
                        g.flush = prev_hot ? 0 : 1;
                        prev_hot = true;
                    }
                }
                ordered.clear();
                for (const PromptGroup& g : groups)
                    if (g.n <= kMaxWindow) ordered.push_back(g);
                for (const PromptGroup& g : groups)
                    if (g.n > kMaxWindow) ordered.push_back(g);
                shuffled.clear();
                int new_pos = c0;
                for (const PromptGroup& g : ordered) {
                    if (g.n > kMaxWindow && g.flush) prompt_flush[(size_t) new_pos] = 1;
                    for (int k = 0; k < g.n; ++k) shuffled.push_back(plan.uses[(size_t) (g.begin + k)]);
                    new_pos += g.n;
                }
                std::copy(shuffled.begin(), shuffled.end(), plan.uses.begin() + c0);
            }
        }
        const bool early_input = copy_with_router(layer, T);
        if (!cpu_specs.empty() && !early_input &&
            cudaMemcpyAsync(cpu_x_host_, moe_latent_in_, (size_t) T * kMoeLatent * sizeof(float),
                            cudaMemcpyDeviceToHost, cpu_stream_) != cudaSuccess)
            return false;
        const size_t layer_off = (size_t) layer * (size_t) prefill_rows_ * (size_t) kTopK;
        int32_t* hr = group_rows_host_ + 3 * layer_off;
        uint64_t* hb = group_blob_host_ + layer_off;
        if (!upload_group_plan(plan, hr, !native && !tensor, work)) return false;
        const int cpu_begin = entries - cpu_entries;

        CpuWaitGuard cpu_guard;
        if (!cpu_specs.empty()) {
            if ((!early_input && cudaStreamSynchronize(cpu_stream_) != cudaSuccess) ||
                !prepare_cpu_groups(native_fmt, cpu_x_host_, T, cpu_entries)) return false;
            const int groups = (int) cpu_specs.size();
            const CpuTiles tiles = native_fmt && !pipeline
                ? native_decode_tiles(native_fmt->w1_type, native_fmt->w2_type, groups, false)
                : CpuTiles{256, groups >= 8 ? 256 : 64};
            cpu_groups_.clear();
            cpu_groups_.reserve(cpu_specs.size());
            for (const CpuSpec& s : cpu_specs)
                cpu_groups_.push_back(cpu_group(m_->expert_blob(layer, s.e), hr + s.plan_offset, s.count,
                                                cpu_partial_host_, s.plan_offset - cpu_begin, native));
            if (!start_cpu_groups(native_fmt, cpu_x_host_, cpu_groups_, tiles)) return false;
            cpu_guard.pool = m_->cpu_pool.get();
        }
        if (!pcie_aliases.empty()) {
            auto& sh = m_->shared;
            const uint32_t slot = sh.pcie_next++ % (uint32_t) kPciePlanSlots;
            if (sh.pcie_used[(size_t) slot] &&
                cudaEventSynchronize(sh.pcie_events[(size_t) slot]) != cudaSuccess)
                return false;
            unsigned long long* hsrc = sh.pcie_src_host + (size_t) slot * core::kPcieStageBlobs;
            int32_t* hn = sh.pcie_n_host + (size_t) slot;
            for (size_t i = 0; i < pcie_aliases.size(); ++i) hsrc[i] = pcie_aliases[i];
            *hn = pcie_slots;
            unsigned long long* dsrc = sh.pcie_src_dev + (size_t) slot * core::kPcieStageBlobs;
            int32_t* dn = sh.pcie_n_dev + (size_t) slot;
            if (cudaMemcpyAsync(dsrc, hsrc, pcie_aliases.size() * sizeof(unsigned long long),
                                cudaMemcpyHostToDevice, work) !=
                    cudaSuccess ||
                cudaMemcpyAsync(dn, hn, sizeof(int32_t), cudaMemcpyHostToDevice, work) != cudaSuccess)
                return false;
            m5k::fetch_blobs(dsrc, dn, expert_blobs_, (int64_t) m_->expert_slot_bytes_, core::kPcieStageBlobs, work);
            if (cudaEventRecord(sh.pcie_events[(size_t) slot], work) != cudaSuccess) return false;
            sh.pcie_used[(size_t) slot] = 1;
        }

        const uint16_t* split_x = nullptr;
        if (!native && tensor && T > 8) split_x = prepare_moe_split(moe_latent_in_, T, work);

        std::optional<ExpertSlotCache> scratch_cache;
        const uint8_t* native_xq_src = nullptr;
        int native_xq_rows = 0;
        uint8_t* native_xq_dst = native_act_;
        size_t native_xq_dst_bytes = native_act_bytes_;
        if (native && T > kMaxWindow && native_act_ != nullptr && native_act_bytes_ > 0 &&
            layer >= 0 && (size_t) layer < m_->native_layers.size()) {
            const NativeExpertFormat& nf = m_->native_layers[(size_t) layer];
            const size_t src_bytes = mmq::q8_bytes((int64_t) T, kMoeLatent);
            const size_t min_dst = mmq::q8_bytes((int64_t) T, kMoeHidden);
            if (mmq::built() && mmq::supported(nf.w1_type) && mmq::supported(nf.w2_type) &&
                src_bytes <= native_act_bytes_ && native_act_bytes_ - src_bytes >= min_dst) {
                native_act_valid_ = false;
                native_mmq_valid_ = false;
                mmq::quantize(moe_latent_in_, nullptr, native_act_, nf.w1_type, kMoeLatent, kMoeLatent, T, work);
                native_xq_src = native_act_;
                native_xq_rows = T;
                native_xq_dst = native_act_ + src_bytes;
                native_xq_dst_bytes = native_act_bytes_ - src_bytes;
            }
        }
        for (const ExpertGroupChunk& ch : schedule.chunks) {
            const int start = ch.start, count = ch.count;
            const cudaStream_t upload = pipeline || async_moe || start == schedule.ready ? upload_stream_ : stream_;
            bool chunk_uploaded = false;
            for (int i = start; i < start + count;) {
                const int e = plan.uses[(size_t) i].expert;
                const int slot = m_->expert_cache.slot_of(layer, e);
                uint8_t* ptr;
                if (pcie_expert[e]) {
                    ptr = expert_blobs_ + (size_t) pcie_slot[e] * m_->expert_slot_bytes_;
                } else if (slot >= 0) {
                    ptr = m_->expert_cache.device_slot(slot);
                    if (!cached[e]) {
                        if (!upload_expert(ptr, layer, e, upload)) return false;
                        chunk_uploaded = true;
                        cached[e] = 1;
                    }
                } else {
                    if (!scratch_cache) scratch_cache.emplace(kExperts, scratch_slots);
                    int idx = scratch_cache->find(e);
                    if (idx < 0) {
                        const auto bound = scratch_cache->bind(e);
                        idx = bound.slot;
                        if (bound.evicted >= 0) ++scratch_rebinds_;
                        ++scratch_uploads_;
                        scratch_bytes_ += (int64_t) m_->expert_blob_bytes(layer);
                        if (!upload_expert(expert_blobs_ +
                                               (size_t) (pcie_slots + idx) * m_->expert_slot_bytes_,
                                           layer, e,
                                           upload))
                            return false;
                        chunk_uploaded = true;
                    }
                    ptr = expert_blobs_ + (size_t) (pcie_slots + idx) * m_->expert_slot_bytes_;
                }
                do {
                    hb[i++] = (uint64_t) ptr;
                } while (i < start + count && plan.uses[(size_t) i].expert == e);
            }
            if (upload == upload_stream_ && chunk_uploaded && !join_uploads(work)) return false;
            // Before uploading chunk n+1, retire chunk n-1. The wait binds to the previous record.
            if (pipeline && start && start + count < entries &&
                cudaStreamWaitEvent(upload_stream_, scratch_done_, 0) != cudaSuccess)
                return false;
            if (native) {
                const int32_t* flush_ptr = prompt_flush.empty() ? nullptr : prompt_flush.data() + start;
                if (!run_native_expert_group(layer, start, count, hb + start, hr + start, flush_ptr,
                                             group_rows_dev_ + start, moe_latent_in_, expert_partials_, work,
                                             native_xq_src, native_xq_rows, native_xq_dst, native_xq_dst_bytes))
                    return false;
            } else if (tensor) {
                uint64_t task_blob_h[kMoePrefillTaskMax];
                int32_t task_start_h[kMoePrefillTaskMax];
                int32_t task_rows_h[kMoePrefillTaskMax];
                int ntasks = 0;
                for (int i = start; i < start + count;) {
                    int end = i + 1;
                    while (end < start + count && hb[end] == hb[i]) ++end;
                    for (int off = i; off < end; off += kMoePrefillTaskRows) {
                        if (ntasks >= kMoePrefillTaskMax) return false;
                        task_blob_h[ntasks] = hb[off];
                        task_start_h[ntasks] = off - start;
                        task_rows_h[ntasks] = std::min(kMoePrefillTaskRows, end - off);
                        ++ntasks;
                    }
                    i = end;
                }
                if (!launch_grouped_task_chunk(task_blob_h, task_start_h, task_rows_h, ntasks, start,
                                               group_rows_dev_, work, split_x))
                    return false;
            } else {
                if (cudaMemcpyAsync(group_blob_dev_ + start, hb + start, (size_t) count * sizeof(uint64_t),
                                    cudaMemcpyHostToDevice, work) != cudaSuccess)
                    return false;
                kernels::mxfp4_expert_w1_group(group_blob_dev_, group_rows_dev_, start, count, moe_latent_in_, group_h_,
                                               kMoeLatent, kMoeHidden, work);
                kernels::mxfp4_expert_w2_group(group_blob_dev_, group_rows_dev_ + 2 * entries, start, count,
                                               group_h_, expert_partials_, kMoeLatent, kMoeHidden, work);
            }
            if (pipeline && start + count < entries && cudaEventRecord(scratch_done_, work) != cudaSuccess)
                return false;
        }
        if (cpu_guard.pool) {
            cpu_guard.pool->wait();
            cpu_guard.pool = nullptr;
            if (cudaMemcpyAsync(expert_partials_ + (size_t) cpu_begin * kMoeLatent, cpu_partial_host_,
                                (size_t) cpu_entries * kMoeLatent * sizeof(float), cudaMemcpyHostToDevice,
                                work) != cudaSuccess)
                return false;
        }
        kernels::mxfp4_expert_combine(group_rows_dev_ + entries, expert_w_dev_, expert_partials_, T, kTopK, kMoeLatent,
                                      moe_latent_out_, work);
        if ((tensor || async_moe) &&
            (cudaEventRecord(moe_done_, work) != cudaSuccess ||
             cudaStreamWaitEvent(stream_, moe_done_, 0) != cudaSuccess))
            return false;
        if (cudaEventRecord(moe_slots_done_, async_moe ? work : stream_) != cudaSuccess) return false;
        return true;
    }

    // The routed experts of layer `layer` for one row: fills the pinned pointer row and queues the cache copies.
    bool prepare_experts(int layer, const int32_t* ids, int row) {
        const size_t base_slot = ((size_t) layer * (size_t) prefill_rows_ + row) * kTopK;
        int64_t offloaded_here = 0;
        if (m_->expert_cache.valid() && !m_->slot_expert.empty()) {
            uint64_t* heat = m_->expert_heat.data() + (size_t) layer * kExperts;
            update_expert_row_history(ids, kTopK, heat, kExperts);
            if (m_->adapt_enabled() && !m_->expert_usage.empty()) {
                float* use = m_->expert_usage.data() + (size_t) layer * kExperts;
                for (int i = 0; i < kTopK; ++i) use[ids[i]] += 1.0f;
            }
            bool uploaded = false;
            for (int i = 0; i < kTopK; ++i) {
                const int e = ids[i];
                if (m_->adapt_rate_measuring) ++m_->adapt_rate_lookups;
                if (m_->pending_expert(layer, e)) {
                    if (!upload_expert(expert_blobs_ + (size_t) i * m_->expert_slot_bytes_, layer, e, stream_))
                        return false;
                    host_ptrs_[base_slot + i] =
                        (uint64_t) (expert_blobs_ + (size_t) i * m_->expert_slot_bytes_);
                    ++offloaded_here;
                    continue;
                }
                int32_t slot = m_->expert_cache.slot_of(layer, e);
                if (slot >= 0) {
                    m_->slot_stamp[(size_t) slot] = ++m_->use_clock;
                    ++hits_;
                    if (m_->adapt_rate_measuring) ++m_->adapt_rate_hits;
                } else {
                    int32_t s = find_free_slot(layer);
                    if (s < 0) {
                        if (!upload_expert(expert_blobs_ + (size_t) i * m_->expert_slot_bytes_, layer, e, stream_))
                            return false;
                        host_ptrs_[base_slot + i] =
                            (uint64_t) (expert_blobs_ + (size_t) i * m_->expert_slot_bytes_);
                        ++offloaded_here;
                        continue;
                    }
                    bool copied = false;
                    bool queued = false;
                    if (!m_->admit_exchanged_slot(layer, s, e, -1, -1, copied, stream_, stream_,
                                                  moe_slots_done_, true, queued))
                        return false;
                    m_->slot_expert[(size_t) s] = e;
                    m_->slot_stamp[(size_t) s] = ++m_->use_clock;
                    slot = s;
                    if (!copied && !upload_expert(m_->expert_cache.device_slot(s), layer, e, upload_stream_))
                        return false;
                    uploaded = uploaded || !copied;
                }
                host_ptrs_[base_slot + i] = (uint64_t) m_->expert_cache.device_slot(slot);
            }
            if (uploaded && !join_uploads(stream_)) return false;
        } else {
            for (int i = 0; i < kTopK; ++i) {
                const int e = ids[i];
                if (!upload_expert(expert_blobs_ + (size_t) i * m_->expert_slot_bytes_, layer, e, stream_))
                    return false;
                host_ptrs_[base_slot + i] =
                    (uint64_t) (expert_blobs_ + (size_t) i * m_->expert_slot_bytes_);
                ++offloaded_here;
            }
        }
        lookups_ += kTopK - offloaded_here;
        offloaded_ += offloaded_here;
        return true;
    }

    bool run_routed_ffn(int layer, int row, const float* x, float* scratch_h, float* out) {
        const size_t base_slot = ((size_t) layer * (size_t) prefill_rows_ + row) * kTopK;
        const size_t dev_off = (size_t) row * kTopK;
        if (cudaMemcpyAsync(expert_ptrs_dev_ + dev_off, host_ptrs_ + base_slot, (size_t) kTopK * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        kernels::mxfp4_expert_ffn((const uint8_t* const*) (expert_ptrs_dev_ + dev_off), kTopK, x, expert_w_dev_ + dev_off,
                                  kMoeLatent, kMoeHidden, scratch_h, out, stream_);
        return cudaEventRecord(moe_slots_done_, stream_) == cudaSuccess;
    }

    // The MTP indexer K row: BF16 indexer cache by default, reference 132-byte FP8 row with --kv fp8.
    int mtp_slot(int64_t cell) const { return (int) (mtp_ringed() ? cell % mtp_cells_ : cell); }
    void mtp_indexer_write(const MtpW& d, int cell, const float* k_raw) {
        using namespace kernels;
        const int slot = mtp_slot(cell);
        if (kv_fp8_) {
            store_indexer_k_norm_fp8(k_raw, d.idx_kn_w, d.idx_kn_b, kIdxEps, f8::kIndexerAmaxFloor,
                                     mtp_ik_cache_fp8_ + (size_t) slot * f8::kIndexerRowBytes, stream_);
        } else {
            layernorm_vec(k_raw, d.idx_kn_w, d.idx_kn_b, kIdxDim, kIdxEps, mtp_idx_k_, stream_);
            store_indexer_k(mtp_ik_cache_, slot, mtp_idx_k_, kIdxDim, stream_);
        }
    }
    void mtp_indexer_scores(const float* q, const float* w, int start, int n_win) {
        using namespace kernels;
        if (kv_fp8_) quantize_indexer_q_fp8(q, w, 1, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor, idx_q8_, idx_w8_, stream_);
        const auto segment = [&](int off, int len, float* out) {
            if (len <= 0) return;
            if (kv_fp8_)
                indexer_scores_fp8_rows(idx_q8_, idx_w8_, 512, 4,
                                       mtp_ik_cache_fp8_ + (size_t) off * f8::kIndexerRowBytes, len, 1, 1,
                                       kIdxHeads, kIdxDim, out, len, stream_);
            else
                indexer_scores(q, w, kIdxScale, mtp_ik_cache_ + (size_t) off * kIdxDim, len, kIdxHeads, kIdxDim, out,
                               stream_);
        };
        if (!mtp_ringed()) {
            segment(start, n_win, scores_);
            return;
        }
        const int slot_start = start % (int) mtp_cells_;
        const int first = std::min(n_win, (int) mtp_cells_ - slot_start);
        segment(slot_start, first, scores_);
        segment(0, n_win - first, scores_ + first);
    }

    bool update_mtp_history(int64_t pos, int T, bool keep_history = true) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        native_act_valid_ = false;
        const bool tail_pending = tail_cell_ == pos - 1 && pos > 0;
        if (keep_history && tail_pending && !mtp_history_row(0, tail_, pos - 1)) return false;
        const int n = T - 1;
        if (keep_history && batch_history_ && n >= kMinHistoryRows) {
            // The mixer scratch is idle after forward_rows. Keep the final hidden row for the next block.
            static_assert(kConvCh >= 4 * kH + 2 * kSparseHeadDim + 2 * kIdxDim);
            float* cat = a_;
            float* x = cat + (size_t) n * 2 * kH;
            float* normed = x + (size_t) n * kH;
            float* k = normed + (size_t) n * kH;
            float* v = k + (size_t) n * kSparseHeadDim;
            float* raw = v + (size_t) n * kSparseHeadDim;
            float* ik = raw + (size_t) n * kIdxDim;
            const size_t cat_q8_bytes = (size_t) n * (size_t) (2 * kH / 32) * kQ8_1BlockBytes;
            const bool fuse_cat_q8 = n <= 8 && native_act_ != nullptr && cat_q8_bytes <= native_act_bytes_;
            invalidate_tc_split(cat);
            embed_rmsnorm2_rows(input_rows_ + kH, hid_, kH, n, kEps, d.norm_e, d.norm_h, cat, stream_,
                                fuse_cat_q8 ? native_act_ : nullptr);
            if (fuse_cat_q8)
                mark_native_q8(cat, 2 * kH, n);
            else
                native_act_valid_ = false;
            if (!proj(d.linear, cat, x, 2 * kH, kH, n)) return false;
            const size_t norm_q8_bytes = (size_t) n * (size_t) (kH / 32) * kQ8_1BlockBytes;
            const bool fuse_norm_q8 = n <= 8 && native_act_ != nullptr && norm_q8_bytes <= native_act_bytes_;
            invalidate_tc_split(normed);
            rmsnorm_rows(x, d.attn_norm, kH, n, kEps, normed, stream_, fuse_norm_q8 ? native_act_ : nullptr);
            if (fuse_norm_q8)
                mark_native_q8(normed, kH, n);
            else
                native_act_valid_ = false;
            const uint16_t* hist_w[3] = {d.wk, d.wv, d.idx_wk};
            float* hist_y[3] = {k, v, raw};
            const int hist_out[3] = {kSparseHeadDim, kSparseHeadDim, kIdxDim};
            if (!proj_batch(hist_w, hist_y, hist_out, 3, normed, kH, n)) return false;
            if (mtp_ringed()) dirty_drafter_.raise(mtp_cells_);
            else {
                dirty_drafter_.raise(pos + n);
                reuse_state_.mark_drafter_rows(pos);
            }
            store_mtp_kv_rows(pos, n, k, v);
            if (kv_fp8_) {
                if (mtp_ringed()) {
                    int64_t off = 0;
                    while (off < n) {
                        const int64_t slot = (pos + off) % mtp_cells_;
                        const int64_t chunk = std::min<int64_t>(n - off, mtp_cells_ - slot);
                        store_indexer_k_norm_fp8_rows(mtp_ik_cache_fp8_, slot, (int) chunk,
                                                     raw + (size_t) off * kIdxDim, d.idx_kn_w, d.idx_kn_b, kIdxEps,
                                                     f8::kIndexerAmaxFloor, stream_);
                        off += chunk;
                    }
                } else {
                    store_indexer_k_norm_fp8_rows(mtp_ik_cache_fp8_, pos, n, raw, d.idx_kn_w, d.idx_kn_b, kIdxEps,
                                                 f8::kIndexerAmaxFloor, stream_);
                }
            } else {
                layernorm_rows(raw, d.idx_kn_w, d.idx_kn_b, kIdxDim, n, kIdxEps, ik, stream_);
                if (mtp_ringed()) {
                    int64_t off = 0;
                    while (off < n) {
                        const int64_t slot = (pos + off) % mtp_cells_;
                        const int64_t chunk = std::min<int64_t>(n - off, mtp_cells_ - slot);
                        store_indexer_k_rows(mtp_ik_cache_, (int) slot, ik + (size_t) off * kIdxDim, kIdxDim,
                                             (int) chunk, stream_);
                        off += chunk;
                    }
                } else {
                    store_indexer_k_rows(mtp_ik_cache_, (int) pos, ik, kIdxDim, n, stream_);
                }
            }
        } else if (keep_history) {
            for (int t = 0; t < n; ++t)
                if (!mtp_history_row(t + 1, hid_ + (size_t) t * kH, pos + t)) return false;
        }
        if (cudaMemcpyAsync(tail_, hid_ + (size_t) (T - 1) * kH, (size_t) kH * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_) != cudaSuccess)
            return false;
        tail_cell_ = pos + T - 1;
        return true;
    }

    bool mtp_history_row(int row, const float* hidden, int64_t cell) {
        using namespace kernels;
        if (cell < 0 || cell >= max_ctx_) return false;
        embed_row(input_rows_, row, kH, mtp_embed_, stream_);
        return mtp_history_from_embed(hidden, cell);
    }

    void draft_head_proj(const float* x, float* y, int n_tok) {
        if (m_->draft_map != nullptr)
            dec_proj_map_rows(m_->out_head, m_->draft_map, x, y, kH, (int) m_->draft_rows, n_tok, stream_);
        else if (const NativeWeight* l = m_->native_weight(m_->out_head)) {
            native_proj_or_fail(*l, m_->out_head, x, y, kH, (int) m_->draft_rows, n_tok, stream_, true);
        } else
            dec_proj(m_->out_head, x, y, kH, (int) m_->draft_rows, n_tok, stream_);
    }

    bool ensure_mtp_draft_embeddings() {
        Model& m = *m_;
        if (m.mtp_draft_embed_dev != nullptr) return true;
        if (m.mtp_draft_embed_tried) return false;
        m.mtp_draft_embed_tried = true;
        const int64_t rows = m.draft_rows;
        if (rows <= 0 || rows > kVocab) return false;
        void* host = nullptr;
        void* dev = nullptr;
        const size_t bytes = (size_t) rows * (size_t) kH * sizeof(uint16_t);
        if (cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(host);
            return false;
        }
        uint16_t* dst = static_cast<uint16_t*>(host);
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t token =
                m.draft_ids.empty() ? (int32_t) r : m.draft_ids[(size_t) r];
            m.copy_embedding(token, dst + (size_t) r * (size_t) kH);
        }
        m.shared.pinned.push_back(host);
        m.mtp_draft_embed_host = dst;
        m.mtp_draft_embed_dev = static_cast<const uint16_t*>(dev);
        halo::log::info("halo mistral5", "draft embedding table: %.1f MiB pinned, shared by all sessions",
                        (double) bytes / 1048576.0);
        return true;
    }

    bool mtp_graph_eligible(int n, int64_t pos) const {
        return !mtp_graph_poisoned_ && draft_ && mtp_enabled_ && mtp_drafting_ && mtp_history_valid_ && !profile_ &&
               mtp_ringed() && mtp_window_ >= kSparseTopK && (int64_t) mtp_cells_ >= mtp_window_ &&
               pos >= 1 && pos + n - 2 < max_ctx_ && dev_tail_mtp_eligible() && n >= 1 && n < kMaxWindow;
    }

    bool capture_mtp_graph(int n, int64_t pos, bool small_topk) {
        if (!ensure_mtp_draft_embeddings()) {
            mtp_graph_poisoned_ = true;
            return false;
        }
        if (!upload_dev_res(kMtpLayer, 1)) {
            mtp_graph_poisoned_ = true;
            return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t ex = nullptr;
        bool ok = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (ok) {
            for (int k = 0; k < n && ok; ++k) {
                const float* in = k == 0 ? tail_ : ((k & 1) ? mtp_chain0_ : mtp_chain1_);
                float* out = (k & 1) ? mtp_chain1_ : mtp_chain0_;
                float* lp = mtp_lp_ + (size_t) k * hk::kLogprobStride;
                ok = mtp_step(0, in, pos - 1 + k, out, lp, true, k, k + 1, small_topk);
            }
            if (ok)
                ok = cudaStreamEndCapture(stream_, &graph) == cudaSuccess && graph != nullptr;
            else {
                cudaGraph_t dummy = nullptr;
                (void) cudaStreamEndCapture(stream_, &dummy);
                if (dummy != nullptr) cudaGraphDestroy(dummy);
            }
        }
        if (ok) ok = cudaGraphInstantiate(&ex, graph, 0) == cudaSuccess && ex != nullptr;
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (!ok) {
            halo::log::error("halo mistral5", "MTP graph capture failed (drafts=%d); using direct drafter", n);
            mtp_graph_poisoned_ = true;
            if (ex != nullptr) cudaGraphExecDestroy(ex);
            return false;
        }
        (small_topk ? mtp_graphs_small_ : mtp_graphs_)[n] = ex;
        ++mtp_graph_captures_;
        halo::log::info("halo mistral5", "MTP graph capture %d: drafts=%d%s", mtp_graph_captures_, n,
                        small_topk ? " short-topk" : "");
        return true;
    }

    bool mtp_step(int32_t token_host, const float* hidden, int64_t cell,
                  float* hid_out, float* lp_out, bool graph_mode = false, int graph_step = 0, int seq = 1,
                  bool small_topk = false) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        native_act_valid_ = false;
        const bool mtp_dev = dev_tail_mtp_eligible();
        const bool mtp_q8 = native_act_ != nullptr &&
                            native_act_bytes_ >= (size_t) (2 * kH / 32) * kQ8_1BlockBytes;
        auto mark_mtp_q8 = [&](const float* x, int n_in) {
            if (mtp_q8) {
                mark_native_q8(x, n_in, 1);
            } else {
                native_act_valid_ = false;
            }
        };
        if (graph_mode) {
            if (graph_step == 0) {
                embed_row(input_rows_, 0, kH, mtp_embed_, stream_);
            } else {
                const int32_t* tok_dev =
                    reinterpret_cast<const int32_t*>(mtp_lp_ + (size_t) (graph_step - 1) * hk::kLogprobStride + 2);
                embed_row_dev(m_->mtp_draft_embed_dev, tok_dev, kH, mtp_embed_, stream_);
            }
        } else {
            if ((unsigned) token_host >= kVocab) return false;
            m_->copy_embedding(token_host, mtp_host_row_);
            if (cudaMemcpyAsync(input_rows_, mtp_host_row_, (size_t) kH * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                stream_) != cudaSuccess)
                return false;
            embed_row(input_rows_, 0, kH, mtp_embed_, stream_);
        }
        invalidate_tc_split(mtp_cat_);
        embed_rmsnorm2_f32_rows(mtp_embed_, hidden, kH, 1, kEps, d.norm_e, d.norm_h, mtp_cat_, stream_,
                                mtp_q8 ? native_act_ : nullptr);
        mark_mtp_q8(mtp_cat_, 2 * kH);
        if (!proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1)) return false;
        invalidate_tc_split(mtp_routed_in_);
        rmsnorm_vec(mtp_x_, d.shortcut_norm, kH, kEps, mtp_routed_in_, stream_,
                    mtp_q8 ? native_act_ : nullptr, 0);
        mark_mtp_q8(mtp_routed_in_, kH);
        dec_proj(d.gate, mtp_routed_in_, mtp_router_, kH, kExperts, 1, stream_);
        router_topk(mtp_router_, d.router_bias, 1, kExperts, kTopK, router_ids_dev_, expert_w_dev_, stream_);
        if (!mtp_dev) {
            if (cudaMemcpyAsync(router_ids_host_, router_ids_dev_, (size_t) kTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaEventRecord(router_event_, stream_) != cudaSuccess)
                return false;
        }
        dec_proj(d.down, mtp_routed_in_, mtp_latent_in_, kH, kMoeLatent, 1, stream_);
        if (mtp_dev) {
            if (!graph_mode) {
                if (!publish_dev_moe_layer(kMtpLayer, 1, 1, mtp_latent_in_)) return false;
            } else if (!publish_dev_moe_layer(kMtpLayer, 1, seq, mtp_latent_in_)) {
                return false;
            }
        }
        invalidate_tc_split(mtp_normed_);
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_, mtp_q8 ? native_act_ : nullptr, 0);
        mark_mtp_q8(mtp_normed_, kH);
        const uint16_t* mtp_w[5] = {d.wq, d.wk, d.wv, d.idx_wk, d.idx_wproj};
        float* mtp_y[5] = {mtp_q_, mtp_k_, mtp_v_, mtp_idx_kraw_, mtp_idx_w_};
        const int mtp_out[5] = {4096, 256, 256, kIdxDim, kIdxHeads};
        if (!proj_batch(mtp_w, mtp_y, mtp_out, 5, mtp_normed_, kH, 1)) return false;
        if (graph_mode) {
            store_sparse_kv_cell_mod(mtp_kv_cache_, mtp_dev_v(), pos_dev_, graph_step, (int) mtp_cells_, mtp_k_,
                                     mtp_v_, kSparseHeadDim, stream_);
        } else {
            const int slot = mtp_slot(cell);
            dirty_drafter_.raise((int64_t) slot + 1);  // this cell's drafter KV and indexer rows, as above
            if (!mtp_ringed()) reuse_state_.mark_drafter_rows(cell);
            store_mtp_kv_cell(cell, mtp_k_, mtp_v_);
        }
        invalidate_tc_split(mtp_idx_qin_);
        layernorm_vec(mtp_normed_, d.idx_qin_w, d.idx_qin_b, kH, kIdxEps, mtp_idx_qin_, stream_,
                      mtp_q8 ? native_act_ : nullptr);
        mark_mtp_q8(mtp_idx_qin_, kH);
        if (!proj(d.idx_wqb, mtp_idx_qin_, mtp_idx_q_, kH, 512, 1)) return false;
        if (graph_mode) {
            if (kv_fp8_) {
                store_indexer_k_norm_fp8_cell_mod(mtp_ik_cache_fp8_, pos_dev_, graph_step, (int) mtp_cells_,
                                                  mtp_idx_kraw_, d.idx_kn_w, d.idx_kn_b, kIdxEps,
                                                  f8::kIndexerAmaxFloor, stream_);
                quantize_indexer_q_fp8(mtp_idx_q_, mtp_idx_w_, 1, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor,
                                       idx_q8_, idx_w8_, stream_);
                mtp_indexer_scores_fp8_ring_dyn(idx_q8_, idx_w8_, mtp_ik_cache_fp8_, pos_dev_, graph_step,
                                                (int) mtp_window_, (int) mtp_cells_, scores_, npos_dev_, stream_);
            } else {
                store_indexer_k_norm_bf16_cell_mod(mtp_ik_cache_, pos_dev_, graph_step, (int) mtp_cells_,
                                                   mtp_idx_kraw_, d.idx_kn_w, d.idx_kn_b, kIdxEps, stream_);
                mtp_indexer_scores_bf16_ring_dyn(mtp_idx_q_, mtp_idx_w_, kIdxScale, mtp_ik_cache_, pos_dev_,
                                                 graph_step, (int) mtp_window_, (int) mtp_cells_, scores_,
                                                 npos_dev_, stream_);
            }
            if (small_topk)
                indexer_topk_dyn(scores_, 1, npos_dev_, 1, 0, 1, kSparseTopK, idx_dev_, stream_);
            else
                indexer_topk_dyn_ws(scores_, 1, npos_dev_, 1, 1, 1, kSparseTopK, idx_dev_, topk_ws_, stream_);
            indexer_ring_add_mod_dyn(idx_dev_, kSparseTopK, pos_dev_, graph_step, (int) mtp_window_, (int) mtp_cells_,
                                     stream_);
            sparse_attn_dyn_k(mtp_q_, mtp_kv_cache_, mtp_dev_v(), idx_dev_, npos_dev_, 1, kSparseHeads,
                              kSparseHeadDim, 1.0f / 16.0f, mtp_attn_, stream_, 0, attn_split_out_);
        } else {
            mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
            const int n_pos_all = (int) cell + 1;
            const int start = mtp_window_ > 0 && n_pos_all > (int) mtp_window_ ? n_pos_all - (int) mtp_window_ : 0;
            const int n_pos = n_pos_all - start;
            mtp_indexer_scores(mtp_idx_q_, mtp_idx_w_, start, n_pos);
            if (use_topk_workspace(1, n_pos))
                indexer_topk_ws_host(scores_, 1, n_pos, n_pos, 0, kSparseTopK, idx_dev_, topk_ws_, stream_);
            else
                indexer_topk(scores_, 1, 0, n_pos, 0, kSparseTopK, idx_dev_, stream_);
            const int nk = std::min(kSparseTopK, n_pos);
            const int cache_off = mtp_ringed() ? 0 : start;
            if (mtp_ringed())
                indexer_add_mod(idx_dev_, nk, start % (int) mtp_cells_, (int) mtp_cells_, stream_);
            if (mtp_streamed()) {
                gather_kv_rows_bf16_split(mtp_kv_cache_, mtp_dev_v(), mtp_host_k_, mtp_host_v_, (int) kv_resident_,
                                          idx_dev_, nk, kv_scratch_k_, kv_scratch_v_, stream_);
                sparse_attn(mtp_q_, kv_scratch_k_, kv_scratch_v_, nullptr, nk, 1, kSparseHeads, kSparseHeadDim,
                            1.0f / 16.0f, mtp_attn_, stream_, 0, attn_split_out_);
            } else {
                const uint16_t* kbase = mtp_kv_cache_ + (size_t) cache_off * kSparseHeadDim;
                const uint16_t* vbase = mtp_dev_v() + (size_t) cache_off * kSparseHeadDim;
                sparse_attn(mtp_q_, kbase, vbase, idx_dev_, nk, 1, kSparseHeads, kSparseHeadDim, 1.0f / 16.0f,
                            mtp_attn_, stream_, 0, attn_split_out_);
            }
        }
        if (!proj(d.wo, mtp_attn_, mtp_attn_out_, 4096, kH, 1)) return false;
        residual_add(mtp_x_, mtp_attn_out_, kH, mtp_res_, stream_);
        invalidate_tc_split(mtp_normed_ffn_);
        rmsnorm_vec(mtp_res_, d.ffn_norm, kH, kEps, mtp_normed_ffn_, stream_, mtp_q8 ? native_act_ : nullptr, 0);
        mark_mtp_q8(mtp_normed_ffn_, kH);
        invalidate_tc_split(mtp_b_);
        if (m_->mx_scales.find(d.shared_w1) == m_->mx_scales.end()) {
            dec_proj_relu2(d.shared_w1, mtp_normed_ffn_, mtp_b_, kH, kMoeHidden, 1, stream_);
        } else {
            if (!proj(d.shared_w1, mtp_normed_ffn_, mtp_a_, kH, kMoeHidden, 1)) return false;
            if (mtp_q8) {
                m5k::iq_clamped_relu2_quant(mtp_a_, kMoeHidden, mtp_b_, native_act_, stream_);
                mark_mtp_q8(mtp_b_, kMoeHidden);
            } else {
                clamped_relu2(mtp_a_, kMoeHidden, mtp_b_, stream_);
            }
        }
        if (!proj(d.shared_w2, mtp_b_, mtp_shared_, kMoeHidden, kH, 1)) return false;
        if (mtp_dev) {
            if (!finish_dev_moe_layer(kMtpLayer, 1, graph_mode ? seq : 1, mtp_latent_in_, mtp_expert_out_))
                return false;
            if (!graph_mode) {
                std::atomic<bool> cancel{false};
                std::string err;
                if (!serve_dev_moe_layers(1, kMtpLayer, 1, &cancel, err)) {
                    halo::log::error("halo mistral5", "device-planned MTP MoE tail failed: %s", err.c_str());
                    return false;
                }
                if (!apply_dev_moe_mailbox_stats(kMtpLayer, 1, kTopK)) return false;
            }
        } else {
            if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
            if (!prepare_experts(kMtpLayer, router_ids_host_, 0)) return false;
            if (!run_routed_ffn(kMtpLayer, 0, mtp_latent_in_, mtp_expert_h_, mtp_expert_out_)) return false;
        }
        invalidate_tc_split(mtp_latent_);
        rmsnorm_vec(mtp_expert_out_, d.rnorm, kMoeLatent, kEps, mtp_latent_, stream_,
                    mtp_q8 ? native_act_ : nullptr, 0);
        mark_mtp_q8(mtp_latent_, kMoeLatent);
        dec_proj(d.up, mtp_latent_, mtp_routed_up_, kMoeLatent, kH, 1, stream_);
        hk::add_inplace(mtp_shared_, mtp_routed_up_, kH, stream_);
        residual_add(mtp_res_, mtp_shared_, kH, mtp_final_pre_, stream_);
        invalidate_tc_split(hid_out);
        rmsnorm_vec(mtp_final_pre_, d.norm, kH, kEps, hid_out, stream_, mtp_q8 ? native_act_ : nullptr, 0);
        mark_mtp_q8(hid_out, kH);
        draft_head_proj(hid_out, mtp_logits_, 1);
        hk::row_logprobs(mtp_logits_, 1, (int) m.draft_rows, pick_zero_, 1, lp_out, mtp_lp_scratch_, stream_);
        return true;
    }

    // The GDP mixer launch sequence shared by the direct path and graph capture
    // (branches/halo-mistral/GDP-GRAPH.md). The per-row-argument audit (see the doc): for a
    // single-row decode-window call every argument here is fixed for the session - fixed buffers,
    // the layer's fixed state/history/weight addresses, t = 0, and no settle copies (T - 1 == 0).
    // Nothing varies with the row position, so the capture stays valid for the session lifetime.
    bool gdp_sequence(const LayerW& b, int T, bool save_state_rows, Session& owner,
                      const float* input, float* output) {
        using namespace kernels;
        float* state = owner.gdp_state_ + ((size_t) b.gdp_index * kGdpHeads * kGdpV * kGdpK);
        float* hist_base = owner.conv_state_ + (size_t) b.gdp_index * 3 * kConvCh;
        float* qhist = hist_base;
        float* khist = hist_base + 3 * 3072;
        float* vhist = hist_base + 3 * 3072 + 3 * 9216;
        pbegin(kProfProj, kProfBucketGdp);
        if (T <= 8 && !hk::bf16_tc_on()) {
            if (!gdp_window({{b.gdp_wq, b.gdp_wk, b.gdp_wv, b.gdp_wo_gate, b.gdp_wdecay, b.gdp_wbeta},
                             {qraw_, kraw_, vraw_, gdp_gate_, decay_, beta_}}, input, T))
                return false;
        } else {
            if (!proj(b.gdp_wq, input, qraw_, kH, 3072, T)) return false;
            if (!proj(b.gdp_wk, input, kraw_, kH, 9216, T)) return false;
            if (!proj(b.gdp_wv, input, vraw_, kH, 4608, T)) return false;
            if (!proj(b.gdp_wo_gate, input, gdp_gate_, kH, 1536, T)) return false;
            if (!proj(b.gdp_wdecay, input, decay_, kH, 24, T)) return false;
            if (!proj(b.gdp_wbeta, input, beta_, kH, 72, T)) return false;
        }
        pend();
        pbegin(kProfGdp, kProfBucketGdp);
        const bool fused_gdp = T > 8 && !save_state_rows;
        const bool gdp_tc_bf16 = fused_gdp &&
                                 gdp_scan_tc_eligible(qconv_, kconv_, vconv_, state, state, T, gdp_raw_,
                                                      m_->shared.gdp_tc_scratch);
        if (T == 1) {
            conv4_silu_qkv_window({qraw_, kraw_, vraw_, qhist, khist, vhist, b.gdp_qconv, b.gdp_kconv, b.gdp_vconv,
                                   qconv_, kconv_, vconv_}, nullptr, 0, b.gdp_index, 1, stream_);
        } else if (gdp_tc_bf16) {
            if (!conv4_silu_norm_window_bf16(qraw_, qhist, b.gdp_qconv, 3072,
                                             reinterpret_cast<uint16_t*>(qconv_), T, true, stream_) ||
                !conv4_silu_norm_window_bf16(kraw_, khist, b.gdp_kconv, 9216,
                                             reinterpret_cast<uint16_t*>(kconv_), T, false, stream_))
                return false;
            conv4_silu_window(vraw_, vhist, b.gdp_vconv, 4608, vconv_, nullptr, 0, b.gdp_index, T, stream_);
        } else if (fused_gdp) {
            conv4_silu_norm_window(qraw_, qhist, b.gdp_qconv, 3072, qconv_, T, true, stream_);
            conv4_silu_norm_window(kraw_, khist, b.gdp_kconv, 9216, kconv_, T, false, stream_);
            conv4_silu_window(vraw_, vhist, b.gdp_vconv, 4608, vconv_, nullptr, 0, b.gdp_index, T, stream_);
        } else {
            float* slots = save_state_rows
                               ? conv_slots_ + (size_t) state_slot_base_ * conv_total_floats()
                               : nullptr;
            const size_t stride = save_state_rows ? conv_total_floats() : 0;
            conv4_silu_qkv_window({qraw_, kraw_, vraw_, qhist, khist, vhist, b.gdp_qconv, b.gdp_kconv, b.gdp_vconv,
                                   qconv_, kconv_, vconv_}, slots, stride, b.gdp_index, T, stream_);
        }
        const size_t gdp_q8_bytes = (size_t) T * (1536 / 32) * kQ8_1BlockBytes;
        const bool fuse_gdp_q8 = T <= 8 && native_act_ != nullptr && gdp_q8_bytes <= native_act_bytes_;
        invalidate_tc_split(gdp_gated_);
        if (T > 8) {
            if (gdp_tc_bf16) {
                if (!gdp_prefill_normalized_bf16(reinterpret_cast<const uint16_t*>(qconv_),
                                                 reinterpret_cast<const uint16_t*>(kconv_), vconv_, decay_, beta_,
                                                 b.gdp_alog, b.gdp_dtbias, state, T, gdp_raw_, stream_,
                                                 m_->shared.gdp_tc_scratch))
                    return false;
            } else if (fused_gdp)
                gdp_prefill_normalized(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, state, T,
                                       gdp_raw_, stream_, m_->shared.gdp_tc_scratch);
            else
                gdp_prefill(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, state, T, gdp_raw_,
                            stream_, m_->shared.gdp_tc_scratch);
            rmsnorm_gated_groups_window(gdp_raw_, gdp_gate_, b.gdp_onorm, kGdpHeads, kGdpV, kEps, T, 1536,
                                        gdp_gated_, 1536, stream_);
        } else {
            gdp_recurrence_window(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, kGdpHeads,
                                  kGdpK, kGdpV, kHouse, T, b.gdp_index, 3072, 9216, 4608, state,
                                  save_state_rows
                                      ? gdp_slots_ + (size_t) state_slot_base_ * gdp_total_floats()
                                      : nullptr,
                                  save_state_rows ? gdp_total_floats() : 0,
                                  {gdp_gate_, b.gdp_onorm, kEps, gdp_gated_, fuse_gdp_q8 ? native_act_ : nullptr,
                                   nullptr}, 1536, stream_);
        }
        if (fuse_gdp_q8) {
            mark_native_q8(gdp_gated_, 1536, T);
        } else {
            native_act_valid_ = false;
        }
        pend();
        pbegin(kProfProj, kProfBucketGdp);
        if (!proj(b.gdp_wo, gdp_gated_, output, 1536, kH, T)) return false;
        pend();
        return true;
    }

    // Captures the GDP sequence for one layer at the first eligible decode call, before any kernel of that
    // call runs. A failed sequence still ends the capture so the stream never stays in capture mode.
    bool capture_gdp_graph(const LayerW& b, int T) {
        const uint64_t k = graph_plan_key(b.gdp_index, kv_fp8_, hk::bf16_tc_on());
        if (graphs_.count(k) != 0) return true;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        bool ok = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (ok) {
            ok = gdp_sequence(b, T, false, *this, norm_, update_);
            if (cudaStreamEndCapture(stream_, &g) != cudaSuccess || g == nullptr) ok = false;
        }
        if (ok) ok = cudaGraphInstantiateWithFlags(&ex, g, 0) == cudaSuccess && ex != nullptr;
        if (g != nullptr) cudaGraphDestroy(g);
        if (!ok) {
            halo::log::error("halo mistral5", "gdp graph capture failed (layer %d); graphs disabled", b.gdp_index);
            disable_graphs();
            return false;
        }
        graphs_.emplace(k, ex);
        ++graph_captures_;
        halo::log::info("halo mistral5", "gdp graph capture %d: layer %d kv_fp8=%d tc=%d",
                        graph_captures_, b.gdp_index, kv_fp8_ ? 1 : 0, hk::bf16_tc_on() ? 1 : 0);
        return true;
    }

    struct DecodeGraphEntry {
        cudaGraphExec_t exec = nullptr;
        uint8_t* idx_base = nullptr;
        uint8_t* cache_base = nullptr;
        int slot_base = 0;
    };

    struct PreCaptureGuard {
        Session* s = nullptr;
        CacheMarks dirty_target{0};
        core::ConversationKvReuseState reuse;
        int state_slot_base = 0;
        const float* tc_split_x = nullptr;
        int tc_split_n_in = 0;
        int tc_split_n_tok = 0;
        bool tc_split_valid = false;
        const float* q8_act_x = nullptr;
        int q8_act_n_in = 0;
        int q8_act_n_tok = 0;
        bool q8_act_valid = false;
        const float* native_act_x = nullptr;
        int native_act_n_in = 0;
        int native_act_n_tok = 0;
        bool native_act_valid = false;
        const float* native_mmq_x = nullptr;
        int native_mmq_n_in = 0;
        int native_mmq_n_tok = 0;
        int native_mmq_layout = -1;
        bool native_mmq_valid = false;

        void snapshot(Session* session) {
            s = session;
            dirty_target = s->dirty_target_;
            reuse = s->reuse_state_;
            state_slot_base = s->state_slot_base_;
            tc_split_x = s->tc_split_x_;
            tc_split_n_in = s->tc_split_n_in_;
            tc_split_n_tok = s->tc_split_n_tok_;
            tc_split_valid = s->tc_split_valid_;
            q8_act_x = s->q8_act_x_;
            q8_act_n_in = s->q8_act_n_in_;
            q8_act_n_tok = s->q8_act_n_tok_;
            q8_act_valid = s->q8_act_valid_;
            native_act_x = s->native_act_x_;
            native_act_n_in = s->native_act_n_in_;
            native_act_n_tok = s->native_act_n_tok_;
            native_act_valid = s->native_act_valid_;
            native_mmq_x = s->native_mmq_x_;
            native_mmq_n_in = s->native_mmq_n_in_;
            native_mmq_n_tok = s->native_mmq_n_tok_;
            native_mmq_layout = s->native_mmq_layout_;
            native_mmq_valid = s->native_mmq_valid_;
            s->state_slot_base_ = 0;
        }

        ~PreCaptureGuard() {
            if (s == nullptr) return;
            s->dirty_target_ = dirty_target;
            s->reuse_state_ = reuse;
            s->state_slot_base_ = state_slot_base;
            s->tc_split_x_ = tc_split_x;
            s->tc_split_n_in_ = tc_split_n_in;
            s->tc_split_n_tok_ = tc_split_n_tok;
            s->tc_split_valid_ = tc_split_valid;
            s->q8_act_x_ = q8_act_x;
            s->q8_act_n_in_ = q8_act_n_in;
            s->q8_act_n_tok_ = q8_act_n_tok;
            s->q8_act_valid_ = q8_act_valid;
            s->native_act_x_ = native_act_x;
            s->native_act_n_in_ = native_act_n_in;
            s->native_act_n_tok_ = native_act_n_tok;
            s->native_act_valid_ = native_act_valid;
            s->native_mmq_x_ = native_mmq_x;
            s->native_mmq_n_in_ = native_mmq_n_in;
            s->native_mmq_n_tok_ = native_mmq_n_tok;
            s->native_mmq_layout_ = native_mmq_layout;
            s->native_mmq_valid_ = native_mmq_valid;
        }
    };
    std::unordered_map<uint64_t, DecodeGraphEntry> decode_graphs_;
    int decode_graph_captures_ = 0;
    int32_t* pos_dev_ = nullptr;
    int32_t* npos_dev_ = nullptr;
    int32_t* pos_pin_ = nullptr;
    uint16_t* graph_input_host_ = nullptr;
    uint16_t* mtp_host_row_ = nullptr;

    // Destroys every captured graph exec and disables graphs for the rest of the session. Called before the
    // owned buffers are freed (the graphs bake those pointers) and after any capture or launch failure.
    void disable_graphs() {
        for (auto& kv : graphs_) cudaGraphExecDestroy(kv.second);
        graphs_.clear();
        for (auto& kv : decode_graphs_) cudaGraphExecDestroy(kv.second.exec);
        decode_graphs_.clear();
        graph_poisoned_ = true;
        // A failed capture or launch leaves the CUDA last error set. A later direct kernel's own check()
        // would report that stale error instead of its own launch result.
        (void) cudaGetLastError();
    }

    bool stage_embeddings_host(const int32_t* tokens, int count, uint16_t* dst = nullptr) {
        uint16_t* out = dst != nullptr ? dst : host_rows_;
        for (int i = 0; i < count; ++i)
            if ((unsigned) tokens[i] >= kVocab) return false;
        const int nt = count >= 512 ? [] {
            static const unsigned hw = std::thread::hardware_concurrency();
            return std::min(16, std::max(1, (int) (hw ? hw / 2 : 1)));
        }() : 1;
        auto copy_rows = [&](int b, int e) {
            for (int i = b; i < e; ++i) m_->copy_embedding(tokens[i], out + (size_t) i * kH);
        };
        if (nt <= 1) {
            copy_rows(0, count);
            return true;
        }
        std::vector<std::thread> pool;
        pool.reserve((size_t) (nt - 1));
        for (int t = 1; t < nt; ++t)
            pool.emplace_back(copy_rows, count * t / nt, count * (t + 1) / nt);
        copy_rows(0, count / nt);
        for (std::thread& th : pool) th.join();
        return true;
    }

    // Reuse the device rows only after settle() has queued their history reads on the same stream.
    bool stage_embeddings(const int32_t* tokens, int count) {
        if (!stage_embeddings_host(tokens, count)) return false;
        return cudaMemcpyAsync(input_rows_, host_rows_, (size_t) count * kH * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_) == cudaSuccess;
    }

    static uint64_t decode_graph_key(int T, bool need_logits, bool need_hidden, bool save_state_rows,
                                     bool short_context, bool resident_window) {
        return (uint64_t) (uint32_t) T | ((uint64_t) need_logits << 8) | ((uint64_t) need_hidden << 9) |
               ((uint64_t) save_state_rows << 10) | ((uint64_t) short_context << 11) |
               ((uint64_t) resident_window << 12);
    }

    bool decode_graph_eligible(int T, bool is_decode, bool need_logits, bool need_hidden, bool save_state_rows,
                               const float* embed_override, int64_t pos, const int32_t* tokens) {
        if (graph_poisoned_ || !is_decode || !dev_tail_ || !kv_fp8_ || !kv_streamed()) return false;
        if (T < 1 || T > kMaxWindow || !need_logits || profile_ || embed_override != nullptr || tokens == nullptr)
            return false;
        if (pos < 1 || pos > 2147480000LL) return false;
        if (T > score_batch_ || score_batch_ < kMaxWindow) return false;
        if (m5k::cvec().loaded()) return false;
        (void) need_hidden;
        (void) save_state_rows;
        if (!dev_tail_target_eligible(T)) return false;
        if (!m_->expert_cache.valid() || m_->expert_cache.device_slot(0) == nullptr) return false;
        if (!idx_arena_.valid() || idx_cells_ <= 0 || ik_base8(0) == nullptr) return false;
        if (dev_slot_ptrs_dev_ == nullptr || dev_slot_ptrs_count_ <= 0) return false;
        return true;
    }

    bool forward_rows(const int32_t* tokens, int64_t pos, int T, bool need_logits, bool need_hidden, bool save_state_rows,
                      const float* embed_override = nullptr, bool is_decode = false,
                      uint16_t* span_streams = nullptr, int layer_begin = -1, int layer_end = -1,
                      bool pre_capture = false, std::span<const BatchSeg> prompts = {}) {
        const Model& m = *m_;
        using namespace kernels;
        if (T < 1 || T > prefill_rows_ || (need_logits && T > kMaxRows)) return false;
        m_->logits_generation.fetch_add(1, std::memory_order_release);
        batch_logits_ = nullptr;
        batch_logits_rows_ = 0;
        batch_logits_gen_ = 0;
        PreCaptureGuard pre_guard;
        if (pre_capture) pre_guard.snapshot(this);
        if (!wait_restore_on(stream_)) return false;
        if (!pre_capture) m_->prepare_adapt_round(is_decode, T, false);
        DevServiceRun svc;
        const bool dev_tail = is_decode && dev_tail_target_eligible(T);
        if (dev_tail && !ensure_dev_moe_slot_ptrs()) return false;
        if (T > kMaxRows) {
            if (!prefill_mapped_ || T > prefill_rows_mapped_) return false;
            use_rows(prefill_rows_layout_);
        } else {
            use_rows(decode_rows_);
        }
        if (span_streams != nullptr) streams_ = span_streams;
        const bool layer_mode = span_streams != nullptr;
        const bool first_layer = layer_begin <= 0;
        const bool graph_seq = decode_graph_eligible(T, is_decode, need_logits, need_hidden, save_state_rows,
                                                     embed_override, pos, tokens);
        const bool graph_short = graph_seq && !use_topk_workspace(T, pos + T);
        const bool graph_resident = graph_seq && pos + T <= kv_resident_;
        uint64_t graph_key = 0;
        cudaGraphExec_t graph_exec = nullptr;
        bool graph_capture = false;
        if (graph_seq) {
            graph_key = decode_graph_key(T, need_logits, need_hidden, save_state_rows, graph_short, graph_resident);
            auto it = decode_graphs_.find(graph_key);
            if (it != decode_graphs_.end()) {
                auto& e = it->second;
                if (e.idx_base != ik_base8(0) || e.cache_base != m_->expert_cache.device_slot(0) ||
                    (save_state_rows && e.slot_base != state_slot_base_)) {
                    cudaGraphExecDestroy(e.exec);
                    decode_graphs_.erase(it);
                } else {
                    graph_exec = e.exec;
                }
            }
            if (graph_exec == nullptr) graph_capture = true;
        }
        const bool graph_eligible =
            !graph_seq &&
            graph_plan_decision(is_decode, T, need_logits, profile_, need_hidden, save_state_rows, false,
                                graph_poisoned_) == GraphPlan::kCapture;
        // Eager capture: every GDP layer graph is captured on the first eligible decode call before any
        // kernel of this call runs, so a capture failure leaves session state untouched and the row runs
        // direct. disable_graphs has already destroyed any execs stored in this pre-pass and poisoned graphs.
        if (graph_eligible && graphs_.empty()) {
            for (const LayerW& b : m.layers) {
                if (b.mixer_kind != 0) continue;
                if (!capture_gdp_graph(b, 1)) break;
            }
        }
        // While the window's largest causal context fits the top-k row count, selection would select every
        // cached position and only reorder them: skip the score and top-k kernels and read the cache
        // contiguously. BF16 caches only; FP8 keeps selection. Key projections and all cache writes stay on.
        const bool skip_selection = !kv_fp8_ && (sparse_force_ == SparseForceMode::Bypass ||
                                                 (sparse_force_ == SparseForceMode::Auto &&
                                                  skip_sparse_selection(pos, T, kSparseTopK)));
        const auto prof_wall0 = std::chrono::steady_clock::now();
        if (profile_) profiler_.begin_block();
        auto run_sequence = [&]() -> bool {
        pbegin(kProfWide, kProfBucketCommon);
        if (embed_override) {
            if (cudaMemcpyAsync(norm_, embed_override, (size_t) T * kH * sizeof(float), cudaMemcpyHostToDevice,
                                stream_) != cudaSuccess) return false;
            invalidate_tc_split(norm_);
            wide_init(norm_, kH, T, streams_, stream_);
        } else if (layer_mode && !first_layer) {
            // The external span stream carries the residual from the preceding layer.
        } else if (graph_seq) {
            if (!stage_embeddings_host(tokens, T, graph_input_host_)) return false;
            if (cudaMemcpyAsync(input_rows_, graph_input_host_, (size_t) T * kH * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return false;
            wide_init(input_rows_, kH, T, streams_, stream_);
        } else {
            if (!stage_embeddings(tokens, T)) return false;
            wide_init(input_rows_, kH, T, streams_, stream_);
        }
        pend();
        const bool steer = m5k::cvec().loaded();
        const bool fused_wide = !layer_mode;
        const size_t wide_q8_bytes = (size_t) T * (size_t) (kH / 32) * kQ8_1BlockBytes;
        const bool fuse_wide_q8 = T <= 8 && native_act_ != nullptr && wide_q8_bytes <= native_act_bytes_;
        auto mark_wide_q8 = [&](const float* dst) {
            if (fuse_wide_q8) {
                mark_native_q8(dst, kH, T);
            } else {
                native_act_valid_ = false;
            }
        };
        bool norm_ready = false;
        bool shortcut_ready = false;
        const size_t li_start =
            layer_begin >= 0 ? std::min<size_t>((size_t) layer_begin, m.layers.size()) : 0;
        const size_t li_end =
            layer_end >= 0 ? std::min<size_t>((size_t) layer_end, m.layers.size()) : m.layers.size();
        const auto capacity = dev_tail ? TargetCapacity{} : target_capacity(m.slot_layer, m.slot_expert);
        for (size_t li = li_start; li < li_end; ++li) {
            const LayerW& b = m.layers[li];
            const ProfBucket attn_bucket = b.mixer_kind == 0 ? kProfBucketGdp : kProfBucketSparse;
            const ProfBucket ffn_bucket = b.ffn_kind == 1 ? kProfBucketDense : kProfBucketMoe;
            auto wide_write_read_next = [&](const uint16_t* write_logit, const uint16_t* ret_logit,
                                            const float* add) {
                const LayerW& next = m.layers[li + 1];
                if (next.ffn_kind == 2) {
                    wide_write_read(streams_, update_, write_logit, ret_logit, kH, T, kMaxForget, add,
                                    next.attn_read, next.attn_norm, kEps, norm_, stream_, nullptr,
                                    next.shortcut_read, next.shortcut_norm, shortcut_,
                                    fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(norm_);
                    invalidate_tc_split(shortcut_);
                    mark_wide_q8(shortcut_);
                    shortcut_ready = true;
                } else {
                    wide_write_read(streams_, update_, write_logit, ret_logit, kH, T, kMaxForget, add,
                                    next.attn_read, next.attn_norm, kEps, norm_, stream_,
                                    fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(norm_);
                    mark_wide_q8(norm_);
                }
                norm_ready = true;
            };
            if (!fused_wide || !norm_ready) {
                pbegin(kProfWide, attn_bucket);
                wide_read_rms(streams_, b.attn_read, b.attn_norm, kH, T, kEps, norm_, stream_,
                              fuse_wide_q8 ? native_act_ : nullptr);
                invalidate_tc_split(norm_);
                mark_wide_q8(norm_);
                pend();
            }
            if (fused_wide) norm_ready = false;
            const bool moe = b.ffn_kind == 2;
            if (moe) {
                if (!shortcut_ready) {
                    pbegin(kProfWide, kProfBucketMoe);
                    wide_read_rms(streams_, b.shortcut_read, b.shortcut_norm, kH, T, kEps, shortcut_, stream_,
                                  fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(shortcut_);
                    mark_wide_q8(shortcut_);
                    pend();
                }
                shortcut_ready = false;
                // The routed branch depends only on the block-input shortcut: run its projections, router top-k
                // and ids copy before the attention kernels, so the host wait lands while the GPU is in attention.
                pbegin(kProfProj, kProfBucketMoe);
                const uint16_t* routed_w[2] = {b.moe_down, b.moe_gate};
                float* routed_y[2] = {moe_latent_in_, router_logits_};
                const int routed_out[2] = {kMoeLatent, kExperts};
                if (!proj_batch(routed_w, routed_y, routed_out, 2, shortcut_, kH, T)) return false;
                pend();
                pbegin(kProfMoe, kProfBucketMoe);
                router_topk(router_logits_, b.router_bias, T, kExperts, kTopK, router_ids_dev_, expert_w_dev_, stream_);
                if (dev_tail) {
                    const int layer = b.moe_index;
                    if (!publish_dev_moe_layer(layer, T, layer + 1, moe_latent_in_)) return false;
                } else if (!publish_host_router(b.moe_index, T)) return false;
                pend();
            }
            // Mixers use a private history and causal position. The router, experts and dense layers
            // operate on all packed rows, with one scratch arena and stream for the whole layer.
            auto mix = [&](Session& owner, int row, int64_t pos, int T, bool skip_selection) -> bool {
                const float* input = norm_ + (size_t) row * kH;
                float* output = update_ + (size_t) row * kH;
                if (!prompts.empty()) invalidate_tc_split(input);
                if (b.mixer_kind == 0) {
                    if (!graph_eligible || graph_poisoned_)
                        return gdp_sequence(b, T, save_state_rows, owner, input, output);
                    if (cudaGraphLaunch(graphs_[graph_plan_key(b.gdp_index, kv_fp8_, hk::bf16_tc_on())],
                                        (cudaStream_t) stream_) == cudaSuccess) return true;
                    disable_graphs();
                    return false;
                }
                const int si = b.sparse_index;
                uint16_t* kc = nullptr;
                uint16_t* vc = nullptr;
                uint16_t* ikc = nullptr;
                uint8_t* kv8 = nullptr;
                uint8_t* ik8 = nullptr;
                if (kv_fp8_) {
                    kv8 = owner.target_dev8(si);
                    ik8 = owner.ik_base8(si);
                } else {
                    kc = owner.target_dev_k(si);
                    vc = owner.target_dev_v(si);
                    ikc = owner.ik_base(si);
                }
                const int64_t stage_prefix = pos + T;
                const int64_t stage_gather =
                    (int64_t) T * std::min<int64_t>(kSparseTopK, stage_prefix);
                const bool stage_kv = kv_streamed() && T > kMaxRows && stage_prefix < stage_gather &&
                                      stage_prefix > kv_resident_;
                const int64_t recent_start = stage_kv ? std::max(kv_resident_, stage_prefix - target_ring_cells()) : pos;
                uint8_t* attn_kv8 = kv8;
                uint16_t* attn_kc = kc;
                uint16_t* attn_vc = vc;
                auto stage_copy = [&](int64_t a, int64_t b) -> bool {
                    if (a >= b) return true;
                    if (kv_fp8_) {
                        const size_t row = (size_t) f8::kKvRowBytes;
                        if (a < kv_resident_) {
                            const int64_t e = std::min<int64_t>(b, kv_resident_);
                            const int64_t n = e - a;
                            if (n > 0 && cudaMemcpyAsync(kv_stage_fp8_ + (size_t) a * row,
                                                         kv8 + (size_t) a * row, (size_t) n * row,
                                                         cudaMemcpyDeviceToDevice,
                                                         kv_stage_stream_) != cudaSuccess)
                                return false;
                        }
                        const int64_t h0 = std::max<int64_t>(a, kv_resident_);
                        if (h0 < b) {
                            const int64_t n = b - h0;
                            if (cudaMemcpyAsync(kv_stage_fp8_ + (size_t) h0 * row,
                                                owner.kv_host_fp8_[(size_t) si] +
                                                    (size_t) (h0 - kv_resident_) * row,
                                                (size_t) n * row, cudaMemcpyDefault,
                                                kv_stage_stream_) != cudaSuccess)
                                return false;
                        }
                    } else {
                        const size_t row = (size_t) kSparseHeadDim * sizeof(uint16_t);
                        if (a < kv_resident_) {
                            const int64_t e = std::min<int64_t>(b, kv_resident_);
                            const int64_t n = e - a;
                            if (n > 0 &&
                                (cudaMemcpyAsync(kv_stage_k_ + (size_t) a * kSparseHeadDim,
                                                 kc + (size_t) a * kSparseHeadDim, (size_t) n * row,
                                                 cudaMemcpyDeviceToDevice, kv_stage_stream_) != cudaSuccess ||
                                 cudaMemcpyAsync(kv_stage_v_ + (size_t) a * kSparseHeadDim,
                                                 vc + (size_t) a * kSparseHeadDim, (size_t) n * row,
                                                 cudaMemcpyDeviceToDevice, kv_stage_stream_) != cudaSuccess))
                                return false;
                        }
                        const int64_t h0 = std::max<int64_t>(a, kv_resident_);
                        if (h0 < b) {
                            const int64_t n = b - h0;
                            if (cudaMemcpyAsync(kv_stage_k_ + (size_t) h0 * kSparseHeadDim,
                                                owner.kv_host_k_[(size_t) si] +
                                                    (size_t) (h0 - kv_resident_) * kSparseHeadDim,
                                                (size_t) n * row, cudaMemcpyDefault, kv_stage_stream_) !=
                                    cudaSuccess ||
                                cudaMemcpyAsync(kv_stage_v_ + (size_t) h0 * kSparseHeadDim,
                                                owner.kv_host_v_[(size_t) si] +
                                                    (size_t) (h0 - kv_resident_) * kSparseHeadDim,
                                                (size_t) n * row, cudaMemcpyDefault, kv_stage_stream_) !=
                                    cudaSuccess)
                                return false;
                        }
                    }
                    return true;
                };
                if (stage_kv) {
                    if (kv_stage_free_recorded_ &&
                        cudaStreamWaitEvent(kv_stage_stream_, kv_stage_free_, 0) != cudaSuccess)
                        return false;
                    if (!stage_copy(0, std::min(pos, recent_start))) return false;
                    if (kv_fp8_)
                        attn_kv8 = kv_stage_fp8_;
                    else {
                        attn_kc = kv_stage_k_;
                        attn_vc = kv_stage_v_;
                    }
                }
                pbegin(kProfProj, kProfBucketSparse);
                const uint16_t* sparse_w[5] = {b.sa_wq, b.sa_wk, b.sa_wv, b.idx_wk, b.idx_wproj};
                float* sparse_y[5] = {sa_q_, sa_k_, sa_v_, idx_kraw_, idx_w_};
                const int sparse_out[5] = {4096, 256, 256, 128, 4};
                if (!proj_batch(sparse_w, sparse_y, sparse_out, skip_selection ? 4 : 5, input, kH, T)) return false;
                pend();
                pbegin(kProfSparseAttn, kProfBucketSparse);
                // Rows [pos, pos + T) are dirty from here on, KV and indexer rows alike. Raise before the stores
                // enqueue, so a store that fails to enqueue cannot hide a written row from the next reset.
                owner.dirty_target_.raise(pos + T);
                owner.reuse_state_.mark_target_rows(pos);
                if (graph_seq) {
                    if (!store_sparse_kv_fp8_rows_dyn_ring(
                            kv8, owner.kv_host_fp8_[(size_t) si], (int) kv_resident_, (int) target_ring_cells(),
                            owner.target_tags(si), pos_dev_, 0, T, sa_k_, sa_v_, stream_))
                        return false;
                } else if (kv_fp8_) {
                    store_target_kv_fp8_into(owner, si, pos, T, sa_k_, sa_v_, stream_);
                } else {
                    store_target_kv_bf16_into(owner, si, pos, T, sa_k_, sa_v_, stream_);
                }
                if (stage_kv) {
                    if (cudaEventRecord(kv_store_done_, stream_) != cudaSuccess ||
                        cudaStreamWaitEvent(kv_stage_stream_, kv_store_done_, 0) != cudaSuccess)
                        return false;
                    if (kv_fp8_) {
                        if (!stage_copy(pos, recent_start)) return false;
                        if (recent_start < stage_prefix)
                            stage_kv_fp8_recent(kv8, owner.kv_host_fp8_[(size_t) si], (int) kv_resident_,
                                                (int) target_ring_cells(), owner.target_tags(si), (int) recent_start,
                                                (int) stage_prefix, kv_stage_fp8_, kv_stage_stream_);
                    } else {
                        if (recent_start < pos)
                            stage_kv_bf16_recent(kc, vc, owner.kv_host_k_[(size_t) si], owner.kv_host_v_[(size_t) si],
                                                 (int) kv_resident_, (int) target_ring_cells(), owner.target_tags(si),
                                                 (int) recent_start, (int) pos, kv_stage_k_, kv_stage_v_, kv_stage_stream_);
                        store_sparse_kv_rows(kv_stage_k_, kv_stage_v_, (int) pos, sa_k_, sa_v_, kSparseHeadDim, T,
                                             kv_stage_stream_);
                    }
                    if (cudaEventRecord(kv_stage_ready_, kv_stage_stream_) != cudaSuccess) return false;
                }
                invalidate_tc_split(idx_qin_);
                if (!skip_selection) {
                    layernorm_rows(input, b.idx_qin_w, b.idx_qin_b, kH, T, kIdxEps, idx_qin_, stream_,
                                   fuse_wide_q8 ? native_act_ : nullptr);
                    if (fuse_wide_q8)
                        mark_native_q8(idx_qin_, kH, T);
                    else
                        native_act_valid_ = false;
                }
                pend();
                pbegin(kProfProj, kProfBucketSparse);
                if (!skip_selection) {
                    if (!proj(b.idx_wqb, idx_qin_, idx_q_, kH, 512, T)) return false;
                }
                pend();
                pbegin(kProfIndexer, kProfBucketSparse);
                if (graph_seq) {
                    if (!store_indexer_k_norm_fp8_rows_dyn(ik8, pos_dev_, T, idx_kraw_, b.idx_kn_w,
                                                          b.idx_kn_b, kIdxEps, f8::kIndexerAmaxFloor, stream_))
                        return false;
                    quantize_indexer_q_fp8(idx_q_, idx_w_, T, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor, idx_q8_,
                                           idx_w8_, stream_);
                } else if (kv_fp8_) {
                    store_indexer_k_norm_fp8_rows(ik8, pos, T, idx_kraw_, b.idx_kn_w, b.idx_kn_b, kIdxEps,
                                                  f8::kIndexerAmaxFloor, stream_);
                    quantize_indexer_q_fp8(idx_q_, idx_w_, T, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor, idx_q8_,
                                           idx_w8_, stream_);
                } else {
                    layernorm_rows(idx_kraw_, b.idx_kn_w, b.idx_kn_b, kIdxDim, T, kIdxEps, idx_k_, stream_);
                    store_indexer_k_rows(ikc, (int) pos, idx_k_, kIdxDim, T, stream_);
                }
                pend();
                if (graph_seq) {
                    pbegin(kProfIndexer, kProfBucketSparse);
                    indexer_scores_fp8_rows_tc_dyn(idx_q8_, idx_w8_, 512, 4, ik8, pos_dev_, 1, T, T, scores_, stream_);
                    if (graph_short)
                        indexer_topk_dyn(scores_, T, pos_dev_, 1, T, 1, kSparseTopK, idx_dev_, stream_);
                    else
                        indexer_topk_dyn_ws(scores_, T, pos_dev_, 1, T, 1, kSparseTopK, idx_dev_, topk_ws_,
                                            stream_);
                    pend();
                    pbegin(kProfSparseAttn, kProfBucketSparse);
                    const int splits = attn_splits(T);
                    if (kv_streamed() && !graph_resident) {
                        const int64_t stride = (int64_t) kSparseTopK * (int64_t) f8::kKvRowBytes;
                        if (kv_union_ws_ != nullptr && kv_union_remap_ != nullptr &&
                            gather_kv_rows_fp8_split_batch_ring_union(
                                kv8, owner.kv_host_fp8_[(size_t) si], (int) kv_resident_, (int) target_ring_cells(),
                                owner.target_tags(si), idx_dev_, 0, pos_dev_, T, kv_scratch_fp8_, kv_union_remap_,
                                kv_union_ws_, stream_)) {
                            if (!sparse_attn_fp8_dyn_k(sa_q_, kv_scratch_fp8_, 0, kv_union_remap_, pos_dev_, T,
                                                       kSparseHeads, 1.0f / 16.0f, sa_attn_, stream_, splits,
                                                       attn_split_out_, attn_split_m_, attn_split_l_))
                                return false;
                        } else if (!gather_kv_rows_fp8_split_batch_ring_dyn(
                                       kv8, owner.kv_host_fp8_[(size_t) si], (int) kv_resident_,
                                       (int) target_ring_cells(), owner.target_tags(si), idx_dev_, pos_dev_, T,
                                       kv_scratch_fp8_, stride, stream_) ||
                                   !sparse_attn_fp8_dyn_k(sa_q_, kv_scratch_fp8_, stride, gather_ids_, pos_dev_, T,
                                                          kSparseHeads, 1.0f / 16.0f, sa_attn_, stream_, splits,
                                                          attn_split_out_, attn_split_m_, attn_split_l_)) {
                            return false;
                        }
                    } else if (!sparse_attn_fp8_dyn_k(sa_q_, attn_kv8, 0, idx_dev_, pos_dev_, T, kSparseHeads,
                                                     1.0f / 16.0f, sa_attn_, stream_, splits, attn_split_out_,
                                                     attn_split_m_, attn_split_l_)) {
                        return false;
                    }
                    pend();
                } else if (skip_selection) {
                    if (stage_kv && cudaStreamWaitEvent(stream_, kv_stage_ready_, 0) != cudaSuccess) return false;
                    pbegin(kProfSparseAttn, kProfBucketSparse);
                    const int nk_base = std::min(kSparseTopK, (int) pos + 1);
                    const int max_nk = std::min(kSparseTopK, (int) pos + T);
                    if (stage_kv) {
                        sparse_attn(sa_q_, attn_kc, attn_vc, nullptr, nk_base, T, kSparseHeads, kSparseHeadDim,
                                    1.0f / 16.0f, sa_attn_, stream_, 0, attn_split_out_);
                    } else if (kv_streamed() && max_nk > (int) kv_resident_) {
                        gather_kv_rows_bf16_split(kc, vc, owner.kv_host_k_[(size_t) si], owner.kv_host_v_[(size_t) si],
                                                  (int) kv_resident_, nullptr, max_nk, kv_scratch_k_,
                                                  kv_scratch_v_, stream_);
                        sparse_attn(sa_q_, kv_scratch_k_, kv_scratch_v_, nullptr, nk_base, T, kSparseHeads,
                                    kSparseHeadDim, 1.0f / 16.0f, sa_attn_, stream_, 0, attn_split_out_);
                    } else {
                        sparse_attn(sa_q_, attn_kc, attn_vc, nullptr, nk_base, T, kSparseHeads, kSparseHeadDim,
                                    1.0f / 16.0f, sa_attn_, stream_, 0, attn_split_out_);
                    }
                    pend();
                    if (stage_kv) {
                        if (cudaEventRecord(kv_stage_free_, stream_) != cudaSuccess) return false;
                        kv_stage_free_recorded_ = true;
                    }
                } else {
                    const bool tensor_scores = !kv_fp8_ && T >= 512;
                    if (tensor_scores) {
                        kernels::f32_to_bf16_split(idx_q_, tc_x16_, tc_xlo16_, (int64_t) T * 512, stream_);
                    }
                    // The score buffer is bounded, but its rows need only the current causal width.
                    // Use that width as the row stride so a 1M context no longer forces 8-row
                    // prefill batches, which starved the GEMMs, top-k and attention grids.
                    int64_t max_rows = (int64_t) m_->shared.score_floats /
                                       std::max<int64_t>(1, pos + T);
                    if (tensor_scores)
                        max_rows = std::min(max_rows,
                            (int64_t) (prefill_mapped_ ? prefill_rows_mapped_ : prefill_rows_) * kConvCh /
                                (kIdxHeads * (pos + T)));
                    else
                        max_rows = std::min<int64_t>(max_rows, 256);
                    max_rows = std::min<int64_t>(max_rows, kMaxScoreBatch);
                    const int batch = (int) std::max<int64_t>(1, max_rows);
                    const auto fp8_online = [&](const float* q, const uint8_t* kv, int64_t stride,
                                                const int32_t* ids, int nk, int rows, float* attn) {
                        int splits = 1;
                        if (nk >= 512 && rows < 256) {
                            const int want = std::min(16, (256 + rows - 1) / rows);
                            const size_t need = (size_t) rows * (size_t) want * (16u * 256u + 32u);
                            if (need <= m_->shared.score_floats) splits = want;
                        }
                        if (splits <= 1) {
                            kernels::sparse_attn_fp8_online(q, kv, stride, ids, nk, rows, kSparseHeads,
                                                            1.0f / 16.0f, attn, stream_);
                        } else {
                            float* po = scores_;
                            float* pm = po + (size_t) rows * (size_t) splits * 16u * 256u;
                            float* pl = pm + (size_t) rows * (size_t) splits * 16u;
                            kernels::sparse_attn_fp8_online_split(q, kv, stride, ids, nk, rows, kSparseHeads,
                                                                  1.0f / 16.0f, po, pm, pl, splits, attn, stream_);
                        }
                    };
                    for (int r0 = 0; r0 < T; r0 += batch) {
                        const int C = std::min(batch, T - r0);
                        const int width = (int) pos + r0 + C;
                        pbegin(kProfIndexer, kProfBucketSparse);
                        if (kv_fp8_) {
                            indexer_scores_fp8_rows(idx_q8_ + (size_t) r0 * 512, idx_w8_ + (size_t) r0 * 4, 512, 4,
                                                    ik8, (int) pos + r0 + 1, 1, C, kIdxHeads, kIdxDim, scores_, width,
                                                    stream_);
                        } else if (tensor_scores) {
                            tc_split_valid_ = false;
                            // The second mixer arena is idle during sparse attention. Its score bands
                            // hold four head dots per position, not an entire context squared.
                            const float alpha = 1.f;
                            auto gemm = [&](const uint16_t* q16, float beta) {
                                return cublasGemmEx(tc_handle_, CUBLAS_OP_T, CUBLAS_OP_N, width, C * kIdxHeads,
                                                    kIdxDim, &alpha, ikc, CUDA_R_16BF, kIdxDim, q16,
                                                    CUDA_R_16BF, kIdxDim, &beta, b_, CUDA_R_32F, width,
                                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
                            };
                            if (!gemm(tc_x16_ + (size_t) r0 * 512, 0.f) ||
                                !gemm(tc_xlo16_ + (size_t) r0 * 512, 1.f))
                                return false;
                            kernels::f32_to_bf16_residual(
                                idx_q_ + (size_t) r0 * 512, tc_x16_ + (size_t) r0 * 512,
                                tc_xlo16_ + (size_t) r0 * 512, (int64_t) C * 512, stream_);
                            if (!gemm(tc_xlo16_ + (size_t) r0 * 512, 1.f)) return false;
                            indexer_sum_heads(b_, idx_w_ + (size_t) r0 * kIdxHeads, width, C, kIdxScale, scores_,
                                              width, stream_);
                        } else {
                            indexer_scores_rows(idx_q_ + (size_t) r0 * 512, idx_w_ + (size_t) r0 * 4, 512, 4, kIdxScale,
                                                ikc, (int) pos + r0 + 1, 1, C, kIdxHeads, kIdxDim, scores_, width,
                                                stream_);
                        }
                        if (use_topk_workspace(C, width)) {
                            indexer_topk_ws_host(scores_, C, width, (int) pos + r0 + 1, 1, kSparseTopK, idx_dev_,
                                                 topk_ws_, stream_);
                        } else {
                            indexer_topk(scores_, C, width, (int) pos + r0 + 1, 1, kSparseTopK, idx_dev_, stream_);
                        }
                        pend();
                        if (stage_kv && r0 == 0 && cudaStreamWaitEvent(stream_, kv_stage_ready_, 0) != cudaSuccess)
                            return false;
                        pbegin(kProfSparseAttn, kProfBucketSparse);
                        if (kv_fp8_) {
                            if (kv_streamed() && !stage_kv && pos + T > kv_resident_) {
                                const int64_t stride = (int64_t) kSparseTopK * (int64_t) f8::kKvRowBytes;
                                for (int a0 = 0; a0 < C; a0 += kMaxWindow) {
                                    const int ca = std::min(kMaxWindow, C - a0);
                                    const int nk_base = std::min(kSparseTopK, (int) pos + r0 + a0 + 1);
                                    const int32_t* ids = idx_dev_ + (size_t) a0 * kSparseTopK;
                                    if (T > kMaxRows) {
                                        int splits = 1;
                                        if (nk_base >= 512 && ca < 256) {
                                            const int want = std::min(16, (256 + ca - 1) / ca);
                                            const size_t need = (size_t) ca * (size_t) want * (16u * 256u + 32u);
                                            if (need <= m_->shared.score_floats) splits = want;
                                        }
                                        float* po = scores_;
                                        float* pm = po + (size_t) ca * (size_t) splits * 16u * 256u;
                                        float* pl = pm + (size_t) ca * (size_t) splits * 16u;
                                        if (!sparse_attn_fp8_online_split_cache(
                                                sa_q_ + (size_t) (r0 + a0) * 4096, kv8,
                                                owner.kv_host_fp8_[(size_t) si], (int) kv_resident_,
                                                (int) target_ring_cells(), owner.target_tags(si), ids, nk_base, ca,
                                                kSparseHeads, 1.0f / 16.0f,
                                                sa_attn_ + (size_t) (r0 + a0) * 4096, stream_, splits,
                                                splits > 1 ? po : nullptr, splits > 1 ? pm : nullptr,
                                                splits > 1 ? pl : nullptr))
                                            return false;
                                    } else if (ca > 1 && kv_union_ws_ != nullptr && kv_union_remap_ != nullptr &&
                                               gather_kv_rows_fp8_split_batch_ring_union(
                                                   kv8, owner.kv_host_fp8_[(size_t) si], (int) kv_resident_,
                                                   (int) target_ring_cells(), owner.target_tags(si), ids, nk_base, nullptr,
                                                   ca, kv_scratch_fp8_, kv_union_remap_, kv_union_ws_, stream_)) {
                                        sparse_attn_fp8_dispatch(sa_q_ + (size_t) (r0 + a0) * 4096,
                                                                 kv_scratch_fp8_, 0, kv_union_remap_, nk_base, ca,
                                                                 sa_attn_ + (size_t) (r0 + a0) * 4096);
                                    } else {
                                        gather_kv_rows_fp8_split_batch_ring(
                                            kv8, owner.kv_host_fp8_[(size_t) si], (int) kv_resident_,
                                            (int) target_ring_cells(), owner.target_tags(si), ids, nk_base, ca,
                                            kv_scratch_fp8_, stride, stream_);
                                        sparse_attn_fp8_dispatch(sa_q_ + (size_t) (r0 + a0) * 4096,
                                                                 kv_scratch_fp8_, stride, gather_ids_, nk_base, ca,
                                                                 sa_attn_ + (size_t) (r0 + a0) * 4096);
                                    }
                                }
                            } else if (C == 1) {
                                const int t = r0;
                                const int nk = std::min(kSparseTopK, (int) pos + t + 1);
                                sparse_attn_fp8_dispatch(sa_q_ + (size_t) t * 4096, attn_kv8, 0, idx_dev_, nk, 1,
                                                         sa_attn_ + (size_t) t * 4096);
                            } else {
                                const int nk_base = std::min(kSparseTopK, (int) pos + r0 + 1);
                                if (T > kMaxRows)
                                    fp8_online(sa_q_ + (size_t) r0 * 4096, attn_kv8, 0, idx_dev_, nk_base, C,
                                               sa_attn_ + (size_t) r0 * 4096);
                                else
                                    sparse_attn_fp8_dispatch(sa_q_ + (size_t) r0 * 4096, attn_kv8, 0, idx_dev_, nk_base,
                                                             C, sa_attn_ + (size_t) r0 * 4096);
                            }
                        } else {
                            if (kv_streamed() && !stage_kv && pos + T > kv_resident_) {
                                const int64_t stride = (int64_t) kSparseTopK * kSparseHeadDim;
                                for (int a0 = 0; a0 < C; a0 += kMaxWindow) {
                                    const int ca = std::min(kMaxWindow, C - a0);
                                    const int nk_base = std::min(kSparseTopK, (int) pos + r0 + a0 + 1);
                                    const int32_t* ids = idx_dev_ + (size_t) a0 * kSparseTopK;
                                    if (ca > 1 && kv_union_ws_ != nullptr && kv_union_remap_ != nullptr &&
                                        gather_kv_rows_bf16_split_batch_ring_union(
                                            kc, vc, owner.kv_host_k_[(size_t) si], owner.kv_host_v_[(size_t) si],
                                            (int) kv_resident_, (int) target_ring_cells(), owner.target_tags(si), ids,
                                            nk_base, nullptr, ca, kv_scratch_k_, kv_scratch_v_, kv_union_remap_,
                                            kv_union_ws_, stream_)) {
                                        sparse_attn(sa_q_ + (size_t) (r0 + a0) * 4096, kv_scratch_k_, kv_scratch_v_,
                                                    kv_union_remap_, nk_base, ca, kSparseHeads, kSparseHeadDim,
                                                    1.0f / 16.0f, sa_attn_ + (size_t) (r0 + a0) * 4096,
                                                    stream_, 0, attn_split_out_);
                                    } else {
                                        gather_kv_rows_bf16_split_batch_ring(
                                            kc, vc, owner.kv_host_k_[(size_t) si], owner.kv_host_v_[(size_t) si],
                                            (int) kv_resident_, (int) target_ring_cells(), owner.target_tags(si), ids,
                                            nk_base, ca, kv_scratch_k_, kv_scratch_v_, stride, stream_);
                                        sparse_attn(sa_q_ + (size_t) (r0 + a0) * 4096, kv_scratch_k_, kv_scratch_v_,
                                                    nullptr, nk_base, ca, kSparseHeads, kSparseHeadDim,
                                                    1.0f / 16.0f, sa_attn_ + (size_t) (r0 + a0) * 4096,
                                                    stream_, stride, attn_split_out_);
                                    }
                                }
                            } else {
                                sparse_attn(sa_q_ + (size_t) r0 * 4096, attn_kc, attn_vc, idx_dev_,
                                            std::min(kSparseTopK, (int) pos + r0 + 1), C, kSparseHeads,
                                            kSparseHeadDim, 1.0f / 16.0f, sa_attn_ + (size_t) r0 * 4096, stream_,
                                            0, attn_split_out_);
                            }
                        }
                        pend();
                    }
                }
                if (stage_kv) {
                    if (cudaEventRecord(kv_stage_free_, stream_) != cudaSuccess) return false;
                    kv_stage_free_recorded_ = true;
                }
                pbegin(kProfProj, kProfBucketSparse);
                invalidate_tc_split(sa_attn_);
                if (!proj(b.sa_wo, sa_attn_, output, 4096, kH, T)) return false;
                pend();
                return true;
            };
            if (prompts.empty()) {
                if (!mix(*this, 0, pos, T, skip_selection)) return false;
            } else {
                for (const BatchSeg& part : prompts)
                    if (!mix(*part.s, part.row0, part.pos, part.rows, part.skip)) return false;
            }
            pbegin(kProfWide, attn_bucket);
            if (fused_wide && b.ffn_kind != 0) {
                wide_write_read(streams_, update_, b.attn_write, b.attn_ret, kH, T, kMaxForget, nullptr,
                                b.ffn_read, b.ffn_norm, kEps, norm_, stream_, fuse_wide_q8 ? native_act_ : nullptr);
                invalidate_tc_split(norm_);
                mark_wide_q8(norm_);
            } else if (fused_wide && !steer && li + 1 < m.layers.size()) {
                wide_write_read_next(b.attn_write, b.attn_ret, nullptr);
            } else {
                wide_write(streams_, update_, b.attn_write, b.attn_ret, kH, T, kMaxForget, nullptr, stream_);
            }
            pend();
            if (b.ffn_kind != 0) {
                if (!fused_wide) {
                    pbegin(kProfWide, ffn_bucket);
                    wide_read_rms(streams_, b.ffn_read, b.ffn_norm, kH, T, kEps, norm_, stream_,
                                  fuse_wide_q8 ? native_act_ : nullptr);
                    invalidate_tc_split(norm_);
                    mark_wide_q8(norm_);
                    pend();
                }
                if (b.ffn_kind == 1) {
                    pbegin(kProfProj, kProfBucketDense);
                    if (T > 8) {
                        invalidate_tc_split(a_);
                        if (!proj(b.dense_w1, norm_, a_, kH, kDenseHidden, T)) return false;
                        if (m_->native_weight(b.dense_w2) != nullptr) {
                            relu2_for_native_mmq(b.dense_w2, a_, kDenseHidden, T, stream_);
                            if (!proj(b.dense_w2, a_, update_, kDenseHidden, kH, T)) return false;
                        } else {
                            kernels::clamped_relu2_bf16(a_, T * kDenseHidden, tc_x16_, stream_);
                            if (!q8_proj_bf16(b.dense_w2, tc_x16_, update_, kDenseHidden, kH, T) &&
                                !tc_proj_bf16(b.dense_w2, tc_x16_, update_, kDenseHidden, kH, T))
                                return false;
                        }
                    } else {
                        invalidate_tc_split(b_);
                        if (m_->mx_scales.find(b.dense_w1) == m_->mx_scales.end()) {
                            dec_proj_relu2(b.dense_w1, norm_, b_, kH, kDenseHidden, T, stream_);
                        } else {
                            if (!proj(b.dense_w1, norm_, a_, kH, kDenseHidden, T)) return false;
                            clamped_relu2(a_, T * kDenseHidden, b_, stream_);
                        }
                        if (!proj(b.dense_w2, b_, update_, kDenseHidden, kH, T)) return false;
                    }
                    pend();
                    pbegin(kProfWide, kProfBucketDense);
                    if (fused_wide && !steer && li + 1 < m.layers.size()) {
                        wide_write_read_next(b.ffn_write, b.ffn_ret, nullptr);
                    } else {
                        wide_write(streams_, update_, b.ffn_write, b.ffn_ret, kH, T, kMaxForget, nullptr, stream_);
                    }
                    pend();
                } else {
                    pbegin(kProfProj, kProfBucketMoe);
                    if (T > 8) {
                        invalidate_tc_split(a_);
                        if (!proj(b.moe_shared_w1, norm_, a_, kH, kMoeHidden, T)) return false;
                        if (m_->native_weight(b.moe_shared_w2) != nullptr) {
                            relu2_for_native_mmq(b.moe_shared_w2, a_, kMoeHidden, T, stream_);
                            if (!proj(b.moe_shared_w2, a_, update_, kMoeHidden, kH, T)) return false;
                        } else {
                            kernels::clamped_relu2_bf16(a_, T * kMoeHidden, tc_x16_, stream_);
                            if (!q8_proj_bf16(b.moe_shared_w2, tc_x16_, update_, kMoeHidden, kH, T) &&
                                !tc_proj_bf16(b.moe_shared_w2, tc_x16_, update_, kMoeHidden, kH, T))
                                return false;
                        }
                    } else {
                        invalidate_tc_split(b_);
                        if (m_->mx_scales.find(b.moe_shared_w1) == m_->mx_scales.end()) {
                            dec_proj_relu2(b.moe_shared_w1, norm_, b_, kH, kMoeHidden, T, stream_);
                        } else {
                            if (!proj(b.moe_shared_w1, norm_, a_, kH, kMoeHidden, T)) return false;
                            clamped_relu2(a_, T * kMoeHidden, b_, stream_);
                        }
                        if (!proj(b.moe_shared_w2, b_, update_, kMoeHidden, kH, T)) return false;
                    }
                    pend();
                    const auto tr = std::chrono::steady_clock::now();
                    const int layer = b.moe_index;
                    pbegin(kProfMoe, kProfBucketMoe);
                    if (dev_tail) {
                        if (!finish_dev_moe_layer(layer, T, layer + 1, moe_latent_in_, moe_latent_out_)) return false;
                    } else {
                        if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
                        const double rwait =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                        timing_router_sync_ms_ += rwait;
                        if (profile_) profiler_.add_router_wait(rwait);
                        const int layer_slot_count = capacity[layer];
                        if (m_->native_experts || lm_layer_ == layer || use_grouped_moe(layer_slot_count, T) ||
                            (T == 1 && cpu_assist_ && layer_slot_count > 0)) {
                            if (!run_grouped_moe(layer, T, layer_slot_count,
                                                 is_decode ? PcieWindow::Verify : PcieWindow::Off))
                                return false;
                        } else {
                            for (int t = 0; t < T; ++t) {
                                if (!prepare_experts(layer, router_ids_host_ + (size_t) t * kTopK, t)) return false;
                                if (!run_routed_ffn(layer, t, moe_latent_in_ + (size_t) t * kMoeLatent, expert_h_,
                                                    moe_latent_out_ + (size_t) t * kMoeLatent))
                                    return false;
                            }
                        }
                    }
                    pend();
                    pbegin(kProfProj, kProfBucketMoe);
                    const size_t latent_q8_bytes = (size_t) T * (kMoeLatent / 32) * kQ8_1BlockBytes;
                    const bool fuse_latent_q8 =
                        T <= 8 && native_act_ != nullptr && latent_q8_bytes <= native_act_bytes_;
                    invalidate_tc_split(latent_);
                    rmsnorm_rows(moe_latent_out_, b.moe_rnorm, kMoeLatent, T, kEps, latent_, stream_,
                                 fuse_latent_q8 ? native_act_ : nullptr);
                    if (fuse_latent_q8) {
                        mark_native_q8(latent_, kMoeLatent, T);
                    } else {
                        native_act_valid_ = false;
                    }
                    if (!proj(b.moe_up, latent_, shortcut_, kMoeLatent, kH, T)) return false;
                    pend();
                    pbegin(kProfWide, kProfBucketMoe);
                    if (fused_wide && !steer && li + 1 < m.layers.size()) {
                        wide_write_read_next(b.ffn_write, b.ffn_ret, shortcut_);
                    } else {
                        wide_write(streams_, update_, b.ffn_write, b.ffn_ret, kH, T, kMaxForget, shortcut_,
                                   stream_);
                    }
                    pend();
                }
            }
            if (steer)
                m5k::cvec_apply_bf16(streams_, (int64_t) li, T, kH, kHouse, 3 * kH, stream_);
        }
        if ((layer_end < 0 || layer_end >= (int) m.layers.size()) && (need_logits || need_hidden)) {
            pbegin(kProfWide, kProfBucketHead);
            wide_read_rms(streams_, m.final_read, m.final_norm, kH, T, kEps, hid_, stream_);
            invalidate_tc_split(hid_);
            round_bf16_inplace(hid_, (int64_t) T * kH, stream_);
            pend();
            pbegin(kProfHead, kProfBucketHead);
            if (need_logits) dec_proj(m.out_head, hid_, logits_, kH, kVocab, T, stream_);
            pend();
        }
        return true;
        };
        auto start_service_thread = [&]() -> bool {
            if (!dev_tail) return true;
            return svc.start(this, T);
        };
        auto wait_service_thread = [&]() -> bool {
            if (!dev_tail) return true;
            if (!svc.wait_ok()) {
                halo::log::error("halo mistral5", "device-planned MoE tail failed: %s", dev_svc_err_.c_str());
                return false;
            }
            return apply_dev_moe_mailbox_stats(0, kMoeLayers, T * kTopK);
        };
        if (graph_capture) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t ex = nullptr;
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
            bool cap_ok = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (cap_ok) {
                cap_ok = run_sequence();
                if (cap_ok)
                    cap_ok = cudaStreamEndCapture(stream_, &graph) == cudaSuccess && graph != nullptr;
                else
                    (void) cudaStreamEndCapture(stream_, &graph);
            }
            if (cap_ok) cap_ok = cudaGraphInstantiateWithFlags(&ex, graph, 0) == cudaSuccess && ex != nullptr;
            if (graph != nullptr) cudaGraphDestroy(graph);
            if (!cap_ok) {
                halo::log::error("halo mistral5", "decode graph capture failed (T=%d); graphs disabled", T);
                disable_graphs();
            } else {
                decode_graphs_.emplace(graph_key, DecodeGraphEntry{ex, ik_base8(0), m_->expert_cache.device_slot(0),
                                                                   state_slot_base_});
                graph_exec = ex;
                ++decode_graph_captures_;
                halo::log::info("halo mistral5", "decode graph capture %d: T=%d hidden=%d save_state=%d",
                                decode_graph_captures_, T, need_hidden ? 1 : 0, save_state_rows ? 1 : 0);
            }
        }
        if (pre_capture) return graph_exec != nullptr;
        if (graph_exec != nullptr) {
            if (!upload_dev_res(0, kMoeLayers)) return false;
            *pos_pin_ = (int32_t) pos;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (cudaMemcpyAsync(pos_dev_, pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return false;
            if (!stage_embeddings_host(tokens, T, graph_input_host_)) return false;
            dirty_target_.raise(pos + T);
            reuse_state_.mark_target_rows(pos);
            if (cudaGraphLaunch(graph_exec, stream_) != cudaSuccess) {
                disable_graphs();
                return false;
            }
            std::atomic<bool> cancel{false};
            std::string serr;
            if (!serve_dev_moe_layers(T, 0, kMoeLayers, &cancel, serr)) {
                halo::log::error("halo mistral5", "device-planned MoE tail failed: %s", serr.c_str());
                return false;
            }
            if (!apply_dev_moe_mailbox_stats(0, kMoeLayers, T * kTopK)) return false;
        } else {
            if (graph_seq) {
                *pos_pin_ = (int32_t) pos;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (cudaMemcpyAsync(pos_dev_, pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                    cudaSuccess)
                    return false;
            }
            if (dev_tail) {
                if (!upload_dev_res(0, kMoeLayers)) return false;
                if (!start_service_thread()) return false;
            }
            if (!run_sequence()) return false;
            if (!wait_service_thread()) return false;
        }
        if (profile_) {
            const double wall_total =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_wall0).count();
            profiler_.finish_block((cudaStream_t) stream_, T, wall_total, T > kMaxRows);
        }
        if (is_decode) m_->finish_adapt_round();
        m_->telem_capture_snapshot(false);
        timing_total_ms_ += 0.0;
        ++timing_tokens_;
        return true;
    }

    std::shared_ptr<Model> m_;
    int cache_layers_ = kMoeLayers;
    int64_t max_ctx_ = 0;
    int64_t mtp_window_ = 0;
    int64_t mtp_cells_ = 0;
    int prefill_rows_ = kMinPrefillRows;
    bool prefill_auto_rows_ = false;
    uint16_t* lm_streams_ = nullptr;
    uint8_t* lm_layer_buf_ = nullptr;
    bool lm_loaded_[kExperts]{};
    cudaEvent_t lm_layer_free_ = nullptr;
    cudaEvent_t lm_chunk_done_[8] = {};
    bool lm_events_ready_ = false;
    bool lm_layer_free_used_ = false;
    int lm_span_cap_ = 0;
    int lm_layer_ = -1;
    int spec_ = 0;
    bool draft_ = false;
    bool batch_history_ = false;
    cudaStream_t stream_ = nullptr;
    cudaStream_t cpu_stream_ = nullptr;
    std::vector<void*> owned_, pinned_;
    RowArena decode_rows_, prefill_rows_layout_;
    core::ElasticArena prefill_region_, idx_arena_;
    bool prefill_mapped_ = false;
    int prefill_rows_mapped_ = 0;
    int64_t prefill_stage_cells_mapped_ = 0;
    int64_t idx_cells_ = 0;
    float* cpu_x_host_ = nullptr;
    float* cpu_partial_host_ = nullptr;
    AlignedFloatVector cpu_h_work_;
    std::vector<uint8_t> cpu_native_xq_work_, cpu_native_hq_work_;
    bool cpu_assist_ = false;
    uint16_t* streams_ = nullptr;
    float *norm_ = nullptr, *shortcut_ = nullptr, *update_ = nullptr, *hid_ = nullptr, *tail_ = nullptr;
    float *a_ = nullptr, *b_ = nullptr, *moe_latent_in_ = nullptr, *moe_latent_out_ = nullptr, *latent_ = nullptr,
          *expert_h_ = nullptr, *router_logits_ = nullptr;
    float* expert_partials_ = nullptr;
    float* group_h_ = nullptr;
    void* nat_xq_ = nullptr;
    float* nat_h_ = nullptr;
    float* nat_hact_ = nullptr;
    void* nat_hq_ = nullptr;
    int32_t* group_rows_dev_ = nullptr;
    uint64_t* group_blob_dev_ = nullptr;
    std::unordered_map<uint64_t, cudaGraphExec_t> graphs_;  // single-row GDP mixer captures, keyed by graph_plan_key
    int graph_captures_ = 0;                                // logged once per capture
    bool graph_poisoned_ = false;                           // a capture or launch failure disabled graphs
    int32_t* group_rows_host_ = nullptr;
    uint64_t* group_blob_host_ = nullptr;
    DeviceMoeLayerPlan* dev_plans_ = nullptr;
    MoeLayerMailbox* dev_mailboxes_h_ = nullptr;
    MoeLayerMailbox* dev_mailboxes_d_ = nullptr;
    int32_t* dev_res_ = nullptr;
    uint64_t* dev_slot_ptrs_dev_ = nullptr;
    uint64_t* dev_slot_ptrs_pin_ = nullptr;
    int64_t dev_slot_ptrs_count_ = 0;
    uint64_t dev_slot_ptrs_version_ = 0;
    uint64_t dev_res_version_ = 0;
    int64_t dev_res_slot_count_ = 0;
    bool dev_tail_ = false;
    std::thread dev_svc_thread_;
    std::mutex dev_svc_mu_;
    std::condition_variable dev_svc_cv_;
    bool dev_svc_quit_ = false;
    bool dev_svc_has_job_ = false;
    bool dev_svc_active_ = false;
    bool dev_svc_done_ = false;
    bool dev_svc_ok_ = false;
    int dev_svc_T_ = 0;
    std::atomic<bool> dev_svc_cancel_{false};
    std::string dev_svc_err_;
    float *qraw_ = nullptr, *kraw_ = nullptr, *vraw_ = nullptr, *qconv_ = nullptr, *kconv_ = nullptr, *vconv_ = nullptr;
    float *gdp_gate_ = nullptr, *gdp_raw_ = nullptr, *gdp_gated_ = nullptr, *decay_ = nullptr, *beta_ = nullptr;
    float *sa_q_ = nullptr, *sa_k_ = nullptr, *sa_v_ = nullptr, *sa_attn_ = nullptr;
    float *attn_split_out_ = nullptr, *attn_split_m_ = nullptr, *attn_split_l_ = nullptr;
    float *idx_qin_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr, *idx_k_ = nullptr, *idx_w_ = nullptr;
    float* logits_ = nullptr;
    std::shared_ptr<float> logits_owner_;
    int score_batch_ = 0;
    float* scores_ = nullptr;
    int32_t* idx_dev_ = nullptr;
    void* topk_ws_ = nullptr;
    int32_t* router_ids_dev_ = nullptr;
    int32_t* router_ids_host_ = nullptr;
    cudaEvent_t router_event_ = nullptr;
    cudaEvent_t batch_done_ = nullptr;
    cudaEvent_t decode_setup_done_ = nullptr;
    cudaEvent_t restore_start_ = nullptr;
    cudaEvent_t restore_end_ = nullptr;
    cudaStream_t restore_stream_ = nullptr;
    cudaEvent_t restore_src_ready_ = nullptr;
    cudaEvent_t restore_done_ = nullptr;
    bool restore_pending_ = false;
    bool restore_event_live_ = false;
    bool restore_done_recorded_ = false;
    bool restore_recorded_ = false;
    float restore_ms_ = 0;
    int32_t* pick_dev_ = nullptr;
    int32_t* pick_zero_ = nullptr;
    float* gdp_state_ = nullptr;
    float* conv_state_ = nullptr;
    float* gdp_slots_ = nullptr;
    float* conv_slots_ = nullptr;
    int state_slot_base_ = 0;
    std::unique_ptr<float, decltype(&cudaFree)> saved_verify_{nullptr, cudaFree};
    uint16_t* kv_cache_ = nullptr;
    uint8_t* kv_cache_fp8_ = nullptr;
    int32_t* kv_ring_tags_ = nullptr;
    uint8_t* idx_q8_ = nullptr;
    float* idx_w8_ = nullptr;
    bool kv_fp8_ = false;
    int64_t kv_resident_ = 0;
    uint64_t kv_host_bytes_ = 0;
    std::vector<uint8_t*> kv_host_fp8_, kv_host_fp8_h_;
    std::vector<uint16_t*> kv_host_k_, kv_host_v_, kv_host_k_h_, kv_host_v_h_;
    uint8_t* kv_scratch_fp8_ = nullptr;
    uint16_t* kv_scratch_k_ = nullptr;
    uint16_t* kv_scratch_v_ = nullptr;
    uint8_t* kv_union_ws_ = nullptr;
    int32_t* kv_union_remap_ = nullptr;
    uint8_t* kv_stage_fp8_ = nullptr;
    uint16_t* kv_stage_k_ = nullptr;
    uint16_t* kv_stage_v_ = nullptr;
    int32_t* gather_ids_ = nullptr;
    // The exclusive end of the sparse-cache rows written since the last full clear, and the guard for a reset that
    // did not finish. See src/models/mistral5/reset_extents.hpp and branches/halo-mistral/RESET-EXTENTS.md.
    CacheMarks dirty_target_, dirty_drafter_;
    core::ConversationKvReuseState reuse_state_;
    bool reset_incomplete_ = false;
    std::string sparse_force_flag_;
    SparseForceMode sparse_force_ = SparseForceMode::Auto;
    bool diag_mistral_timing_ = false;
    cublasHandle_t tc_handle_ = nullptr;
    cublasHandle_t moe_handle_ = nullptr;
    cudaStream_t moe_stream_ = nullptr;
    cudaEvent_t moe_done_ = nullptr;
    cudaEvent_t moe_slots_done_ = nullptr;
    uint16_t* moe_scratch_ = nullptr;
    uint16_t* tc_x16_ = nullptr;
    uint16_t* tc_xlo16_ = nullptr;
    const float* tc_split_x_ = nullptr;
    int tc_split_n_in_ = 0;
    int tc_split_n_tok_ = 0;
    bool tc_split_valid_ = false;
    uint16_t* tc_weight16_ = nullptr;
    std::unique_ptr<mmq::Context> mmq_ctx_;
    uint8_t* q8_weight_ = nullptr;
    uint8_t* q8_act_ = nullptr;
    uint8_t* native_act_ = nullptr;
    size_t native_act_bytes_ = 0;
    bool q8_prefill_ = true;
    int moe_terms_ = 1;
    bool q8_supported_ = false;
    const float* q8_act_x_ = nullptr;
    int q8_act_n_in_ = 0;
    int q8_act_n_tok_ = 0;
    bool q8_act_valid_ = false;
    const float* native_act_x_ = nullptr;
    int native_act_n_in_ = 0;
    int native_act_n_tok_ = 0;
    bool native_act_valid_ = false;
    const float* native_mmq_x_ = nullptr;
    int native_mmq_n_in_ = 0;
    int native_mmq_n_tok_ = 0;
    int native_mmq_layout_ = -1;
    bool native_mmq_valid_ = false;
    static constexpr int kUploadSlots = 3;
    std::optional<ExpertStage<kBlobBytes>> stage_;
    uint8_t* upload_host_ = nullptr;
    cudaEvent_t upload_done_[kUploadSlots]{};
    int next_upload_ = 0;
    cudaStream_t upload_stream_ = nullptr;
    cudaStream_t kv_stage_stream_ = nullptr;
    cudaEvent_t kv_store_done_ = nullptr, kv_stage_ready_ = nullptr, kv_stage_free_ = nullptr;
    bool kv_stage_free_recorded_ = false;
    cudaEvent_t uploads_ready_ = nullptr;
    cudaEvent_t scratch_done_ = nullptr;
    uint8_t* expert_blobs_ = nullptr;
    float* expert_w_dev_ = nullptr;
    float* d_bias_ = nullptr;
    float* d_mask_ = nullptr;
    float* lp_buf_ = nullptr;
    size_t lp_scratch_ = 0;
    int32_t* lp_picks_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t hist_cap_ = 0;
    int history_len_ = 0;
    std::shared_ptr<const float> batch_logits_;
    int batch_logits_rows_ = 0;
    uint64_t batch_logits_gen_ = 0;   // view of the lead session's combined logits until the next forward
    bool bias_on_ = false;
    hk::SamplerParams last_sampling_{};
    uint64_t* expert_ptrs_dev_ = nullptr;
    uint64_t* host_ptrs_ = nullptr;
    int64_t hits_ = 0, lookups_ = 0, offloaded_ = 0;
    int64_t scratch_uploads_ = 0;  // scratch uploads with the persistent slot cache (LAYERWISE-PREFILL.md)
    int64_t scratch_bytes_ = 0;    // scratch upload bytes with the persistent slot cache
    int64_t scratch_rebinds_ = 0;  // cross-chunk slot rebinds
    bool profile_ = false;
    bool layer_major_ = false;
    MistralProfiler profiler_;
    int32_t* h_picks_ = nullptr;
    // MTP drafter state
    uint16_t* mtp_kv_cache_ = nullptr;
    uint16_t *mtp_host_k_ = nullptr, *mtp_host_v_ = nullptr, *mtp_host_k_h_ = nullptr, *mtp_host_v_h_ = nullptr;
    uint16_t* mtp_ik_cache_ = nullptr;
    uint8_t* mtp_ik_cache_fp8_ = nullptr;
    float *mtp_embed_ = nullptr, *mtp_cat_ = nullptr, *mtp_x_ = nullptr, *mtp_normed_ = nullptr, *mtp_normed_ffn_ = nullptr;
    float *mtp_q_ = nullptr, *mtp_k_ = nullptr, *mtp_v_ = nullptr, *mtp_attn_ = nullptr, *mtp_attn_out_ = nullptr;
    float *mtp_res_ = nullptr, *mtp_routed_in_ = nullptr, *mtp_shared_ = nullptr, *mtp_routed_up_ = nullptr;
    float *mtp_chain0_ = nullptr, *mtp_chain1_ = nullptr, *mtp_final_pre_ = nullptr;
    float *mtp_idx_qin_ = nullptr, *mtp_idx_q_ = nullptr, *mtp_idx_kraw_ = nullptr, *mtp_idx_k_ = nullptr, *mtp_idx_w_ = nullptr;
    float *mtp_a_ = nullptr, *mtp_b_ = nullptr, *mtp_latent_in_ = nullptr, *mtp_expert_out_ = nullptr, *mtp_latent_ = nullptr;
    float* mtp_expert_h_ = nullptr;
    float* mtp_router_ = nullptr;
    float* mtp_logits_ = nullptr;
    float* mtp_lp_ = nullptr;
    float* mtp_lp_scratch_ = nullptr;
    uint16_t *host_rows_ = nullptr, *input_rows_ = nullptr;
    cudaGraphExec_t mtp_graphs_[kMaxWindow] = {};
    cudaGraphExec_t mtp_graphs_small_[kMaxWindow] = {};
    bool mtp_graph_poisoned_ = false;
    int mtp_graph_captures_ = 0;
    std::vector<int32_t> mtp_svc_ids_;
    std::vector<uint8_t> mtp_svc_kind_;
    int64_t pend_pos_ = -1;
    int pend_T_ = 0;
    int64_t tail_cell_ = -1;
    int n_draft_ = 0;
    bool mtp_enabled_ = true;
    bool mtp_drafting_ = true;
    bool mtp_history_valid_ = true;
    double timing_total_ms_ = 0, timing_sparse_sync_ms_ = 0, timing_router_sync_ms_ = 0;
    std::vector<CpuGroup> cpu_groups_;
    int64_t timing_tokens_ = 0;
};

}  // namespace

model::ModelDesc describe_model() {
    model::ModelDesc d;
    d.arch = "mistral5";
    d.n_layers = kBlocks;
    d.n_embd = kH;
    d.n_vocab = kVocab;
    d.n_expert = kExperts;
    d.n_expert_used = kTopK;
    d.n_ff_exp = kMoeHidden;
    d.n_expert_shared = 1;
    d.context_length = 1048576;
    d.prefill_first = true;
    return d;
}

std::shared_ptr<Model> load_model(const std::string& path, const model::LoadRequest& req, const LoadOptions& options,
                                  std::string& err) {
    auto m = build_model(path, req, options, err);
    if (!m) return nullptr;
    if (req.max_context > 1048576) {
        err = "mistral5: --max-context is beyond the model's 1048576 cells";
        return nullptr;
    }
    if (req.draft && !m->mtp_present) {
        err = "mistral5: --spec needs the pack's MTP drafter, and this pack has none";
        return nullptr;
    }
    if (req.draft && req.draft_vocab.empty()) {
        // For the leading vocabulary, draft row numbers already equal token IDs.
        m->draft_rows = std::min<int64_t>(kDefaultDraftRows, kVocab);
        halo::log::info("halo mistral5", "draft head: rows 0..%lld of %d (%.1f MiB per draft step; --draft-vocab FILE for another subset)",
                        (long long) (m->draft_rows - 1), kVocab, (double) m->draft_rows * kH * 2 / 1048576.0);
    }
    if (!req.draft_vocab.empty() && m->native_weight(m->out_head) != nullptr) {
        err = "mistral5: --draft-vocab needs a BF16 or MXFP8 output head; this pack's output head is source-quantized";
        return nullptr;
    }
    if (!req.draft_vocab.empty()) {
        std::vector<int32_t> ids;
        std::string verr;
        if (!read_draft_vocab(req.draft_vocab, kVocab, ids, verr)) {
            err = "mistral5: --draft-vocab " + verr;
            return nullptr;
        }
        int32_t* map = nullptr;
        if (cudaMalloc((void**) &map, ids.size() * sizeof(int32_t)) != cudaSuccess) {
            err = "mistral5: out of device memory for the draft vocabulary map";
            return nullptr;
        }
        if (cudaMemcpy(map, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(map);
            err = "mistral5: the draft vocabulary upload failed";
            return nullptr;
        }
        m->draft_map = map;
        m->weights_bytes += ids.size() * sizeof(int32_t);
        m->draft_ids = std::move(ids);
        m->draft_rows = (int64_t) m->draft_ids.size();
        halo::log::info("halo mistral5", "draft head over %lld tokens (rows read from the main head)",
                        (long long) m->draft_rows);
    }
    if (req.vision) {
        core::ModelFile mf;
        std::string e;
        if (!mf.open(path, e)) { err = "mistral5: " + e; return nullptr; }
        const core::FileRange range = mf.range("vision/mmproj");
        if (range.empty()) {
            err = "mistral5: --vision needs a pack with the vision/mmproj section (convert with --vision)";
            return nullptr;
        }
        m->vision = std::make_unique<vision::Encoder>();
        if (!m->vision->open(range, req.vision_weights == "on-demand", e)) {
            err = "mistral5: " + e;
            return nullptr;
        }
        halo::log::info("halo mistral5",
                        "vision encoder ready: Pixtral %d layers, %d hidden, BF16 %s",
                        30, 2048,
                        req.vision_weights == "on-demand" ? "reread from the pack per image" : "page-locked host image");
    }
    if (!req.cvec_files.empty()) {
        m5k::ControlVectorSpec spec;
        spec.files = req.cvec_files;
        spec.first = req.cvec_first;
        spec.last = req.cvec_last;
        spec.mode = req.cvec_mode;
        spec.single = req.cvec_single;
        spec.arch = "mistral5";
        std::string summary, ce;
        if (!m5k::load_control_vectors(spec, kBlocks, kH, kHouse, summary, ce)) {
            err = "mistral5: control vector: " + ce;
            return nullptr;
        }
        m->cvec_summary = summary;
    }
    halo::log::info("halo mistral5", "%zu tensors, %.2f GiB on the GPU; experts %.2f GiB (mapped file)",
                    m->infos.size(), (double) m->weights_bytes / 1073741824.0,
                    (double) m->expert_source.expert_bytes() / 1073741824.0);
    return m;
}

std::unique_ptr<model::ModelSession> make_session(std::shared_ptr<Model> model, int64_t max_context, int spec,
                                                  int64_t mtp_window, bool draft, bool kv_fp8, int64_t kv_resident,
                                                  bool no_gdp_graphs, const std::string& sparse_force,
                                                  bool diag_mistral_timing, bool layer_major, std::string& err) {
    const int64_t ctx = max_context > 0 ? max_context : 8192;
    auto s = std::make_unique<Session>(std::move(model), ctx, spec, mtp_window, draft, kv_fp8, kv_resident, no_gdp_graphs,
                                       sparse_force, diag_mistral_timing, layer_major);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace halo::models::mistral5
