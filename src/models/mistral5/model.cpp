// src/models/mistral5/model.cpp - Mistral 5 Nano (95B-A7B-Preview) text sessions in Halocline.
#include "model.hpp"
#include "vision.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/diag.hpp"
#include "halo/core/conversation_cache.hpp"
#include "halo/core/expert_cache.hpp"
#include "halo/core/expert_source.hpp"
#include "halo/core/model_file.hpp"
#include "halo/core/ram_load.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/cpu/cpu_quota.hpp"
#include "halo/kernels/cvec.hpp"
#include "halo/kernels/cvec_loader.hpp"
#include "halo/kernels/elementwise.hpp"
#include "halo/kernels/head_rows.hpp"
#include "halo/kernels/logprobs.hpp"
#include "halo/kernels/sampler.hpp"
#include "halo/log.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/host_kv.hpp"
#include "halo/platform/file.hpp"
#include "halo/platform/cpu.hpp"
#include "halo/platform/mapped_file.hpp"
#include "halo/platform/memory.hpp"
#include "halo/program/auto_plan.hpp"
#include "halo/program/probe_rates.hpp"
#include "draft_vocab.hpp"
#include "expert_group.hpp"
#include "expert_stage.hpp"
#include "cpu_expert.hpp"
#include "graph_plan.hpp"
#include "parked_cells.hpp"
#include "sparse_bypass.hpp"
#include "expert_slot_cache.hpp"
#include "state_slots.hpp"
#include "reset_extents.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <system_error>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace halo::models::mistral5 {
namespace hk = ::halo::kernels;
namespace f8 = fp8;
namespace hkv = halo::models::mistral5::host_kv;
using model::Result;
namespace {

constexpr int kH = 3072;
constexpr int kVocab = 262144;
constexpr int kBlocks = 40;
constexpr int kGdpLayers = 32;
constexpr int kSparseLayers = 8;
constexpr int kExpertLayers = kMoeLayers + 1;  // target MoE layers, then the MTP layer (ordinal 28)
constexpr int kMtpLayer = kMoeLayers;
constexpr int kMaxRows = 8;      // decode/spec window rows and old-path capacity
constexpr int kMinPrefillRows = 256;   // smallest automatic prefill block
constexpr int kMaxPrefillRows = 2048;
constexpr int kMaxPrefillRowsEnv = 16384;  // cap for HALO_MISTRAL_PREFILL_ROWS overrides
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
constexpr int kDenseHidden = 12288;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kGdpHeads = 24;
constexpr int kGdpK = 128;
constexpr int kGdpV = 64;
constexpr int kHouse = 3;
constexpr int kConvCh = 16896;  // 3072 + 9216 + 4608
constexpr int kSparseHeads = 16;
constexpr int kSparseHeadDim = 256;
constexpr int kSparseTopK = 2048;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr float kEps = 1e-5f;
constexpr float kIdxEps = 1e-6f;
constexpr float kIdxScale = 0.044194173824159216f;  // 128^-0.5 * 4^-0.5
constexpr float kRoutedScale = 3.16f;
constexpr float kMaxForget = 0.1f;
constexpr uint64_t kBlobBytes = 3342336;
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
    return (int) std::clamp<int64_t>((8 << 20) / max_ctx, 8, 128);
}

// Exact VRAM cost of one prefill row's working buffers (the per-row terms in Session::init).
size_t prefill_row_vram_bytes(bool kv_fp8) {
    return (size_t) 4 * kH * 2
         + (size_t) 4 * kH * 4
         + (size_t) 3 * kMoeLatent * 4
         + (size_t) kExperts * 4
         + (size_t) 2 * kConvCh * 4
         + (size_t) 1536 * 4
         + (size_t) (24 + 72) * 4
         + (size_t) kTopK * 4      // router_ids_dev_
         + (size_t) 4              // pick_dev_
         + (size_t) kTopK * 4      // expert_w_dev_
         + (size_t) kTopK * 8      // expert_ptrs_dev_
         + (size_t) kTopK * 4      // group_rows_dev_
         + (size_t) kTopK * 4      // group_entries_dev_
         + (size_t) kTopK * 4      // group_order_dev_
         + (size_t) kTopK * 8      // group_blob_dev_
         + (kv_fp8 ? (size_t) 512 + (size_t) 4 * 4 : 0)  // idx_q8_, idx_w8_
         + (size_t) 2 * kDenseHidden * 2 + kTopK * kMoeLatent * 4;
}

size_t prefill_scratch_vram_bytes(int rows, int64_t max_ctx, bool kv_fp8) {
    return (size_t) rows * prefill_row_vram_bytes(kv_fp8)
         + (size_t) kGroupEntries * kMoeHidden * 4
         + (size_t) kTopK * kMoeHidden * 4
         + (size_t) score_rows(max_ctx) * (size_t) max_ctx * 4
         + (size_t) score_rows(max_ctx) * kSparseTopK * 4;
}

// Fixed session VRAM (everything except the per-row prefill block): KV/indexer caches, running state,
// logits, scores, MTP buffers and the permanent expert scratch blobs.
size_t session_fixed_vram_bytes(int64_t max_ctx, int spec, bool draft, bool kv_fp8, bool kv_host,
                                int64_t mtp_window) {
    size_t n = (size_t) kH * 4                                         // tail_
             + (size_t) kTopK * kMoeHidden * 4                         // expert_h_
             + (size_t) kMaxRows * kVocab * 4                          // logits_
             + (size_t) score_rows(max_ctx) * (size_t) max_ctx * 4                    // scores_
             + (size_t) score_rows(max_ctx) * kSparseTopK * 4                         // idx_dev_
             + 4                                                        // pick_zero_
             + (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4     // gdp_state_
             + (size_t) kGdpLayers * 3 * kConvCh * 4;                  // conv_state_
    if (draft && spec >= 2)
        n += (size_t) kMaxWindow * kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4
           + (size_t) kMaxWindow * kGdpLayers * 3 * kConvCh * 4;
    if (kv_fp8) {
        if (!kv_host) n += (size_t) kSparseLayers * (size_t) max_ctx * (size_t) f8::kKvRowBytes;
        n += (size_t) kSparseLayers * (size_t) max_ctx * (size_t) f8::kIndexerRowBytes;
    } else {
        if (!kv_host) n += (size_t) kSparseLayers * (size_t) max_ctx * ((size_t) kSparseHeadDim * 2 * 2);
        n += (size_t) kSparseLayers * (size_t) max_ctx * ((size_t) kIdxDim * 2);
    }
    if (kv_host) {
        n += hkv::scratch_bytes(kv_fp8, draft, kSparseTopK, kSparseHeadDim, f8::kKvRowBytes, kMaxWindow, kMaxWindow);
        n += hkv::stage_bytes(max_ctx, kv_fp8, kSparseHeadDim, f8::kKvRowBytes);
    }
    n += (size_t) std::max(kTopK, kGroupScratchBlobs) * kBlobBytes;    // expert_blobs_/scratch
    n += (size_t) kGroupEntries * kMoeHidden * 4;                     // group_h_
    n += (size_t) kDenseHidden * kH * 2 + kExpertWorkspace + kBlasWorkspace;
    if (draft) {
        const int64_t ring = mtp_ring_cap(max_ctx, mtp_window);
        const int64_t mtp_cells = ring > 0 ? ring : max_ctx;
        if (!kv_host) n += (size_t) mtp_cells * kSparseHeadDim * 2 * 2;  // mtp_kv_cache_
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

// The driver and graph floor after every session and the shared expert cache have taken their memory.
size_t session_plan_reserve_bytes(int sessions) {
    return ((size_t) 700 + (size_t) 64 * (size_t) std::max(sessions - 1, 0)) << 20;
}

struct CpuWaitGuard {
    CpuExpertPool* pool = nullptr;
    ~CpuWaitGuard() { if (pool != nullptr) pool->wait(); }
};


// Opt-in (?HALO_MISTRAL_PROFILE=1) phase profiler.  Every phase instance records a CUDA event pair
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
    int planned_prefill_rows = 0;
    int planned_cache_slots = 0;
    int planned_cache_layers = kMoeLayers;
    int requested_expert_cache = 0;
    int vram_reserve_mib = 0;
    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;
    int64_t prefill_rows_requested = 0;
    int64_t prefill_auto_max = 16384;
    double prefill_cpu_share = 0.6;
    bool no_pool = false;
    bool cache_ready = false;
    core::ExpertCache expert_cache;
    bool stage_ready = false;
    int64_t stage_ctx = 0;
    bool stage_fp8 = false;
    uint16_t* kv_stage_k = nullptr;
    uint16_t* kv_stage_v = nullptr;
    uint8_t* kv_stage_fp8 = nullptr;
    std::vector<int32_t> slot_expert;
    std::vector<uint64_t> slot_stamp, expert_heat;
    struct EvictedSlot {
        int32_t layer = 0;
        int32_t expert = 0;
        int32_t slot = 0;
    };
    std::vector<EvictedSlot> vram_evicted;   ///< tail slots a VRAM shrink gave back, refilled on grow
    unsigned group_windows[kMoeLayers]{};
    uint64_t use_clock = 0;
    std::unique_ptr<CpuExpertPool> cpu_pool;
    std::mutex run_mu;
    std::map<std::string, TensorInfo> infos;
    std::map<std::string, const void*> ptrs;
    std::optional<GgufFile> mapped_weights;  // owns the file-backed token rows
    // The shared file/RAM expert source used by the Mistral5 cache and the QFN resident tiers.
    mutable core::FileExpertSource expert_source;
    bool resident_requested = false;
    bool resident_pin = false;
    bool resident_soft = false;
    bool resident_checked = false;
    uint64_t resident_budget = 0;
    uint64_t resident_headroom = 8ull << 30;
    std::string expert_profile_path;
    std::vector<std::pair<int32_t, int32_t>> profile_ranked;
    bool profile_loaded = false;
    std::string profile_error;
    std::string cvec_summary = "0";
    std::vector<LayerW> layers;
    const uint16_t* host_embeddings = nullptr;
    const uint16_t* out_head = nullptr;
    const uint16_t* final_norm = nullptr;
    const uint16_t* final_read = nullptr;
    int expert_layers = kExpertLayers;
    MtpW mtp;
    bool mtp_present = false;
    uint16_t* draft_head = nullptr;
    uint16_t* draft_embeddings = nullptr;
    std::vector<int32_t> draft_ids;
    int64_t draft_rows = 0;
    std::unique_ptr<vision::Encoder> vision;
    // MXFP8 trunk matrices: the handle returned by mat() is the E4M3 code pointer, mapped to its UE8M0 scales.
    mutable std::unordered_map<const uint16_t*, const uint8_t*> mx_scales;

    bool prepare_resident_experts(int planned_layers, std::string& err);
    bool load_expert_profile(std::string& err);
    bool prefill_profile_cache(std::string& err);
    size_t reserve_bytes(int sessions) const {
        if (vram_reserve_mib > 0)
            return ((size_t) vram_reserve_mib + (size_t) 64 * (size_t) std::max(sessions - 1, 0)) << 20;
        return session_plan_reserve_bytes(sessions);
    }

    ~Model() {
        if (kv_stage_k != nullptr) cudaFree(kv_stage_k);
        if (kv_stage_v != nullptr) cudaFree(kv_stage_v);
        if (kv_stage_fp8 != nullptr) cudaFree(kv_stage_fp8);
        if (draft_head != nullptr) cudaFree(draft_head);
        if (draft_embeddings) cudaFree(draft_embeddings);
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

    const uint16_t* bf16(const std::string& name, int64_t elements = 0) const {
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
        if (t.type != 44) return bf16(name, elements);
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        if (t.shape.size() != 2 || t.elements() % 32 != 0)
            throw std::runtime_error("mistral5: " + name + " is not an MXFP8 block-32 matrix");
        if (name.size() < 8 || name.compare(name.size() - 7, 7, ".weight") != 0)
            throw std::runtime_error("mistral5: MXFP8 tensor " + name + " is not a .weight");
        const std::string qn = name.substr(0, name.size() - 7) + ".qscale_weight";
        auto qi = infos.find(qn);
        if (qi == infos.end() || qi->second.type != 24 ||
            (int64_t) qi->second.elements() != (int64_t) t.elements() / 32)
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
    const int64_t layers[] = {expert_layers, kMoeLayers};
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
    if (profile_ranked.empty() || !expert_cache.valid()) return true;
    std::vector<uint8_t> seen((size_t) std::max(planned_cache_layers, 0) * kExperts, 0);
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
    }
    if (pairs.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    std::string ferr;
    if (!core::fill_cache_slots_uniform(expert_source, expert_cache, 0, pairs.data(), slots.data(),
                                        (int64_t) pairs.size(), kBlobBytes, nullptr, ferr)) {
        err = "mistral5: profile fill failed: " + ferr;
        return false;
    }
    const int32_t first_slot = expert_cache.slot_of(pairs[0].first, pairs[0].second);
    const uint8_t* first_blob = expert_source.blob(pairs[0].first, pairs[0].second);
    if (first_slot < 0 || first_blob == nullptr ||
        !expert_cache.verify_slot(first_slot, first_blob, ferr, kBlobBytes)) {
        err = "mistral5: profile fill verification failed: " + ferr;
        return false;
    }
    for (size_t i = 0; i < pairs.size(); ++i) {
        slot_expert[(size_t) slots[i]] = pairs[i].second;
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
    const uint64_t complement_bytes =
        ((uint64_t) n_layers * kExperts - primary.size()) * (uint64_t) kBlobBytes;
    core::FileCache fc;
    fc.layer_bytes = (uint64_t) kExperts * kBlobBytes;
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
    platform::watch_resident_ram(true, expert_source.resident_bytes());
    halo::log::info("halo mistral5", "resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU cache",
                    (double) expert_source.resident_bytes() / 1073741824.0,
                    expert_source.complement_pinned() ? "page-locked" :
                    expert_source.locked_bytes() > 0 ? "locked" : "pageable",
                    (long long) expert_cache.resident());
    return true;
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
            b.gdp_wq = m.bf16(p + "attention.wq.weight", (int64_t) kH * kH);
            b.gdp_wk = m.bf16(p + "attention.wk.weight", (int64_t) 24 * 3 * 128 * kH);
            b.gdp_wv = m.bf16(p + "attention.wv.weight", (int64_t) 24 * 3 * 64 * kH);
            b.gdp_wo_gate = m.bf16(p + "attention.wo_gate.weight", (int64_t) 1536 * kH);
            b.gdp_wo = m.bf16(p + "attention.wo.weight", (int64_t) kH * 1536);
            b.gdp_qconv = m.bf16(p + "attention.q_conv1d.weight", (int64_t) 3072 * 4);
            b.gdp_kconv = m.bf16(p + "attention.k_conv1d.weight", (int64_t) 9216 * 4);
            b.gdp_vconv = m.bf16(p + "attention.v_conv1d.weight", (int64_t) 4608 * 4);
            b.gdp_wdecay = m.bf16(p + "attention.w_decay.weight", 24LL * kH);
            b.gdp_wbeta = m.bf16(p + "attention.w_beta.weight", 72LL * kH);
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
            b.idx_wk = m.bf16(p + "attention.indexer.wk.weight", (int64_t) 128 * kH);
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
                b.moe_gate = m.bf16(fp + "gate.weight", (int64_t) kExperts * kH);
                b.router_bias = m.f32(fp + "router_biases", kExperts);
                b.router_bias_host.resize(kExperts);
                b.moe_down = m.bf16(fp + "routed_expert_down_proj.weight", (int64_t) kMoeLatent * kH);
                b.moe_up = m.bf16(fp + "routed_expert_up_proj.weight", (int64_t) kH * kMoeLatent);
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
    if (t.type != 44 || (elements > 0 && (int64_t) t.elements() != elements)) return false;
    if (t.shape.size() != 2 || t.elements() % 32 != 0) return false;
    if (name.size() < 8 || name.compare(name.size() - 7, 7, ".weight") != 0) return false;
    const std::string qn = name.substr(0, name.size() - 7) + ".qscale_weight";
    auto qi = m.infos.find(qn);
    return qi != m.infos.end() && qi->second.type == 24 &&
           (int64_t) qi->second.elements() == (int64_t) t.elements() / 32;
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
        !has_bf16(m, "mtp_layers.0.attention.indexer.wk.weight", (int64_t) 128 * H) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.weights_proj.weight", 4LL * H) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.k_norm.weight", 128) ||
        !has_bf16(m, "mtp_layers.0.attention.indexer.k_norm.bias", 128) ||
        !has_bf16(m, "mtp_layers.0.ffn_norm.weight", H) || !has_bf16(m, "mtp_layers.0.shortcut_moe_pre_norm.weight", H) ||
        !has_bf16(m, "mtp_layers.0.gate.weight", (int64_t) kExperts * H) ||
        !has_bf16(m, "mtp_layers.0.routed_expert_down_proj.weight", (int64_t) kMoeLatent * H) ||
        !has_bf16(m, "mtp_layers.0.routed_expert_norm.weight", kMoeLatent) ||
        !has_bf16(m, "mtp_layers.0.routed_expert_up_proj.weight", (int64_t) H * kMoeLatent) ||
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
    d.idx_wk = m.bf16("mtp_layers.0.attention.indexer.wk.weight");
    d.idx_wproj = m.bf16("mtp_layers.0.attention.indexer.weights_proj.weight");
    d.idx_kn_w = m.bf16("mtp_layers.0.attention.indexer.k_norm.weight");
    d.idx_kn_b = m.bf16("mtp_layers.0.attention.indexer.k_norm.bias");
    d.ffn_norm = m.bf16("mtp_layers.0.ffn_norm.weight");
    d.shortcut_norm = m.bf16("mtp_layers.0.shortcut_moe_pre_norm.weight");
    d.gate = m.bf16("mtp_layers.0.gate.weight");
    d.router_bias = m.f32("mtp_layers.0.router_biases");
    d.down = m.bf16("mtp_layers.0.routed_expert_down_proj.weight");
    d.up = m.bf16("mtp_layers.0.routed_expert_up_proj.weight");
    d.rnorm = m.bf16("mtp_layers.0.routed_expert_norm.weight");
    d.shared_w1 = m.mat("mtp_layers.0.shared_experts.w1.weight");
    d.shared_w2 = m.mat("mtp_layers.0.shared_experts.w2.weight");
    d.norm = m.bf16("mtp_norm.weight");
    m.mtp_present = true;
}


std::shared_ptr<Model> build_model(const std::string& path, const model::LoadRequest& req, std::string& err) {
    auto m = std::make_shared<Model>();
    m->path = path;
    m->sessions = std::max(req.sessions, 1);
    m->resident_requested = req.resident_cpu_experts;
    m->resident_pin = req.resident_pin;
    m->resident_soft = req.resident_soft;
    m->resident_budget = req.resident_budget;
    m->resident_headroom = req.resident_headroom;
    m->expert_profile_path = req.expert_profile;
    m->no_pool = req.no_pool;
    m->requested_expert_cache = req.expert_cache > 0 ? req.expert_cache : 0;
    m->vram_reserve_mib = req.vram_reserve_mib;
    m->vram_elastic = req.vram_elastic;
    m->vram_segment_mib = req.vram_segment_mib;
    m->prefill_rows_requested =
        req.prefill_given && !req.prefill_auto ? std::clamp<int64_t>(req.prefill_chunk, 8, 16384) : 0;
    m->prefill_auto_max =
        req.prefill_given && req.prefill_auto ? std::clamp<int64_t>(req.prefill_auto_max, 8, 16384) : 16384;
    m->prefill_cpu_share = req.prefill_cpu_share;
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
    const core::ModelFile::Section* es = mf.find("experts");
    if (es == nullptr) {
        err = "mistral5: the pack has no experts section";
        return nullptr;
    }
    if (es->bytes < (uint64_t) kExpertLayers * kExperts * kBlobBytes) {
        err = "mistral5: the experts section is too short";
        return nullptr;
    }
    if (!m->expert_source.open_uniform(mf.range("experts"), kExpertLayers, kExperts, kBlobBytes, err)) {
        err = "mistral5: " + err;
        return nullptr;
    }
    const auto& gg = m->mapped_weights.emplace(path);
    // MXFP8 trunk: type 44 .weight tensors carry a companion type 24 .qscale_weight UE8M0 tensor.
    std::map<std::string, uint32_t> gtypes;
    for (const TensorInfo& t : gg.tensors()) gtypes[t.name] = t.type;
    auto mx_scale_name = [](const std::string& weight_name, std::string& out) -> bool {
        if (weight_name.size() < 8 || weight_name.compare(weight_name.size() - 7, 7, ".weight") != 0) return false;
        out = weight_name.substr(0, weight_name.size() - 7) + ".qscale_weight";
        return true;
    };
    for (const TensorInfo& t : gg.tensors()) {
        if (t.type == 44) {
            std::string qn;
            if (!mx_scale_name(t.name, qn) || t.shape.size() != 2 || t.elements() % 32 != 0 ||
                gtypes.count(qn) == 0 || gtypes[qn] != 24) {
                err = "mistral5: MXFP8 tensor " + t.name + " has no valid block-32 scale tensor";
                return nullptr;
            }
        }
    }
    for (const TensorInfo& t : gg.tensors()) {
        if (t.type == 44) {
            // kept with its scales below
        } else if (t.type == 24) {
            std::string wn;
            if (t.name.size() < 15 || t.name.compare(t.name.size() - 14, 14, ".qscale_weight") != 0) continue;
            wn = t.name.substr(0, t.name.size() - 14) + ".weight";
            if (gtypes.count(wn) == 0 || gtypes[wn] != 44) continue;   // a plain BF16/F32 pack: skip
        } else if (skipped_weight(t.name)) {
            continue;
        }
        m->infos[t.name] = t;
    }
    uint64_t total = 0;
    for (const auto& [name, t] : m->infos) {
        const bool mx_pair = t.type == 44 || (t.type == 24 && name.size() >= 14 &&
                                              name.compare(name.size() - 14, 14, ".qscale_weight") == 0);
        if (t.type != 30 && t.type != 0 && !mx_pair) {
            err = "mistral5: unsupported kept tensor type for " + name;
            return nullptr;
        }
        const uint64_t bytes = tensor_payload_bytes(t);
        if (bytes == 0) {
            err = "mistral5: bad tensor shape for " + name;
            return nullptr;
        }
        if (name == "tok_embeddings.weight") {
            if (t.offset > gg.file_size() - gg.data_start() || bytes > gg.file_size() - gg.data_start() - t.offset) {
                err = "mistral5: input embeddings extend past the pack";
                return nullptr;
            }
            m->ptrs[name] = gg.tensor_data(t);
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
    if (cudaMalloc((void**) &m->weights_base, total) != cudaSuccess) {
        err = std::string("mistral5: out of device memory for ") + std::to_string(total >> 20) + " MiB of weights: " +
              cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    m->weights_bytes = total;
    uint64_t at = 0;
    for (auto& [name, t] : m->infos) {
        if (name == "tok_embeddings.weight") continue;
        at = (at + 255) & ~uint64_t(255);
        m->ptrs[name] = m->weights_base + at;
        const uint64_t bytes = tensor_payload_bytes(t);
        if (cudaMemcpy(m->weights_base + at, gg.tensor_data(t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "mistral5: uploading " + name + " failed: " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        at += bytes;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mistral5: weight upload failed: ") + cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    try {
        m->host_embeddings = m->bf16("tok_embeddings.weight", (int64_t) kVocab * kH);
        m->out_head = m->bf16("output.weight", (int64_t) kVocab * kH);
        m->final_norm = m->bf16("norm.weight", kH);
        m->final_read = m->bf16("wide_residual_readout.read_logit", 3);
        m->layers = load_layers(*m);
        load_mtp_weights(*m);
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
    return m;
}

// ------------------------------- session -------------------------------

struct Tok {
    int32_t id;
    float p;
};

class Session final : public model::ModelSession {
public:
    Session(std::shared_ptr<Model> m, int64_t max_context, int spec, int64_t mtp_window, bool draft, bool kv_fp8,
            bool kv_host, bool no_gdp_graphs, const std::string& sparse_force, bool diag_mistral_timing)
        : m_(std::move(m)), max_ctx_(max_context), mtp_window_(mtp_window),
          mtp_cells_(draft ? [&] { const int64_t ring = mtp_ring_cap(max_context, mtp_window);
                                   return ring > 0 ? ring : max_context; }()
                            : max_context),
          spec_(spec), kv_fp8_(kv_fp8), kv_host_(kv_host),
          dirty_target_(max_ctx_), dirty_drafter_(mtp_cells_), sparse_force_flag_(sparse_force),
          diag_mistral_timing_(diag_mistral_timing) {
        // --diag-no-gdp-graphs: the direct arm for the eval; the session never captures or replays.
        if (no_gdp_graphs) graph_poisoned_ = true;
        draft_ = draft && m_->mtp_present;
        const char* prof_env = std::getenv("HALO_MISTRAL_PROFILE");
        profile_ = prof_env != nullptr && *prof_env != '\0' && std::strcmp(prof_env, "0") != 0;
        const char* prof_all = std::getenv("HALO_MISTRAL_PROFILE_ALL");
        profile_all_blocks_ = profile_ && prof_all != nullptr && *prof_all != '\0' && std::strcmp(prof_all, "0") != 0;
        if (profile_) halo::log::info("halo mistral5", "profiling enabled (HALO_MISTRAL_PROFILE); each block syncs for event timing");
    }
    ~Session() override {
        // Graph execs first: they bake pointers into every owned buffer. Then the buffers, then the stream, so
        // no queued kernel can reference a freed buffer (branches/halo-mistral/GDP-GRAPH.md).
        disable_graphs();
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
        if (moe_handle_) cublasDestroy(moe_handle_);
        if (moe_done_) cudaEventDestroy(moe_done_);
        if (moe_stream_) cudaStreamDestroy(moe_stream_);
        if (tc_handle_) {
            cublasDestroy(tc_handle_);
            tc_handle_ = nullptr;
        }
        stage_.reset();
        if (kv_stage_stream_ != nullptr) (void) cudaStreamSynchronize(kv_stage_stream_);
        if (kv_stage_ready_ != nullptr) cudaEventDestroy(kv_stage_ready_);
        if (kv_stage_host_done_ != nullptr) cudaEventDestroy(kv_stage_host_done_);
        if (kv_stage_stream_ != nullptr) cudaStreamDestroy(kv_stage_stream_);
        for (auto event : upload_done_) if (event) cudaEventDestroy(event);
        if (scratch_done_) cudaEventDestroy(scratch_done_);
        if (uploads_ready_) cudaEventDestroy(uploads_ready_);
        if (upload_stream_) cudaStreamDestroy(upload_stream_);
        if (router_event_) cudaEventDestroy(router_event_);
        if (restore_start_) cudaEventDestroy(restore_start_);
        if (restore_end_) cudaEventDestroy(restore_end_);
        if (cpu_stream_) {
            (void) cudaStreamSynchronize(cpu_stream_);
            cudaStreamDestroy(cpu_stream_);
        }
        for (void* p : owned_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool ensure_expert_cache(std::string& err) {
        if (m_->cache_ready) return true;
        const int ns = std::max(1, m_->sessions);
        const int cache_layers = m_->planned_cache_layers;
        if (m_->vram_elastic) m_->expert_cache.set_segment_bytes(m_->vram_segment_mib << 20);
        const size_t reserve = m_->reserve_bytes(ns);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            free_b = 0;
        }
        uint64_t slots = free_b > reserve ? (free_b - reserve) / kBlobBytes : 0;
        if (m_->planned_cache_slots >= 0) slots = std::min<uint64_t>(slots, (uint64_t) m_->planned_cache_slots);
        slots = std::min<uint64_t>(slots, (uint64_t) cache_layers * kExperts);
        const std::vector<int> offsets = expert_slot_offsets((int) slots, kExperts, kTopK, draft_);
        if (offsets.back() > 0) {
            std::vector<int32_t> layer_slots((size_t) cache_layers);
            for (int l = 0; l < cache_layers; ++l)
                layer_slots[(size_t) l] = offsets[(size_t) l + 1] - offsets[(size_t) l];
            if (!m_->expert_cache.open_layered(layer_slots, kExperts, kBlobBytes, err)) {
                err = "mistral5: " + err;
                return false;
            }
            m_->slot_expert.assign((size_t) slots, -1);
            m_->slot_stamp.assign((size_t) slots, 0);
            m_->expert_heat.assign((size_t) cache_layers * kExperts, 0);
            m_->use_clock = 0;
            halo::log::info("halo mistral5",
                            "expert cache: %d slots (%.2f GiB), first layer %d, last %d, draft %d%s",
                            (int) slots, (double) slots * kBlobBytes / 1073741824.0,
                            layer_slots[0], layer_slots[kMoeLayers - 1],
                            draft_ ? layer_slots[kMtpLayer] : 0,
                            ns > 1 ? (", shared by " + std::to_string(ns) + " sessions").c_str() : "");
        } else {
            m_->slot_expert.clear();
            m_->slot_stamp.clear();
            m_->expert_heat.assign((size_t) cache_layers * kExperts, 0);
            halo::log::warn("halo mistral5", "expert cache: 0 slots (not enough VRAM for a top-k per layer)");
        }
        if (!m_->prefill_profile_cache(err) || !m_->prepare_resident_experts(m_->planned_cache_layers, err))
            return false;
        m_->cache_ready = true;
        return true;
    }

    bool ensure_shared_stage(std::string& err) {
        if (!kv_host_) return true;
        if (m_->stage_ready) {
            if (m_->stage_ctx != max_ctx_ || m_->stage_fp8 != kv_fp8_) {
                err = "mistral5: batch slots disagree on the --kv-host staging geometry";
                return false;
            }
            return true;
        }
        if (kv_fp8_) {
            if (cudaMalloc((void**) &m_->kv_stage_fp8, (size_t) max_ctx_ * f8::kKvRowBytes) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "mistral5: out of device memory for the shared FP8 KV staging buffer";
                return false;
            }
        } else {
            const size_t plane = (size_t) max_ctx_ * kSparseHeadDim * sizeof(uint16_t);
            if (cudaMalloc((void**) &m_->kv_stage_k, plane) != cudaSuccess ||
                cudaMalloc((void**) &m_->kv_stage_v, plane) != cudaSuccess) {
                (void) cudaGetLastError();
                if (m_->kv_stage_k != nullptr) { cudaFree(m_->kv_stage_k); m_->kv_stage_k = nullptr; }
                if (m_->kv_stage_v != nullptr) { cudaFree(m_->kv_stage_v); m_->kv_stage_v = nullptr; }
                err = "mistral5: out of device memory for the shared BF16 KV staging buffer";
                return false;
            }
        }
        m_->stage_ctx = max_ctx_;
        m_->stage_fp8 = kv_fp8_;
        m_->stage_ready = true;
        return true;
    }

    void bind_stage() {
        kv_stage_k_ = m_->kv_stage_k;
        kv_stage_v_ = m_->kv_stage_v;
        kv_stage_fp8_ = m_->kv_stage_fp8;
    }

    Result prepare() override {
        std::lock_guard<std::mutex> lock(m_->run_mu);
        std::string e;
        if (!ensure_shared_stage(e) || !ensure_expert_cache(e)) return {model::Status::Error, e};
        bind_stage();
        return {};
    }

    bool init(std::string& err) {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mistral5: cannot create a CUDA stream";
            return false;
        }
        if (kv_host_ && (cudaStreamCreateWithFlags(&kv_stage_stream_, cudaStreamNonBlocking) != cudaSuccess ||
                         cudaEventCreateWithFlags(&kv_stage_host_done_, cudaEventDisableTiming) != cudaSuccess ||
                         cudaEventCreateWithFlags(&kv_stage_ready_, cudaEventDisableTiming) != cudaSuccess)) {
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
        if (!core::diagnostics().draft_log.empty() &&
            (cudaEventCreate(&restore_start_) != cudaSuccess || cudaEventCreate(&restore_end_) != cudaSuccess)) {
            err = "mistral5: cannot create restore timing events";
            return false;
        }
        cache_layers_ = draft_ ? kExpertLayers : kMoeLayers;
        if (cudaStreamCreateWithFlags(&moe_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&moe_done_, cudaEventDisableTiming) != cudaSuccess ||
            cublasCreate(&tc_handle_) != CUBLAS_STATUS_SUCCESS ||
            cublasCreate(&moe_handle_) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(tc_handle_, stream_) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(moe_handle_, moe_stream_) != CUBLAS_STATUS_SUCCESS) {
            err = "mistral5: cannot initialize tensor prefill streams";
            return false;
        }
        halo::log::info("halo mistral5", "split-BF16 tensor prefill (three activation terms, FP32 sums)");
        // bf16_tc_mm rounds even a single history row. The tile keeps FP32 activations.
        batch_history_ = draft_ && mtp_cells_ == max_ctx_ && !kv_fp8_ && !hk::bf16_tc_on() && mtp_weights_are_bf16();
        std::string rows_source = "auto";
        if (!m_->plan_ready) {
            size_t free_at_start = 0, total_at_start = 0;
            if (cudaMemGetInfo(&free_at_start, &total_at_start) != cudaSuccess) {
                (void) cudaGetLastError();
                free_at_start = 0;
            }
            const int ns = std::max(1, m_->sessions);
            const size_t row_bytes = prefill_row_vram_bytes(kv_fp8_);
            const size_t fixed_bytes =
                session_fixed_vram_bytes(max_ctx_, spec_, draft_, kv_fp8_, kv_host_, mtp_window_);
            const size_t stage_bytes =
                kv_host_ ? hkv::stage_bytes(max_ctx_, kv_fp8_, kSparseHeadDim, f8::kKvRowBytes) : 0;
            const size_t session_fixed = fixed_bytes - stage_bytes;
            const size_t reserve = m_->reserve_bytes(ns);
            const uint64_t max_slots = (uint64_t) cache_layers_ * kExperts;
            const bool cache_given = m_->requested_expert_cache > 0;
            const size_t min_cache =
                cache_given ? (size_t) std::min<uint64_t>((uint64_t) m_->requested_expert_cache, max_slots) * kBlobBytes
                            : (size_t) (ns == 1 ? 80 : 16) * cache_layers_ * kBlobBytes;
            int chosen = 0;
            const char* env_rows = std::getenv("HALO_MISTRAL_PREFILL_ROWS");
            if (env_rows != nullptr && *env_rows != '\0') {
                char* end = nullptr;
                const long v = std::strtol(env_rows, &end, 10);
                if (end != env_rows && *end == '\0' && v >= 8 && v <= kMaxPrefillRowsEnv) {
                    chosen = (int) v;
                } else {
                    halo::log::warn("halo mistral5", "HALO_MISTRAL_PREFILL_ROWS=%s ignored (want 8..%d)", env_rows,
                                    kMaxPrefillRowsEnv);
                }
            }
            if (chosen == 0 && m_->prefill_rows_requested > 0) chosen = (int) m_->prefill_rows_requested;
            if (chosen == 0) {
                chosen = kMinPrefillRows;
                const int candidates[] = {16384, 8192, 4096, kMaxPrefillRows, 1024, 512, kMinPrefillRows};
                for (int cand : candidates) {
                    if (cand > kMaxPrefillRows && (ns > 1 || cand > max_ctx_)) continue;
                    if (cand > m_->prefill_auto_max) continue;
                    if (free_at_start >=
                        (size_t) ns * (session_fixed + (size_t) cand * row_bytes) + stage_bytes + reserve +
                            min_cache) {
                        chosen = cand;
                        break;
                    }
                }
            }
            m_->planned_prefill_rows = chosen;
            m_->planned_cache_layers = cache_layers_;
            const size_t used =
                (size_t) ns * (session_fixed + (size_t) chosen * row_bytes) + stage_bytes;
            const uint64_t avail = free_at_start > used + reserve ? free_at_start - used - reserve : 0;
            m_->planned_cache_slots =
                cache_given ? (int) std::min<uint64_t>((uint64_t) m_->requested_expert_cache, max_slots)
                            : (int) std::min<uint64_t>(avail / kBlobBytes, max_slots);
            m_->plan_ready = true;
        }
        prefill_rows_ = m_->planned_prefill_rows;
        {
            const char* env_rows = std::getenv("HALO_MISTRAL_PREFILL_ROWS");
            if (env_rows != nullptr && *env_rows != '\0') {
                char* end = nullptr;
                const long v = std::strtol(env_rows, &end, 10);
                if (end != env_rows && *end == '\0' && v == prefill_rows_) rows_source = "env";
            }
            if (rows_source == "auto" && m_->prefill_rows_requested > 0 &&
                prefill_rows_ == m_->prefill_rows_requested)
                rows_source = "cli";
        }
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
        const size_t kv_per_layer = (size_t) max_ctx_ * kSparseHeadDim * 2;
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
        auto pin_mapped = [&](size_t bytes, void** out) -> bool {
            void* h = nullptr;
            void* d = nullptr;
            if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                if (h != nullptr) cudaFreeHost(h);
                (void) cudaGetLastError();
                alloc_err = "mistral5: cannot pin " + std::to_string((unsigned long long) (bytes >> 20)) +
                            " MiB of host RAM for --kv-host (lower --max-context or omit --kv-host)";
                return false;
            }
            pinned_.push_back(h);
            kv_host_bytes_ += bytes;
            *out = d;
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
        ok = ok && A(R * 3 * kH, 2, streams_) && A(R * kH, 2, input_rows_) &&
             pin(R * kH * sizeof(uint16_t), (void**) &host_rows_);
        ok = ok && A(R * kH, 4, norm_) && A(R * kH, 4, shortcut_) && A(R * kH, 4, update_) &&
             A(R * kH, 4, hid_) && A((size_t) kH, 4, tail_);
        ok = ok && A(R * kMoeLatent, 4, moe_latent_in_) && A(R * kMoeLatent, 4, moe_latent_out_) &&
             A(R * kMoeLatent, 4, latent_) && A((size_t) kTopK * kMoeHidden, 4, expert_h_) &&
             A(R * kExperts, 4, router_logits_);
        ok = ok && A(R * kConvCh, 4, a_) && A(R * kConvCh, 4, b_) &&
             A(R * 1536, 4, gdp_gate_) && A(R * 24, 4, decay_) && A(R * 72, 4, beta_);
        // The compute stream finishes a mixer before its FFN. Neither arena holds saved state
        // or upload destinations. Keep addresses fixed for graph replay.
        static_assert(kConvCh == 3072 + 9216 + 4608 && kConvCh >= kDenseHidden && kConvCh >= kTopK * kMoeLatent);
        static_assert(kConvCh >= 4096 + 256 + 256 + 4096 + kH + 512 + 128 + 128 + 4);
        if (ok) {
            qraw_ = a_;
            kraw_ = qraw_ + R * 3072;
            vraw_ = kraw_ + R * 9216;
            qconv_ = b_;
            kconv_ = qconv_ + R * 3072;
            vconv_ = kconv_ + R * 9216;
            gdp_raw_ = a_;
            gdp_gated_ = gdp_raw_ + R * 1536;
            sa_q_ = a_;
            sa_k_ = sa_q_ + R * 4096;
            sa_v_ = sa_k_ + R * 256;
            sa_attn_ = sa_v_ + R * 256;
            idx_qin_ = sa_attn_ + R * 4096;
            idx_q_ = idx_qin_ + R * kH;
            idx_kraw_ = idx_q_ + R * 512;
            idx_k_ = idx_kraw_ + R * 128;
            idx_w_ = idx_k_ + R * 128;
            expert_partials_ = a_;
        }
        ok = ok && A((size_t) kMaxRows * kVocab, 4, logits_);
        score_batch_ = score_rows(max_ctx_);
        ok = ok && A((size_t) score_batch_ * (size_t) max_ctx_, 4, scores_);
        ok = ok && A((size_t) score_batch_ * kSparseTopK, 4, idx_dev_);
        ok = ok && A(R * kTopK, 4, router_ids_dev_);
        ok = ok && A(R, 4, pick_dev_);
        ok = ok && A(1, 4, pick_zero_);
        ok = ok && A((size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4, gdp_state_);
        ok = ok && A((size_t) kGdpLayers * 3 * kConvCh, 4, conv_state_);
        if (draft_ && spec_ >= 2) {
            ok = ok && A((size_t) kMaxWindow * kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4, gdp_slots_);
            ok = ok && A((size_t) kMaxWindow * kGdpLayers * 3 * kConvCh, 4, conv_slots_);
        }
        if (kv_host_) {
            if (kv_fp8_) {
                kv_host_fp8_.assign(kSparseLayers, nullptr);
                for (int si = 0; si < kSparseLayers && ok; ++si)
                    ok = pin_mapped((size_t) max_ctx_ * (size_t) f8::kKvRowBytes, (void**) &kv_host_fp8_[(size_t) si]);
            } else {
                const size_t plane = (size_t) max_ctx_ * (size_t) kSparseHeadDim;
                kv_host_k_.assign(kSparseLayers, nullptr);
                kv_host_v_.assign(kSparseLayers, nullptr);
                for (int si = 0; si < kSparseLayers && ok; ++si)
                    ok = pin_mapped(plane * sizeof(uint16_t), (void**) &kv_host_k_[(size_t) si]) &&
                         pin_mapped(plane * sizeof(uint16_t), (void**) &kv_host_v_[(size_t) si]);
            }
        } else if (kv_fp8_) {
            ok = ok && A((size_t) kSparseLayers * (size_t) max_ctx_ * (size_t) f8::kKvRowBytes, 1, kv_cache_fp8_);
        } else {
            ok = ok && A((size_t) kSparseLayers * kv_per_layer, 2, kv_cache_);
        }
        if (kv_fp8_) {
            ok = ok && A((size_t) kSparseLayers * (size_t) max_ctx_ * (size_t) f8::kIndexerRowBytes, 1, ik_cache_fp8_);
            ok = ok && A(R * 512, 1, idx_q8_) && A(R * 4, 4, idx_w8_);
        } else {
            ok = ok && A((size_t) kSparseLayers * max_ctx_ * kIdxDim, 2, ik_cache_);
        }
        if (kv_host_) {
            if (kv_fp8_) {
                ok = ok && A((size_t) kMaxWindow * kSparseTopK * (size_t) f8::kKvRowBytes, 1, kv_scratch_fp8_);
                ok = ok && A((size_t) kMaxWindow * kSparseTopK, sizeof(int32_t), gather_ids_);
            }
            if (!kv_fp8_ || draft_)
                ok = ok && A((size_t) kMaxWindow * kSparseTopK * kSparseHeadDim, 2, kv_scratch_k_) &&
                     A((size_t) kMaxWindow * kSparseTopK * kSparseHeadDim, 2, kv_scratch_v_);
            if (ok && kv_fp8_ && gather_ids_ != nullptr) {
                std::vector<int32_t> ids((size_t) kMaxWindow * kSparseTopK);
                for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % (size_t) kSparseTopK);
                ok = cudaMemcpy(gather_ids_, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
                if (!ok) (void) cudaGetLastError();
            }
        }
        ok = ok && A((size_t) std::max(kTopK, kGroupScratchBlobs) * kBlobBytes, 1, expert_blobs_);
        if (ok) {
            ok = pin(kUploadSlots * kBlobBytes, (void**) &upload_host_);
            try {
                if (ok) stage_.emplace();
            } catch (const std::system_error& e) {
                err = std::string("mistral5: cannot start expert staging: ") + e.what();
                return false;
            }
            for (auto& event : upload_done_)
                ok = ok && cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && A(R * kTopK, 4, expert_w_dev_);
        ok = ok && A(R * kTopK, sizeof(uint64_t), expert_ptrs_dev_);
        ok = ok && A((size_t) kGroupEntries * kMoeHidden, 4, group_h_) &&
             A(R * kTopK, 4, group_rows_dev_) &&
             A(R * kTopK, 4, group_entries_dev_) &&
             A(R * kTopK, 4, group_order_dev_) &&
             A(R * kTopK, sizeof(uint64_t), group_blob_dev_);
        ok = ok && pin(kExpertLayers * R * kTopK * sizeof(uint64_t), (void**) &host_ptrs_) &&
             pin(R * kTopK * sizeof(int32_t), (void**) &router_ids_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(int32_t), (void**) &group_rows_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(int32_t), (void**) &group_entries_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(int32_t), (void**) &group_order_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(uint64_t), (void**) &group_blob_host_) &&
             pin(kMaxRows * sizeof(int32_t), (void**) &h_picks_);
        if (ok && draft_) {
            if (kv_host_)
                ok = ok && pin_mapped((size_t) mtp_cells_ * kSparseHeadDim * 2 * sizeof(uint16_t),
                                      (void**) &mtp_kv_cache_);
            else
                ok = ok && A((size_t) mtp_cells_ * kSparseHeadDim * 2, 2, mtp_kv_cache_);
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
        if (ok) {
            void* ws = nullptr;
            ok = alloc(kBlasWorkspace, &ws) && cublasSetWorkspace(tc_handle_, ws, kBlasWorkspace) == CUBLAS_STATUS_SUCCESS &&
                 A(R * kDenseHidden, 2, tc_x16_) && A((size_t) kDenseHidden * kH, 2, tc_weight16_) &&
                 A(kExpertWorkspace, 1, moe_scratch_) && A(R * kTopK * kMoeLatent, 4, expert_partials_);
            if (ok) ok = A(R * kDenseHidden, 2, tc_xlo16_);
        }
        if (ok && m_->cpu_pool && m_->cpu_pool->usable()) {
            const bool cpu_ok =
                cudaStreamCreateWithFlags(&cpu_stream_, cudaStreamNonBlocking) == cudaSuccess &&
                pin((size_t) prefill_rows_ * kMoeLatent * sizeof(float), (void**) &cpu_x_host_) &&
                pin((size_t) kCpuHostEntries * kMoeLatent * sizeof(float), (void**) &cpu_partial_host_);
            if (cpu_ok) {
                cpu_assist_ = true;
                halo::log::info("halo mistral5", "CPU expert assist: %d workers", m_->cpu_pool->workers());
            } else {
                (void) cudaGetLastError();
                halo::log::warn("halo mistral5", "CPU expert assist unavailable: pinned host buffers failed");
                if (cpu_stream_ != nullptr) {
                    cudaStreamDestroy(cpu_stream_);
                    cpu_stream_ = nullptr;
                }
                cpu_x_host_ = nullptr;
                cpu_partial_host_ = nullptr;
            }
        }
        if (ok && m_->sessions <= 1) {
            if (!ensure_shared_stage(err) || !ensure_expert_cache(err)) ok = false;
            else bind_stage();
        }
        if (ok) {
            const size_t prefill_scratch = prefill_scratch_vram_bytes(prefill_rows_, max_ctx_, kv_fp8_);
            const size_t expert_scratch = (size_t) std::max(kTopK, kGroupScratchBlobs) * kBlobBytes;
            halo::log::info("halo mistral5", "tensor-core scratch: x16 %.1f MiB, weight16 %.1f MiB",
                            (double) ((size_t) prefill_rows_ * kDenseHidden * 2) / 1048576.0,
                            (double) ((size_t) kDenseHidden * kH * 2) / 1048576.0);
            halo::log::info("halo mistral5",
                            "prefill block: %d rows (%s), group chunk %d entries, group scratch %d blobs, "
                            "prefill scratch %.1f MiB, expert scratch %.1f MiB",
                            prefill_rows_, rows_source.c_str(), kGroupEntries, kGroupScratchBlobs,
                            (double) prefill_scratch / 1048576.0, (double) expert_scratch / 1048576.0);
            const f8::CacheBytes cb = f8::cache_bytes(max_ctx_, kSparseLayers, draft_ ? 1 : 0);
            halo::log::info("halo mistral5", "KV cache: %s (%zu bytes target%s; fp8 target kv %zu + idx %zu bytes)",
                            kv_fp8_ ? "fp8 528/132-byte reference rows" : "bf16 1024/256-byte rows",
                            kv_fp8_ ? cb.total_fp8_target_only() : cb.total_bf16_target_only(),
                            draft_ ? ", plus MTP" : "", cb.target_kv_fp8, cb.target_idx_fp8);
            if (kv_host_)
                halo::log::info("halo mistral5",
                                "KV host: %.2f GiB of target%s K/V pinned in RAM; indexers stay in VRAM; "
                                "gather scratch %.2f MiB, stage %.2f MiB",
                                (double) kv_host_bytes_ / 1073741824.0, draft_ ? " and MTP" : "",
                                (double) hkv::scratch_bytes(kv_fp8_, draft_, kSparseTopK, kSparseHeadDim,
                                                            f8::kKvRowBytes, kMaxWindow, kMaxWindow) / 1048576.0,
                                (double) hkv::stage_bytes(max_ctx_, kv_fp8_, kSparseHeadDim, f8::kKvRowBytes) / 1048576.0);
        }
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
        const int T = r.n_tokens;
        if (T < 1 || T > max_window())
            return fail("mistral5: a window of " + std::to_string(T) + " rows (max " + std::to_string(max_window()) + ")");
        if (r.pos < 0 || r.pos + T > max_ctx_) return fail("mistral5: the window passes the context");
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (Result s = settle(r.pos); !s.ok()) return s;
        const bool capture = T > 1;
        if (capture) {
            if (gdp_slots_ == nullptr || conv_slots_ == nullptr) return fail("mistral5: no state slots for a verify window");
            if (!state_to_slot(0)) return fail("mistral5: saving the state before the verify window failed");
            state_capture_T_ = T;
        }
        if (!forward_rows(r.tokens, r.pos, T, true, draft_, capture, nullptr, true)) return fail("mistral5: forward failed");
        hk::SamplerParams sp{};
        sp.greedy = true;
        if (r.sampling != nullptr) sp = *r.sampling;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {
            if (history_len_ > 4096) history_len_ = 4096;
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
            if (cudaMemcpyAsync(d_hist_, r.history, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("mistral5: history copy failed");
        }
        last_sampling_ = sp;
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
        pend_pos_ = r.pos;
        pend_T_ = T;
        return {};
    }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        if (r.pos < 0 || r.pos + r.n_tokens > max_ctx_) return fail("mistral5: the prompt passes the context");
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (Result s = settle(r.pos); !s.ok()) return s;
        for (int at = 0; at < r.n_tokens;) {
            const int n = std::min(prefill_rows_, r.n_tokens - at);
            const int64_t p = r.pos + at;
            if (!forward_rows(r.tokens + at, p, n, false, draft_, false)) return fail("mistral5: forward failed");
            if (draft_ && !update_mtp_history(p, n)) return fail("mistral5: the drafter history failed");
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the prompt chunk failed");
            at += n;
            if (r.progress) r.progress(at);
            if (at < r.n_tokens && r.stop && r.stop()) break;
        }
        return {};
    }

    int max_window() const override {
        return draft_ ? std::clamp(spec_, 1, kMaxWindow) : 1;
    }
    bool supports_short_read() const override { return true; }
    bool supports_periodic_checkpoints() const override { return true; }
    bool copy_drafts() const override { return max_window() > 1; }
    int batch_rows() const override { return 0; }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        std::lock_guard<std::mutex> run_lock(m_->run_mu);
        if (!draft_ || max_window() < 2) return {model::Status::NotImplemented, "mistral5: no drafter is loaded"};
        if (Result s = settle(pos); !s.ok()) return s;
        if (tail_cell_ != pos - 1) return fail("mistral5: the drafter has no row before position " + std::to_string((long long) pos));
        if (pos < 1 || pos > max_ctx_) return fail("mistral5: no room for a draft");
        n = std::clamp(n, 1, max_window() - 1);
        if (pos + n > max_ctx_) n = (int) std::max<int64_t>(1, max_ctx_ - pos);
        for (int k = 0; k < n; ++k) {
            float* out = (k & 1) ? mtp_chain1_ : mtp_chain0_;
            const float* in = k == 0 ? tail_ : ((k & 1) ? mtp_chain0_ : mtp_chain1_);
            const int32_t* tok_dev = k == 0 ? nullptr : reinterpret_cast<const int32_t*>(mtp_lp_ + (size_t) (k - 1) * hk::kLogprobStride + 2);
            float* lp = mtp_lp_ + (size_t) k * hk::kLogprobStride;
            if (!mtp_step(tok_dev, anchor, in, pos - 1 + k, out, lp)) return fail("mistral5: the drafter failed");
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
    Result resample_row(int row, const float* bias, int32_t& token) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (row < 0 || row >= kMaxRows) return fail("mistral5: row out of range");
        if (d_mask_ == nullptr && cudaMalloc((void**) &d_mask_, (size_t) kVocab * sizeof(float)) != cudaSuccess)
            return fail("mistral5: out of device memory for the mask");
        if (cudaMemcpyAsync(d_mask_, bias, (size_t) kVocab * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: mask copy failed");
        hk::SamplerParams sp = last_sampling_;
        sp.logit_bias = d_mask_;
        sp.counter += (uint64_t) row;
        sp.n_drawn = 0;
        const int32_t* hist = history_len_ > 0 ? d_hist_ + (size_t) row * (size_t) history_len_ : nullptr;
        hk::sample_tokens(logits_ + (size_t) row * kVocab, 1, kVocab, hist, history_len_, sp, pick_dev_, stream_);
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
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(out, logits_ + (size_t) row * kVocab, (size_t) kVocab * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess)
            return fail("mistral5: logits copy failed");
        return {};
    }
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        if (n <= 0 || row0 < 0 || row0 + n > kMaxRows) return fail("mistral5: rows out of range");
        if (top <= 0 || top > hk::kLogprobMaxTop) return fail("mistral5: top out of range");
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
        hk::row_logprobs(logits_ + (size_t) row0 * kVocab, n, kVocab, lp_picks_, top, d_out, lp_buf_, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(out, d_out, (size_t) n * hk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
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
        if (Result s = settle(pos); !s.ok()) return s;
        for (int at = 0; at < n_rows;) {
            const int n = std::min(prefill_rows_, n_rows - at);
            const int64_t p = pos + at;
            const float* emb_rows = rows + (size_t) at * kH;
            if (!forward_rows(nullptr, p, n, false, draft_, false, emb_rows)) return fail("mistral5: forward failed");
            if (draft_ && !update_mtp_history_embed(emb_rows, p, n))
                return fail("mistral5: the drafter history failed");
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
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: state sync failed");
            const int64_t head[2] = {pos, tail_cell_};
            s.head.assign((const uint8_t*) head, (const uint8_t*) head + sizeof head);
        } else {
            s.head.assign(16, 0);
        }
        s.regions.clear();
        s.regions.push_back({gdp_state_, (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4});
        s.regions.push_back({conv_state_, (size_t) kGdpLayers * 3 * kConvCh * 4});
        s.regions.push_back({tail_, (size_t) kH * 4});
        s.stream = stream_;
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        if (reset_incomplete_) return refuse_incomplete_reset();
        int64_t h[2];
        std::memcpy(h, head, sizeof h);
        if (h[0] != pos) return fail("mistral5: restoring the state failed: its head does not match the position");
        tail_cell_ = h[1];
        pend_T_ = 0;
        state_capture_T_ = 0;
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
        return c;
    }
    Result probe_env(halo::program::ProbeEnv& env) override {
        env.ram_blob = [this](int64_t layer, int64_t expert) {
            return m_->expert_source.resident_blob(layer, expert);
        };
        env.n_layers = m_->planned_cache_layers;
        env.n_expert = kExperts;
        env.top_k = kTopK;
        env.blob_bytes = (size_t) kBlobBytes;
        env.blob_format = "mxfp4";
        const bool usable = m_->cpu_pool && m_->cpu_pool->usable();
        env.host_workers = usable ? m_->cpu_pool->workers() : 0;
        env.host_active_workers = usable ? m_->cpu_pool->active_workers() : 0;
        env.set_host_workers = [this](int workers) {
            if (!m_->cpu_pool || !m_->cpu_pool->usable()) return 0;
            m_->cpu_pool->set_active_workers(workers);
            return m_->cpu_pool->active_workers();
        };
        if (usable) {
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
    Result save_expert_profile(const std::string& path) override {
        if (!m_->cache_ready || m_->expert_heat.empty()) return fail("mistral5: no expert heat to save");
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
               " host_weight_bytes=0 host_embedding_bytes=" + std::to_string((size_t) kVocab * kH * 2) +
               (draft_ ? " drafter=mtp" : "") +
               (mtp_window_ > 0 ? " mtp_window=" + std::to_string((long long) mtp_window_) : "") +
               (mtp_ringed() ? " mtp_ring=" + std::to_string((long long) mtp_cells_) : "") +
               (kv_host_ ? " kv_host=1 host_kv_bytes=" + std::to_string(kv_host_bytes_) : "") +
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
            const int64_t live_after = m_->expert_cache.slots_after_shrink(keep);
            for (int l = 0; l < m_->planned_cache_layers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const int32_t slot = m_->expert_cache.slot_of(l, e);
                    if (slot >= live_after) {
                        m_->vram_evicted.push_back({l, e, slot});
                        m_->expert_cache.evict(l, e);
                        if ((size_t) slot < m_->slot_expert.size()) m_->slot_expert[(size_t) slot] = -1;
                    }
                }
            if (!m_->expert_cache.shrink(keep, err)) return fail("mistral5: VRAM: " + err);
        } else if (mapped < full) {
            const int64_t want = mapped + ((int64_t) free_b - want_free);
            std::string grow_note;
            if (!m_->expert_cache.grow(want, err)) grow_note = " (" + err + ")";
            const int64_t live = m_->expert_cache.slots();
            std::vector<Model::EvictedSlot> keep;
            std::vector<Model::EvictedSlot> filled;
            std::string ferr;
            for (const Model::EvictedSlot& ev : m_->vram_evicted) {
                if (ev.slot >= live) {
                    keep.push_back(ev);
                    continue;
                }
                if (m_->expert_cache.slot_of(ev.layer, ev.expert) >= 0) continue;
                if (ev.slot < 0 || (size_t) ev.slot >= m_->slot_expert.size() ||
                    m_->slot_expert[(size_t) ev.slot] >= 0) continue;
                const uint8_t* blob = m_->expert_source.blob(ev.layer, ev.expert);
                if (blob == nullptr)
                    return fail("mistral5: VRAM: refilling the cache failed: an expert has no RAM copy");
                if (!m_->expert_cache.fill_slot_queued(ev.slot, blob, ferr, kBlobBytes))
                    return fail("mistral5: VRAM: refilling the cache failed: " + ferr);
                filled.push_back(ev);
            }
            if (!m_->expert_cache.sync_queued(ferr))
                return fail("mistral5: VRAM: refilling the cache failed: " + ferr);
            for (const Model::EvictedSlot& ev : filled) {
                if (!m_->expert_cache.place(ev.layer, ev.slot, ev.expert))
                    return fail("mistral5: VRAM: refilling the cache failed: cannot place an expert");
                m_->slot_expert[(size_t) ev.slot] = ev.expert;
                m_->slot_stamp[(size_t) ev.slot] = ++m_->use_clock;
            }
            m_->vram_evicted.swap(keep);
            if (!grow_note.empty()) halo::log::warn("halo serve", "VRAM grow%s", grow_note.c_str());
        }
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
        CacheBuffer target[3];
        int n_target = 0;
        if (kv_fp8_) {
            if (!kv_host_)
                target[n_target++] = {kv_cache_fp8_, kSparseLayers, (size_t) max_ctx_ * f8::kKvRowBytes,
                                      (size_t) f8::kKvRowBytes};
            target[n_target++] = {ik_cache_fp8_, kSparseLayers, (size_t) max_ctx_ * f8::kIndexerRowBytes,
                                  (size_t) f8::kIndexerRowBytes};
        } else {
            const size_t kv_stride = (size_t) 2 * max_ctx_ * kSparseHeadDim * 2;
            if (!kv_host_) {
                target[n_target++] = {kv_cache_, kSparseLayers, kv_stride, (size_t) kSparseHeadDim * 2};
                target[n_target++] = {kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim, kSparseLayers, kv_stride,
                                      (size_t) kSparseHeadDim * 2};
            }
            target[n_target++] = {ik_cache_, kSparseLayers, (size_t) max_ctx_ * kIdxDim * 2, (size_t) kIdxDim * 2};
        }
        CacheBuffer drafter[3];
        int n_drafter = 0;
        if (draft_) {
            // Draft KV stays BF16; only its indexer rows follow --kv fp8. A windowed drafter keeps a ring.
            if (!kv_host_) {
                drafter[n_drafter++] = {mtp_kv_cache_, 1, (size_t) mtp_cells_ * kSparseHeadDim * 2,
                                        (size_t) kSparseHeadDim * 2};
                drafter[n_drafter++] = {mtp_kv_cache_ + (size_t) mtp_cells_ * kSparseHeadDim, 1,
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
        return cudaMemsetAsync(gdp_state_, 0, gdp_bytes, stream_) == cudaSuccess &&
               cudaMemsetAsync(conv_state_, 0, conv_bytes, stream_) == cudaSuccess &&
               for_each_clear_span(target, n_target, target_rows, enqueue) &&
               for_each_clear_span(drafter, n_drafter, drafter_rows, enqueue);
    }

    // The committed sparse cells: one ConversationKv per sparse target layer, followed by the drafter layer when
    // loaded. The target keeps the original capacity strides in BF16; FP8 keeps one packed KV row and one indexer
    // row per cell. The drafter keeps BF16 K/V planes and its indexer row in the matching width.
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (!parks_cells()) return fail("mistral5: this cache has no parked-cell image");
        if (positions < 0 || positions > max_ctx_) return fail("mistral5: the parked cells pass the context");
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the cell save sync failed");
        kv.clear();
        const auto rd = [](const void* dev, core::ConversationBuffer& dst, size_t bytes) {
            return dst.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        for (int si = 0; si < kSparseLayers; ++si) {
            core::ConversationKv k;
            k.cells = positions;
            k.heads = parked::kHeads;
            k.head_dim = kSparseHeadDim;
            k.page_size = parked::kPageSize;
            k.idx_dim = kIdxDim;
            bool ok = false;
            if (kv_fp8_) {
                k.format = parked::kFormatFp8Rows;
                const size_t kv_bytes = (size_t) positions * (size_t) f8::kKvRowBytes;
                const size_t ik_bytes = (size_t) positions * (size_t) f8::kIndexerRowBytes;
                k.k.resize_for_overwrite(kv_bytes);
                k.k_scale.resize_for_overwrite(ik_bytes);
                const uint8_t* rows = kv_host_ ? kv_host_fp8_[(size_t) si]
                                               : kv_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kKvRowBytes;
                const uint8_t* ic = ik_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kIndexerRowBytes;
                ok = rd(rows, k.k, kv_bytes) && rd(ic, k.k_scale, ik_bytes);
            } else {
                k.format = parked::kFormat16Bit;
                const size_t plane_bytes = parked::kv_plane_bytes(kSparseHeadDim, positions);
                const size_t ik_bytes = parked::scale_bytes(kIdxDim, positions);
                k.k.resize_for_overwrite(plane_bytes);
                k.v.resize_for_overwrite(plane_bytes);
                k.k_scale.resize_for_overwrite(ik_bytes);
                const uint16_t* kc = kv_host_ ? kv_host_k_[(size_t) si]
                                              : kv_cache_ + (size_t) si * max_ctx_ * kSparseHeadDim * 2;
                const uint16_t* vc = kv_host_ ? kv_host_v_[(size_t) si]
                                              : kc + (size_t) max_ctx_ * kSparseHeadDim;
                const uint16_t* ic = ik_cache_ + (size_t) si * max_ctx_ * kIdxDim;
                ok = rd(kc, k.k, plane_bytes) && rd(vc, k.v, plane_bytes) && rd(ic, k.k_scale, ik_bytes);
            }
            if (!ok) return fail("mistral5: reading the sparse cells back failed");
            kv.push_back(std::move(k));
        }
        if (draft_) {
            core::ConversationKv k;
            k.format = kv_fp8_ ? parked::kFormat16BitFp8Index : parked::kFormat16Bit;
            k.cells = positions;
            k.heads = parked::kHeads;
            k.head_dim = kSparseHeadDim;
            k.page_size = parked::kPageSize;
            k.idx_dim = kIdxDim;
            const size_t plane_bytes = parked::kv_plane_bytes(kSparseHeadDim, positions);
            const size_t ik_bytes = kv_fp8_ ? (size_t) positions * (size_t) f8::kIndexerRowBytes
                                            : parked::scale_bytes(kIdxDim, positions);
            k.k.resize_for_overwrite(plane_bytes);
            k.v.resize_for_overwrite(plane_bytes);
            k.k_scale.resize_for_overwrite(ik_bytes);
            const uint16_t* kc = mtp_kv_cache_;
            const uint16_t* vc = mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim;
            const void* ic = kv_fp8_ ? (const void*) mtp_ik_cache_fp8_ : (const void*) mtp_ik_cache_;
            const bool ok = rd(kc, k.k, plane_bytes) && rd(vc, k.v, plane_bytes) && rd(ic, k.k_scale, ik_bytes);
            if (!ok) return fail("mistral5: reading the drafter cells back failed");
            kv.push_back(std::move(k));
        }
        return {};
    }

    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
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
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: the cell restore sync failed");
        raise_dirty_bounds(positions);
        const auto up = [](void* dev, const core::ConversationBuffer& from, size_t bytes) {
            return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        for (int si = 0; si < kSparseLayers; ++si) {
            const core::ConversationKv& k = kv[(size_t) si];
            bool ok = false;
            if (kv_fp8_) {
                const size_t kv_bytes = (size_t) positions * (size_t) f8::kKvRowBytes;
                const size_t ik_bytes = (size_t) positions * (size_t) f8::kIndexerRowBytes;
                uint8_t* rows = kv_host_ ? kv_host_fp8_[(size_t) si]
                                         : kv_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kKvRowBytes;
                uint8_t* ic = ik_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kIndexerRowBytes;
                ok = up(rows, k.k, kv_bytes) && up(ic, k.k_scale, ik_bytes);
            } else {
                const size_t plane_bytes = parked::kv_plane_bytes(kSparseHeadDim, positions);
                const size_t ik_bytes = parked::scale_bytes(kIdxDim, positions);
                uint16_t* kc = kv_host_ ? kv_host_k_[(size_t) si]
                                        : kv_cache_ + (size_t) si * max_ctx_ * kSparseHeadDim * 2;
                uint16_t* vc = kv_host_ ? kv_host_v_[(size_t) si]
                                        : kc + (size_t) max_ctx_ * kSparseHeadDim;
                uint16_t* ic = ik_cache_ + (size_t) si * max_ctx_ * kIdxDim;
                ok = up(kc, k.k, plane_bytes) && up(vc, k.v, plane_bytes) && up(ic, k.k_scale, ik_bytes);
            }
            if (!ok) return fail("mistral5: writing the sparse cells failed");
        }
        if (draft_) {
            const core::ConversationKv& k = kv[(size_t) kSparseLayers];
            const size_t plane_bytes = parked::kv_plane_bytes(kSparseHeadDim, positions);
            const size_t ik_bytes = kv_fp8_ ? (size_t) positions * (size_t) f8::kIndexerRowBytes
                                            : parked::scale_bytes(kIdxDim, positions);
            uint16_t* kc = mtp_kv_cache_;
            uint16_t* vc = mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim;
            void* ic = kv_fp8_ ? (void*) mtp_ik_cache_fp8_ : (void*) mtp_ik_cache_;
            if (!up(kc, k.k, plane_bytes) || !up(vc, k.v, plane_bytes) || !up(ic, k.k_scale, ik_bytes))
                return fail("mistral5: writing the drafter cells failed");
        }
        // The restored rows end at `positions`; the drafter tail starts over from there and no window stays.
        pend_T_ = 0;
        pend_pos_ = -1;
        return {};
    }

    bool reset_state() {
        pend_T_ = 0;
        pend_pos_ = -1;
        tail_cell_ = -1;
        n_draft_ = 0;
        state_capture_T_ = 0;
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
    bool state_to_slot(int slot) {
        return cudaMemcpyAsync(gdp_slots_ + (size_t) slot * gdp_total_floats(), gdp_state_, gdp_total_floats() * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_) == cudaSuccess &&
               cudaMemcpyAsync(conv_slots_ + (size_t) slot * conv_total_floats(), conv_state_,
                               conv_total_floats() * sizeof(float), cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    }
    bool slot_to_state(int slot) {
        return cudaMemcpyAsync(gdp_state_, gdp_slots_ + (size_t) slot * gdp_total_floats(), gdp_total_floats() * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_) == cudaSuccess &&
               cudaMemcpyAsync(conv_state_, conv_slots_ + (size_t) slot * conv_total_floats(),
                               conv_total_floats() * sizeof(float), cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    }

    // Both callers already synchronize the stream to read picks. Do not add a barrier to the measured path.
    bool read_restore_time() {
        restore_ms_ = 0;
        return !restore_recorded_ || cudaEventElapsedTime(&restore_ms_, restore_start_, restore_end_) == cudaSuccess;
    }

    Result settle(int64_t pos) {
        if (reset_incomplete_) return refuse_incomplete_reset();
        restore_recorded_ = false;
        if (pend_T_ <= 0) return {};
        if (pos < pend_pos_ || pos - pend_pos_ > pend_T_)
            return fail("mistral5: position " + std::to_string((long long) pos) + " is not reachable from the last window");
        const int n = (int) (pos - pend_pos_);
        if (state_capture_T_ > 0) {
            const int slot = state_restore_slot(n, state_capture_T_);
            if (slot >= 0) {
                if (restore_start_ && cudaEventRecord(restore_start_, stream_) != cudaSuccess)
                    return fail("mistral5: cannot record restore start");
                if (!slot_to_state(slot)) return fail("mistral5: rolling the verify window state back failed");
                if (restore_end_ && cudaEventRecord(restore_end_, stream_) != cudaSuccess)
                    return fail("mistral5: cannot record restore end");
                restore_recorded_ = true;
            }
            state_capture_T_ = 0;
        }
        if (draft_ && n > 0) {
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
        }
        pend_T_ = 0;
        return {};
    }

    bool mtp_history_row_embed(const float* embed_row, const float* hidden, int64_t cell) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        if (cudaMemcpyAsync(mtp_embed_, embed_row, (size_t) kH * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        rmsnorm_vec(mtp_embed_, d.norm_e, kH, kEps, mtp_cat_, stream_);
        rmsnorm_vec(hidden, d.norm_h, kH, kEps, mtp_cat_ + kH, stream_);
        if (!proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1)) return false;
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_);
        if (!proj(d.wk, mtp_normed_, mtp_k_, kH, 256, 1)) return false;
        if (!proj(d.wv, mtp_normed_, mtp_v_, kH, 256, 1)) return false;
        // The drafter's KV and indexer rows of this cell are dirty from here on: raise before the store enqueues,
        // so a store that fails to enqueue cannot hide a written row from the next reset.
        const int slot = mtp_slot(cell);
        dirty_drafter_.raise((int64_t) slot + 1);
        store_sparse_kv(mtp_kv_cache_, mtp_kv_cache_ + (size_t) mtp_cells_ * kSparseHeadDim, slot, mtp_k_, mtp_v_,
                        kSparseHeadDim, stream_);
        hk::bf16_proj(d.idx_wk, mtp_normed_, mtp_idx_kraw_, kH, kIdxDim, 1, stream_);
        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
        return true;
    }

    bool update_mtp_history_embed(const float* embed_rows, int64_t pos, int T) {
        const bool tail_pending = tail_cell_ == pos - 1 && pos > 0;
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
    }

    // One BF16-input tensor-core projection for the already-rounded clamped-ReLU^2 activation.
    bool tc_proj_bf16(const uint16_t* w, const uint16_t* x16, float* y, int n_in, int n_out, int n_tok) {
        const size_t x_elems = (size_t) n_tok * (size_t) n_in;
        const size_t w_elems = (size_t) n_in * (size_t) n_out;
        if (x_elems > (size_t) prefill_rows_ * kDenseHidden || w_elems > (size_t) kDenseHidden * kH) return false;
        tc_split_valid_ = false;
        const void* a = (const void*) w;
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end()) {
            kernels::mxfp8_to_bf16(reinterpret_cast<const uint8_t*>(w), it->second, tc_weight16_, n_in, n_out, stream_);
            a = (const void*) tc_weight16_;
        }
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

    // Split-BF16 tensor-core projection: x is split into two BF16 terms whose sum
    // recovers FP32-level precision, and both GEMMs accumulate into FP32. Weights are exact BF16 values.
    bool tc_proj_precise(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        const size_t x_elems = (size_t) n_tok * (size_t) n_in;
        const size_t w_elems = (size_t) n_in * (size_t) n_out;
        if (x_elems > (size_t) prefill_rows_ * kDenseHidden || w_elems > (size_t) kDenseHidden * kH) return false;
        const void* a = (const void*) w;
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end()) {
            kernels::mxfp8_to_bf16(reinterpret_cast<const uint8_t*>(w), it->second, tc_weight16_, n_in, n_out, stream_);
            a = (const void*) tc_weight16_;
        }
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

    // One trunk projection over n_tok rows: BF16 as stored, or MXFP8 block-32 dequantized in the matvec kernel.
    bool proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        if (n_tok > 8) return tc_proj_precise(w, x, y, n_in, n_out, n_tok);
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end())
            kernels::mxfp8_proj(reinterpret_cast<const uint8_t*>(w), it->second, x, y, n_in, n_out, n_tok, stream_);
        else if (n_tok > 8)
            kernels::bf16_proj_rows(w, x, y, n_in, n_out, n_tok, stream_);
        else
            hk::bf16_proj(w, x, y, n_in, n_out, n_tok, stream_);
        return true;
    }

    bool upload_expert(uint8_t* dst, int layer, int expert, cudaStream_t stream) {
        const uint8_t* src = m_->expert_blob(layer, expert);
        if (!stage_ || m_->expert_source.pinned(layer, expert))
            return cudaMemcpyAsync(dst, src, kBlobBytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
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

    bool join_uploads(cudaStream_t consumer) {
        return cudaEventRecord(uploads_ready_, upload_stream_) == cudaSuccess &&
               cudaStreamWaitEvent(consumer, uploads_ready_, 0) == cudaSuccess;
    }

    int layer_slots(int layer) const {
        int64_t lo = 0, hi = 0;
        if (m_->expert_cache.valid()) m_->expert_cache.layer_slot_range(layer, lo, hi);
        hi = std::max(lo, std::min<int64_t>(hi, m_->expert_cache.slots()));
        return (int) (hi - lo);
    }

    // The router event retires the preceding layer before this block reuses its scratch.
    bool run_grouped_moe(int layer, int T) {
        int64_t slot_lo = 0, slot_hi = 0;
        if (m_->expert_cache.valid()) m_->expert_cache.layer_slot_range(layer, slot_lo, slot_hi);
        slot_hi = std::max(slot_lo, std::min<int64_t>(slot_hi, m_->expert_cache.slots()));
        const int capacity = (int) (slot_hi - slot_lo);
        ExpertGroupPlan plan = build_expert_group_plan(router_ids_host_, T, kTopK, kExperts);
        const int entries = plan.entries;
        const size_t base_e = (size_t) layer * kExperts;
        uint64_t* heat = m_->expert_heat.data() + base_e;

        std::vector<uint8_t> cached(kExperts, 0);
        for (int e = 0; e < kExperts; ++e)
            cached[(size_t) e] = m_->expert_cache.valid() && m_->expert_cache.slot_of(layer, e) >= 0 ? 1 : 0;
        update_expert_history(plan, heat, kExperts, m_->group_windows[layer]);
        std::vector<uint8_t> resident =
            select_resident_experts(plan, cached.data(), heat, kExperts, capacity);

        // Cache hit counters for this block (cache contents before this block's expert loads).
        for (size_t g = 0; g < plan.group_expert.size(); ++g) {
            const int e = plan.group_expert[g];
            lookups_ += plan.group_count[g];
            if (cached[(size_t) e]) hits_ += plan.group_count[g];
        }

        // Only retained experts are ready. New admissions share the upload budget with streamed misses.
        for (int e = 0; e < kExperts; ++e) {
            if (cached[(size_t) e] && !resident[(size_t) e]) {
                cached[(size_t) e] = 0;
                const int32_t slot = m_->expert_cache.slot_of(layer, e);
                m_->expert_cache.evict(layer, e);
                if (slot >= 0 && (size_t) slot < m_->slot_expert.size()) m_->slot_expert[(size_t) slot] = -1;
            }
        }
        const bool pipeline = T > kMaxWindow;
        const bool tensor = T >= 512;
        // The router event has completed. Only the routed branch reads these inputs.
        const cudaStream_t work = tensor ? moe_stream_ : stream_;

        struct CpuSpec {
            int e;
            int plan_offset;
            int count;
            int cpu_slot;
        };
        std::vector<uint8_t> cpu_expert(kExperts, 0);
        std::vector<CpuSpec> cpu_specs;
        int cpu_entries = 0;
        if (cpu_assist_ && m_->cpu_pool && m_->cpu_pool->usable()) {
            struct Cand {
                int e, count;
            };
            std::vector<Cand> cand;
            int n_stream = 0;
            for (size_t g = 0; g < plan.group_expert.size(); ++g) {
                const int e = plan.group_expert[g];
                const int count = plan.group_count[g];
                if (!resident[(size_t) e] && count > 0) ++n_stream;
                if (!resident[(size_t) e] && count > 0 && count <= kCpuMaxRows) cand.push_back({e, count});
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
                return a.count != b.count ? a.count < b.count : a.e < b.e;
            });
            const int share_take = T > kMaxWindow
                                       ? (int) std::lround((double) n_stream * m_->prefill_cpu_share)
                                       : std::numeric_limits<int>::max();
            const char* ms_env = std::getenv("HALO_MISTRAL_CPU_MS");
            const double budget = ms_env != nullptr
                                      ? std::atof(ms_env)
                                      : (T <= kMaxWindow ? 64.0
                                                         : std::clamp(600.0 + 0.0933 * ((double) T - 384.0),
                                                                      600.0, 1950.0));
            double used = 0.0;
            int cpu_experts = 0;
            for (const Cand& c : cand) {
                if (budget <= 0.0) break;
                if (cpu_experts >= share_take) break;
                if (cpu_entries + c.count > kCpuHostEntries) break;
                const double cost = 0.48 + 0.31 * (double) c.count;
                if (used + cost > budget) break;
                cpu_expert[(size_t) c.e] = 1;
                cpu_entries += c.count;
                ++cpu_experts;
                used += cost;
            }
        }
        for (int e : plan.group_expert) {
            if (!resident[(size_t) e]) continue;
            int32_t slot = m_->expert_cache.slot_of(layer, e);
            if (slot < 0) {
                int32_t free_slot = -1;
                for (int32_t s = (int32_t) slot_lo; s < (int32_t) slot_hi; ++s)
                    if (m_->slot_expert[(size_t) s] < 0) {
                        free_slot = s;
                        break;
                    }
                if (free_slot < 0 || !m_->expert_cache.place(layer, free_slot, e)) return false;
                slot = free_slot;
                m_->slot_expert[(size_t) slot] = e;
            }
            m_->slot_stamp[(size_t) slot] = ++m_->use_clock;
        }

        const auto schedule =
            schedule_experts(plan, cached.data(), resident.data(), heat, kExperts, pipeline, cpu_expert.data());
        for (size_t g = 0; g < plan.group_expert.size(); ++g) {
            const int e = plan.group_expert[g];
            if (!cpu_expert[(size_t) e]) continue;
            cpu_specs.push_back({e, plan.group_offset[g], plan.group_count[g], 0});
        }
        std::sort(cpu_specs.begin(), cpu_specs.end(), [](const CpuSpec& a, const CpuSpec& b) {
            return a.count != b.count ? a.count > b.count : a.plan_offset < b.plan_offset;
        });
        const size_t layer_off = (size_t) layer * (size_t) prefill_rows_ * (size_t) kTopK;
        int32_t* hr = group_rows_host_ + layer_off;
        int32_t* he = group_entries_host_ + layer_off;
        int32_t* ho = group_order_host_ + layer_off;
        uint64_t* hb = group_blob_host_ + layer_off;
        for (int i = 0; i < entries; ++i) {
            hr[i] = plan.uses[(size_t) i].row;
            const int selection = hr[i] * kTopK + plan.uses[(size_t) i].sel;
            he[i] = i;
            ho[selection] = i;
        }
        if (cudaMemcpyAsync(group_rows_dev_, hr, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, work) !=
                cudaSuccess ||
            cudaMemcpyAsync(group_entries_dev_, he, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, work) !=
                cudaSuccess ||
            cudaMemcpyAsync(group_order_dev_, ho, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, work) !=
                cudaSuccess)
            return false;

        std::vector<CpuTask> cpu_w1, cpu_w2;
        CpuWaitGuard cpu_guard;
        if (!cpu_specs.empty()) {
            if (cudaMemcpyAsync(cpu_x_host_, moe_latent_in_, (size_t) T * kMoeLatent * sizeof(float),
                                cudaMemcpyDeviceToHost, cpu_stream_) != cudaSuccess ||
                cudaStreamSynchronize(cpu_stream_) != cudaSuccess) return false;
            int slot = 0;
            for (const CpuSpec& s : cpu_specs) slot += s.count;
            if ((size_t) slot * kMoeHidden > cpu_h_work_.size()) cpu_h_work_.resize((size_t) slot * kMoeHidden);
            cpu_w1.reserve(cpu_specs.size() * 8);
            cpu_w2.reserve(cpu_specs.size() * 6);
            slot = 0;
            for (CpuSpec& s : cpu_specs) {
                s.cpu_slot = slot;
                const uint8_t* blob = m_->expert_blob(layer, s.e);
                const int32_t* rows = hr + s.plan_offset;
                float* h = cpu_h_work_.data() + (size_t) slot * kMoeHidden;
                float* out = cpu_partial_host_ + (size_t) slot * kMoeLatent;
                for (int r0 = 0; r0 < kMoeHidden; r0 += 512)
                    cpu_w1.push_back({blob, cpu_x_host_, rows, s.count, r0, std::min(kMoeHidden, r0 + 512), h, nullptr});
                for (int r0 = 0; r0 < kMoeLatent; r0 += 128)
                    cpu_w2.push_back({blob, nullptr, nullptr, s.count, r0, std::min(kMoeLatent, r0 + 128), h, out});
                slot += s.count;
            }
            m_->cpu_pool->start(cpu_w1, cpu_w2);
            cpu_guard.pool = m_->cpu_pool.get();
        }

        ExpertSlotCache scratch_cache(kExperts, kGroupScratchBlobs);
        for (const ExpertGroupChunk& ch : schedule.chunks) {
            const int start = ch.start, count = ch.count;
            const cudaStream_t upload = pipeline || start == schedule.ready ? upload_stream_ : stream_;
            for (int i = start; i < start + count;) {
                const int e = plan.uses[(size_t) i].expert;
                const int slot = m_->expert_cache.slot_of(layer, e);
                uint8_t* ptr;
                if (slot >= 0) {
                    ptr = m_->expert_cache.device_slot(slot);
                    if (!cached[(size_t) e]) {
                        if (!upload_expert(ptr, layer, e, upload)) return false;
                        cached[(size_t) e] = 1;
                    }
                } else {
                    int idx = scratch_cache.find(e);
                    if (idx < 0) {
                        const auto bound = scratch_cache.bind(e);
                        idx = bound.slot;
                        if (bound.evicted >= 0) ++scratch_rebinds_;
                        ++scratch_uploads_;
                        scratch_bytes_ += (int64_t) kBlobBytes;
                        if (!upload_expert(expert_blobs_ + (size_t) idx * kBlobBytes, layer, e, upload))
                            return false;
                    }
                    ptr = expert_blobs_ + (size_t) idx * kBlobBytes;
                }
                do {
                    hb[i++] = (uint64_t) ptr;
                } while (i < start + count && plan.uses[(size_t) i].expert == e);
            }
            if (upload == upload_stream_ && !join_uploads(work)) return false;
            // Before uploading chunk n+1, retire chunk n-1. The wait binds to the previous record.
            if (pipeline && start && start + count < entries &&
                cudaStreamWaitEvent(upload_stream_, scratch_done_, 0) != cudaSuccess) return false;
            if (tensor) {
                for (int i = start; i < start + count;) {
                    int end = i + 1;
                    while (end < start + count && hb[end] == hb[i]) ++end;
                    const bool ok = kernels::mxfp4_prefill_precise(
                        moe_handle_, (const uint8_t*) hb[i], moe_latent_in_, group_rows_dev_ + i, end - i,
                        moe_scratch_, group_h_, expert_partials_ + (size_t) i * kMoeLatent, work);
                    if (!ok) return false;
                    i = end;
                }
            } else {
                if (cudaMemcpyAsync(group_blob_dev_ + start, hb + start, (size_t) count * sizeof(uint64_t),
                                    cudaMemcpyHostToDevice, work) != cudaSuccess)
                    return false;
                kernels::mxfp4_expert_w1_group(group_blob_dev_, group_rows_dev_, start, count, moe_latent_in_, group_h_,
                                               kMoeLatent, kMoeHidden, stream_);
                kernels::mxfp4_expert_w2_group(group_blob_dev_, group_entries_dev_, start, count, group_h_, expert_partials_,
                                               kMoeLatent, kMoeHidden, stream_);
            }
            if (pipeline && start + count < entries && cudaEventRecord(scratch_done_, work) != cudaSuccess)
                return false;
        }
        if (!cpu_w1.empty()) {
            m_->cpu_pool->wait();
            cpu_guard.pool = nullptr;
            for (const CpuSpec& s : cpu_specs) {
                if (cudaMemcpyAsync(expert_partials_ + (size_t) s.plan_offset * kMoeLatent,
                                    cpu_partial_host_ + (size_t) s.cpu_slot * kMoeLatent,
                                    (size_t) s.count * kMoeLatent * sizeof(float), cudaMemcpyHostToDevice,
                                    work) != cudaSuccess)
                    return false;
            }
        }
        kernels::mxfp4_expert_combine(group_order_dev_, expert_w_dev_, expert_partials_, T, kTopK, kMoeLatent,
                                      moe_latent_out_, work);
        if (tensor && (cudaEventRecord(moe_done_, work) != cudaSuccess ||
                       cudaStreamWaitEvent(stream_, moe_done_, 0) != cudaSuccess)) return false;
        return true;
    }

    // The routed experts of layer `layer` for one row: fills the pinned pointer row and queues the cache copies.
    bool prepare_experts(int layer, const int32_t* ids, int row) {
        const size_t base_slot = ((size_t) layer * (size_t) prefill_rows_ + row) * kTopK;
        int64_t slot_lo = 0, slot_hi = 0;
        if (m_->expert_cache.valid()) m_->expert_cache.layer_slot_range(layer, slot_lo, slot_hi);
        slot_hi = std::max(slot_lo, std::min<int64_t>(slot_hi, m_->expert_cache.slots()));
        const int capacity = (int) (slot_hi - slot_lo);
        if (capacity > 0) {
            bool uploaded = false;
            for (int i = 0; i < kTopK; ++i) {
                const int e = ids[i];
                int32_t slot = m_->expert_cache.slot_of(layer, e);
                if (slot >= 0) {
                    m_->slot_stamp[(size_t) slot] = ++m_->use_clock;
                    ++hits_;
                } else {
                    int32_t s = -1;
                    for (int32_t j = (int32_t) slot_lo; j < (int32_t) slot_hi; ++j)
                        if (m_->slot_expert[(size_t) j] < 0) {
                            s = j;
                            break;
                        }
                    if (s < 0) {
                        uint64_t best = UINT64_MAX;
                        for (int32_t j = (int32_t) slot_lo; j < (int32_t) slot_hi; ++j)
                            if (m_->slot_stamp[(size_t) j] < best) {
                                best = m_->slot_stamp[(size_t) j];
                                s = j;
                            }
                        const int old = m_->slot_expert[(size_t) s];
                        m_->expert_cache.evict(layer, old);
                        m_->slot_expert[(size_t) s] = -1;
                    }
                    if (!m_->expert_cache.place(layer, s, e)) return false;
                    m_->slot_expert[(size_t) s] = e;
                    m_->slot_stamp[(size_t) s] = ++m_->use_clock;
                    slot = s;
                    if (!upload_expert(m_->expert_cache.device_slot(s), layer, e, upload_stream_))
                        return false;
                    uploaded = true;
                }
                host_ptrs_[base_slot + i] = (uint64_t) m_->expert_cache.device_slot(slot);
            }
            if (uploaded && !join_uploads(stream_)) return false;
        } else {
            for (int i = 0; i < kTopK; ++i) {
                if (!upload_expert(expert_blobs_ + (size_t) i * kBlobBytes, layer, ids[i], stream_))
                    return false;
                host_ptrs_[base_slot + i] = (uint64_t) (expert_blobs_ + (size_t) i * kBlobBytes);
            }
        }
        lookups_ += kTopK;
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
        return true;
    }

    // The MTP indexer K row: BF16 indexer cache by default, reference 132-byte FP8 row with --kv fp8.
    bool mtp_ringed() const { return mtp_cells_ != max_ctx_; }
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
                indexer_scores_fp8(idx_q8_, idx_w8_, mtp_ik_cache_fp8_ + (size_t) off * f8::kIndexerRowBytes, len,
                                   kIdxHeads, kIdxDim, out, stream_);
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

    bool mtp_weights_are_bf16() const {
        const MtpW& d = m_->mtp;
        for (const auto* p : {d.linear, d.wk, d.wv, d.idx_wk})
            if (m_->mx_scales.find(p) != m_->mx_scales.end()) return false;
        return true;
    }

    bool update_mtp_history(int64_t pos, int T) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        const bool tail_pending = tail_cell_ == pos - 1 && pos > 0;
        if (tail_pending && !mtp_history_row(0, tail_, pos - 1)) return false;
        const int n = T - 1;
        if (batch_history_ && n >= kMinHistoryRows) {
            // The mixer scratch is idle after forward_rows. Keep the final hidden row for the next block.
            static_assert(kConvCh >= 4 * kH + 2 * kSparseHeadDim + 2 * kIdxDim);
            float* cat = a_;
            float* x = cat + (size_t) n * 2 * kH;
            float* normed = x + (size_t) n * kH;
            float* k = normed + (size_t) n * kH;
            float* v = k + (size_t) n * kSparseHeadDim;
            float* raw = v + (size_t) n * kSparseHeadDim;
            float* ik = raw + (size_t) n * kIdxDim;
            embed_rmsnorm2_rows(input_rows_ + kH, hid_, kH, n, kEps, d.norm_e, d.norm_h, cat, stream_);
            bf16_proj_rows(d.linear, cat, x, 2 * kH, kH, n, stream_);
            rmsnorm_rows(x, d.attn_norm, kH, n, kEps, normed, stream_);
            bf16_proj_rows(d.wk, normed, k, kH, kSparseHeadDim, n, stream_);
            bf16_proj_rows(d.wv, normed, v, kH, kSparseHeadDim, n, stream_);
            dirty_drafter_.raise(pos + n);
            store_sparse_kv_rows(mtp_kv_cache_, mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim, (int) pos,
                                 k, v, kSparseHeadDim, n, stream_);
            bf16_proj_rows(d.idx_wk, normed, raw, kH, kIdxDim, n, stream_);
            layernorm_rows(raw, d.idx_kn_w, d.idx_kn_b, kIdxDim, n, kIdxEps, ik, stream_);
            store_indexer_k_rows(mtp_ik_cache_, (int) pos, ik, kIdxDim, n, stream_);
        } else {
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
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        embed_row(input_rows_, row, kH, mtp_embed_, stream_);
        rmsnorm_vec(mtp_embed_, d.norm_e, kH, kEps, mtp_cat_, stream_);
        rmsnorm_vec(hidden, d.norm_h, kH, kEps, mtp_cat_ + kH, stream_);
        if (!proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1)) return false;
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_);
        if (!proj(d.wk, mtp_normed_, mtp_k_, kH, 256, 1)) return false;
        if (!proj(d.wv, mtp_normed_, mtp_v_, kH, 256, 1)) return false;
        const int slot = mtp_slot(cell);
        dirty_drafter_.raise((int64_t) slot + 1);  // this cell's drafter KV and indexer rows, as above
        store_sparse_kv(mtp_kv_cache_, mtp_kv_cache_ + (size_t) mtp_cells_ * kSparseHeadDim, slot, mtp_k_, mtp_v_,
                        kSparseHeadDim, stream_);
        hk::bf16_proj(d.idx_wk, mtp_normed_, mtp_idx_kraw_, kH, kIdxDim, 1, stream_);
        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
        return true;
    }

    bool mtp_step(const int32_t* token_dev, int32_t token_host, const float* hidden, int64_t cell,
                  float* hid_out, float* lp_out) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        if (token_dev) {
            embed_row_dev(m.draft_embeddings, token_dev, kH, mtp_embed_, stream_);
        } else {
            if (!stage_embeddings(&token_host, 1)) return false;
            embed_row(input_rows_, 0, kH, mtp_embed_, stream_);
        }
        rmsnorm_vec(mtp_embed_, d.norm_e, kH, kEps, mtp_cat_, stream_);
        rmsnorm_vec(hidden, d.norm_h, kH, kEps, mtp_cat_ + kH, stream_);
        if (!proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1)) return false;
        rmsnorm_vec(mtp_x_, d.shortcut_norm, kH, kEps, mtp_routed_in_, stream_);
        hk::bf16_proj(d.gate, mtp_routed_in_, mtp_router_, kH, kExperts, 1, stream_);
        router_topk(mtp_router_, d.router_bias, 1, kExperts, kTopK, router_ids_dev_, expert_w_dev_, stream_);
        if (cudaMemcpyAsync(router_ids_host_, router_ids_dev_, (size_t) kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost,
                            stream_) != cudaSuccess ||
            cudaEventRecord(router_event_, stream_) != cudaSuccess)
            return false;
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_);
        if (!proj(d.wq, mtp_normed_, mtp_q_, kH, 4096, 1)) return false;
        if (!proj(d.wk, mtp_normed_, mtp_k_, kH, 256, 1)) return false;
        if (!proj(d.wv, mtp_normed_, mtp_v_, kH, 256, 1)) return false;
        const int slot = mtp_slot(cell);
        dirty_drafter_.raise((int64_t) slot + 1);  // this cell's drafter KV and indexer rows, as above
        store_sparse_kv(mtp_kv_cache_, mtp_kv_cache_ + (size_t) mtp_cells_ * kSparseHeadDim, slot, mtp_k_, mtp_v_,
                        kSparseHeadDim, stream_);
        layernorm_vec(mtp_normed_, d.idx_qin_w, d.idx_qin_b, kH, kIdxEps, mtp_idx_qin_, stream_);
        if (!proj(d.idx_wqb, mtp_idx_qin_, mtp_idx_q_, kH, 512, 1)) return false;
        hk::bf16_proj(d.idx_wk, mtp_normed_, mtp_idx_kraw_, kH, kIdxDim, 1, stream_);
        hk::bf16_proj(d.idx_wproj, mtp_normed_, mtp_idx_w_, kH, kIdxHeads, 1, stream_);
        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
        const int n_pos_all = (int) cell + 1;
        const int start = mtp_window_ > 0 && n_pos_all > (int) mtp_window_ ? n_pos_all - (int) mtp_window_ : 0;
        const int n_pos = n_pos_all - start;
        mtp_indexer_scores(mtp_idx_q_, mtp_idx_w_, start, n_pos);
        indexer_topk(scores_, 1, 0, n_pos, 0, kSparseTopK, idx_dev_, stream_);
        const int nk = std::min(kSparseTopK, n_pos);
        const int cache_off = mtp_ringed() ? 0 : start;
        if (mtp_ringed())
            indexer_add_mod(idx_dev_, nk, start % (int) mtp_cells_, (int) mtp_cells_, stream_);
        const uint16_t* kbase = mtp_kv_cache_ + (size_t) cache_off * kSparseHeadDim;
        const uint16_t* vbase = mtp_kv_cache_ + (size_t) (mtp_cells_ + cache_off) * kSparseHeadDim;
        if (kv_host_) {
            gather_kv_rows_bf16(kbase, vbase, idx_dev_, nk, kv_scratch_k_, kv_scratch_v_, stream_);
            sparse_attn(mtp_q_, kv_scratch_k_, kv_scratch_v_, nullptr, nk, 1, kSparseHeads, kSparseHeadDim,
                        1.0f / 16.0f, mtp_attn_, stream_);
        } else {
            sparse_attn(mtp_q_, kbase, vbase, idx_dev_, nk, 1, kSparseHeads, kSparseHeadDim, 1.0f / 16.0f,
                        mtp_attn_, stream_);
        }
        if (!proj(d.wo, mtp_attn_, mtp_attn_out_, 4096, kH, 1)) return false;
        residual_add(mtp_x_, mtp_attn_out_, kH, mtp_res_, stream_);
        rmsnorm_vec(mtp_res_, d.ffn_norm, kH, kEps, mtp_normed_ffn_, stream_);
        if (!proj(d.shared_w1, mtp_normed_ffn_, mtp_a_, kH, kMoeHidden, 1)) return false;
        clamped_relu2(mtp_a_, kMoeHidden, mtp_b_, stream_);
        if (!proj(d.shared_w2, mtp_b_, mtp_shared_, kMoeHidden, kH, 1)) return false;
        hk::bf16_proj(d.down, mtp_routed_in_, mtp_latent_in_, kH, kMoeLatent, 1, stream_);
        if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
        if (!prepare_experts(kMtpLayer, router_ids_host_, 0)) return false;
        if (!run_routed_ffn(kMtpLayer, 0, mtp_latent_in_, mtp_expert_h_, mtp_expert_out_)) return false;
        rmsnorm_vec(mtp_expert_out_, d.rnorm, kMoeLatent, kEps, mtp_latent_, stream_);
        hk::bf16_proj(d.up, mtp_latent_, mtp_routed_up_, kMoeLatent, kH, 1, stream_);
        hk::add_inplace(mtp_shared_, mtp_routed_up_, kH, stream_);
        residual_add(mtp_res_, mtp_shared_, kH, mtp_final_pre_, stream_);
        rmsnorm_vec(mtp_final_pre_, d.norm, kH, kEps, hid_out, stream_);
        const uint16_t* head = m.draft_head ? m.draft_head : m.out_head;
        hk::bf16_proj(head, hid_out, mtp_logits_, kH, (int) m.draft_rows, 1, stream_);
        hk::row_logprobs(mtp_logits_, 1, (int) m.draft_rows, pick_zero_, 1, lp_out, mtp_lp_scratch_, stream_);
        return true;
    }

    // The GDP mixer launch sequence shared by the direct path and graph capture
    // (branches/halo-mistral/GDP-GRAPH.md). The per-row-argument audit (see the doc): for a
    // single-row decode-window call every argument here is fixed for the session - fixed buffers,
    // the layer's fixed state/history/weight addresses, t = 0, and no settle copies (T - 1 == 0).
    // Nothing varies with the row position, so the capture stays valid for the session lifetime.
    bool gdp_sequence(const LayerW& b, int T, bool save_state_rows) {
        using namespace kernels;
        float* state = gdp_state_ + ((size_t) b.gdp_index * kGdpHeads * kGdpV * kGdpK);
        float* hist_base = conv_state_ + (size_t) b.gdp_index * 3 * kConvCh;
        float* qhist = hist_base;
        float* khist = hist_base + 3 * 3072;
        float* vhist = hist_base + 3 * 3072 + 3 * 9216;
        pbegin(kProfProj, kProfBucketGdp);
        if (T <= 4 && !hk::bf16_tc_on()) {
            gdp_project_window({{b.gdp_wq, b.gdp_wk, b.gdp_wv, b.gdp_wo_gate, b.gdp_wdecay, b.gdp_wbeta},
                                {qraw_, kraw_, vraw_, gdp_gate_, decay_, beta_}}, norm_, T, stream_);
        } else {
            if (!proj(b.gdp_wq, norm_, qraw_, kH, 3072, T)) return false;
            if (!proj(b.gdp_wk, norm_, kraw_, kH, 9216, T)) return false;
            if (!proj(b.gdp_wv, norm_, vraw_, kH, 4608, T)) return false;
            if (!proj(b.gdp_wo_gate, norm_, gdp_gate_, kH, 1536, T)) return false;
            if (!proj(b.gdp_wdecay, norm_, decay_, kH, 24, T)) return false;
            if (!proj(b.gdp_wbeta, norm_, beta_, kH, 72, T)) return false;
        }
        pend();
        pbegin(kProfGdp, kProfBucketGdp);
        const bool fused_gdp = T > 8 && !save_state_rows;
        if (T == 1) {
            conv4_silu(qraw_, qhist, b.gdp_qconv, 3072, qconv_, stream_);
            conv4_silu(kraw_, khist, b.gdp_kconv, 9216, kconv_, stream_);
            conv4_silu(vraw_, vhist, b.gdp_vconv, 4608, vconv_, stream_);
        } else if (fused_gdp) {
            conv4_silu_norm_window(qraw_, qhist, b.gdp_qconv, 3072, qconv_, T, true, stream_);
            conv4_silu_norm_window(kraw_, khist, b.gdp_kconv, 9216, kconv_, T, false, stream_);
            conv4_silu_window(vraw_, vhist, b.gdp_vconv, 4608, vconv_, nullptr, 0, b.gdp_index, T, stream_);
        } else {
            float* slots = save_state_rows ? conv_slots_ : nullptr;
            const size_t stride = save_state_rows ? conv_total_floats() : 0;
            conv4_silu_window(qraw_, qhist, b.gdp_qconv, 3072, qconv_, slots, stride, b.gdp_index, T, stream_);
            conv4_silu_window(kraw_, khist, b.gdp_kconv, 9216, kconv_, slots, stride, b.gdp_index, T, stream_);
            conv4_silu_window(vraw_, vhist, b.gdp_vconv, 4608, vconv_, slots, stride, b.gdp_index, T, stream_);
        }
        if (T > 8) {
            if (fused_gdp)
                gdp_prefill_normalized(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, state, T,
                                       gdp_raw_, stream_);
            else
                gdp_prefill(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, state, T, gdp_raw_,
                            stream_);
        } else {
            gdp_recurrence_window(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, kGdpHeads,
                                  kGdpK, kGdpV, kHouse, T, b.gdp_index, 3072, 9216, 4608, state,
                                  save_state_rows ? gdp_slots_ : nullptr, save_state_rows ? gdp_total_floats() : 0,
                                  gdp_raw_, 1536, stream_);
        }
        if (T == 1) {
            rmsnorm_gated_groups(gdp_raw_, gdp_gate_, b.gdp_onorm, kGdpHeads, kGdpV, kEps, gdp_gated_, stream_);
        } else {
            rmsnorm_gated_groups_window(gdp_raw_, gdp_gate_, b.gdp_onorm, kGdpHeads, kGdpV, kEps, T, 1536,
                                        gdp_gated_, 1536, stream_);
        }
        invalidate_tc_split(gdp_gated_);
        pend();
        pbegin(kProfProj, kProfBucketGdp);
        if (!proj(b.gdp_wo, gdp_gated_, update_, 1536, kH, T)) return false;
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
            ok = gdp_sequence(b, T, false);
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

    // Destroys every captured graph exec and disables graphs for the rest of the session. Called before the
    // owned buffers are freed (the graphs bake those pointers) and after any capture or launch failure.
    void disable_graphs() {
        for (auto& kv : graphs_) cudaGraphExecDestroy(kv.second);
        graphs_.clear();
        graph_poisoned_ = true;
        // A failed capture or launch leaves the CUDA last error set. A later direct kernel's own check()
        // would report that stale error instead of its own launch result.
        (void) cudaGetLastError();
    }

    // Reuse the device rows only after settle() has queued their history reads on the same stream.
    bool stage_embeddings(const int32_t* tokens, int count) {
        for (int i = 0; i < count; ++i) {
            if ((unsigned) tokens[i] >= kVocab) return false;
            std::memcpy(host_rows_ + (size_t) i * kH, m_->host_embeddings + (size_t) tokens[i] * kH, kH * sizeof(uint16_t));
        }
        return cudaMemcpyAsync(input_rows_, host_rows_, (size_t) count * kH * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_) == cudaSuccess;
    }

    bool forward_rows(const int32_t* tokens, int64_t pos, int T, bool need_logits, bool need_hidden, bool save_state_rows,
                      const float* embed_override = nullptr, bool is_decode = false) {
        const Model& m = *m_;
        using namespace kernels;
        if (T < 1 || T > prefill_rows_ || (need_logits && T > kMaxRows)) return false;
        const bool graph_eligible =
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
        pbegin(kProfWide, kProfBucketCommon);
        if (embed_override) {
            if (cudaMemcpyAsync(norm_, embed_override, (size_t) T * kH * sizeof(float), cudaMemcpyHostToDevice,
                                stream_) != cudaSuccess) return false;
            wide_init(norm_, kH, T, streams_, stream_);
        } else {
            if (!stage_embeddings(tokens, T)) return false;
            wide_init(input_rows_, kH, T, streams_, stream_);
        }
        pend();
        const bool steer = halo::kernels::cvec().loaded();
        for (const LayerW& b : m.layers) {
            const ProfBucket attn_bucket = b.mixer_kind == 0 ? kProfBucketGdp : kProfBucketSparse;
            const ProfBucket ffn_bucket = b.ffn_kind == 1 ? kProfBucketDense : kProfBucketMoe;
            pbegin(kProfWide, attn_bucket);
            wide_read_rms(streams_, b.attn_read, b.attn_norm, kH, T, kEps, norm_, stream_);
            invalidate_tc_split(norm_);
            pend();
            const bool moe = b.ffn_kind == 2;
            if (moe) {
                pbegin(kProfWide, kProfBucketMoe);
                wide_read_rms(streams_, b.shortcut_read, b.shortcut_norm, kH, T, kEps, shortcut_, stream_);
                invalidate_tc_split(shortcut_);
                pend();
                // The routed branch depends only on the block-input shortcut: run its projections, router top-k
                // and ids copy before the attention kernels, so the host wait lands while the GPU is in attention.
                pbegin(kProfProj, kProfBucketMoe);
                if (!proj(b.moe_down, shortcut_, moe_latent_in_, kH, kMoeLatent, T)) return false;
                if (!proj(b.moe_gate, shortcut_, router_logits_, kH, kExperts, T)) return false;
                pend();
                pbegin(kProfMoe, kProfBucketMoe);
                router_topk(router_logits_, b.router_bias, T, kExperts, kTopK, router_ids_dev_, expert_w_dev_, stream_);
                if (cudaMemcpyAsync(router_ids_host_, router_ids_dev_, (size_t) T * kTopK * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                    cudaEventRecord(router_event_, stream_) != cudaSuccess)
                    return false;
                pend();
            }
            if (b.mixer_kind == 0) {
                // Eager capture: every GDP layer graph is captured on the first eligible decode call before
                // any kernel of that call runs, so a capture failure leaves session state untouched and the
                // row runs direct. A failed launch still fails the row.
                if (graph_eligible && !graph_poisoned_) {
                    // A failed graph launch is never re-run as a direct sequence (design rule: state
                    // updates execute exactly once).
                    if (cudaGraphLaunch(graphs_[graph_plan_key(b.gdp_index, kv_fp8_, hk::bf16_tc_on())],
                                        (cudaStream_t) stream_) != cudaSuccess) {
                        disable_graphs();
                        return false;
                    }
                } else {
                    if (!gdp_sequence(b, T, save_state_rows)) return false;
                }
            } else {
                const int si = b.sparse_index;
                uint16_t* kc = nullptr;
                uint16_t* vc = nullptr;
                uint16_t* ikc = nullptr;
                uint8_t* kv8 = nullptr;
                uint8_t* ik8 = nullptr;
                if (kv_fp8_) {
                    kv8 = kv_host_ ? kv_host_fp8_[(size_t) si]
                                   : kv_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kKvRowBytes;
                    ik8 = ik_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kIndexerRowBytes;
                } else {
                    if (kv_host_) {
                        kc = kv_host_k_[(size_t) si];
                        vc = kv_host_v_[(size_t) si];
                    } else {
                        kc = kv_cache_ + (size_t) si * max_ctx_ * kSparseHeadDim * 2;
                        vc = kc + (size_t) max_ctx_ * kSparseHeadDim;
                    }
                    ikc = ik_cache_ + (size_t) si * max_ctx_ * kIdxDim;
                }
                pbegin(kProfProj, kProfBucketSparse);
                if (!proj(b.sa_wq, norm_, sa_q_, kH, 4096, T)) return false;
                if (!proj(b.sa_wk, norm_, sa_k_, kH, 256, T)) return false;
                if (!proj(b.sa_wv, norm_, sa_v_, kH, 256, T)) return false;
                pend();
                pbegin(kProfSparseAttn, kProfBucketSparse);
                // Rows [pos, pos + T) are dirty from here on, KV and indexer rows alike. Raise before the stores
                // enqueue, so a store that fails to enqueue cannot hide a written row from the next reset.
                dirty_target_.raise(pos + T);
                if (kv_fp8_) {
                    for (int t = 0; t < T; ++t)
                        store_sparse_kv_fp8(kv8, (int) (pos + t), sa_k_ + (size_t) t * 256, sa_v_ + (size_t) t * 256,
                                            stream_);
                } else {
                    store_sparse_kv_rows(kc, vc, (int) pos, sa_k_, sa_v_, kSparseHeadDim, T, stream_);
                }
                bool staged_kv = false;
                uint8_t* attn_kv8 = kv8;
                uint16_t* attn_kc = kc;
                uint16_t* attn_vc = vc;
                if (kv_host_) {
                    const int64_t prefix = pos + T;
                    const int64_t gather_rows = (int64_t) T * std::min<int64_t>(kSparseTopK, prefix);
                    if (prefix < gather_rows) {
                        if (cudaEventRecord(kv_stage_host_done_, stream_) != cudaSuccess ||
                            cudaStreamWaitEvent(kv_stage_stream_, kv_stage_host_done_, 0) != cudaSuccess)
                            return false;
                        if (kv_fp8_) {
                            if (cudaMemcpyAsync(kv_stage_fp8_, kv8, (size_t) prefix * f8::kKvRowBytes,
                                                cudaMemcpyDefault, kv_stage_stream_) != cudaSuccess)
                                return false;
                            attn_kv8 = kv_stage_fp8_;
                        } else {
                            const size_t bytes = (size_t) prefix * kSparseHeadDim * sizeof(uint16_t);
                            if (cudaMemcpyAsync(kv_stage_k_, kc, bytes, cudaMemcpyDefault, kv_stage_stream_) != cudaSuccess ||
                                cudaMemcpyAsync(kv_stage_v_, vc, bytes, cudaMemcpyDefault, kv_stage_stream_) != cudaSuccess)
                                return false;
                            attn_kc = kv_stage_k_;
                            attn_vc = kv_stage_v_;
                        }
                        if (cudaEventRecord(kv_stage_ready_, kv_stage_stream_) != cudaSuccess) return false;
                        staged_kv = true;
                    }
                }
                if (!skip_selection)
                    layernorm_rows(norm_, b.idx_qin_w, b.idx_qin_b, kH, T, kIdxEps, idx_qin_, stream_);
                invalidate_tc_split(idx_qin_);
                pend();
                pbegin(kProfProj, kProfBucketSparse);
                // Future rows can select these keys even if the current prefix needs no ranking.
                if (!proj(b.idx_wk, norm_, idx_kraw_, kH, 128, T)) return false;
                if (!skip_selection) {
                    if (!proj(b.idx_wproj, norm_, idx_w_, kH, 4, T)) return false;
                    if (!proj(b.idx_wqb, idx_qin_, idx_q_, kH, 512, T)) return false;
                }
                pend();
                pbegin(kProfIndexer, kProfBucketSparse);
                if (kv_fp8_) {
                    for (int t = 0; t < T; ++t) {
                        store_indexer_k_norm_fp8(idx_kraw_ + (size_t) t * 128, b.idx_kn_w, b.idx_kn_b, kIdxEps,
                                                 f8::kIndexerAmaxFloor,
                                                 ik8 + (size_t) (pos + t) * f8::kIndexerRowBytes, stream_);
                        quantize_indexer_q_fp8(idx_q_ + (size_t) t * 512, idx_w_ + (size_t) t * 4, 1, kIdxHeads,
                                               kIdxScale, f8::kIndexerAmaxFloor, idx_q8_ + (size_t) t * 512,
                                               idx_w8_ + (size_t) t * 4, stream_);
                    }
                } else {
                    layernorm_rows(idx_kraw_, b.idx_kn_w, b.idx_kn_b, kIdxDim, T, kIdxEps, idx_k_, stream_);
                    store_indexer_k_rows(ikc, (int) pos, idx_k_, kIdxDim, T, stream_);
                }
                pend();
                if (staged_kv && cudaStreamWaitEvent(stream_, kv_stage_ready_, 0) != cudaSuccess) return false;
                if (skip_selection) {
                    pbegin(kProfSparseAttn, kProfBucketSparse);
                    if (kv_host_ && !staged_kv) {
                        if (T <= kMaxWindow) {
                            const int nk_base = std::min(kSparseTopK, (int) pos + 1);
                            const int64_t stride = (int64_t) kSparseTopK * kSparseHeadDim;
                            gather_kv_rows_bf16_batch(kc, vc, nullptr, nk_base, T, kv_scratch_k_, kv_scratch_v_,
                                                      stride, stream_);
                            sparse_attn(sa_q_, kv_scratch_k_, kv_scratch_v_, nullptr, nk_base, T, kSparseHeads,
                                        kSparseHeadDim, 1.0f / 16.0f, sa_attn_, stream_, stride);
                        } else {
                            for (int t = 0; t < T; ++t) {
                                const int nk = std::min(kSparseTopK, (int) pos + t + 1);
                                gather_kv_rows_bf16(kc, vc, nullptr, nk, kv_scratch_k_, kv_scratch_v_, stream_);
                                sparse_attn(sa_q_ + (size_t) t * 4096, kv_scratch_k_, kv_scratch_v_, nullptr, nk, 1,
                                            kSparseHeads, kSparseHeadDim, 1.0f / 16.0f, sa_attn_ + (size_t) t * 4096,
                                            stream_);
                            }
                        }
                    } else {
                        sparse_attn(sa_q_, attn_kc, attn_vc, nullptr, std::min(kSparseTopK, (int) pos + 1), T, kSparseHeads,
                                    kSparseHeadDim, 1.0f / 16.0f, sa_attn_, stream_);
                    }
                    pend();
                } else {
                    const bool tensor_scores = !kv_fp8_ && T >= 512;
                    if (tensor_scores) {
                        kernels::f32_to_bf16_split(idx_q_, tc_x16_, tc_xlo16_, (int64_t) T * 512, stream_);
                    }
                    const int batch = tensor_scores ? std::min<int64_t>(score_batch_,
                        (int64_t) prefill_rows_ * kConvCh / (kIdxHeads * (pos + T))) : score_batch_;
                    for (int r0 = 0; r0 < T; r0 += batch) {
                        const int C = std::min(batch, T - r0);
                        pbegin(kProfIndexer, kProfBucketSparse);
                        if (kv_fp8_) {
                            if (C == 1) {
                                const int t = r0;
                                indexer_scores_fp8(idx_q8_ + (size_t) t * 512, idx_w8_ + (size_t) t * 4, ik8,
                                                   (int) (pos + t) + 1, kIdxHeads, kIdxDim, scores_, stream_);
                            } else {
                                indexer_scores_fp8_rows(idx_q8_ + (size_t) r0 * 512, idx_w8_ + (size_t) r0 * 4,
                                                        512, 4, ik8, (int) pos + r0 + 1, 1, C, kIdxHeads, kIdxDim,
                                                        scores_, max_ctx_, stream_);
                            }
                        } else if (tensor_scores) {
                            tc_split_valid_ = false;
                            // The second mixer arena is idle during sparse attention. Its score bands
                            // hold four head dots per position, not an entire context squared.
                            const int width = (int) pos + r0 + C;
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
                                              max_ctx_, stream_);
                        } else if (C == 1) {
                            // single-row decode keeps the single-row kernel: no tile to amortize
                            indexer_scores(idx_q_ + (size_t) r0 * 512, idx_w_ + (size_t) r0 * 4, kIdxScale, ikc,
                                           (int) (pos + r0) + 1, kIdxHeads, kIdxDim, scores_, stream_);
                        } else {
                            // adjacent chunk rows share every key read; scores are bit-identical to the per-row kernel
                            indexer_scores_rows(idx_q_ + (size_t) r0 * 512, idx_w_ + (size_t) r0 * 4, 512, 4, kIdxScale,
                                                ikc, (int) pos + r0 + 1, 1, C, kIdxHeads, kIdxDim, scores_, max_ctx_,
                                                stream_);
                        }
                        indexer_topk(scores_, C, max_ctx_, (int) pos + r0 + 1, 1, kSparseTopK, idx_dev_, stream_);
                        pend();
                        pbegin(kProfSparseAttn, kProfBucketSparse);
                        if (kv_fp8_) {
                            if (kv_host_ && !staged_kv) {
                                if (C <= kMaxWindow) {
                                    const int nk_base = std::min(kSparseTopK, (int) pos + r0 + 1);
                                    gather_kv_rows_fp8_batch(kv8, idx_dev_, nk_base, C, kv_scratch_fp8_,
                                                             (int64_t) kSparseTopK * (int64_t) f8::kKvRowBytes,
                                                             stream_);
                                    sparse_attn_fp8_batch(sa_q_ + (size_t) r0 * 4096, kv_scratch_fp8_,
                                                          (int64_t) kSparseTopK * (int64_t) f8::kKvRowBytes,
                                                          gather_ids_, nk_base, C, kSparseHeads, 1.0f / 16.0f,
                                                          sa_attn_ + (size_t) r0 * 4096, stream_);
                                } else {
                                    for (int c = 0; c < C; ++c) {
                                        const int t = r0 + c;
                                        const int nk = std::min(kSparseTopK, (int) pos + t + 1);
                                        gather_kv_rows_fp8(kv8, idx_dev_ + (size_t) c * kSparseTopK, nk,
                                                           kv_scratch_fp8_, stream_);
                                        sparse_attn_fp8(sa_q_ + (size_t) t * 4096, kv_scratch_fp8_, gather_ids_, nk,
                                                        kSparseHeads, 1.0f / 16.0f, sa_attn_ + (size_t) t * 4096,
                                                        stream_);
                                    }
                                }
                            } else if (C == 1) {
                                const int t = r0;
                                const int nk = std::min(kSparseTopK, (int) pos + t + 1);
                                sparse_attn_fp8(sa_q_ + (size_t) t * 4096, attn_kv8, idx_dev_, nk, kSparseHeads,
                                                1.0f / 16.0f, sa_attn_ + (size_t) t * 4096, stream_);
                            } else {
                                const int nk_base = std::min(kSparseTopK, (int) pos + r0 + 1);
                                sparse_attn_fp8_batch(sa_q_ + (size_t) r0 * 4096, attn_kv8, 0, idx_dev_, nk_base, C,
                                                      kSparseHeads, 1.0f / 16.0f,
                                                      sa_attn_ + (size_t) r0 * 4096, stream_);
                            }
                        } else {
                            if (kv_host_ && !staged_kv) {
                                if (C <= kMaxWindow) {
                                    const int nk_base = std::min(kSparseTopK, (int) pos + r0 + 1);
                                    const int64_t stride = (int64_t) kSparseTopK * kSparseHeadDim;
                                    gather_kv_rows_bf16_batch(kc, vc, idx_dev_, nk_base, C, kv_scratch_k_,
                                                              kv_scratch_v_, stride, stream_);
                                    sparse_attn(sa_q_ + (size_t) r0 * 4096, kv_scratch_k_, kv_scratch_v_, nullptr,
                                                nk_base, C, kSparseHeads, kSparseHeadDim, 1.0f / 16.0f,
                                                sa_attn_ + (size_t) r0 * 4096, stream_, stride);
                                } else {
                                    for (int c = 0; c < C; ++c) {
                                        const int t = r0 + c;
                                        const int nk = std::min(kSparseTopK, (int) pos + t + 1);
                                        gather_kv_rows_bf16(kc, vc, idx_dev_ + (size_t) c * kSparseTopK, nk,
                                                            kv_scratch_k_, kv_scratch_v_, stream_);
                                        sparse_attn(sa_q_ + (size_t) t * 4096, kv_scratch_k_, kv_scratch_v_, nullptr,
                                                    nk, 1, kSparseHeads, kSparseHeadDim, 1.0f / 16.0f,
                                                    sa_attn_ + (size_t) t * 4096, stream_);
                                    }
                                }
                            } else {
                                sparse_attn(sa_q_ + (size_t) r0 * 4096, attn_kc, attn_vc, idx_dev_,
                                            std::min(kSparseTopK, (int) pos + r0 + 1), C, kSparseHeads,
                                            kSparseHeadDim, 1.0f / 16.0f, sa_attn_ + (size_t) r0 * 4096, stream_);
                            }
                        }
                        pend();
                    }
                }
                pbegin(kProfProj, kProfBucketSparse);
                if (!proj(b.sa_wo, sa_attn_, update_, 4096, kH, T)) return false;
                pend();
            }
            pbegin(kProfWide, attn_bucket);
            wide_write(streams_, update_, b.attn_write, b.attn_ret, kH, T, kMaxForget, nullptr, stream_);
            pend();
            if (b.ffn_kind != 0) {
                pbegin(kProfWide, ffn_bucket);
                wide_read_rms(streams_, b.ffn_read, b.ffn_norm, kH, T, kEps, norm_, stream_);
                invalidate_tc_split(norm_);
                pend();
                if (b.ffn_kind == 1) {
                    pbegin(kProfProj, kProfBucketDense);
                    if (!proj(b.dense_w1, norm_, a_, kH, kDenseHidden, T)) return false;
                    if (T > 8) {
                        kernels::clamped_relu2_bf16(a_, T * kDenseHidden, tc_x16_, stream_);
                        if (!tc_proj_bf16(b.dense_w2, tc_x16_, update_, kDenseHidden, kH, T)) return false;
                    } else {
                        clamped_relu2(a_, T * kDenseHidden, b_, stream_);
                        invalidate_tc_split(b_);
                        if (!proj(b.dense_w2, b_, update_, kDenseHidden, kH, T)) return false;
                    }
                    pend();
                    pbegin(kProfWide, kProfBucketDense);
                    wide_write(streams_, update_, b.ffn_write, b.ffn_ret, kH, T, kMaxForget, nullptr, stream_);
                    pend();
                } else {
                    pbegin(kProfProj, kProfBucketMoe);
                    if (!proj(b.moe_shared_w1, norm_, a_, kH, kMoeHidden, T)) return false;
                    if (T > 8) {
                        kernels::clamped_relu2_bf16(a_, T * kMoeHidden, tc_x16_, stream_);
                        if (!tc_proj_bf16(b.moe_shared_w2, tc_x16_, update_, kMoeHidden, kH, T)) return false;
                    } else {
                        clamped_relu2(a_, T * kMoeHidden, b_, stream_);
                        invalidate_tc_split(b_);
                        if (!proj(b.moe_shared_w2, b_, update_, kMoeHidden, kH, T)) return false;
                    }
                    pend();
                    const auto tr = std::chrono::steady_clock::now();
                    if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
                    const double rwait = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                    timing_router_sync_ms_ += rwait;
                    if (profile_) profiler_.add_router_wait(rwait);
                    const int layer = b.moe_index;
                    pbegin(kProfMoe, kProfBucketMoe);
                    if (use_grouped_moe(layer_slots(layer), T) || (T == 1 && cpu_assist_ && layer_slots(layer) > 0)) {
                        if (!run_grouped_moe(layer, T)) return false;
                    } else {
                        for (int t = 0; t < T; ++t) {
                            if (!prepare_experts(layer, router_ids_host_ + (size_t) t * kTopK, t)) return false;
                            if (!run_routed_ffn(layer, t, moe_latent_in_ + (size_t) t * kMoeLatent, expert_h_,
                                                moe_latent_out_ + (size_t) t * kMoeLatent))
                                return false;
                        }
                    }
                    pend();
                    pbegin(kProfProj, kProfBucketMoe);
                    rmsnorm_rows(moe_latent_out_, b.moe_rnorm, kMoeLatent, T, kEps, latent_, stream_);
                    invalidate_tc_split(latent_);
                    if (!proj(b.moe_up, latent_, shortcut_, kMoeLatent, kH, T)) return false;
                    pend();
                    pbegin(kProfWide, kProfBucketMoe);
                    wide_write(streams_, update_, b.ffn_write, b.ffn_ret, kH, T, kMaxForget, shortcut_, stream_);
                    pend();
                }
            }
            if (steer)
                halo::kernels::cvec_apply_bf16(streams_, (int64_t) (&b - m.layers.data()), T, kH, kHouse, 3 * kH,
                                               stream_);
        }
        if (need_logits || need_hidden) {
            pbegin(kProfWide, kProfBucketHead);
            wide_read_rms(streams_, m.final_read, m.final_norm, kH, T, kEps, hid_, stream_);
            invalidate_tc_split(hid_);
            pend();
            pbegin(kProfHead, kProfBucketHead);
            if (need_logits) hk::bf16_proj(m.out_head, hid_, logits_, kH, kVocab, T, stream_);
            pend();
        }
        if (profile_) {
            const double wall_total =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_wall0).count();
            profiler_.finish_block((cudaStream_t) stream_, T, wall_total, T > kMaxRows || profile_all_blocks_);
        }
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
    int spec_ = 0;
    bool draft_ = false;
    bool batch_history_ = false;
    cudaStream_t stream_ = nullptr;
    cudaStream_t kv_stage_stream_ = nullptr;
    cudaStream_t cpu_stream_ = nullptr;
    cudaEvent_t kv_stage_host_done_ = nullptr;
    cudaEvent_t kv_stage_ready_ = nullptr;
    std::vector<void*> owned_, pinned_;
    float* cpu_x_host_ = nullptr;
    float* cpu_partial_host_ = nullptr;
    std::vector<float> cpu_h_work_;
    bool cpu_assist_ = false;
    uint16_t* streams_ = nullptr;
    float *norm_ = nullptr, *shortcut_ = nullptr, *update_ = nullptr, *hid_ = nullptr, *tail_ = nullptr;
    float *a_ = nullptr, *b_ = nullptr, *moe_latent_in_ = nullptr, *moe_latent_out_ = nullptr, *latent_ = nullptr,
          *expert_h_ = nullptr, *router_logits_ = nullptr;
    float* expert_partials_ = nullptr;
    float* group_h_ = nullptr;
    int32_t* group_rows_dev_ = nullptr;
    int32_t* group_entries_dev_ = nullptr;
    int32_t* group_order_dev_ = nullptr;
    uint64_t* group_blob_dev_ = nullptr;
    std::unordered_map<uint64_t, cudaGraphExec_t> graphs_;  // single-row GDP mixer captures, keyed by graph_plan_key
    int graph_captures_ = 0;                                // logged once per capture
    bool graph_poisoned_ = false;                           // a capture or launch failure disabled graphs
    int32_t* group_rows_host_ = nullptr;
    int32_t* group_entries_host_ = nullptr;
    int32_t* group_order_host_ = nullptr;
    uint64_t* group_blob_host_ = nullptr;
    float *qraw_ = nullptr, *kraw_ = nullptr, *vraw_ = nullptr, *qconv_ = nullptr, *kconv_ = nullptr, *vconv_ = nullptr;
    float *gdp_gate_ = nullptr, *gdp_raw_ = nullptr, *gdp_gated_ = nullptr, *decay_ = nullptr, *beta_ = nullptr;
    float *sa_q_ = nullptr, *sa_k_ = nullptr, *sa_v_ = nullptr, *sa_attn_ = nullptr;
    float *idx_qin_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr, *idx_k_ = nullptr, *idx_w_ = nullptr;
    float* logits_ = nullptr;
    int score_batch_ = 0;
    float* scores_ = nullptr;
    int32_t* idx_dev_ = nullptr;
    int32_t* router_ids_dev_ = nullptr;
    int32_t* router_ids_host_ = nullptr;
    cudaEvent_t router_event_ = nullptr;
    cudaEvent_t restore_start_ = nullptr;
    cudaEvent_t restore_end_ = nullptr;
    bool restore_recorded_ = false;
    float restore_ms_ = 0;
    int32_t* pick_dev_ = nullptr;
    int32_t* pick_zero_ = nullptr;
    float* gdp_state_ = nullptr;
    float* conv_state_ = nullptr;
    float* gdp_slots_ = nullptr;
    float* conv_slots_ = nullptr;
    int state_capture_T_ = 0;
    uint16_t* kv_cache_ = nullptr;
    uint16_t* ik_cache_ = nullptr;
    uint8_t* kv_cache_fp8_ = nullptr;
    uint8_t* ik_cache_fp8_ = nullptr;
    uint8_t* idx_q8_ = nullptr;
    float* idx_w8_ = nullptr;
    bool kv_fp8_ = false;
    bool kv_host_ = false;
    uint64_t kv_host_bytes_ = 0;
    std::vector<uint8_t*> kv_host_fp8_;
    std::vector<uint16_t*> kv_host_k_, kv_host_v_;
    uint8_t* kv_scratch_fp8_ = nullptr;
    uint16_t* kv_scratch_k_ = nullptr;
    uint16_t* kv_scratch_v_ = nullptr;
    uint8_t* kv_stage_fp8_ = nullptr;
    uint16_t* kv_stage_k_ = nullptr;
    uint16_t* kv_stage_v_ = nullptr;
    int32_t* gather_ids_ = nullptr;
    // The exclusive end of the sparse-cache rows written since the last full clear, and the guard for a reset that
    // did not finish. See src/models/mistral5/reset_extents.hpp and branches/halo-mistral/RESET-EXTENTS.md.
    CacheMarks dirty_target_, dirty_drafter_;
    bool reset_incomplete_ = false;
    std::string sparse_force_flag_;
    SparseForceMode sparse_force_ = SparseForceMode::Auto;
    bool diag_mistral_timing_ = false;
    cublasHandle_t tc_handle_ = nullptr;
    cublasHandle_t moe_handle_ = nullptr;
    cudaStream_t moe_stream_ = nullptr;
    cudaEvent_t moe_done_ = nullptr;
    uint16_t* moe_scratch_ = nullptr;
    uint16_t* tc_x16_ = nullptr;
    uint16_t* tc_xlo16_ = nullptr;
    const float* tc_split_x_ = nullptr;
    int tc_split_n_in_ = 0;
    int tc_split_n_tok_ = 0;
    bool tc_split_valid_ = false;
    uint16_t* tc_weight16_ = nullptr;
    static constexpr int kUploadSlots = 3;
    std::optional<ExpertStage<kBlobBytes>> stage_;
    uint8_t* upload_host_ = nullptr;
    cudaEvent_t upload_done_[kUploadSlots]{};
    int next_upload_ = 0;
    cudaStream_t upload_stream_ = nullptr;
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
    bool bias_on_ = false;
    hk::SamplerParams last_sampling_{};
    uint64_t* expert_ptrs_dev_ = nullptr;
    uint64_t* host_ptrs_ = nullptr;
    int64_t hits_ = 0, lookups_ = 0;
    int64_t scratch_uploads_ = 0;  // scratch uploads with the persistent slot cache (LAYERWISE-PREFILL.md)
    int64_t scratch_bytes_ = 0;    // scratch upload bytes with the persistent slot cache
    int64_t scratch_rebinds_ = 0;  // cross-chunk slot rebinds
    bool profile_ = false, profile_all_blocks_ = false;
    MistralProfiler profiler_;
    int32_t* h_picks_ = nullptr;
    // MTP drafter state
    uint16_t* mtp_kv_cache_ = nullptr;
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
    int64_t pend_pos_ = -1;
    int pend_T_ = 0;
    int64_t tail_cell_ = -1;
    int n_draft_ = 0;
    double timing_total_ms_ = 0, timing_sparse_sync_ms_ = 0, timing_router_sync_ms_ = 0;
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
    return d;
}

std::shared_ptr<Model> load_model(const std::string& path, const model::LoadRequest& req, std::string& err) {
    auto m = build_model(path, req, err);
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
    if (!req.draft_vocab.empty()) {
        std::vector<int32_t> ids;
        std::string verr;
        if (!read_draft_vocab(req.draft_vocab, kVocab, ids, verr)) {
            err = "mistral5: --draft-vocab " + verr;
            return nullptr;
        }
        uint16_t* head = nullptr;
        int32_t* map = nullptr;
        const uint64_t bytes = (uint64_t) ids.size() * (uint64_t) kH * 2;
        if (cudaMalloc((void**) &head, bytes) != cudaSuccess) {
            err = "mistral5: out of device memory for the draft head (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB)";
            return nullptr;
        }
        if (cudaMalloc((void**) &map, ids.size() * sizeof(int32_t)) != cudaSuccess) {
            cudaFree(head);
            err = "mistral5: out of device memory for the draft vocabulary map";
            return nullptr;
        }
        if (cudaMemcpy(map, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(head);
            cudaFree(map);
            err = "mistral5: the draft vocabulary upload failed";
            return nullptr;
        }
        halo::kernels::gather_rows(reinterpret_cast<const uint8_t*>(m->out_head), (int64_t) kH * 2, map, (int64_t) ids.size(),
                                   reinterpret_cast<uint8_t*>(head), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(head);
            cudaFree(map);
            err = "mistral5: gathering the draft head failed";
            return nullptr;
        }
        cudaFree(map);
        m->draft_head = head;
        m->weights_bytes += bytes;
        m->draft_ids = std::move(ids);
        m->draft_rows = (int64_t) m->draft_ids.size();
        halo::log::info("halo mistral5", "draft head: %lld rows of %d (%.1f MiB)",
                        (long long) m->draft_rows, kH, (double) bytes / 1048576.0);
    }
    if (req.draft) {
        // Device picks are draft row numbers until draft_end maps them back to token IDs.
        const size_t bytes = (size_t) m->draft_rows * kH * sizeof(uint16_t);
        if (cudaMalloc(&m->draft_embeddings, bytes) != cudaSuccess) {
            err = "mistral5: out of device memory for draft embeddings";
            return nullptr;
        }
        constexpr size_t batch = 512;
        std::vector<uint16_t> rows(m->draft_ids.empty() ? 0 : batch * kH);
        for (size_t start = 0; start < (size_t) m->draft_rows;) {
            const size_t left = (size_t) m->draft_rows - start;
            const size_t n = rows.empty() ? left : std::min(batch, left);
            if (!rows.empty()) {
                for (size_t i = 0; i < n; ++i)
                    std::memcpy(rows.data() + i * kH, m->host_embeddings + (size_t) m->draft_ids[start + i] * kH, kH * 2);
            }
            if (cudaMemcpy(m->draft_embeddings + start * kH, rows.empty() ? m->host_embeddings : rows.data(),
                           n * kH * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mistral5: uploading draft embeddings failed";
                return nullptr;
            }
            start += n;
        }
        m->weights_bytes += bytes;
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
        halo::kernels::ControlVectorSpec spec;
        spec.files = req.cvec_files;
        spec.first = req.cvec_first;
        spec.last = req.cvec_last;
        spec.mode = req.cvec_mode;
        spec.single = req.cvec_single;
        spec.arch = "mistral5";
        std::string summary, ce;
        if (!halo::kernels::load_control_vectors(spec, kBlocks, kH, kHouse, summary, ce)) {
            err = "mistral5: control vector: " + ce;
            return nullptr;
        }
        m->cvec_summary = summary;
    }
    halo::log::info("halo mistral5", "%zu tensors, %.2f GiB on the GPU; experts %.2f GiB (mapped file)",
                    m->infos.size(), (double) m->weights_bytes / 1073741824.0,
                    (double) m->expert_source.blobs() * (double) kBlobBytes / 1073741824.0);
    return m;
}

std::unique_ptr<model::ModelSession> make_session(std::shared_ptr<Model> model, int64_t max_context, int spec,
                                                  int64_t mtp_window, bool draft, bool kv_fp8, bool kv_host,
                                                  bool no_gdp_graphs, const std::string& sparse_force,
                                                  bool diag_mistral_timing, std::string& err) {
    const int64_t ctx = max_context > 0 ? max_context : 8192;
    auto s = std::make_unique<Session>(std::move(model), ctx, spec, mtp_window, draft, kv_fp8, kv_host, no_gdp_graphs,
                                       sparse_force, diag_mistral_timing);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace halo::models::mistral5
