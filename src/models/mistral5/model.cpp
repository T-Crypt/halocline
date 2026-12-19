// src/models/mistral5/model.cpp - Mistral 5 Nano (95B-A7B-Preview) text sessions in Halocline.
//
// The trunk is BF16 as stored and routed experts are MXFP4 as stored.  This first build runs one
// token per window, processes prompts one token at a time, and reads the selected expert blobs from
// the mapped experts section.  The math follows the Mistral vLLM reference layer by layer.
#include "model.hpp"
#include "vision.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/model_file.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/elementwise.hpp"
#include "halo/kernels/head_rows.hpp"
#include "halo/kernels/logprobs.hpp"
#include "halo/kernels/sampler.hpp"
#include "halo/log.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/platform/mapped_file.hpp"
#include "draft_vocab.hpp"
#include "expert_group.hpp"
#include "expert_slot_cache.hpp"
#include "state_slots.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace halo::models::mistral5 {
namespace hk = ::halo::kernels;
namespace f8 = fp8;
using model::Result;
namespace {

constexpr int kH = 3072;
constexpr int kVocab = 262144;
constexpr int kBlocks = 40;
constexpr int kGdpLayers = 32;
constexpr int kSparseLayers = 8;
constexpr int kMoeLayers = 28;
constexpr int kExpertLayers = kMoeLayers + 1;  // target MoE layers, then the MTP layer (ordinal 28)
constexpr int kMtpLayer = kMoeLayers;
constexpr int kMaxRows = 8;      // decode/spec window rows and old-path capacity
constexpr int kMinPrefillRows = 256;   // smallest automatic prefill block
constexpr int kMaxPrefillRows = 2048;  // largest automatic prefill block the 24 GB card can fit
constexpr int kMaxPrefillRowsEnv = 4096;  // cap for HALO_MISTRAL_PREFILL_ROWS overrides
constexpr int kScoreRows = 8;    // sparse indexer score/top-k chunk rows
constexpr int kGroupEntries = 2048;  // active selections per grouped-expert kernel chunk
constexpr int kGroupScratchBlobs = 32;  // expert blobs for cache misses streamed through scratch
constexpr int kTransferBanks = 2;       // --transfer-overlap: alternating device banks, each at least kTopK blobs
constexpr int kScratchBankBlobs = kGroupScratchBlobs / kTransferBanks;  // one bank's blobs; the overlap chunk limit
constexpr int kMaxWindow = 4;    // the 1-token anchor plus the 3-token MTP drafter
constexpr int64_t kDefaultDraftRows = 32768;  // the draft head's leading rows: all specials plus the most frequent Tekken ranks
constexpr int kDenseLayers = 4;
constexpr int kMoeLatent = 768;
constexpr int kMoeHidden = 4096;
constexpr int kDenseHidden = 12288;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
static_assert(kGroupScratchBlobs % kTransferBanks == 0 && kScratchBankBlobs >= kTopK,
              "transfer overlap: each bank must hold a full row of kTopK blobs");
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

// Exact VRAM cost of one prefill row's working buffers (the per-row terms in Session::init).
size_t prefill_row_vram_bytes(bool kv_fp8, bool tc) {
    return (size_t) 3 * kH * 2
         + (size_t) 9 * kH * 4
         + (size_t) 2 * kDenseHidden * 4
         + (size_t) 3 * kMoeLatent * 4
         + (size_t) kExperts * 4
         + (size_t) 2 * (3072 + 9216 + 4608) * 4
         + (size_t) 3 * 1536 * 4
         + (size_t) (24 + 72) * 4
         + (size_t) (4096 + 256 + 256 + 4096) * 4
         + (size_t) (kH + 512 + 128 + 128 + 4) * 4
         + (size_t) kTopK * kMoeLatent * 4
         + (size_t) kTopK * 4      // router_ids_dev_
         + (size_t) 4              // pick_dev_
         + (size_t) kTopK * 4      // expert_w_dev_
         + (size_t) kTopK * 8      // expert_ptrs_dev_
         + (size_t) kTopK * 4      // group_rows_dev_
         + (size_t) kTopK * 4      // group_entries_dev_
         + (size_t) kTopK * 8      // group_blob_dev_
         + (kv_fp8 ? (size_t) 512 + (size_t) 4 * 4 : 0)  // idx_q8_, idx_w8_
         + (tc ? (size_t) kDenseHidden * 2 : 0);          // tc_x16_
}

size_t prefill_scratch_vram_bytes(int rows, int64_t max_ctx, bool kv_fp8, bool tc) {
    return (size_t) rows * prefill_row_vram_bytes(kv_fp8, tc)
         + (size_t) kGroupEntries * kMoeHidden * 4
         + (size_t) kTopK * kMoeHidden * 4
         + (size_t) kScoreRows * (size_t) max_ctx * 4
         + (size_t) kScoreRows * kSparseTopK * 4;
}

// Fixed session VRAM (everything except the per-row prefill block): KV/indexer caches, running state,
// logits, scores, MTP buffers and the permanent expert scratch blobs.
size_t session_fixed_vram_bytes(int64_t max_ctx, int spec, bool draft, bool kv_fp8, bool tc) {
    size_t n = (size_t) kH * 4                                         // tail_
             + (size_t) kTopK * kMoeHidden * 4                         // expert_h_
             + (size_t) kMaxRows * kVocab * 4                          // logits_
             + (size_t) kScoreRows * (size_t) max_ctx * 4              // scores_
             + (size_t) kScoreRows * kSparseTopK * 4                   // idx_dev_
             + 4                                                        // pick_zero_
             + (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4     // gdp_state_
             + (size_t) kGdpLayers * 3 * kConvCh * 4;                  // conv_state_
    if (draft && spec >= 2)
        n += (size_t) kMaxWindow * kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4
           + (size_t) kMaxWindow * kGdpLayers * 3 * kConvCh * 4;
    if (kv_fp8)
        n += (size_t) kSparseLayers * (size_t) max_ctx * ((size_t) f8::kKvRowBytes + (size_t) f8::kIndexerRowBytes);
    else
        n += (size_t) kSparseLayers * (size_t) max_ctx * ((size_t) kSparseHeadDim * 2 * 2 + (size_t) kIdxDim * 2);
    n += (size_t) std::max(kTopK, kGroupScratchBlobs) * kBlobBytes;    // expert_blobs_/scratch
    n += (size_t) kGroupEntries * kMoeHidden * 4;                     // group_h_
    if (tc) n += (size_t) kDenseHidden * kH * 2;                      // tc_weight16_
    if (draft) {
        n += (size_t) max_ctx * kSparseHeadDim * 2 * 2;               // mtp_kv_cache_
        n += kv_fp8 ? (size_t) max_ctx * (size_t) f8::kIndexerRowBytes : (size_t) max_ctx * kIdxDim * 2;
        n += (size_t) 16 * kH * 4                                     // mtp_embed_, cat(2), x, normed, normed_ffn,
                                                                      // attn_out, res, routed_in, shared, routed_up,
                                                                      // chain0, chain1, hid_out, final_pre, idx_qin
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
            std::fprintf(stderr,
                         "mistral5 profile block: rows=%d wall=%.1f gpu=%.1f host_gap=%.1f sync=%.1f router_wait=%.1f\n",
                         T, wall_total_ms, block_gpu, host_gap, sync_ms, block_router_wait_ms);
            for (int p = 0; p < kProfHead + 1; ++p) {
                std::fprintf(stderr, "  %-10s gpu=%.2f wall=%.2f\n", prof_phase_name(p), block_gpu_ms[p],
                             block_wall_ms[p]);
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
        std::fprintf(stderr,
                     "mistral5 profile total: blocks=%llu rows=%llu wall=%.1f gpu=%.1f host_gap=%.1f sync=%.1f "
                     "router_wait=%.1f\n",
                     (unsigned long long) blocks, (unsigned long long) rows, total_wall_ms, total_gpu_ms,
                     total_host_gap_ms, total_sync_ms, total_router_wait_ms);
        std::fprintf(stderr, "  phase gpu ms:");
        for (int p = 0; p < kProfHead + 1; ++p) std::fprintf(stderr, " %s=%.1f", prof_phase_name(p), phase_gpu[p]);
        std::fprintf(stderr, " h_host=%.1f\n", total_host_gap_ms);
        std::fprintf(stderr, "  phase wall ms:");
        for (int p = 0; p < kProfHead + 1; ++p) std::fprintf(stderr, " %s=%.1f", prof_phase_name(p), phase_wall[p]);
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "  bucket gpu ms:");
        for (int b = 0; b < kProfBucketCount; ++b)
            std::fprintf(stderr, " %s=%.1f(%.1f wall)", prof_bucket_name(b), bucket_gpu[b], bucket_wall[b]);
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "  cells gpu ms:");
        for (int p = 0; p < kProfHead + 1; ++p)
            for (int b = 0; b < kProfBucketCount; ++b)
                if (count[p][b] > 0)
                    std::fprintf(stderr, " %s/%s=%.1f[%llu, %.1f wall]", prof_phase_name(p), prof_bucket_name(b),
                                 gpu_ms[p][b], (unsigned long long) count[p][b], wall_ms[p][b]);
        std::fprintf(stderr, "\n");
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
    std::map<std::string, TensorInfo> infos;
    std::map<std::string, void*> ptrs;
    uint8_t* expert_map_raw = nullptr;
    std::vector<LayerW> layers;
    const uint16_t* tok_emb = nullptr;
    const uint16_t* out_head = nullptr;
    const uint16_t* final_norm = nullptr;
    const uint16_t* final_read = nullptr;
    uint64_t experts_bytes = 0;
    uint64_t experts_file_offset = 0;
    int expert_layers = kExpertLayers;
    bool experts_pinned = false;
    MtpW mtp;
    bool mtp_present = false;
    uint16_t* draft_head = nullptr;
    int32_t* draft_map = nullptr;
    int64_t draft_rows = 0;
    std::unique_ptr<vision::Encoder> vision;
    // MXFP8 trunk matrices: the handle returned by mat() is the E4M3 code pointer, mapped to its UE8M0 scales.
    mutable std::unordered_map<const uint16_t*, const uint8_t*> mx_scales;

    ~Model() {
        if (draft_head != nullptr) cudaFree(draft_head);
        if (draft_map != nullptr) cudaFree(draft_map);
        if (expert_map_raw != nullptr) {
            if (experts_pinned) cudaHostUnregister(expert_map_raw);
            munmap(expert_map_raw, (size_t) experts_bytes);
            expert_map_raw = nullptr;
        }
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
        const uint64_t off = ((uint64_t) moe_index * kExperts + (uint64_t) expert) * kBlobBytes;
        if (off + kBlobBytes > experts_bytes) throw std::runtime_error("mistral5: experts section is too short");
        return expert_map_raw + off;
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


std::shared_ptr<Model> build_model(const std::string& path, std::string& err) {
    auto m = std::make_shared<Model>();
    m->path = path;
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
    {
        const int efd = ::open(path.c_str(), O_RDONLY);
        if (efd < 0) {
            err = "mistral5: cannot open " + path + " for the experts mapping";
            return nullptr;
        }
        void* mp = ::mmap(nullptr, (size_t) es->bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, efd, (off_t) es->offset);
        ::close(efd);
        if (mp == MAP_FAILED) {
            err = "mistral5: cannot map the experts section";
            return nullptr;
        }
        m->expert_map_raw = (uint8_t*) mp;
    }
    m->experts_bytes = es->bytes;
    m->experts_file_offset = es->offset;
    if (m->experts_bytes < (uint64_t) kExpertLayers * kExperts * kBlobBytes) {
        err = "mistral5: the experts section is too short";
        return nullptr;
    }
    GgufFile gg(path);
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
        m->tok_emb = m->bf16("tok_embeddings.weight", (int64_t) kVocab * kH);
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
    const char* pin_env = std::getenv("HALO_MISTRAL_PIN_EXPERTS");
    const bool want_pin = pin_env != nullptr && std::strcmp(pin_env, "1") == 0;
    if (want_pin) {
        const auto t0 = std::chrono::steady_clock::now();
        halo::log::info("halo mistral5", "populating mapped experts for pinning");
        const int pr = ::madvise(m->expert_map_raw, (size_t) m->experts_bytes, MADV_POPULATE_READ);
        halo::log::info("halo mistral5", "populate result %d in %.1f s", pr,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (pr != 0) {
            const size_t page = (size_t) ::sysconf(_SC_PAGESIZE);
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < m->experts_bytes; off += page) sink ^= m->expert_map_raw[off];
            (void) sink;
        }
        bool all = true;
        uint64_t off = 0;
        const uint64_t chunk = 2ull << 30;
        halo::log::info("halo mistral5", "registering mapped experts");
        while (off < m->experts_bytes) {
            const uint64_t n = std::min(chunk, m->experts_bytes - off);
            const cudaError_t e = cudaHostRegister(m->expert_map_raw + off, (size_t) n, cudaHostRegisterPortable);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                halo::log::warn("halo mistral5", "cudaHostRegister of mapped experts failed at %llu MiB: %s",
                                (unsigned long long) (off >> 20), cudaGetErrorString(e));
                all = false;
                break;
            }
            off += n;
            if ((off >> 30) % 8 == 0)
                halo::log::info("halo mistral5", "  registered %llu GiB in %.1f s", (unsigned long long) (off >> 30),
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        if (all) {
            m->experts_pinned = true;
            halo::log::info("halo mistral5", "experts mapped and pinned in %.1f s (%.2f GiB)",
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                            (double) m->experts_bytes / 1073741824.0);
        } else {
            uint64_t u = 0;
            while (u < off) {
                const uint64_t n = std::min(chunk, off - u);
                cudaHostUnregister(m->expert_map_raw + u);
                u += n;
            }
            halo::log::warn("halo mistral5", "experts stay unpinned; copies use the staging buffer");
        }
    }
    halo::log::info("halo mistral5", "%zu tensors, %.2f GiB on the GPU; experts %.2f GiB (%s)", m->infos.size(),
                    (double) m->weights_bytes / 1073741824.0, (double) m->experts_bytes / 1073741824.0,
                    m->experts_pinned ? "pinned page cache" : "mapped file");
    return m;
}

// ------------------------------- session -------------------------------

struct Tok {
    int32_t id;
    float p;
};

class Session final : public model::ModelSession {
public:
    Session(std::shared_ptr<Model> m, int64_t max_context, int spec, bool draft, bool kv_fp8, bool transfer_overlap)
        : m_(std::move(m)), max_ctx_(max_context), spec_(spec), kv_fp8_(kv_fp8), transfer_overlap_(transfer_overlap) {
        draft_ = draft && m_->mtp_present;
        const char* prof_env = std::getenv("HALO_MISTRAL_PROFILE");
        profile_ = prof_env != nullptr && *prof_env != '\0' && std::strcmp(prof_env, "0") != 0;
        const char* prof_all = std::getenv("HALO_MISTRAL_PROFILE_ALL");
        profile_all_blocks_ = profile_ && prof_all != nullptr && *prof_all != '\0' && std::strcmp(prof_all, "0") != 0;
        if (profile_) halo::log::info("halo mistral5", "profiling enabled (HALO_MISTRAL_PROFILE); each block syncs for event timing");
    }
    ~Session() override {
        if (profile_) {
            profiler_.print_summary();
            profiler_.shutdown();
        }
        if (std::getenv("HALO_MISTRAL_TIMING") != nullptr && timing_tokens_ > 0) {
            const double n = (double) timing_tokens_;
            std::fprintf(stderr,
                         "mistral5 timing: tokens=%.0f total=%.1f ms/tok | sparse_sync=%.1f router_sync=%.1f "
                         "launch/other=%.1f\n",
                         n, timing_total_ms_ / n, timing_sparse_sync_ms_ / n, timing_router_sync_ms_ / n,
                         (timing_total_ms_ - timing_sparse_sync_ms_ - timing_router_sync_ms_) / n);
        }
        if (std::getenv("HALO_MISTRAL_TIMING") != nullptr && transfer_overlap_) {
            halo::log::info("halo mistral5",
                            "transfer overlap: grouped chunks=%.0f staged uploads=%.0f bytes=%.1f MiB",
                            (double) transfer_chunks_, (double) staged_uploads_,
                            (double) staged_bytes_ / 1048576.0);
        }
        if (std::getenv("HALO_MISTRAL_TIMING") != nullptr && scratch_uploads_ > 0) {
            halo::log::info("halo mistral5", "scratch reuse: uploads=%.0f bytes=%.1f MiB rebinds=%.0f",
                            (double) scratch_uploads_, (double) scratch_bytes_ / 1048576.0,
                            (double) scratch_rebinds_);
        }
        if (tc_handle_) {
            cublasDestroy(tc_handle_);
            tc_handle_ = nullptr;
        }
        if (tc_bf16_flag_set_) {
            hk::bf16_tc_set(false);
            tc_bf16_flag_set_ = false;
        }
        if (router_event_) cudaEventDestroy(router_event_);
        // Teardown drains both streams before freeing either bank: an upload queued on the copy stream can
        // still write device storage, and a consumed event gates a bank overwrite
        // (branches/halo-mistral/TRANSFER-OVERLAP.md).
        drain_streams();
        if (copy_stream_) {
            cudaStreamDestroy(copy_stream_);
            copy_stream_ = nullptr;
        }
        for (int b = 0; b < kTransferBanks; ++b) {
            if (bank_ready_[b]) cudaEventDestroy(bank_ready_[b]);
            if (bank_done_[b]) cudaEventDestroy(bank_done_[b]);
        }
        if (resident_ready_) cudaEventDestroy(resident_ready_);
        if (stream_) cudaStreamDestroy(stream_);
        for (void* p : owned_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
    }

    bool init(std::string& err) {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mistral5: cannot create a CUDA stream";
            return false;
        }
        if (cudaEventCreateWithFlags(&router_event_, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the router event";
            return false;
        }
        cache_layers_ = draft_ ? kExpertLayers : kMoeLayers;
        {
            const char* tc_env = std::getenv("HALO_MISTRAL_TC");
            tc_enabled_ = tc_env != nullptr && *tc_env != '\0' && std::strcmp(tc_env, "0") != 0;
            if (tc_enabled_) {
                if (cublasCreate(&tc_handle_) != CUBLAS_STATUS_SUCCESS) {
                    err = "mistral5: cublasCreate failed for HALO_MISTRAL_TC";
                    return false;
                }
                (void) cublasSetStream(tc_handle_, (cudaStream_t) stream_);
                const size_t ws_bytes = 32ull << 20;
                if (cudaMalloc(&tc_workspace_, ws_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "mistral5: out of device memory for the cuBLAS workspace";
                    return false;
                }
                owned_.push_back(tc_workspace_);
                (void) cublasSetWorkspace(tc_handle_, tc_workspace_, ws_bytes);
                hk::bf16_tc_set(true);
                tc_bf16_flag_set_ = true;
                halo::log::info("halo mistral5",
                                "HALO_MISTRAL_TC=1: prefill projections n_tok>8 on cuBLAS BF16 tensor cores; "
                                "n_tok<=8 BF16 weights via bf16_tc_mm (lossy activation rounding)");
            }
        }
        std::string rows_source = "auto";
        prefill_rows_ = kMinPrefillRows;
        {
            size_t free_at_start = 0, total_at_start = 0;
            if (cudaMemGetInfo(&free_at_start, &total_at_start) != cudaSuccess) {
                (void) cudaGetLastError();
                free_at_start = 0;
            }
            const char* env_rows = std::getenv("HALO_MISTRAL_PREFILL_ROWS");
            if (env_rows != nullptr && *env_rows != '\0') {
                char* end = nullptr;
                const long v = std::strtol(env_rows, &end, 10);
                if (end != env_rows && *end == '\0' && v >= 8 && v <= kMaxPrefillRowsEnv) {
                    prefill_rows_ = (int) v;
                    rows_source = "env";
                } else {
                    halo::log::warn("halo mistral5", "HALO_MISTRAL_PREFILL_ROWS=%s ignored (want 8..%d)", env_rows,
                                    kMaxPrefillRowsEnv);
                }
            }
            if (rows_source == "auto") {
                const size_t row_bytes = prefill_row_vram_bytes(kv_fp8_, tc_enabled_);
                const size_t fixed_bytes = session_fixed_vram_bytes(max_ctx_, spec_, draft_, kv_fp8_, tc_enabled_);
                const size_t reserve = 700ull << 20;
                const size_t min_cache = (size_t) std::min(kExperts, 96) * (size_t) cache_layers_ * kBlobBytes;
                const int candidates[] = {kMaxPrefillRows, 1024, 512, kMinPrefillRows};
                for (int cand : candidates) {
                    if (free_at_start >= fixed_bytes + (size_t) cand * row_bytes + reserve + min_cache) {
                        prefill_rows_ = cand;
                        break;
                    }
                }
            }
        }
        const size_t kv_per_layer = (size_t) max_ctx_ * kSparseHeadDim * 2;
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
        auto A = [&](size_t count, size_t elem, auto& ptr) {
            void* v = nullptr;
            if (!alloc(count * elem, &v)) return false;
            ptr = static_cast<std::decay_t<decltype(ptr)>>(v);
            return true;
        };
        const size_t R = (size_t) prefill_rows_;
        bool ok = true;
        ok = ok && A(R * 3 * kH, 2, streams_);
        ok = ok && A(R * kH, 4, emb_) && A(R * kH, 4, norm_) && A(R * kH, 4, shortcut_) && A(R * kH, 4, ffn_in_) &&
             A(R * kH, 4, update_) && A(R * kH, 4, ffn_out_) && A(R * kH, 4, routed_up_) && A(R * kH, 4, shared_out_) &&
             A(R * kH, 4, hid_) && A((size_t) kH, 4, tail_);
        ok = ok && A(R * kDenseHidden, 4, a_) && A(R * kDenseHidden, 4, b_);
        ok = ok && A(R * kMoeLatent, 4, moe_latent_in_) && A(R * kMoeLatent, 4, moe_latent_out_) &&
             A(R * kMoeLatent, 4, latent_) && A((size_t) kTopK * kMoeHidden, 4, expert_h_) &&
             A(R * kExperts, 4, router_logits_);
        ok = ok && A(R * 3072, 4, qraw_) && A(R * 9216, 4, kraw_) && A(R * 4608, 4, vraw_) && A(R * 3072, 4, qconv_) &&
             A(R * 9216, 4, kconv_) && A(R * 4608, 4, vconv_) && A(R * 1536, 4, gdp_gate_) && A(R * 1536, 4, gdp_raw_) &&
             A(R * 1536, 4, gdp_gated_) && A(R * 24, 4, decay_) && A(R * 72, 4, beta_);
        ok = ok && A(R * 4096, 4, sa_q_) && A(R * 256, 4, sa_k_) && A(R * 256, 4, sa_v_) && A(R * 4096, 4, sa_attn_) &&
             A(R * kH, 4, idx_qin_) && A(R * 512, 4, idx_q_) && A(R * 128, 4, idx_kraw_) && A(R * 128, 4, idx_k_) &&
             A(R * 4, 4, idx_w_);
        ok = ok && A((size_t) kMaxRows * kVocab, 4, logits_);
        ok = ok && A((size_t) kScoreRows * (size_t) max_ctx_, 4, scores_);
        ok = ok && A((size_t) kScoreRows * kSparseTopK, 4, idx_dev_);
        ok = ok && A(R * kTopK, 4, router_ids_dev_);
        ok = ok && A(R, 4, pick_dev_);
        ok = ok && A(1, 4, pick_zero_);
        ok = ok && A((size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4, gdp_state_);
        ok = ok && A((size_t) kGdpLayers * 3 * kConvCh, 4, conv_state_);
        if (draft_ && spec_ >= 2) {
            ok = ok && A((size_t) kMaxWindow * kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4, gdp_slots_);
            ok = ok && A((size_t) kMaxWindow * kGdpLayers * 3 * kConvCh, 4, conv_slots_);
        }
        if (kv_fp8_) {
            ok = ok && A((size_t) kSparseLayers * (size_t) max_ctx_ * (size_t) f8::kKvRowBytes, 1, kv_cache_fp8_);
            ok = ok && A((size_t) kSparseLayers * (size_t) max_ctx_ * (size_t) f8::kIndexerRowBytes, 1, ik_cache_fp8_);
            ok = ok && A(R * 512, 1, idx_q8_) && A(R * 4, 4, idx_w8_);
        } else {
            ok = ok && A((size_t) kSparseLayers * kv_per_layer, 2, kv_cache_);
            ok = ok && A((size_t) kSparseLayers * max_ctx_ * kIdxDim, 2, ik_cache_);
        }
        const size_t scratch_blobs = transfer_overlap_ ? (size_t) kGroupScratchBlobs : (size_t) std::max(kTopK, kGroupScratchBlobs);
        ok = ok && A(scratch_blobs * kBlobBytes, 1, expert_blobs_);
        if (ok && transfer_overlap_) {
            // Bounded pinned host staging: one bank of blobs, the single copy the design allows (the plan's
            // "copy each distinct scratch miss once per chunk"). Resident bytes are logged at init.
            ok = ok && pin(kScratchBankBlobs * kBlobBytes, (void**) &stage_blobs_host_);
        }
        ok = ok && A(R * kTopK, 4, expert_w_dev_);
        ok = ok && A(R * kTopK, sizeof(uint64_t), expert_ptrs_dev_);
        ok = ok && A(R * kTopK * kMoeLatent, 4, expert_partials_) &&
             A((size_t) kGroupEntries * kMoeHidden, 4, group_h_) &&
             A(R * kTopK, 4, group_rows_dev_) &&
             A(R * kTopK, 4, group_entries_dev_) &&
             A(R * kTopK, sizeof(uint64_t), group_blob_dev_);
        ok = ok && pin(kExpertLayers * R * kTopK * sizeof(uint64_t), (void**) &host_ptrs_) &&
             pin(R * kTopK * sizeof(int32_t), (void**) &router_ids_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(int32_t), (void**) &group_rows_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(int32_t), (void**) &group_entries_host_) &&
             pin((size_t) kMoeLayers * R * kTopK * sizeof(uint64_t), (void**) &group_blob_host_) &&
             pin(kMaxRows * sizeof(int32_t), (void**) &h_picks_);
        if (ok && transfer_overlap_) {
            if (cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "mistral5: cannot create the copy stream";
                return false;
            }
            bool events_ok = true;
            for (int b = 0; b < kTransferBanks && events_ok; ++b)
                events_ok = events_ok &&
                            cudaEventCreateWithFlags(&bank_ready_[b], cudaEventDisableTiming) == cudaSuccess &&
                            cudaEventCreateWithFlags(&bank_done_[b], cudaEventDisableTiming) == cudaSuccess;
            events_ok = events_ok && cudaEventCreateWithFlags(&resident_ready_, cudaEventDisableTiming) == cudaSuccess;
            if (!events_ok) {
                (void) cudaGetLastError();
                err = "mistral5: cannot create the transfer events";
                return false;
            }
            halo::log::info("halo mistral5",
                            "transfer overlap: %d banks of %d blobs, scratch chunk limit %d, host staging %.1f MiB",
                            kTransferBanks, kScratchBankBlobs, kScratchBankBlobs,
                            (double) ((size_t) kScratchBankBlobs * kBlobBytes) / 1048576.0);
        }
        if (ok && draft_) {
            ok = ok && A((size_t) max_ctx_ * kSparseHeadDim * 2, 2, mtp_kv_cache_);
            if (kv_fp8_)
                ok = ok && A((size_t) max_ctx_ * (size_t) f8::kIndexerRowBytes, 1, mtp_ik_cache_fp8_);
            else
                ok = ok && A((size_t) max_ctx_ * kIdxDim, 2, mtp_ik_cache_);
            ok = ok && A(kH, 4, mtp_embed_) && A(2 * kH, 4, mtp_cat_) && A(kH, 4, mtp_x_) && A(kH, 4, mtp_normed_) &&
                 A(kH, 4, mtp_normed_ffn_) && A(4096, 4, mtp_q_) && A(256, 4, mtp_k_) && A(256, 4, mtp_v_) &&
                 A(4096, 4, mtp_attn_) && A(kH, 4, mtp_attn_out_) && A(kH, 4, mtp_res_) && A(kH, 4, mtp_routed_in_) &&
                 A(kH, 4, mtp_shared_) && A(kH, 4, mtp_routed_up_) && A(kH, 4, mtp_chain0_) && A(kH, 4, mtp_chain1_) &&
                 A(kH, 4, mtp_hid_out_) && A(kH, 4, mtp_final_pre_);
            ok = ok && A(kH, 4, mtp_idx_qin_) && A(512, 4, mtp_idx_q_) && A(128, 4, mtp_idx_kraw_) &&
                 A(128, 4, mtp_idx_k_) && A(4, 4, mtp_idx_w_);
            ok = ok && A(4096, 4, mtp_a_) && A(4096, 4, mtp_b_) && A(kMoeLatent, 4, mtp_latent_in_) &&
                 A(kMoeLatent, 4, mtp_expert_out_) && A(kMoeLatent, 4, mtp_latent_) &&
                 A((size_t) kTopK * kMoeHidden, 4, mtp_expert_h_) && A(kExperts, 4, mtp_router_) &&
                 A((size_t) kVocab, 4, mtp_logits_) &&
                 A((size_t) kMaxWindow * hk::kLogprobStride, 4, mtp_lp_) &&
                 A(hk::row_logprobs_scratch_floats(1, kVocab), 4, mtp_lp_scratch_);
        }
        if (ok && tc_enabled_) {
            ok = ok && A((size_t) prefill_rows_ * kDenseHidden, 2, tc_x16_) &&
                 A((size_t) kDenseHidden * kH, 2, tc_weight16_);
        }
        if (ok) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const size_t reserve = 700ull << 20;
            if (free_b > reserve) {
                const uint64_t slots = (uint64_t) (free_b - reserve) / kBlobBytes;
                const int per = (int) std::min<uint64_t>(kExperts, slots / (uint64_t) cache_layers_);
                if (per >= kTopK) {
                    uint8_t* cache = nullptr;
                    if (alloc((size_t) cache_layers_ * (size_t) per * kBlobBytes, (void**) &cache)) {
                        expert_cache_ = cache;
                        slots_per_layer_ = per;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (slots_per_layer_ > 0) {
                slot_expert_.assign((size_t) cache_layers_ * slots_per_layer_, -1);
                expert_slot_.assign((size_t) cache_layers_ * kExperts, -1);
                slot_stamp_.assign((size_t) cache_layers_ * slots_per_layer_, 0);
                expert_heat_.assign((size_t) cache_layers_ * kExperts, 0);
                scratch_bank_.assign(kGroupScratchBlobs, -1);  // one entry per scratch blob slot
                halo::log::info("halo mistral5", "expert cache: %d slots per layer (%d slots, %.2f GiB)",
                                slots_per_layer_, slots_per_layer_ * cache_layers_,
                                (double) ((size_t) slots_per_layer_ * cache_layers_ * kBlobBytes) / 1073741824.0);
            }
        }
        if (ok) {
            const size_t prefill_scratch = prefill_scratch_vram_bytes(prefill_rows_, max_ctx_, kv_fp8_, tc_enabled_);
            const size_t expert_scratch = (size_t) std::max(kTopK, kGroupScratchBlobs) * kBlobBytes;
            if (tc_enabled_)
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
        }
        if (!ok) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "mistral5: out of device memory for a session of " + std::to_string((long long) max_ctx_) + " cells (" +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB free); lower --max-context";
            return false;
        }
        if (cudaMemsetAsync(pick_zero_, 0, sizeof(int32_t), stream_) != cudaSuccess || !clear_state_gpu()) {
            err = "mistral5: clearing the session state failed";
            return false;
        }
        cudaStreamSynchronize(stream_);
        return true;
    }

    Result decode_window(const model::DecodeRequest& r) override {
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
        if (!forward_rows(r.tokens, r.pos, T, true, draft_, capture)) return fail("mistral5: forward failed");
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
        if (r.row_tokens != nullptr) std::copy(h_picks_, h_picks_ + T, r.row_tokens);
        if (r.next_token != nullptr) *r.next_token = h_picks_[T - 1];
        pend_pos_ = r.pos;
        pend_T_ = T;
        for (int t = 0; t < T; ++t) pend_tokens_[t] = r.tokens[t];
        return {};
    }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.pos < 0 || r.pos + r.n_tokens > max_ctx_) return fail("mistral5: the prompt passes the context");
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (Result s = settle(r.pos); !s.ok()) return s;
        for (int at = 0; at < r.n_tokens;) {
            const int n = std::min(prefill_rows_, r.n_tokens - at);
            const int64_t p = r.pos + at;
            if (!forward_rows(r.tokens + at, p, n, false, draft_, false)) return fail("mistral5: forward failed");
            if (draft_ && !update_mtp_history(r.tokens + at, p, n)) return fail("mistral5: the drafter history failed");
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
    bool copy_drafts() const override { return max_window() > 1; }
    int batch_rows() const override { return 0; }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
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
            if (!mtp_step(tok_dev, anchor, in, pos - 1 + k, true, out, lp)) return fail("mistral5: the drafter failed");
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
        for (int k = 0; k < n; ++k) {
            const float* row = h + (size_t) k * hk::kLogprobStride;
            int32_t id;
            std::memcpy(&id, row + 2, sizeof id);
            ids[k] = id;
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
        if (row < 0 || row >= kMaxRows) return fail("mistral5: row out of range");
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(out, logits_ + (size_t) row * kVocab, (size_t) kVocab * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess)
            return fail("mistral5: logits copy failed");
        return {};
    }
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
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
        (void) grid;
        if (n_rows < 0 || pos < 0 || pos + n_rows > max_ctx_) return fail("mistral5: the image passes the context");
        if (pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (Result s = settle(pos); !s.ok()) return s;
        for (int at = 0; at < n_rows;) {
            const int n = std::min(prefill_rows_, n_rows - at);
            const int64_t p = pos + at;
            const float* emb_rows = rows + (size_t) at * kH;
            if (!forward_rows(nullptr, p, n, false, draft_, false, emb_rows)) return fail("mistral5: forward failed");
            if (draft_ && !update_mtp_history_embed(emb_rows, p, n)) return fail("mistral5: the drafter history failed");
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
        int64_t h[2];
        std::memcpy(h, head, sizeof h);
        if (h[0] != pos) return fail("mistral5: restoring the state failed: its head does not match the position");
        tail_cell_ = h[1];
        pend_T_ = 0;
        state_capture_T_ = 0;
        return {};
    }
    Result set_low_memory(bool low, int64_t& expert_slots) override {
        (void) low;
        expert_slots = -1;
        return {};
    }
    Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        (void) mib;
        expert_slots = -1;
        return {};
    }
    ExpertCounts expert_counts() const override {
        ExpertCounts c;
        c.lookups = lookups_;
        c.hits = hits_;
        return c;
    }
    std::string info_words() const override {
        return std::string("kv=") + (kv_fp8_ ? "fp8" : "bf16") + " gpu_weight_bytes=" + std::to_string(m_->weights_bytes) +
               " host_weight_bytes=0 host_embedding_bytes=0" + (draft_ ? " drafter=mtp" : "") +
               (tc_enabled_ ? " proj=bf16-tc" : "");
    }
    int64_t disk_min_tokens() const override { return 8192; }

private:
    static Result fail(const std::string& s) { return {model::Status::Error, s}; }

    static double wall_ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void pbegin(ProfPhase phase, ProfBucket bucket) {
        if (profile_) profiler_.begin_phase((cudaStream_t) stream_, (int) phase, (int) bucket);
    }
    void pend() {
        if (profile_) profiler_.end_phase((cudaStream_t) stream_);
    }

    bool clear_state_gpu() {
        const size_t kv_elems = (size_t) kSparseLayers * (size_t) max_ctx_ * kSparseHeadDim * 2;
        bool ok = cudaMemsetAsync(gdp_state_, 0, (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4, stream_) == cudaSuccess &&
                  cudaMemsetAsync(conv_state_, 0, (size_t) kGdpLayers * 3 * kConvCh * 4, stream_) == cudaSuccess;
        if (ok && kv_fp8_) {
            ok = cudaMemsetAsync(kv_cache_fp8_, 0, (size_t) kSparseLayers * (size_t) max_ctx_ * f8::kKvRowBytes,
                                 stream_) == cudaSuccess &&
                 cudaMemsetAsync(ik_cache_fp8_, 0, (size_t) kSparseLayers * (size_t) max_ctx_ * f8::kIndexerRowBytes,
                                 stream_) == cudaSuccess;
        } else if (ok) {
            ok = cudaMemsetAsync(kv_cache_, 0, kv_elems * 2, stream_) == cudaSuccess &&
                 cudaMemsetAsync(ik_cache_, 0, (size_t) kSparseLayers * max_ctx_ * kIdxDim * 2, stream_) == cudaSuccess;
        }
        if (ok && draft_) {
            ok = cudaMemsetAsync(mtp_kv_cache_, 0, (size_t) max_ctx_ * kSparseHeadDim * 2 * 2, stream_) == cudaSuccess;
            if (ok) {
                if (kv_fp8_)
                    ok = cudaMemsetAsync(mtp_ik_cache_fp8_, 0, (size_t) max_ctx_ * f8::kIndexerRowBytes, stream_) == cudaSuccess;
                else
                    ok = cudaMemsetAsync(mtp_ik_cache_, 0, (size_t) max_ctx_ * kIdxDim * 2, stream_) == cudaSuccess;
            }
        }
        return ok;
    }

    bool reset_state() {
        pend_T_ = 0;
        pend_pos_ = -1;
        tail_cell_ = -1;
        n_draft_ = 0;
        state_capture_T_ = 0;
        return clear_state_gpu();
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

    Result settle(int64_t pos) {
        if (pend_T_ <= 0) return {};
        if (pos < pend_pos_ || pos - pend_pos_ > pend_T_)
            return fail("mistral5: position " + std::to_string((long long) pos) + " is not reachable from the last window");
        const int n = (int) (pos - pend_pos_);
        if (state_capture_T_ > 0) {
            const int slot = state_restore_slot(n, state_capture_T_);
            if (slot >= 0 && !slot_to_state(slot)) return fail("mistral5: rolling the verify window state back failed");
            state_capture_T_ = 0;
        }
        if (draft_ && n > 0) {
            if (tail_cell_ == pend_pos_ - 1 && pend_pos_ > 0) {
                if (!mtp_history_row(pend_tokens_[0], tail_, pend_pos_ - 1)) return fail("mistral5: the drafter history failed");
            }
            for (int t = 0; t + 1 < n; ++t)
                if (!mtp_history_row(pend_tokens_[t + 1], hid_ + (size_t) t * kH, pend_pos_ + t))
                    return fail("mistral5: the drafter history failed");
            if (cudaMemcpyAsync(tail_, hid_ + (size_t) (n - 1) * kH, (size_t) kH * sizeof(float), cudaMemcpyDeviceToDevice,
                                stream_) != cudaSuccess)
                return fail("mistral5: the drafter tail copy failed");
            tail_cell_ = pend_pos_ + n - 1;
        }
        pend_T_ = 0;
        return {};
    }

    bool update_mtp_history(const int32_t* tokens, int64_t pos, int T) {
        const bool tail_pending = tail_cell_ == pos - 1 && pos > 0;
        if (tail_pending) {
            if (!mtp_history_row(tokens[0], tail_, pos - 1)) return false;
            for (int t = 0; t + 1 < T; ++t)
                if (!mtp_history_row(tokens[t + 1], hid_ + (size_t) t * kH, pos + t)) return false;
        } else {
            for (int t = 0; t + 1 < T; ++t)
                if (!mtp_history_row(tokens[t + 1], hid_ + (size_t) t * kH, pos + t)) return false;
        }
        if (cudaMemcpyAsync(tail_, hid_ + (size_t) (T - 1) * kH, (size_t) kH * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_) != cudaSuccess)
            return false;
        tail_cell_ = pos + T - 1;
        return true;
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
        proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1);
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_);
        proj(d.wk, mtp_normed_, mtp_k_, kH, 256, 1);
        proj(d.wv, mtp_normed_, mtp_v_, kH, 256, 1);
        store_sparse_kv(mtp_kv_cache_, mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim, (int) cell, mtp_k_, mtp_v_,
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

    // Tensor-core prefill projection (HALO_MISTRAL_TC=1): activations round to BF16, MXFP8 weights dequantize
    // exactly to BF16 in the scratch, then cuBLAS multiplies W^T * X with FP32 accumulation.  Lossy in the
    // activation rounding, so it stays opt-in and identity/KLD checks compare it against the default path.
    bool tc_proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        if (!tc_enabled_ || tc_handle_ == nullptr || tc_x16_ == nullptr || tc_weight16_ == nullptr) return false;
        const size_t x_elems = (size_t) n_tok * (size_t) n_in;
        const size_t w_elems = (size_t) n_in * (size_t) n_out;
        if (x_elems > (size_t) prefill_rows_ * kDenseHidden || w_elems > (size_t) kDenseHidden * kH) return false;
        kernels::f32_to_bf16(x, tc_x16_, (int64_t) x_elems, stream_);
        const void* a = (const void*) w;
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end()) {
            kernels::mxfp8_to_bf16(reinterpret_cast<const uint8_t*>(w), it->second, tc_weight16_, n_in, n_out, stream_);
            a = (const void*) tc_weight16_;
        }
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            tc_handle_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n_tok, n_in, &alpha, a, CUDA_R_16BF, n_in, tc_x16_, CUDA_R_16BF,
            n_in, &beta, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            halo::log::warn("halo mistral5", "tc_proj %d x %d x %d: cuBLAS status %d, using scalar", n_tok, n_in, n_out,
                            (int) st);
            return false;
        }
        return true;
    }

    // One trunk projection over n_tok rows: BF16 as stored, or MXFP8 block-32 dequantized in the matvec kernel.
    void proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok) {
        if (tc_enabled_ && n_tok > 8 && tc_proj(w, x, y, n_in, n_out, n_tok)) return;
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end())
            kernels::mxfp8_proj(reinterpret_cast<const uint8_t*>(w), it->second, x, y, n_in, n_out, n_tok, stream_);
        else if (n_tok > 8)
            kernels::bf16_proj_rows(w, x, y, n_in, n_out, n_tok, stream_);
        else
            hk::bf16_proj(w, x, y, n_in, n_out, n_tok, stream_);
    }

    // Drains both streams on errors and before teardown, so no queued transfer survives its buffers
    // (branches/halo-mistral/TRANSFER-OVERLAP.md).
    void drain_streams() {
        if (copy_stream_) (void) cudaStreamSynchronize(copy_stream_);
        if (stream_) (void) cudaStreamSynchronize(stream_);
    }

    // Grouped routed MoE over a block of T rows: hot experts stay resident in the per-layer cache and every
    // other used expert streams once per chunk through the scratch blobs.  Uses are combined in the original
    // top-k selection order, so the arithmetic is bitwise the same as the per-row path.  router_ids_host_
    // holds T*10 ids.
    //
    // With --transfer-overlap the scratch budget splits into alternating banks and every host-to-device copy
    // (resident admissions and scratch misses) rides a copy stream: one pinned staging bank, one event pair
    // per bank (ready gates the compute stream, consumed gates the next overwrite of that bank). The chunk
    // limit drops to one bank's blobs, which raises the chunk count; the counters print on teardown.
    bool run_grouped_moe(int layer, int T) {
        if (slots_per_layer_ <= 0 || expert_heat_.size() < (size_t) cache_layers_ * kExperts) return false;
        const ExpertGroupPlan plan = build_expert_group_plan(router_ids_host_, T, kTopK, kExperts);
        const int entries = plan.entries;
        const size_t base_e = (size_t) layer * kExperts;
        const size_t base_slot = (size_t) layer * (size_t) slots_per_layer_;
        uint64_t* heat = expert_heat_.data() + base_e;

        std::vector<uint8_t> cached(kExperts, 0);
        for (int e = 0; e < kExperts; ++e) cached[(size_t) e] = expert_slot_[base_e + (size_t) e] >= 0 ? 1 : 0;
        add_expert_group_heat(plan, heat, kExperts);
        const std::vector<uint8_t> resident =
            select_resident_experts(plan, cached.data(), heat, kExperts, slots_per_layer_);

        // Cache hit counters for this block (cache contents before this block's expert loads).
        for (size_t g = 0; g < plan.group_expert.size(); ++g) {
            const int e = plan.group_expert[g];
            lookups_ += plan.group_count[g];
            if (cached[(size_t) e]) hits_ += plan.group_count[g];
        }

        // Reconcile the per-layer cache with the chosen resident set.  This happens before any kernel of the
        // block uses a blob pointer; admitted experts are copied on the same stream ahead of the grouped kernels.
        for (int e = 0; e < kExperts; ++e) {
            if (cached[(size_t) e] && !resident[(size_t) e]) {
                const int32_t slot = expert_slot_[base_e + (size_t) e];
                if (slot >= 0) {
                    slot_expert_[base_slot + (size_t) slot] = -1;
                    expert_slot_[base_e + (size_t) e] = -1;
                }
            }
        }
        std::vector<uint64_t> resident_ptr(kExperts, 0);
        int next_free = 0;
        bool admitted = false;
        for (int e = 0; e < kExperts; ++e) {
            if (!resident[(size_t) e]) continue;
            int32_t slot = expert_slot_[base_e + (size_t) e];
            if (slot < 0) {
                while (next_free < slots_per_layer_ && slot_expert_[base_slot + (size_t) next_free] >= 0) ++next_free;
                if (next_free >= slots_per_layer_) return false;
                slot = next_free;
                slot_expert_[base_slot + (size_t) slot] = e;
                expert_slot_[base_e + (size_t) e] = slot;
                const uint8_t* src = m_->expert_blob(layer, e);
                // Resident admission copies are blocking transfers too (review): with overlap they ride the
                // copy stream and one ready event gates the first grouped kernel.
                if (cudaMemcpyAsync(expert_cache_ + (base_slot + (size_t) slot) * kBlobBytes, src, kBlobBytes,
                                    cudaMemcpyHostToDevice, transfer_overlap_ ? copy_stream_ : stream_) != cudaSuccess) {
                    drain_streams();
                    return false;
                }
                admitted = true;
            }
            slot_stamp_[base_slot + (size_t) slot] = ++use_clock_;
            resident_ptr[(size_t) e] = (uint64_t) (expert_cache_ + (base_slot + (size_t) slot) * kBlobBytes);
        }
        if (transfer_overlap_ && admitted &&
            (cudaEventRecord(resident_ready_, copy_stream_) != cudaSuccess ||
             cudaStreamWaitEvent(stream_, resident_ready_, 0) != cudaSuccess)) {
            drain_streams();
            return false;
        }

        const ExpertGroupPlan ordered = reorder_expert_group_plan_for_cache(plan, resident.data(), heat, kExperts);
        const size_t layer_off = (size_t) layer * (size_t) prefill_rows_ * (size_t) kTopK;
        int32_t* hr = group_rows_host_ + layer_off;
        int32_t* he = group_entries_host_ + layer_off;
        uint64_t* hb = group_blob_host_ + layer_off;
        for (int i = 0; i < entries; ++i) {
            hr[i] = ordered.uses[(size_t) i].row;
            he[i] = ordered.uses[(size_t) i].row * kTopK + ordered.uses[(size_t) i].sel;
        }
        if (cudaMemcpyAsync(group_rows_dev_, hr, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess ||
            cudaMemcpyAsync(group_entries_dev_, he, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess)
            return false;

        const int scratch_cap = transfer_overlap_ ? kScratchBankBlobs : kGroupScratchBlobs;
        const std::vector<ExpertGroupChunk> chunks =
            chunk_expert_group_plan(ordered, resident.data(), kExperts, kGroupEntries, scratch_cap);
        // Scratch slots persist across the chunks of this grouped expert step, not across steps: a hit
        // skips the upload, and a full cache evicts the slot with the oldest use stamp
        // (branches/halo-mistral/LAYERWISE-PREFILL.md).
        ExpertSlotCache scratch_cache(kExperts, scratch_cap);
        std::fill(scratch_bank_.begin(), scratch_bank_.end(), -1);
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const ExpertGroupChunk& ch = chunks[ci];
            const int start = ch.start, count = ch.count;
            const int bank = transfer_overlap_ ? (int) (ci % (size_t) kTransferBanks) : 0;
            if (transfer_overlap_ && ci >= (size_t) kTransferBanks && cudaEventSynchronize(bank_done_[bank]) != cudaSuccess) {
                drain_streams();
                return false;
            }
            for (int i = start; i < start + count; ++i) {
                const int e = ordered.uses[(size_t) i].expert;
                uint64_t ptr = 0;
                if (resident[(size_t) e]) {
                    ptr = resident_ptr[(size_t) e];
                } else {
                    int idx = scratch_cache.find(e);
                    if (idx < 0) {
                        const ExpertSlotCache::Bind bound = scratch_cache.bind(e);
                        idx = bound.slot;
                        if (transfer_overlap_ && bound.evicted >= 0 && scratch_bank_[idx] >= 0) {
                            // The slot holds bytes another chunk's kernels may still read: wait that bank's
                            // consumed event, then the bank's ready event. Ready is recorded after the bank's
                            // uploads, so it also proves the last upload of these staging bytes left host
                            // memory before the memcpy below rewrites them.
                            const int evbank = scratch_bank_[idx];
                            if (cudaEventSynchronize(bank_done_[evbank]) != cudaSuccess ||
                                cudaEventSynchronize(bank_ready_[evbank]) != cudaSuccess) {
                                drain_streams();
                                return false;
                            }
                        }
                        if (transfer_overlap_) {
                            const int bank_now = bank * kScratchBankBlobs + idx;
                            if (bank_now >= kGroupScratchBlobs) {
                                drain_streams();
                                return false;
                            }
                            scratch_bank_[idx] = bank;
                            ++scratch_rebinds_;
                        }
                        ++scratch_uploads_;
                        scratch_bytes_ += (int64_t) kBlobBytes;
                        const uint8_t* src = m_->expert_blob(layer, e);
                        if (transfer_overlap_) {
                            // One staging copy of the mapped bytes, then the only DMA; the next job of this
                            // bank waits the consumed event before touching these bytes again.
                            std::memcpy(stage_blobs_host_ + (size_t) idx * kBlobBytes, src, (size_t) kBlobBytes);
                            if (cudaMemcpyAsync(expert_blobs_ + (size_t) (bank * kScratchBankBlobs + idx) * kBlobBytes,
                                                stage_blobs_host_ + (size_t) idx * kBlobBytes, kBlobBytes,
                                                cudaMemcpyHostToDevice, copy_stream_) != cudaSuccess) {
                                drain_streams();
                                return false;
                            }
                            ++staged_uploads_;
                            staged_bytes_ += (int64_t) kBlobBytes;
                        } else if (cudaMemcpyAsync(expert_blobs_ + (size_t) idx * kBlobBytes, src, kBlobBytes,
                                                   cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                            return false;
                        }
                    }
                    const int pbank = transfer_overlap_ ? scratch_bank_[idx] : 0;
                    ptr = (uint64_t) (expert_blobs_ + (size_t) (pbank * kScratchBankBlobs + idx) * kBlobBytes);
                }
                hb[i] = ptr;
            }
            if (transfer_overlap_ &&
                (cudaEventRecord(bank_ready_[bank], copy_stream_) != cudaSuccess ||
                 cudaStreamWaitEvent(stream_, bank_ready_[bank], 0) != cudaSuccess)) {
                drain_streams();
                return false;
            }
            if (cudaMemcpyAsync(group_blob_dev_ + start, hb + start, (size_t) count * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                drain_streams();
                return false;
            }
            kernels::mxfp4_expert_w1_group(group_blob_dev_, group_rows_dev_, start, count, moe_latent_in_, group_h_,
                                           kMoeLatent, kMoeHidden, stream_);
            kernels::mxfp4_expert_w2_group(group_blob_dev_, group_entries_dev_, start, count, group_h_, expert_partials_,
                                           kMoeLatent, kMoeHidden, stream_);
            if (transfer_overlap_ && cudaEventRecord(bank_done_[bank], stream_) != cudaSuccess) {
                drain_streams();
                return false;
            }
            ++transfer_chunks_;
        }
        kernels::mxfp4_expert_combine(expert_w_dev_, expert_partials_, T, kTopK, kMoeLatent, moe_latent_out_, stream_);
        return true;
    }

    // The routed experts of layer `layer` for one row: fills the pinned pointer row and queues the cache copies.
    bool prepare_experts(int layer, const int32_t* ids, int row) {
        const size_t base_slot = ((size_t) layer * (size_t) prefill_rows_ + row) * kTopK;
        if (slots_per_layer_ > 0) {
            const int base = layer * slots_per_layer_;
            for (int i = 0; i < kTopK; ++i) {
                const int e = ids[i];
                int32_t slot = expert_slot_[(size_t) layer * kExperts + e];
                if (slot >= 0) {
                    slot_stamp_[(size_t) base + slot] = ++use_clock_;
                    ++hits_;
                } else {
                    int s = -1;
                    for (int j = 0; j < slots_per_layer_; ++j)
                        if (slot_expert_[(size_t) base + j] < 0) {
                            s = j;
                            break;
                        }
                    if (s < 0) {
                        uint64_t best = UINT64_MAX;
                        for (int j = 0; j < slots_per_layer_; ++j)
                            if (slot_stamp_[(size_t) base + j] < best) {
                                best = slot_stamp_[(size_t) base + j];
                                s = j;
                            }
                        const int old = slot_expert_[(size_t) base + s];
                        expert_slot_[(size_t) layer * kExperts + old] = -1;
                    }
                    slot_expert_[(size_t) base + s] = e;
                    expert_slot_[(size_t) layer * kExperts + e] = s;
                    slot_stamp_[(size_t) base + s] = ++use_clock_;
                    slot = s;
                    const uint8_t* src = m_->expert_blob(layer, e);
                    if (cudaMemcpyAsync(expert_cache_ + (size_t) (base + s) * kBlobBytes, src, kBlobBytes,
                                        cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                        return false;
                }
                host_ptrs_[base_slot + i] = (uint64_t) (expert_cache_ + (size_t) (base + slot) * kBlobBytes);
            }
        } else {
            for (int i = 0; i < kTopK; ++i) {
                const uint8_t* src = m_->expert_blob(layer, ids[i]);
                if (cudaMemcpyAsync(expert_blobs_ + (size_t) i * kBlobBytes, src, kBlobBytes, cudaMemcpyHostToDevice,
                                    stream_) != cudaSuccess)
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
    void mtp_indexer_write(const MtpW& d, int cell, const float* k_raw) {
        using namespace kernels;
        if (kv_fp8_) {
            store_indexer_k_norm_fp8(k_raw, d.idx_kn_w, d.idx_kn_b, kIdxEps, f8::kIndexerAmaxFloor,
                                     mtp_ik_cache_fp8_ + (size_t) cell * f8::kIndexerRowBytes, stream_);
        } else {
            layernorm_vec(k_raw, d.idx_kn_w, d.idx_kn_b, kIdxDim, kIdxEps, mtp_idx_k_, stream_);
            store_indexer_k(mtp_ik_cache_, cell, mtp_idx_k_, kIdxDim, stream_);
        }
    }
    void mtp_indexer_scores(const float* q, const float* w, int cell) {
        using namespace kernels;
        const int n_pos = cell + 1;
        if (kv_fp8_) {
            quantize_indexer_q_fp8(q, w, 1, kIdxHeads, kIdxScale, f8::kIndexerAmaxFloor, idx_q8_, idx_w8_, stream_);
            indexer_scores_fp8(idx_q8_, idx_w8_, mtp_ik_cache_fp8_, n_pos, kIdxHeads, kIdxDim, scores_, stream_);
        } else {
            indexer_scores(q, w, kIdxScale, mtp_ik_cache_, n_pos, kIdxHeads, kIdxDim, scores_, stream_);
        }
    }

    // The MTP layer's history row: only the attention K/V and indexer K caches are written.
    bool mtp_history_row(int32_t token_host, const float* hidden, int64_t cell) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        embed_row(m.tok_emb, token_host, kH, mtp_embed_, stream_);
        rmsnorm_vec(mtp_embed_, d.norm_e, kH, kEps, mtp_cat_, stream_);
        rmsnorm_vec(hidden, d.norm_h, kH, kEps, mtp_cat_ + kH, stream_);
        proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1);
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_);
        proj(d.wk, mtp_normed_, mtp_k_, kH, 256, 1);
        proj(d.wv, mtp_normed_, mtp_v_, kH, 256, 1);
        store_sparse_kv(mtp_kv_cache_, mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim, (int) cell, mtp_k_, mtp_v_,
                        kSparseHeadDim, stream_);
        hk::bf16_proj(d.idx_wk, mtp_normed_, mtp_idx_kraw_, kH, kIdxDim, 1, stream_);
        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
        return true;
    }

    bool mtp_step(const int32_t* token_dev, int32_t token_host, const float* hidden, int64_t cell, bool need_logits,
                  float* hid_out, float* lp_out) {
        const Model& m = *m_;
        using namespace kernels;
        const MtpW& d = m.mtp;
        if (cell < 0 || cell >= max_ctx_) return false;
        if (token_dev != nullptr)
            embed_row_dev(m.tok_emb, token_dev, kH, mtp_embed_, stream_);
        else
            embed_row(m.tok_emb, token_host, kH, mtp_embed_, stream_);
        rmsnorm_vec(mtp_embed_, d.norm_e, kH, kEps, mtp_cat_, stream_);
        rmsnorm_vec(hidden, d.norm_h, kH, kEps, mtp_cat_ + kH, stream_);
        proj(d.linear, mtp_cat_, mtp_x_, 2 * kH, kH, 1);
        rmsnorm_vec(mtp_x_, d.attn_norm, kH, kEps, mtp_normed_, stream_);
        proj(d.wq, mtp_normed_, mtp_q_, kH, 4096, 1);
        proj(d.wk, mtp_normed_, mtp_k_, kH, 256, 1);
        proj(d.wv, mtp_normed_, mtp_v_, kH, 256, 1);
        store_sparse_kv(mtp_kv_cache_, mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim, (int) cell, mtp_k_, mtp_v_,
                        kSparseHeadDim, stream_);
        layernorm_vec(mtp_normed_, d.idx_qin_w, d.idx_qin_b, kH, kIdxEps, mtp_idx_qin_, stream_);
        proj(d.idx_wqb, mtp_idx_qin_, mtp_idx_q_, kH, 512, 1);
        hk::bf16_proj(d.idx_wk, mtp_normed_, mtp_idx_kraw_, kH, kIdxDim, 1, stream_);
        hk::bf16_proj(d.idx_wproj, mtp_normed_, mtp_idx_w_, kH, kIdxHeads, 1, stream_);
        mtp_indexer_write(d, (int) cell, mtp_idx_kraw_);
        const int n_pos = (int) cell + 1;
        mtp_indexer_scores(mtp_idx_q_, mtp_idx_w_, (int) cell);
        indexer_topk(scores_, 1, 0, n_pos, 0, kSparseTopK, idx_dev_, stream_);
        const int nk = std::min(kSparseTopK, n_pos);
        sparse_attn(mtp_q_, mtp_kv_cache_, mtp_kv_cache_ + (size_t) max_ctx_ * kSparseHeadDim, idx_dev_, nk, kSparseHeads,
                    kSparseHeadDim, 1.0f / 16.0f, mtp_attn_, stream_);
        proj(d.wo, mtp_attn_, mtp_attn_out_, 4096, kH, 1);
        residual_add(mtp_x_, mtp_attn_out_, kH, mtp_res_, stream_);
        rmsnorm_vec(mtp_res_, d.ffn_norm, kH, kEps, mtp_normed_ffn_, stream_);
        proj(d.shared_w1, mtp_normed_ffn_, mtp_a_, kH, kMoeHidden, 1);
        clamped_relu2(mtp_a_, kMoeHidden, mtp_b_, stream_);
        proj(d.shared_w2, mtp_b_, mtp_shared_, kMoeHidden, kH, 1);
        rmsnorm_vec(mtp_x_, d.shortcut_norm, kH, kEps, mtp_routed_in_, stream_);
        hk::bf16_proj(d.gate, mtp_routed_in_, mtp_router_, kH, kExperts, 1, stream_);
        router_topk(mtp_router_, d.router_bias, 1, kExperts, kTopK, router_ids_dev_, expert_w_dev_, stream_);
        if (cudaMemcpyAsync(router_ids_host_, router_ids_dev_, (size_t) kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost,
                            stream_) != cudaSuccess ||
            cudaEventRecord(router_event_, stream_) != cudaSuccess)
            return false;
        hk::bf16_proj(d.down, mtp_routed_in_, mtp_latent_in_, kH, kMoeLatent, 1, stream_);
        if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
        if (!prepare_experts(kMtpLayer, router_ids_host_, 0)) return false;
        if (!run_routed_ffn(kMtpLayer, 0, mtp_latent_in_, mtp_expert_h_, mtp_expert_out_)) return false;
        rmsnorm_vec(mtp_expert_out_, d.rnorm, kMoeLatent, kEps, mtp_latent_, stream_);
        hk::bf16_proj(d.up, mtp_latent_, mtp_routed_up_, kMoeLatent, kH, 1, stream_);
        hk::add_inplace(mtp_shared_, mtp_routed_up_, kH, stream_);
        residual_add(mtp_res_, mtp_shared_, kH, mtp_final_pre_, stream_);
        rmsnorm_vec(mtp_final_pre_, d.norm, kH, kEps, hid_out, stream_);
        if (need_logits) {
            const uint16_t* head = m.draft_head != nullptr ? m.draft_head : m.out_head;
            const int nv = (int) (m.draft_rows > 0 ? m.draft_rows : kVocab);
            hk::bf16_proj(head, hid_out, mtp_logits_, kH, nv, 1, stream_);
            hk::row_logprobs(mtp_logits_, 1, nv, pick_zero_, 1, lp_out, mtp_lp_scratch_, stream_);
            if (m.draft_map != nullptr) hk::map_ids(reinterpret_cast<int32_t*>(lp_out + 2), m.draft_map, 1, stream_);
        }
        return true;
    }

    bool forward_rows(const int32_t* tokens, int64_t pos, int T, bool need_logits, bool need_hidden, bool save_state_rows,
                      const float* embed_override = nullptr) {
        const Model& m = *m_;
        using namespace kernels;
        if (T < 1 || T > prefill_rows_ || (need_logits && T > kMaxRows)) return false;
        const auto prof_wall0 = std::chrono::steady_clock::now();
        if (profile_) profiler_.begin_block();
        pbegin(kProfWide, kProfBucketCommon);
        for (int t = 0; t < T; ++t) {
            if (embed_override != nullptr) {
                if (cudaMemcpyAsync(emb_ + (size_t) t * kH, embed_override + (size_t) t * kH, (size_t) kH * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return false;
            } else {
                embed_row(m.tok_emb, tokens[t], kH, emb_ + (size_t) t * kH, stream_);
            }
            wide_init(emb_ + (size_t) t * kH, kH, streams_ + (size_t) t * 3 * kH, stream_);
        }
        pend();
        for (const LayerW& b : m.layers) {
            const ProfBucket attn_bucket = b.mixer_kind == 0 ? kProfBucketGdp : kProfBucketSparse;
            const ProfBucket ffn_bucket = b.ffn_kind == 1 ? kProfBucketDense : kProfBucketMoe;
            pbegin(kProfWide, attn_bucket);
            for (int t = 0; t < T; ++t)
                wide_read_rms(streams_ + (size_t) t * 3 * kH, b.attn_read, b.attn_norm, kH, kEps, norm_ + (size_t) t * kH,
                              stream_);
            pend();
            const bool moe = b.ffn_kind == 2;
            if (moe) {
                pbegin(kProfWide, kProfBucketMoe);
                for (int t = 0; t < T; ++t)
                    wide_read_rms(streams_ + (size_t) t * 3 * kH, b.shortcut_read, b.shortcut_norm, kH, kEps,
                                  shortcut_ + (size_t) t * kH, stream_);
                pend();
                // The routed branch depends only on the block-input shortcut: run its projections, router top-k
                // and ids copy before the attention kernels, so the host wait lands while the GPU is in attention.
                pbegin(kProfProj, kProfBucketMoe);
                proj(b.moe_down, shortcut_, moe_latent_in_, kH, kMoeLatent, T);
                proj(b.moe_gate, shortcut_, router_logits_, kH, kExperts, T);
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
                const size_t state_off = ((size_t) b.gdp_index * kGdpHeads * kGdpV * kGdpK);
                float* state = gdp_state_ + state_off;
                float* hist_base = conv_state_ + (size_t) b.gdp_index * 3 * kConvCh;
                float* qhist = hist_base;
                float* khist = hist_base + 3 * 3072;
                float* vhist = hist_base + 3 * 3072 + 3 * 9216;
                pbegin(kProfProj, kProfBucketGdp);
                proj(b.gdp_wq, norm_, qraw_, kH, 3072, T);
                proj(b.gdp_wk, norm_, kraw_, kH, 9216, T);
                proj(b.gdp_wv, norm_, vraw_, kH, 4608, T);
                proj(b.gdp_wo_gate, norm_, gdp_gate_, kH, 1536, T);
                proj(b.gdp_wdecay, norm_, decay_, kH, 24, T);
                proj(b.gdp_wbeta, norm_, beta_, kH, 72, T);
                pend();
                pbegin(kProfGdp, kProfBucketGdp);
                for (int t = 0; t < T; ++t) {
                    conv4_silu(qraw_ + (size_t) t * 3072, qhist, b.gdp_qconv, 3072, qconv_ + (size_t) t * 3072, stream_);
                    conv4_silu(kraw_ + (size_t) t * 9216, khist, b.gdp_kconv, 9216, kconv_ + (size_t) t * 9216, stream_);
                    conv4_silu(vraw_ + (size_t) t * 4608, vhist, b.gdp_vconv, 4608, vconv_ + (size_t) t * 4608, stream_);
                    gdp_recurrence(qconv_ + (size_t) t * 3072, kconv_ + (size_t) t * 9216, vconv_ + (size_t) t * 4608,
                                   decay_ + (size_t) t * 24, beta_ + (size_t) t * 72, b.gdp_alog, b.gdp_dtbias, kGdpHeads,
                                   kGdpK, kGdpV, kHouse, state, gdp_raw_ + (size_t) t * 1536, stream_);
                    rmsnorm_gated_groups(gdp_raw_ + (size_t) t * 1536, gdp_gate_ + (size_t) t * 1536, b.gdp_onorm, kGdpHeads,
                                         kGdpV, kEps, gdp_gated_ + (size_t) t * 1536, stream_);
                    if (save_state_rows && t < T - 1) {
                        const int slot = state_slot_after_row(t);
                        const size_t gdp_layer = (size_t) kGdpHeads * kGdpV * kGdpK;
                        const size_t conv_layer = (size_t) 3 * kConvCh;
                        const size_t gi = (size_t) b.gdp_index;
                        if (cudaMemcpyAsync(gdp_slots_ + (size_t) slot * gdp_total_floats() + gi * gdp_layer,
                                            gdp_state_ + gi * gdp_layer, gdp_layer * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                            cudaMemcpyAsync(conv_slots_ + (size_t) slot * conv_total_floats() + gi * conv_layer,
                                            conv_state_ + gi * conv_layer, conv_layer * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                            return false;
                    }
                }
                pend();
                pbegin(kProfProj, kProfBucketGdp);
                proj(b.gdp_wo, gdp_gated_, update_, 1536, kH, T);
                pend();
            } else {
                const int si = b.sparse_index;
                uint16_t* kc = nullptr;
                uint16_t* vc = nullptr;
                uint16_t* ikc = nullptr;
                uint8_t* kv8 = nullptr;
                uint8_t* ik8 = nullptr;
                if (kv_fp8_) {
                    kv8 = kv_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kKvRowBytes;
                    ik8 = ik_cache_fp8_ + (size_t) si * (size_t) max_ctx_ * f8::kIndexerRowBytes;
                } else {
                    kc = kv_cache_ + (size_t) si * max_ctx_ * kSparseHeadDim * 2;
                    vc = kc + (size_t) max_ctx_ * kSparseHeadDim;
                    ikc = ik_cache_ + (size_t) si * max_ctx_ * kIdxDim;
                }
                pbegin(kProfProj, kProfBucketSparse);
                proj(b.sa_wq, norm_, sa_q_, kH, 4096, T);
                proj(b.sa_wk, norm_, sa_k_, kH, 256, T);
                proj(b.sa_wv, norm_, sa_v_, kH, 256, T);
                pend();
                pbegin(kProfSparseAttn, kProfBucketSparse);
                for (int t = 0; t < T; ++t) {
                    if (kv_fp8_)
                        store_sparse_kv_fp8(kv8, (int) (pos + t), sa_k_ + (size_t) t * 256, sa_v_ + (size_t) t * 256,
                                            stream_);
                    else
                        store_sparse_kv(kc, vc, (int) (pos + t), sa_k_ + (size_t) t * 256, sa_v_ + (size_t) t * 256,
                                        kSparseHeadDim, stream_);
                    layernorm_vec(norm_ + (size_t) t * kH, b.idx_qin_w, b.idx_qin_b, kH, kIdxEps,
                                  idx_qin_ + (size_t) t * kH, stream_);
                }
                pend();
                pbegin(kProfProj, kProfBucketSparse);
                proj(b.idx_wqb, idx_qin_, idx_q_, kH, 512, T);
                proj(b.idx_wk, norm_, idx_kraw_, kH, 128, T);
                proj(b.idx_wproj, norm_, idx_w_, kH, 4, T);
                pend();
                pbegin(kProfIndexer, kProfBucketSparse);
                for (int t = 0; t < T; ++t) {
                    if (kv_fp8_) {
                        store_indexer_k_norm_fp8(idx_kraw_ + (size_t) t * 128, b.idx_kn_w, b.idx_kn_b, kIdxEps,
                                                 f8::kIndexerAmaxFloor,
                                                 ik8 + (size_t) (pos + t) * f8::kIndexerRowBytes, stream_);
                        quantize_indexer_q_fp8(idx_q_ + (size_t) t * 512, idx_w_ + (size_t) t * 4, 1, kIdxHeads,
                                               kIdxScale, f8::kIndexerAmaxFloor, idx_q8_ + (size_t) t * 512,
                                               idx_w8_ + (size_t) t * 4, stream_);
                    } else {
                        layernorm_vec(idx_kraw_ + (size_t) t * 128, b.idx_kn_w, b.idx_kn_b, kIdxDim, kIdxEps,
                                      idx_k_ + (size_t) t * 128, stream_);
                        store_indexer_k(ikc, (int) (pos + t), idx_k_ + (size_t) t * 128, kIdxDim, stream_);
                    }
                }
                pend();
                // Score/top-k in chunks of kScoreRows against the row's own causal cache length; attention is per row.
                for (int r0 = 0; r0 < T; r0 += kScoreRows) {
                    const int C = std::min(kScoreRows, T - r0);
                    pbegin(kProfIndexer, kProfBucketSparse);
                    for (int c = 0; c < C; ++c) {
                        const int t = r0 + c;
                        if (kv_fp8_)
                            indexer_scores_fp8(idx_q8_ + (size_t) t * 512, idx_w8_ + (size_t) t * 4, ik8,
                                               (int) (pos + t) + 1, kIdxHeads, kIdxDim,
                                               scores_ + (size_t) c * max_ctx_, stream_);
                        else
                            indexer_scores(idx_q_ + (size_t) t * 512, idx_w_ + (size_t) t * 4, kIdxScale, ikc,
                                           (int) (pos + t) + 1, kIdxHeads, kIdxDim,
                                           scores_ + (size_t) c * max_ctx_, stream_);
                    }
                    indexer_topk(scores_, C, max_ctx_, (int) pos + r0 + 1, 1, kSparseTopK, idx_dev_, stream_);
                    pend();
                    pbegin(kProfSparseAttn, kProfBucketSparse);
                    for (int c = 0; c < C; ++c) {
                        const int t = r0 + c;
                        const int nk = std::min(kSparseTopK, (int) pos + t + 1);
                        if (kv_fp8_)
                            sparse_attn_fp8(sa_q_ + (size_t) t * 4096, kv8, idx_dev_ + (size_t) c * kSparseTopK, nk,
                                            kSparseHeads, 1.0f / 16.0f, sa_attn_ + (size_t) t * 4096, stream_);
                        else
                            sparse_attn(sa_q_ + (size_t) t * 4096, kc, vc, idx_dev_ + (size_t) c * kSparseTopK, nk,
                                        kSparseHeads, kSparseHeadDim, 1.0f / 16.0f, sa_attn_ + (size_t) t * 4096, stream_);
                    }
                    pend();
                }
                pbegin(kProfProj, kProfBucketSparse);
                proj(b.sa_wo, sa_attn_, update_, 4096, kH, T);
                pend();
            }
            pbegin(kProfWide, attn_bucket);
            for (int t = 0; t < T; ++t)
                wide_write(streams_ + (size_t) t * 3 * kH, update_ + (size_t) t * kH, b.attn_write, b.attn_ret, kH,
                           kMaxForget, stream_);
            pend();
            if (b.ffn_kind != 0) {
                pbegin(kProfWide, ffn_bucket);
                for (int t = 0; t < T; ++t)
                    wide_read_rms(streams_ + (size_t) t * 3 * kH, b.ffn_read, b.ffn_norm, kH, kEps,
                                  ffn_in_ + (size_t) t * kH, stream_);
                pend();
                if (b.ffn_kind == 1) {
                    pbegin(kProfProj, kProfBucketDense);
                    proj(b.dense_w1, ffn_in_, a_, kH, kDenseHidden, T);
                    clamped_relu2(a_, T * kDenseHidden, b_, stream_);
                    proj(b.dense_w2, b_, ffn_out_, kDenseHidden, kH, T);
                    pend();
                    pbegin(kProfWide, kProfBucketDense);
                    for (int t = 0; t < T; ++t)
                        wide_write(streams_ + (size_t) t * 3 * kH, ffn_out_ + (size_t) t * kH, b.ffn_write, b.ffn_ret, kH,
                                   kMaxForget, stream_);
                    pend();
                } else {
                    pbegin(kProfProj, kProfBucketMoe);
                    proj(b.moe_shared_w1, ffn_in_, a_, kH, kMoeHidden, T);
                    clamped_relu2(a_, T * kMoeHidden, b_, stream_);
                    proj(b.moe_shared_w2, b_, shared_out_, kMoeHidden, kH, T);
                    pend();
                    const auto tr = std::chrono::steady_clock::now();
                    if (cudaEventSynchronize(router_event_) != cudaSuccess) return false;
                    const double rwait = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                    timing_router_sync_ms_ += rwait;
                    if (profile_) profiler_.add_router_wait(rwait);
                    const int layer = b.moe_index;
                    pbegin(kProfMoe, kProfBucketMoe);
                    if (use_grouped_moe(slots_per_layer_, T)) {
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
                    for (int t = 0; t < T; ++t)
                        rmsnorm_vec(moe_latent_out_ + (size_t) t * kMoeLatent, b.moe_rnorm, kMoeLatent, kEps,
                                    latent_ + (size_t) t * kMoeLatent, stream_);
                    proj(b.moe_up, latent_, routed_up_, kMoeLatent, kH, T);
                    pend();
                    pbegin(kProfWide, kProfBucketMoe);
                    hk::add_inplace(shared_out_, routed_up_, (int64_t) T * kH, stream_);
                    for (int t = 0; t < T; ++t)
                        wide_write(streams_ + (size_t) t * 3 * kH, shared_out_ + (size_t) t * kH, b.ffn_write, b.ffn_ret,
                                   kH, kMaxForget, stream_);
                    pend();
                }
            }
        }
        if (need_logits || need_hidden) {
            pbegin(kProfWide, kProfBucketHead);
            for (int t = 0; t < T; ++t)
                wide_readout_rms(streams_ + (size_t) t * 3 * kH, m.final_read, m.final_norm, kH, kEps,
                                 hid_ + (size_t) t * kH, stream_);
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
    int prefill_rows_ = kMinPrefillRows;
    int spec_ = 0;
    bool draft_ = false;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> owned_, pinned_;
    uint16_t* streams_ = nullptr;
    float *emb_ = nullptr, *norm_ = nullptr, *shortcut_ = nullptr, *ffn_in_ = nullptr, *update_ = nullptr, *ffn_out_ = nullptr,
          *routed_up_ = nullptr, *shared_out_ = nullptr, *hid_ = nullptr, *tail_ = nullptr;
    float *a_ = nullptr, *b_ = nullptr, *moe_latent_in_ = nullptr, *moe_latent_out_ = nullptr, *latent_ = nullptr,
          *expert_h_ = nullptr, *router_logits_ = nullptr;
    float* expert_partials_ = nullptr;
    float* group_h_ = nullptr;
    int32_t* group_rows_dev_ = nullptr;
    int32_t* group_entries_dev_ = nullptr;
    uint64_t* group_blob_dev_ = nullptr;
    int32_t* group_rows_host_ = nullptr;
    int32_t* group_entries_host_ = nullptr;
    uint64_t* group_blob_host_ = nullptr;
    float *qraw_ = nullptr, *kraw_ = nullptr, *vraw_ = nullptr, *qconv_ = nullptr, *kconv_ = nullptr, *vconv_ = nullptr;
    float *gdp_gate_ = nullptr, *gdp_raw_ = nullptr, *gdp_gated_ = nullptr, *decay_ = nullptr, *beta_ = nullptr;
    float *sa_q_ = nullptr, *sa_k_ = nullptr, *sa_v_ = nullptr, *sa_attn_ = nullptr;
    float *idx_qin_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr, *idx_k_ = nullptr, *idx_w_ = nullptr;
    float* logits_ = nullptr;
    float* scores_ = nullptr;
    int32_t* idx_dev_ = nullptr;
    int32_t* router_ids_dev_ = nullptr;
    int32_t* router_ids_host_ = nullptr;
    cudaEvent_t router_event_ = nullptr;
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
    // --transfer-overlap state (branches/halo-mistral/TRANSFER-OVERLAP.md). Declaration order matches the
    // constructor's initializer order.
    bool transfer_overlap_ = false;
    cudaStream_t copy_stream_ = nullptr;
    uint8_t* stage_blobs_host_ = nullptr;  // pinned staging: one bank of blobs, the plan's one copy per miss
    cudaEvent_t bank_ready_[kTransferBanks] = {};  // uploads for the bank finished on the copy stream
    cudaEvent_t bank_done_[kTransferBanks] = {};   // the bank's kernels consumed it on the compute stream
    cudaEvent_t resident_ready_ = nullptr;         // resident admission copies finished on the copy stream
    int64_t transfer_chunks_ = 0;                  // grouped chunks issued (the extra-launches counter)
    int64_t staged_uploads_ = 0;                   // staged scratch uploads
    int64_t staged_bytes_ = 0;                     // staged upload bytes
    std::vector<int> scratch_bank_;                // scratch slot -> bank holding its bytes, -1 when unused
    int64_t scratch_uploads_ = 0;                  // scratch uploads with the persistent slot cache (LAYERWISE-PREFILL.md)
    int64_t scratch_bytes_ = 0;                    // scratch upload bytes with the persistent slot cache
    int64_t scratch_rebinds_ = 0;                  // cross-chunk slot rebinds (each waits its consumed event)
    bool tc_enabled_ = false;
    bool tc_bf16_flag_set_ = false;
    cublasHandle_t tc_handle_ = nullptr;
    void* tc_workspace_ = nullptr;
    uint16_t* tc_x16_ = nullptr;
    uint16_t* tc_weight16_ = nullptr;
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
    uint8_t* expert_cache_ = nullptr;
    int slots_per_layer_ = 0;
    uint64_t* expert_ptrs_dev_ = nullptr;
    uint64_t* host_ptrs_ = nullptr;
    std::vector<int32_t> slot_expert_, expert_slot_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<uint64_t> expert_heat_;
    uint64_t use_clock_ = 0;
    int64_t hits_ = 0, lookups_ = 0;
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
    float *mtp_chain0_ = nullptr, *mtp_chain1_ = nullptr, *mtp_hid_out_ = nullptr, *mtp_final_pre_ = nullptr;
    float *mtp_idx_qin_ = nullptr, *mtp_idx_q_ = nullptr, *mtp_idx_kraw_ = nullptr, *mtp_idx_k_ = nullptr, *mtp_idx_w_ = nullptr;
    float *mtp_a_ = nullptr, *mtp_b_ = nullptr, *mtp_latent_in_ = nullptr, *mtp_expert_out_ = nullptr, *mtp_latent_ = nullptr;
    float* mtp_expert_h_ = nullptr;
    float* mtp_router_ = nullptr;
    float* mtp_logits_ = nullptr;
    float* mtp_lp_ = nullptr;
    float* mtp_lp_scratch_ = nullptr;
    int64_t pend_pos_ = -1;
    int pend_T_ = 0;
    int32_t pend_tokens_[kMaxRows]{};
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
    auto m = build_model(path, err);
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
        // The draft head may score only a token subset: the target verifies every draft with the full head, so the
        // subset changes no output, only the cost of a draft step and its acceptance.  The leading rows are all special
        // tokens (0..999) and the low Tekken ranks, the common subwords; rows are token ids in order for this range.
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
        m->draft_head = head;
        m->draft_map = map;
        m->draft_rows = (int64_t) ids.size();
        halo::log::info("halo mistral5", "draft head: %lld rows of %d (%.1f MiB)",
                        (long long) ids.size(), kH, (double) bytes / 1048576.0);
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
        if (!m->vision->open(range, e)) {
            err = "mistral5: " + e;
            return nullptr;
        }
        halo::log::info("halo mistral5", "vision encoder ready: Pixtral %d layers, %d hidden, BF16 mapped from the pack",
                        30, 2048);
    }
    return m;
}

std::unique_ptr<model::ModelSession> make_session(std::shared_ptr<Model> model, int64_t max_context, int spec, bool draft,
                                                  bool kv_fp8, bool transfer_overlap, std::string& err) {
    const int64_t ctx = max_context > 0 ? max_context : 8192;
    auto s = std::make_unique<Session>(std::move(model), ctx, spec, draft, kv_fp8, transfer_overlap);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace halo::models::mistral5
