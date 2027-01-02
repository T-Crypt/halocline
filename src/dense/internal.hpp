// src/dense/internal.hpp - the dense stack's model, session state and forward passes (see halo/dense/model.hpp).
#pragma once

#include "halo/dense/model.hpp"
#include "halo/dense/profile.hpp"
#include "halo/kernels/window_gemm.hpp"
#include "halo/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace halo::vision {
class Mmproj;
class CpuEncoder;
class CudaEncoder;
}

namespace halo::dense {

class WindowProfile;

constexpr int kWindow = 16;       // rows one session's decode window holds
static_assert(kProfileWidths == kWindow, "the profile's table covers every decode window width");
constexpr int kBatch = 16;        // rows a batch window (several sessions' windows) holds
constexpr int kNarrow = 8;        // the narrower MMQ tile for windows of up to 8 rows
constexpr int kDraftQ = 20;       // candidates a block drafter's position keeps at most (its selector's top_k)
constexpr int64_t kDraftVocab = 131072;   // vocabulary rows the block drafter's head scores (a multiple of 128)
constexpr int kChunk = 4096;      // tokens a prompt chunk reads at once
constexpr int kAttnSplits = 3;    // key splits the prompt attention may use: the most its plan picks for a full chunk
constexpr int kTypeF8 = 44;       // F8_E4M3 projections (Linear::type)
constexpr int kTypeQ8P = 108;     // Q8_0 in planes (window_gemm Format::Q8), made at load for the decode window
constexpr int kTypeNvfp4Planes = 45;   // NVFP4_PLANES matrices (Linear::type, nvfp4_planes.hpp)

/// Device buffers carved from one allocation.
class Arena {
public:
    ~Arena();
    bool reserve(size_t bytes);
    template <class T> T* take(size_t n) { return static_cast<T*>(take_bytes(n * sizeof(T))); }
    void* take_bytes(size_t n);
    void rewind(size_t mark) { used_ = mark; }
    size_t mark() const { return used_; }
    size_t size() const { return size_; }
    void* base() const { return base_; }
private:
    uint8_t* base_ = nullptr;
    size_t size_ = 0, used_ = 0;
};

/// A batch window's device table: per window row its GDN segment, where its GDN rows go in its session, per segment its
/// first cell.
struct BatchTable {
    kernels::SegRow first[kBatch];   // per segment its first row's entry, and where its GDN rows go
    kernels::SegDst sdst[kBatch];
    int32_t pos0[kBatch];
};

/// The decode window's scratch (kBatch rows).
struct WindowScratch {
    uint16_t* x = nullptr;                       // the residual rows, BF16 (every add in fp32, rounded once)
    float *xn = nullptr, *tmp = nullptr;
    void* xq = nullptr;                          // the window gemm's activations (bf16 rows)
    void* hq = nullptr;                          // the down product's (SwiGLU's bf16 rows)
    void* x8 = nullptr;                          // MMQ's (q8_1 rows)
    kernels::wgemm::Workspace w8;                // the window gemm's split-K sums
    float* dacc = nullptr;                       // a batch window's block drafter features, packed
    float *z = nullptr;
    float *qfull = nullptr, *k = nullptr, *v = nullptr, *qo = nullptr, *ao = nullptr, *ag = nullptr;
    float *g = nullptr, *u = nullptr, *h = nullptr;
    float* attn = nullptr;                       // gqa_decode_attn's partial sums
    int32_t *tok = nullptr, *pos = nullptr;      // the window's tokens and [row][3] positions (device)
    float* cat = nullptr;                        // the drafter's [embedding | hidden] rows
    float *lp = nullptr, *lp_scratch = nullptr;  // the drafter's picks (row_logprobs rows) and their scratch
    float *y = nullptr, *hl = nullptr;           // the GDN output rows; the drafter's head rows
    int32_t *iota = nullptr, *bounds = nullptr;  // the products' row map and the window's rows
    int32_t* pos0 = nullptr;                     // the window's first cell (device), read by its attention
    // a batch window's: the packed GDN rows of the layer in hand (before they go to each session), its table
    float* rq = nullptr;
    float* gab = nullptr;                        // its GDN gates (dec_gdn_gates): alpha [rows][h_v], then beta
    BatchTable* btab = nullptr;
    // the block drafter's: its rows' q, k, v, attention and convolution coefficients, the selector's projection
    float *bq = nullptr, *bk = nullptr, *bv = nullptr, *bqo = nullptr, *bao = nullptr, *dyn = nullptr, *bh = nullptr;
    float *battn = nullptr, *blp = nullptr, *bsel = nullptr;
    int32_t* bpos = nullptr;
};

/// The prompt chunk's scratch (kChunk rows), its mixer and FFN buffers sharing memory.
struct ChunkScratch {
    float *x = nullptr, *xn = nullptr, *tmp = nullptr;
    void* xq = nullptr;                           // MMQ activations
    // what chunk_act last readied in xq: its source rows, their width and the weight type (gemm readies them again for a
    // matrix of another type: a GGUF pack mixes types among the products of one input, and MMQ's q8_1 layout is per type)
    const float* xq_src = nullptr;
    int64_t xq_cols = 0;
    int xq_type = -1;
    float *qkv = nullptr, *z = nullptr, *hc = nullptr, *gate = nullptr, *beta = nullptr, *ab = nullptr;
    float *y = nullptr, *yn = nullptr;
    void* work = nullptr;
    float *qfull = nullptr, *k = nullptr, *v = nullptr, *qo = nullptr, *ao = nullptr, *ag = nullptr;
    float* attn_split = nullptr;                  // gqa_prompt_attn's key-split scratch (kAttnSplits splits)
    float *g = nullptr, *u = nullptr, *h = nullptr;
    float *hn = nullptr, *cat = nullptr;          // the drafter's history: main's normed rows, its input rows
    float* dacc = nullptr;                        // the block drafter's projected features of the chunk's rows
    void* a4 = nullptr;                           // the FP4 activations (fp4_dense), their token scales
    float* gs = nullptr;
    float* hmax = nullptr;                        // each row's largest |H| (the SwiGLU product's), for its FP4 rounding
    int32_t *tok = nullptr, *pos = nullptr, *iota = nullptr, *bounds = nullptr;
};

struct SessionState;

class Model {
public:
    Geometry g;
    Weights w;
    Options o;
    ScratchPaths paths;          // which optional scratch paths the pack's tensors run (window_bytes, chunk_bytes)
    Arena dec_arena, pre_arena;
    WindowScratch ws;
    ChunkScratch cs;
    bool chunk_ready = false;
    // K/V streaming: the VRAM copy of one attention layer's far cells a prompt chunk reads (at = the resident cells; at
    // INT64_MAX without streaming), filled on stage_side from stage_free (the stage's last reader done) to stage_ready
    kernels::KvFar stage;
    cudaStream_t stage_side = nullptr;
    cudaEvent_t stage_free = nullptr, stage_ready = nullptr;
    std::unique_ptr<prefill::mmq::Context> mmq;
    int n_gdn = 0, n_attn = 0;                   // the GDN and attention layers
    std::vector<int> gdn_index, attn_index;      // per layer: its index among the GDN or attention layers (-1)
    // the batch windows' graphs, one per composition (the sessions in the window and their rows), the least recently used out
    using BatchKey = std::vector<std::pair<const SessionState*, int>>;
    struct BatchGraph {
        BatchKey key;
        cudaGraphExec_t exec = nullptr;
        uint64_t used = 0;
    };
    static constexpr size_t kBatchGraphs = 64;
    std::vector<BatchGraph> batch_graphs;
    uint64_t batch_clock = 0;
    // a batch window's GDN gates run on gate_side beside the qkv/z product, from gate_fork to gate_join
    cudaStream_t gate_side = nullptr;
    cudaEvent_t gate_fork = nullptr, gate_join = nullptr;
    std::unique_ptr<vision::Mmproj> mmproj;
    std::unique_ptr<vision::CudaEncoder> encoder;
    // the CPU fallback (branch halo-cyber): when the card has no room for the encoder's arena, a picture is encoded on
    // the CPU with the same encoder halocline-vision runs for --vision cpu (bf16-rounded GEMM inputs, every hardware thread),
    // from its own mapping of the pack's projector, made on first use.
    std::unique_ptr<vision::Mmproj> cpu_mmproj;
    std::unique_ptr<vision::CpuEncoder> cpu_encoder;
    int64_t cpu_images = 0;                      // pictures that fell back, for the log
    BlockDrafter bd_dec;                         // the block drafter as decode windows run it (its products in Q8 planes)
    std::vector<void*> owned;                    // device buffers the model allocated (Q8 plane copies, a wider workspace)
    void* enc_arena = nullptr;
    size_t enc_bytes = 0;
    // the encoder borrowed pre_arena (the prompt workspace) for this picture: an encode runs alone on the engine thread,
    // and no prompt chunk leaves anything in pre_arena the next one reads but the token iota, which vision_detach
    // writes again (the MTP row a chunk carries goes through the session's tail, forward.cpp)
    bool enc_lent = false;
    int64_t lent_images = 0;                     // pictures encoded in the borrowed workspace, for the log
    ~Model();
    bool ensure_chunk(std::string& err);
    /// llama.cpp's MMQ readied for every product of the model (its kernels loaded for each format and height).
    bool ready_products(std::string& err);
    /// The image encoder placed in device memory for pictures of up to `tokens` merged tokens: in the prompt
    /// workspace when it is large enough (no memory of its own), else in an arena of its own.
    bool vision_attach(int tokens, std::string& err);
    /// Its memory goes back: a borrowed workspace is handed back to the prompt chunks, an own arena is freed.
    void vision_detach();
    /// The CPU encoder ready (opened on first use). False with `err` when the projector cannot be read.
    bool vision_cpu_ready(std::string& err);
};

/// One conversation's device state.
struct SessionState {
    cudaStream_t stream = nullptr;
    cudaStream_t side = nullptr;                  // the GDN commit, beside the block drafter
    cudaEvent_t fork = nullptr, join = nullptr;   // the commit's start (after the window) and end
    /// --profile's window table (null without the flag): the session's stamps go here, and its windows run uncaptured
    WindowProfile* prof = nullptr;
    Arena arena;
    float* gdn = nullptr;                        // per GDN layer: state [S][h_v][S], then conv history [C][3]
    // the other state buffer: a one-row window writes its state after the row there (alt_ready), and keeping the row
    // swaps the two instead of committing.  Every window graph reads the state where it was captured: wg[1] holds the
    // graphs captured while gdn was the second buffer
    float* gdn_alt = nullptr;
    float* gdn_first = nullptr;                  // the buffer gdn started as
    bool alt_ready = false;
    size_t gdn_floats = 0;                       // per layer
    std::vector<uint16_t*> kc, vc;               // per attention layer: [cell][n_kv][head_dim] fp16 (null with int8)
    std::vector<kernels::KvInt8> kq;             // per attention layer: the int8 cache ({} with fp16)
    std::vector<kernels::KvK8V4> k8v4;           // per attention layer: the K8V4 cache ({} with the other formats)
    std::vector<kernels::KvQ4> q4;               // per attention layer: the rotated 4-bit cache ({} with the others)
    // per attention layer, with K/V streaming: the cells from Options::kv_resident on, in page-locked host memory
    // (device-mapped); {} without.  kc/vc/kq then hold only the first kv_resident cells
    std::vector<kernels::KvFar> far_kv;
    void* far_host = nullptr;                    // page-locked mapped host fallback for the far cells (null on VRAM fallback)
    void* far_dev = nullptr;                     // VRAM fallback when the pinned host allocation was refused
    // the last window's rows per GDN layer, until its commit
    float *rec_qkv = nullptr, *rec_h = nullptr, *rec_gate = nullptr, *rec_beta = nullptr;
    int32_t* n_keep = nullptr;                   // device
    float* logits = nullptr;                     // [kWindow][n_vocab]
    int32_t* picks = nullptr;                    // device [kWindow]
    int64_t rope_delta = 0;                      // rope position - cell index for the next text token
    cudaGraphExec_t wg[2][kWindow + 1] = {};     // the decode window of T rows, captured once per T and state buffer
    // the drafter (null without one): its KV, the last window's normed hidden rows, and the row waiting for the
    // token after it (cell tail_cell, -1 none)
    uint16_t *mtp_kc = nullptr, *mtp_vc = nullptr;
    kernels::KvInt8 mtp_kq;                      // its int8 cache instead (Options::mtp_format Int8), kc/vc null then
    int64_t mtp_cap = 0;                         // cells its cache holds when the window keeps it in a ring (0: the context's)
    float *hid = nullptr, *tail = nullptr, *chain = nullptr;   // chain: [2][n_embd]
    float *dlogits = nullptr, *lp = nullptr;     // the drafter's head row and its picks [kWindow][kLogprobStride]
    int32_t* win_tok = nullptr;                  // the last window's tokens (device)
    int32_t* dpick = nullptr;                    // one device zero: the row_logprobs pick of a subset head (its value is unused)
    int64_t tail_cell = -1;
    // the block drafter: its context K/V per layer (cyclic, dctx_cap cells), the last window's projected features,
    // its picks and their confidence, and the proposal each pick came from ([kWindow][top_k] candidates and their q)
    std::vector<uint16_t*> dk, dv;
    int64_t dctx_cap = 0, dctx_from = 0;         // cells; the first position its context holds
    float* dacc = nullptr;
    int32_t* dids = nullptr;
    float* dconf = nullptr;
    int32_t* dq_ids = nullptr;
    float* dq_p = nullptr;
    // how the block drafter picks (temperature 0: its best candidates; above, drawn), set by the request's sampling
    float dtemp = 0.0f;
    uint64_t dseed = 0;
};

/// One session's device state for model `m` (its layers' cells and recurrent state, the logits, the picks and the drafter's
/// state), on the current device; free_state releases it there.
bool init_state(Model& m, SessionState& st, std::string& err);
void free_state(SessionState& st);

/// Whether the session runs the MTP drafter (its cache is fp16 or int8: either pointer set).
inline bool mtp_cache(const SessionState& st) { return st.mtp_kc != nullptr || st.mtp_kq.k != nullptr; }

/// Runs a decode window of T rows at cells pos..pos+T-1 (`pos3` [T][3] their rope positions); leaves the logits in
/// st.logits and the GDN rows for the commit.
bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err);
/// One window of S sessions as one batch: segment k is segs[k].T rows (tokens and pos3 [row][3] packed in segment order, at
/// most kWindow rows in all) at cells segs[k].pos.. of its session.  Each session is left as after its own forward_window
/// (logits, the GDN rows for its commit, the drafter's rows); runs on the first session's stream.
struct BatchSeg {
    SessionState* st = nullptr;
    int T = 0;
    int64_t pos = 0;
};
bool forward_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err);
bool forward_prompts(Model& m, std::span<const BatchSeg> parts, const int32_t* tokens, const int32_t* pos3, std::string& err);
/// Runs a prompt chunk; rows are token embeddings, or `rows` (fp32 [T][n_embd]) when given.  `pos3` [T][3].
bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err);
/// A prompt chunk in phases (forward_chunk runs them in turn).  chunk_start: the bounds (host [2], null: {0, T}) and
/// positions, then the input rows into the BF16 residual (token embeddings, or `rows`; neither: the caller places it).
void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds = nullptr);
/// Layers [l0, l1) of the chunk in m.cs; with `taps`, the block drafter's features of its target layers in the range
/// into cs.dacc (the first target layer's written, the later ones' added).  The last layer's rows are made in full when
/// something reads them (`read_last`, a drafter), else only its cells.
void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps,
                  bool read_last = false, std::span<const BatchSeg> parts = {});
/// The block drafter's feature projection j of the rows in cs.x into cs.dacc (j == 0 writes it, later ones add).
void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j);
/// After the last layer: the block drafter's context from cs.dacc, or the MTP history.
bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, cudaStream_t stream, std::string& err);
/// The block drafter's context cells at positions pos .. pos + n - 1 from n rows of features `dacc` (device).
void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos, cudaStream_t stream);

/// The commit of the last window's first n rows into the recurrent state.
void commit_window(Model& m, SessionState& st, int n, cudaStream_t s);

/// The block drafter's context from the last window's first n rows (st.dacc) at positions pos.. .
bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err);
/// The block drafter's pass after `anchor` at `pos`: its picks for slots 1 .. block-1 into st.dids / st.dconf.
/// The block is `width` rows (the drafter's block or wider, up to kWindow: one anchor, then mask tokens).
bool block_draft(Model& m, SessionState& st, int32_t anchor, int64_t pos, int width, std::string& err);
/// The same pass for S sessions at once (session k's block of widths[k] rows, at least the drafter's block, at most kBatch rows
/// in all), on `stream` (null: the first session's).
bool block_draft_batch(Model& m, SessionState* const* sts, const int32_t* anchors, const int64_t* pos, const int* widths, int S,
                       std::string& err, cudaStream_t stream = nullptr);

/// The drafter over n rows of (hidden, next token) pairs at cells c0..c0+n-1: `hid` device rows [n][n_embd] (main's
/// normed hidden, or the drafter's own output), `tok` device ids of the tokens after them.  Writes its KV; with
/// `out` (device [n][n_embd]) also its normed output rows and, for the last row, the head's pick and probability
/// into lp_row (row_logprobs layout, device).  n <= kWindow.
bool mtp_window(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out,
                float* lp_row, std::string& err);
/// Drafter history over the hidden and embedding rows of one prompt segment.
bool mtp_chunk(Model& m, SessionState& st, const float* hid, const float* emb, int n, int64_t c0,
               cudaStream_t stream, std::string& err);

}  // namespace halo::dense
