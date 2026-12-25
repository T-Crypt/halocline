// include/halo/prefill/moe_mmq.hpp - prompt-speed plan step 2b: the prompt path's experts through llama.cpp's MMQ
// kernels (ggml-cuda mmq.cuh, MIT): the weights stay quantized and the activations are rounded to q8_1, the
// products run on int8 tensor cores.  The dequantize-to-FP16 + cuBLAS path wrote ~10 MB of FP16 per expert and
// multiplied in FP16; this reads the ~1.4-2 MB expert once.  A group of experts is gathered into one buffer
// (`gather_*`, one launch per expert as its blob arrives) and multiplied in one launch per product.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::prefill::mmq {

/// This build has the MMQ path (the ggml sources were available to the build).
bool built();
/// MMQ covers this ggml type (the i-quants, Q2_0, NVFP4, the K-quants Q2_K to Q6_K, and Q5_0 / Q5_1 / Q8_0).
bool supported(int ggml_type);
/// `supported`, with at least one visible GPU and, on every visible GPU, a llama.cpp MMQ tile for this type and a
/// weight matrix of `w_rows` rows that fits the card's shared memory - the same test its tile choice makes, which
/// aborts the process ("J_best=0") when nothing fits.  false (said once per type) keeps that product on the non-MMQ
/// path.
bool fits(int ggml_type, int64_t w_rows);
/// Bytes of one expert's gate+up ([2*n_ff, n_embd]) or down ([n_embd, n_ff]) weights in `ggml_type`.
size_t matrix_bytes(int ggml_type, int64_t rows, int64_t cols);
/// A group buffer's slot for one expert's gate and up rows ([n_ff, n_embd] of `gate_type`, then of `up_type`):
/// matrix_bytes of the [2 n_ff, n_embd] matrix when the types agree; otherwise rounded up to whole blocks of both
/// types and 16 bytes, so the gate product and the up product each step from expert to expert in whole blocks.
size_t gu_slot_bytes(int gate_type, int up_type, int64_t n_ff, int64_t n_embd);
/// Bytes of `rows` activation rows of `cols` values quantized by `quantize` (each row padded to 512 values).
size_t q8_bytes(int64_t rows, int64_t cols);
/// Blocks per padded row written by `quantize` (`cols` rounded up to 512 values, one block per 128 values); a
/// buffer of R rows holds block k of row r at block k R + r.
int64_t q8_blocks(int64_t cols);

/// q8_1 activations for MMQ against weights of `ggml_type`: row i of the output is row ids[i] of x (or row i when
/// ids is null); `x` has `ld` floats per row (`ld >= cols`).  `cols` and `ld` are multiples of 4, `x` is 16-byte
/// aligned and `xq` is 4-byte aligned and has `q8_bytes(rows, cols)` bytes.
void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld, int64_t rows,
              void* stream);
/// Q8_1 scale/sum layout `quantize` writes for weights of `ggml_type` (0 D4, 1 DS4, 2 D2S6).
int q8_1_layout(int ggml_type);
/// Fused `clamped_relu2` (the model's BF16-rounded 16 tanh(v/16), clamped at 0, squared and BF16-rounded) and D4
/// q8_1 quantization: `xq` gets the bytes `quantize` writes for those `rows` rows of `cols` values (no row map)
/// without writing the activated rows.  For D4 weights (`q8_1_layout(ggml_type) == 0`) the bytes equal
/// `kernels::clamped_relu2` followed by `quantize`; returns false (nothing launched) for any other type or layout
/// (the caller applies clamped_relu2 then `quantize`).  `x` has `ld` floats per row (`ld >= cols`), `cols` and
/// `ld` are multiples of 4, `x` is 16-byte aligned, `xq` 4-byte aligned and has `q8_bytes(rows, cols)` bytes.
bool clamped_relu2_quantize(const float* x, void* xq, int ggml_type, int64_t cols, int64_t ld, int64_t rows,
                            void* stream);
/// q8_1 activations for unpadded MMQ rows (`cols` a positive multiple of 128), using the D4 scale layout: `xq` gets
/// `rows * (cols / 128)` blocks, block k of row r at block k rows + r.  `x` is 16-byte aligned, `xq` 4-byte aligned.
void quantize_exact(const float* x, void* xq, int64_t cols, int64_t rows, void* stream);
/// `quantize_exact` from BF16 values on the device (`cols` a positive multiple of 128): same D4 block layout.  `x` is
/// 2-byte aligned, `xq` 4-byte aligned.
void quantize_bf16(const uint16_t* x, void* xq, int64_t cols, int64_t rows, void* stream);

/// Rows ids[0..rows) of `xq` (`src_rows` rows quantized for MMQ, `cols` values each) into `dst` as `rows` rows: the same
/// bytes `quantize` writes when given those ids.
void gather_q8(const void* xq, int64_t src_rows, const int32_t* ids, void* dst, int64_t rows, int64_t cols, void* stream);

/// One launch over n experts whose weights lie `expert_bytes` apart from `w`: for expert e, the activation rows
/// [bounds[e], bounds[e+1]) of `xq` (bounds on the device, n+1 entries) times its [w_rows, w_cols] matrix into
/// dst rows of the same indices (`ld_dst` floats apart, via `ids`: dst row = ids[row], an identity table works).
/// `total_rows`: the rows of xq; `max_rows`: the most rows one expert has (the launch grid).
struct Product {
    const void* w = nullptr;
    int type = -1;
    int64_t w_rows = 0, w_cols = 0;
    size_t expert_bytes = 0;
    int n = 0;
    const void* xq = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    int64_t total_rows = 0, max_rows = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    /// The rows MMQ sizes its tile against (it takes its smallest tile of at least this many); 0: max_rows.
    int64_t opt_rows = 0;
};

/// Readies on the current device every tile `Context::run` may launch for weights of `ggml_type` with `w_rows` rows (its
/// kernels loaded, their shared memory limit raised): done at a tile's first launch, that waits for the copies queued on
/// the card.
void load(int ggml_type, int64_t w_rows);

/// The launch context (llama.cpp's MMQ keeps a small scratch pool for its stream-k fixup).  One per prompt path.
class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    void run(const Product& p, void* stream);

private:
    void* ctx_ = nullptr;
};

/// A GGUF-native expert (gate at `gate`, up at `up`, down at `down`, each its GGUF rows) into a group buffer's
/// slot: gate rows then up rows at `gu_dst`, down at `d_dst`.  `tail` (NVFP4: the blob's 16-byte FP32 scale tail
/// {s_gate, s_up, s_down, 0}) is copied to `tail_dst` when both are given.  `gate_bytes` of gate rows; `up_bytes` of
/// up rows (0: as many as the gate's).
void gather_native(const void* gate, const void* up, size_t gate_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream, const void* tail = nullptr, void* tail_dst = nullptr,
                   size_t up_bytes = 0);
/// gather_native for an MMQ group's experts [first, n) in ONE launch: expert q's blob (`blob[q]`; gate at +0, up at
/// +up_off, down at +down_off) to gu_dst + q * gu_stride and d_dst + q * d_stride - the same bytes as one gather_native
/// each.  Every pointer, offset and size 16-byte aligned (false otherwise: nothing launched, gather one at a time).
/// With `tail_dst`, expert q's 16-byte scale tail (at +tail_off in its blob) goes to tail_dst + 16 q.
constexpr int kGatherGroupMax = 16;
struct GatherGroup {
    const uint8_t* blob[kGatherGroupMax] = {};
    int first = 0, n = 0;
};
bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gate_bytes, size_t down_off, size_t d_bytes,
                         void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride, void* stream,
                         size_t tail_off = 0, void* tail_dst = nullptr, size_t up_bytes = 0);

/// A bounded batch of native expert blobs at scattered addresses for one MMQ batch: `src[i]` is expert i's blob,
/// `rows[i]` its routed row count and `bounds` the prefix sums ([0] = 0) over those rows.
struct BlobGroup {
    static constexpr int kMax = 16;
    const uint8_t* src[kMax] = {};
    int32_t rows[kMax] = {};        // per-expert row count for bounds
    int32_t bounds[kMax + 1] = {};  // [0]=0, prefix sums of rows
    int n = 0;
};
constexpr int kBlobGroupMax = BlobGroup::kMax;
/// Copies each src[i] blob (`blob_bytes`) to dst + i * dst_stride in 16-byte copies and the group's n + 1 prefix-sum
/// bounds to bounds_dst.  Returns false (nothing launched) when n < 1 or n > kMax, dst or bounds_dst is null, a
/// src pointer is null, blob_bytes is zero or not 16-byte aligned, dst_stride < blob_bytes or not 16-byte aligned,
/// dst or a src pointer is not 16-byte aligned, bounds_dst is not 4-byte aligned, a row is negative, or the prefix
/// sums do not fit int32.  Enqueues on stream without a host synchronisation.
bool copy_blob_group(const BlobGroup& group, size_t blob_bytes, void* dst, size_t dst_stride, void* bounds_dst,
                     void* stream);
/// A the engine-pack Q2_0 expert blob (codes and fp16 scales in separate planes, gate/up rows interleaved) into GGUF
/// Q2_0 blocks: gate/up [1280, 2560] at `gu_dst` (rows stay interleaved), down [2560, 640] at `d_dst`.  Same values.
void gather_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream);

/// h[r, k] = silu(gate) * up of GU rows [2 n_ff wide]: interleaved (gate 2k, up 2k+1: the the engine pack) or split
/// (gate k, up n_ff + k: GGUF).  FP32 out (the down product's quantizer reads floats).  NVFP4: `tail` holds the
/// group's {s_gate, s_up, s_down, 0} per expert and `bounds` its n + 1 row bounds (relative to these rows); then
/// h = silu(s_gate g) * (s_up u) * s_down, so the down product's output carries s_down (q8_1 keeps an fp32 scale
/// per 32 values, so the scaled H rounds to the same codes up to fp32 rounding of that scale).
void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream,
            const float* tail = nullptr, const int32_t* bounds = nullptr, int n = 0);

/// dst[i] = i for i < n (the identity row map MMQ's MoE mode writes through).
void iota(int32_t* dst, int64_t n, void* stream);

}  // namespace halo::prefill::mmq
