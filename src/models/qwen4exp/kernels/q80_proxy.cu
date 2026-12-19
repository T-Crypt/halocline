// src/models/qwen4exp/kernels/q80_proxy.cu - see include/halo/models/qwen4exp/kernels/q80_proxy.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose one-column Q8_0 x q8_1 dot the exact rows repeat.
#include "halo/models/qwen4exp/kernels/q80_proxy.hpp"
#include "halo/kernels/dp4a.hpp"
#include "halo/kernels/pdl.hpp"
#include "head_proxy.cuh"
#include "q80p.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include "halo/log.hpp"

namespace halo::kernels {
namespace {

constexpr int WARP = 32;
// KB: blocks of 32 per row (80 at n_in 2560, 64 at 2048); a row's bytes, the 2-bit copy's uint4 per row
template <int KB> constexpr size_t RB = q80p::Lay<KB>::kRowBytes;
template <int KB> constexpr int NW4 = KB / 2;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// ---- the 2-bit copy

// One thread per 32-weight group: the group's Q8_0 values fitted into the copy (head_proxy.cuh).
template <int KB>
__global__ void q80_proxy_pack_kernel(const uint8_t* __restrict__ q8, int64_t row0, int64_t n,
                                      uint4* __restrict__ wq, uint16_t* __restrict__ sc,
                                      const int32_t* __restrict__ rows) {
    constexpr int BPR = KB;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * BPR) return;
    const int64_t row = row0 + i / BPR;
    const int g = (int) (i % BPR);
    const int64_t wr = rows != nullptr ? (int64_t) rows[row] : row;
    if (wr < 0) return;
    int8_t q[32];
    float d;
    q80p::block_codes<KB>(q8 + (size_t) wr * RB<KB>, g, q, d);
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = d * (float) q[l];
    px::pack_group<true, NW4<KB>>(w, row, g, wq, sc);
}

// ---- one row by one warp, in native_mmvq's order

// native_mmvq's one-column Q8_0 kernel runs a row on four warps: thread tid takes blocks kbx = tid / 4, += 32, words
// kqs = 2 (tid % 4), kqs + 1.  Lane L stands for its threads L, L + 32, L + 64, L + 96 (virtual threads 0..3: three
// blocks for 0 and 1, two for 2 and 3); their sums are added in the cross-warp order before the same xor tree.  The
// rows are the head's bit planes (q80p.cuh), read back to the Q8_0 codes.  A row of 64 blocks (n_in 2048): two blocks
// per virtual thread.  Ex<KB>: a lane's chunks, virtual thread by virtual thread, blocks ascending within one.
template <int KB> struct Ex;
template <> struct Ex<80> { static constexpr int kNch = 10; };
template <> struct Ex<64> { static constexpr int kNch = 8; };
template <int KB>
__device__ __forceinline__ int q80_kb(int lane, int c) {
    if constexpr (KB == 80) {
        constexpr int off[10] = {0, 32, 64, 8, 40, 72, 16, 48, 24, 56};
        return lane / 4 + off[c];
    } else {
        constexpr int off[8] = {0, 32, 8, 40, 16, 48, 24, 56};
        return lane / 4 + off[c];
    }
}
template <int KB>
__device__ __forceinline__ void q80_row_load(const uint8_t* __restrict__ w, int lane, q80p::Quarter (&r)[Ex<KB>::kNch]) {
#pragma unroll
    for (int c = 0; c < Ex<KB>::kNch; ++c) r[c] = q80p::load_quarter<true, KB>(w, q80_kb<KB>(lane, c), lane % 4);
}
// xe: per q8_1 block b and word pair p (0..3), {q[2p], q[2p + 1], the block's scale as float}
template <int KB>
__device__ __forceinline__ float q80_row_dot(const q80p::Quarter (&r)[Ex<KB>::kNch], const int4* __restrict__ xe, int lane) {
    constexpr int kNch = Ex<KB>::kNch;
    constexpr int vt[10] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3};   // 64 blocks: c >> 1
    const int p = lane % 4;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < kNch; ++c) {
        const int4 e = xe[q80_kb<KB>(lane, c) * 4 + p];
        int v0, v1;
        q80p::codes(r[c].nib, r[c].top, r[c].low, p, v0, v1);
        int sumi = 0;
        sumi = DP4A(v0, e.x, sumi);
        sumi = DP4A(v1, e.y, sumi);
        s[KB == 80 ? vt[c] : c >> 1] += r[c].d * __int_as_float(e.z) * float(sumi);
    }
    float t = s[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += s[v];
    return warp_sum(t);
}

// The columns' activations into shared memory: per q8_1 block b and word pair p (0..3) {q[2p], q[2p + 1], scale}.
template <int KB>
__device__ __forceinline__ void load_xe(const Q81Block* __restrict__ x, int4* __restrict__ xe) {
    for (int i = threadIdx.x; i < KB * 4; i += blockDim.x) {
        const Q81Block* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
}

// One block: the rows near the best approximate score are scored exactly (a warp per row, two rows in flight), the
// exact best is the pick.  `by_map`: w is the whole head and row r is w's row map[r].
template <int KB>
__global__ void __launch_bounds__(512) q80_proxy_final_kernel(const uint8_t* __restrict__ w,
                                                              const Q81Block* __restrict__ x, int n_tiles,
                                                              const int32_t* __restrict__ map,
                                                              const float2* __restrict__ cand,
                                                              const float2* __restrict__ part, int* __restrict__ out_id,
                                                              float* __restrict__ out_prob, int by_map) {
    constexpr int kNch = Ex<KB>::kNch;
    __shared__ __align__(16) int4 xe[KB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    load_xe<KB>(x, xe);
    const int n = px::collect(f, n_tiles, map, cand, out_id, out_prob);
    if (n == 0) return;
    auto row_of = [&](int c) { const int r = f.list[c]; return w + (size_t) (by_map ? __ldg(map + r) : r) * RB<KB>; };
    q80p::Quarter cur[kNch], nxt[kNch];
    if (warp < n) q80_row_load<KB>(row_of(warp), lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) q80_row_load<KB>(row_of(c + 16), lane, nxt);
        const float y = q80_row_dot<KB>(cur, xe, lane);
        if (lane == 0) f.ex[c] = y;
#pragma unroll
        for (int k = 0; k < kNch; ++k) cur[k] = nxt[k];
    }
    __syncthreads();
    if (warp != 0) return;
    px::pick(f, n, n_tiles, map, part, out_id, out_prob);
}

// q80_proxy_final_kernel for drawn drafts: the same pick and probability, and the rescored rows with their exact
// scores to `list_rows` / `list_ex` (`*list_n` of them).
template <int KB>
__global__ void __launch_bounds__(512) q80_proxy_list_kernel(const uint8_t* __restrict__ w,
                                                             const Q81Block* __restrict__ x, int n_tiles,
                                                             const int32_t* __restrict__ map,
                                                             const float2* __restrict__ cand,
                                                             const float2* __restrict__ part, int* __restrict__ out_id,
                                                             float* __restrict__ out_prob, int by_map,
                                                             int32_t* __restrict__ list_rows,
                                                             float* __restrict__ list_ex, int32_t* __restrict__ list_n) {
    constexpr int kNch = Ex<KB>::kNch;
    __shared__ __align__(16) int4 xe[KB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    load_xe<KB>(x, xe);
    const int n = px::collect(f, n_tiles, map, cand, out_id, out_prob);
    if (n == 0) {
        if (tid == 0) *list_n = 0;
        return;
    }
    auto row_of = [&](int c) { const int r = f.list[c]; return w + (size_t) (by_map ? __ldg(map + r) : r) * RB<KB>; };
    q80p::Quarter cur[kNch], nxt[kNch];
    if (warp < n) q80_row_load<KB>(row_of(warp), lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) q80_row_load<KB>(row_of(c + 16), lane, nxt);
        const float y = q80_row_dot<KB>(cur, xe, lane);
        if (lane == 0) f.ex[c] = y;
#pragma unroll
        for (int k = 0; k < kNch; ++k) cur[k] = nxt[k];
    }
    __syncthreads();
    px::write_list(f, n, list_rows, list_ex, list_n);
    if (warp != 0) return;
    px::pick(f, n, n_tiles, map, part, out_id, out_prob);
}

// ---- every row of a subset through a row map

// A warp per row (the rescoring's arithmetic), row r read from head row rows[r]; a negative entry reads row 0.
constexpr int kRowWarps = 8;
template <int KB>
__global__ void __launch_bounds__(kRowWarps * WARP) q80_rows_kernel(const uint8_t* __restrict__ w,
                                                                     const int32_t* __restrict__ rows,
                                                                     const Q81Block* __restrict__ x,
                                                                     float* __restrict__ y, int n_out) {
    __shared__ __align__(16) int4 xe[KB * 4];
    const int lane = threadIdx.x & 31, r = (int) blockIdx.x * kRowWarps + (int) (threadIdx.x >> 5);
    pdl_wait();
    load_xe<KB>(x, xe);
    __syncthreads();
    if (r >= n_out) return;
    const int32_t id = rows[r];
    q80p::Quarter cur[Ex<KB>::kNch];
    q80_row_load<KB>(w + (size_t) (id < 0 ? 0 : id) * RB<KB>, lane, cur);
    const float v = q80_row_dot<KB>(cur, xe, lane);
    if (lane == 0) y[r] = v;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}


template <int KB>
void proxy_pack(const void* q80_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream,
                const int32_t* rows) {
    const int64_t total = n * KB;
    q80_proxy_pack_kernel<KB><<<(unsigned) ((total + 127) / 128), 128, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) q80_rows, row0, n, (uint4*) proxy, px::scales<NW4<KB>>(proxy, n_cap), rows);
}

template <int KB>
void proxy_top1(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                const int32_t* map, int* out_id, float* out_prob, void* scratch, void* stream, bool rows_by_map) {
    const int tiles = (int) px::tiles(n_rows);
    const uint4* wq = (const uint4*) proxy;
    const uint32_t* sc = (const uint32_t*) px::scales<NW4<KB>>(const_cast<void*>(proxy), n_cap);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_cap) * px::kPer;
    launch_pdl(px::score_kernel<NW4<KB>>, dim3((unsigned) tiles), dim3(128), 0, (cudaStream_t) stream, wq, sc,
               (const px::X81*) x_q8_1, n_rows, map, cand, part);
    launch_pdl(q80_proxy_final_kernel<KB>, dim3(1), dim3(512), 0, (cudaStream_t) stream, (const uint8_t*) q80_rows,
               (const Q81Block*) x_q8_1, tiles, map, (const float2*) cand, (const float2*) part, out_id, out_prob,
               rows_by_map ? 1 : 0);
}

template <int KB>
void proxy_list(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                const int32_t* map, int* out_id, float* out_prob, int32_t* list_rows, float* list_ex, int32_t* list_n,
                void* scratch, void* stream, bool rows_by_map) {
    const int tiles = (int) px::tiles(n_rows);
    const uint4* wq = (const uint4*) proxy;
    const uint32_t* sc = (const uint32_t*) px::scales<NW4<KB>>(const_cast<void*>(proxy), n_cap);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_cap) * px::kPer;
    launch_pdl(px::score_kernel<NW4<KB>>, dim3((unsigned) tiles), dim3(128), 0, (cudaStream_t) stream, wq, sc,
               (const px::X81*) x_q8_1, n_rows, map, cand, part);
    launch_pdl(q80_proxy_list_kernel<KB>, dim3(1), dim3(512), 0, (cudaStream_t) stream, (const uint8_t*) q80_rows,
               (const Q81Block*) x_q8_1, tiles, map, (const float2*) cand, (const float2*) part, out_id, out_prob,
               rows_by_map ? 1 : 0, list_rows, list_ex, list_n);
}

bool supported_n_in(int n_in) { return n_in == 80 * 32 || n_in == 64 * 32; }

}  // namespace

size_t q80_proxy_bytes(int64_t n_cap, int n_in) { return n_in == 64 * 32 ? px::bytes<32>(n_cap) : px::bytes<40>(n_cap); }

void q80_proxy_pack(const void* q80_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream,
                    const int32_t* rows, int n_in) {
    if (n <= 0) return;
    if (!supported_n_in(n_in)) {
        halo::log::error("halo", "q80_proxy_pack: unsupported n_in %d", n_in);
        std::exit(1);
    }
    if (n_in == 64 * 32) proxy_pack<64>(q80_rows, row0, n, proxy, n_cap, stream, rows);
    else proxy_pack<80>(q80_rows, row0, n, proxy, n_cap, stream, rows);
    check("q80_proxy_pack");
}

bool q80_proxy_top1(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, void* scratch, void* stream, bool rows_by_map,
                    int n_in) {
    if (n_rows <= 0 || n_rows > n_cap || !proxy || !q80_rows || !x_q8_1 || !map || !out_id || !out_prob || !scratch ||
        !supported_n_in(n_in))
        return false;
    if (n_in == 64 * 32) proxy_top1<64>(proxy, q80_rows, x_q8_1, n_rows, n_cap, map, out_id, out_prob, scratch, stream, rows_by_map);
    else proxy_top1<80>(proxy, q80_rows, x_q8_1, n_rows, n_cap, map, out_id, out_prob, scratch, stream, rows_by_map);
    check("q80_proxy_top1");
    return true;
}

bool q80_proxy_list(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, int32_t* list_rows, float* list_ex,
                    int32_t* list_n, void* scratch, void* stream, bool rows_by_map, int n_in) {
    if (n_rows <= 0 || n_rows > n_cap || !proxy || !q80_rows || !x_q8_1 || !map || !out_id || !out_prob ||
        !list_rows || !list_ex || !list_n || !scratch || !supported_n_in(n_in))
        return false;
    if (n_in == 64 * 32)
        proxy_list<64>(proxy, q80_rows, x_q8_1, n_rows, n_cap, map, out_id, out_prob, list_rows, list_ex, list_n,
                       scratch, stream, rows_by_map);
    else
        proxy_list<80>(proxy, q80_rows, x_q8_1, n_rows, n_cap, map, out_id, out_prob, list_rows, list_ex, list_n,
                       scratch, stream, rows_by_map);
    check("q80_proxy_list");
    return true;
}

void q80_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                   void* stream) {
    if (!supported_n_in(n_in) || n_out <= 0 || !weights || !rows || !x_q8_1 || !y) {
        halo::log::error("halo", "q80_mmvq_rows: unsupported shape (n_in %d, n_out %d)", n_in, n_out);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((n_out + kRowWarps - 1) / kRowWarps)), block(kRowWarps * WARP);
    if (n_in == 64 * 32)
        launch_pdl(q80_rows_kernel<64>, grid, block, 0, (cudaStream_t) stream, (const uint8_t*) weights, rows,
                   (const Q81Block*) x_q8_1, y, n_out);
    else
        launch_pdl(q80_rows_kernel<80>, grid, block, 0, (cudaStream_t) stream, (const uint8_t*) weights, rows,
                   (const Q81Block*) x_q8_1, y, n_out);
    check("q80_mmvq_rows");
}

}  // namespace halo::kernels
