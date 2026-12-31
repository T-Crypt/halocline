// tests/models/mistral5/shared_kv_test.cpp
// Shared K/V tile sparse attention (GPU). The bitwise reference is the frozen per-head GPU kernel through
// sparse_attn_ref_for_test, not a CPU transcription: CPU expf and FMA contraction can differ from CUDA
// output. A CPU double-precision transcription runs too, with an absolute plus floored-relative tolerance
// (CONTRIBUTING reference). The launcher runs the tile kernel for every k this model uses; this file pins
// that, the partial-tile and duplicate-position shapes, and the layout readback.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "halo/models/mistral5/kernels.hpp"

namespace halo::models::mistral5::kernels {
// ops.cu exports this for this test only; it launches the frozen per-head kernel directly.
void sparse_attn_ref_for_test(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx,
                              int k, int heads, int head_dim, float scale, float* out, void* stream);
}  // namespace halo::models::mistral5::kernels

namespace {

int failures = 0;
int checks = 0;
double worst_abs = 0;
double worst_rel = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        ++checks;                                                                                                      \
        if (!(cond)) {                                                                                                 \
            ++failures;                                                                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                                                \
        }                                                                                                              \
    } while (0)

const float kScale = 1.0f / 16.0f;
constexpr int kHeads = 16;
constexpr int kDim = 256;
constexpr int kMaxK = 2048;
// Tolerance of the fp32 kernel against the double-accumulating CPU transcription. The transcription
// follows the kernel's reduction order but not its arithmetic mode: nvcc contracts the score dot and the
// value accumulate with FMA, the host build uses separate multiply and add, CUDA expf can differ by 2 ULP,
// the softmax sum is a per-thread strided partial sum plus a warp tree instead of a sequential sum, the
// kernel multiplies by 1/sum where the transcription divides, and the value sum accumulates in fp32
// rather than double. Each output is a zero-mean weighted average of v in [-2, 2] (RMS about 0.06 at
// k = 2048), so an element near zero has an unbounded relative error and a bit-pattern ULP distance that
// spans many exponents: the recorded 898,926 ULP / 5.71% worst case at k = 2048 is one such near-zero
// element whose absolute error is about 5e-7. Offline emulation of the kernel arithmetic on this fixture
// (both contraction modes, plus or minus 2 ULP expf perturbation, k = 1..2048 including the duplicate and
// sorted arms) bounds the absolute error at 1.4e-6 and the relative error against max(|cpu|, 1e-2) at
// 3e-5. The bounds below keep about 7x headroom and still catch a wrong scale, index, tile guard or
// softmax. The GPU-vs-GPU bitwise check in round() carries the exact contract.
constexpr double kAbsTolerance = 1e-5;
constexpr double kRelTolerance = 1e-3;
constexpr double kRelFloor = 1e-2;

uint16_t to_bf(float x) {
    uint32_t w;
    std::memcpy(&w, &x, 4);
    return static_cast<uint16_t>((w + 0x8000u) >> 16);
}

float bf(uint16_t h) {
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

float frand() { return (rand() % 2001 - 1000) / 500.0f; }

// CPU transcription of the reduction orders: one dot per row ascending d, the softmax max/sum over the
// same map, the value sum over j ascending. Double accumulate for the reference (CONTRIBUTING), single
// float elsewhere; compared with the absolute and floored-relative tolerance above.
void cpu_sparse_attn(const std::vector<float>& q, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc,
                     const std::vector<int>& idx, int k, std::vector<float>& out) {
    for (int h = 0; h < kHeads; ++h) {
        std::vector<float> s(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) {
            const uint16_t* row = &kc[static_cast<size_t>(idx[j]) * kDim];
            float dot = 0.f;
            for (int d = 0; d < kDim; ++d) dot += q[h * kDim + d] * bf(row[d]);
            s[j] = dot * kScale;
        }
        float mx = -3.402823466e+38f;
        for (int j = 0; j < k; ++j) mx = std::fmax(mx, s[j]);
        float sum = 0.f;
        for (int j = 0; j < k; ++j) {
            s[j] = std::exp(s[j] - mx);
            sum += s[j];
        }
        for (int d = 0; d < kDim; ++d) {
            double a = 0.0;
            for (int j = 0; j < k; ++j) a += static_cast<double>(s[j] / sum) * static_cast<double>(bf(vc[static_cast<size_t>(idx[j]) * kDim + d]));
            out[h * kDim + d] = static_cast<float>(a);
        }
    }
}

double abs_error(float a, float b) { return std::fabs(static_cast<double>(a) - static_cast<double>(b)); }

double rel_error(float a, float b) {
    return abs_error(a, b) / std::fmax(std::fabs(static_cast<double>(b)), kRelFloor);
}

struct Fixture {
    std::vector<float> q;
    std::vector<uint16_t> kc, vc;
    float* dq = nullptr;
    float* dout = nullptr;
    float* dref = nullptr;
    float* scratch = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    int32_t* didx = nullptr;
};

// One comparison round: same buffers, both kernels, bitwise output equality; plus the CPU tolerance check.
void round(Fixture& f, const std::vector<int>& idx, int k, const char* label) {
    CHECK(cudaMemcpy(f.didx, idx.data(), static_cast<size_t>(k) * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemset(f.dout, 0, static_cast<size_t>(kHeads) * kDim * 4) == cudaSuccess);
    CHECK(cudaMemset(f.dref, 0, static_cast<size_t>(kHeads) * kDim * 4) == cudaSuccess);
    halo::models::mistral5::kernels::sparse_attn(f.dq, f.dkc, f.dvc, f.didx, k, 1, kHeads, kDim, kScale, f.dout,
                                                nullptr, 0, f.scratch);
    halo::models::mistral5::kernels::sparse_attn_ref_for_test(f.dq, f.dkc, f.dvc, f.didx, k, kHeads, kDim, kScale,
                                                              f.dref, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got(static_cast<size_t>(kHeads) * kDim), ref(got.size());
    CHECK(cudaMemcpy(got.data(), f.dout, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(ref.data(), f.dref, ref.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &ref[i], 4) == 0 ? 0 : 1;
    CHECK(diff == 0);
    if (diff) std::printf("%s k=%d: %zu/%zu differ bitwise\n", label, k, diff, got.size());
    std::vector<float> cpu(got.size());
    cpu_sparse_attn(f.q, f.kc, f.vc, idx, k, cpu);
    size_t off = 0;
    double max_abs = 0;
    double max_rel = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = abs_error(got[i], cpu[i]);
        const double r = rel_error(got[i], cpu[i]);
        if (a > max_abs) max_abs = a;
        if (r > max_rel) max_rel = r;
        off += (a <= kAbsTolerance && r <= kRelTolerance) ? 0 : 1;
    }
    if (max_abs > worst_abs) worst_abs = max_abs;
    if (max_rel > worst_rel) worst_rel = max_rel;
    std::printf("%s k=%d: tile vs frozen bitwise %s (%zu/%zu differ); vs CPU max abs %.3e, max rel(floor %g) %.3e\n",
                label, k, diff ? "DIFFERS" : "identical", diff, got.size(), max_abs, kRelFloor, max_rel);
    // The single-tile path also holds scores. Its dynamic shared request bounds both paths.
    {
        int max_shared = 0;
        CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess);
        const size_t want = halo::models::mistral5::kernels::sparse_tile_shared_bytes(2, 128);
        CHECK(want == 84488u);
        CHECK(want <= static_cast<size_t>(max_shared));
        std::printf("resource: tile dynamic shared maximum %zu B, device opt-in max %d B\n", want, max_shared);
    }

    CHECK(off == 0);
    if (off) std::printf("%s k=%d: %zu/%zu exceed abs %g / rel %g against the CPU reference\n", label, k, off,
                         got.size(), kAbsTolerance, kRelTolerance);
}

// Timing-only microbench (CONTRIBUTING item 2): prints mean/median us per call and achieved GB/s for the shipped
// shared-KV tile path and the frozen per-head reference; it never adds a check or a failure.
//
// Logical payload only, excluding indices, score scratch and repeated query loads.
//   q_bytes   = heads * head_dim * 4
//   out_bytes = heads * head_dim * 4
//   K+V bytes = blocks * k * head_dim * 2 * 2
//     blocks = head groups in the tile path and heads in the per-head reference.
// GB/s = bytes / (mean_us * 1e3). One CUDA event pair measures each call; event overhead is included in the sample.
unsigned long long bench_bytes(int k, bool tile) {
    const unsigned long long blocks =
        static_cast<unsigned long long>(tile ? kHeads / halo::models::mistral5::kernels::kSparseTileG : kHeads);
    const unsigned long long q_out = 2ull * kHeads * kDim * 4;
    const unsigned long long kv = blocks * static_cast<unsigned long long>(k) * kDim * 2 * 2;
    return q_out + kv;
}

void bench_one(Fixture& f, int k, const std::vector<int>& idx, bool tile, const char* label) {
    constexpr int kWarmup = 10;
    constexpr int kReps = 50;
    const unsigned long long bytes = bench_bytes(k, tile);
    if (cudaMemcpy(f.didx, idx.data(), static_cast<size_t>(k) * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("bench k=%d %s: skipped (idx upload failed)\n", k, label);
        return;
    }
    const auto run = [&] {
        if (tile) {
            halo::models::mistral5::kernels::sparse_attn(f.dq, f.dkc, f.dvc, f.didx, k, 1, kHeads, kDim, kScale, f.dout,
                                                          nullptr, 0, f.scratch);
        } else {
            halo::models::mistral5::kernels::sparse_attn_ref_for_test(f.dq, f.dkc, f.dvc, f.didx, k, kHeads, kDim,
                                                                       kScale, f.dref, nullptr);
        }
    };
    cudaEvent_t e0, e1;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        std::printf("bench k=%d %s: skipped (event create failed)\n", k, label);
        return;
    }
    for (int i = 0; i < kWarmup; ++i) run();
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("bench k=%d %s: skipped (warmup failed)\n", k, label);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return;
    }
    std::vector<double> us;
    us.reserve(kReps);
    for (int i = 0; i < kReps; ++i) {
        bool ok = cudaEventRecord(e0) == cudaSuccess;
        if (ok) {
            run();
            ok = cudaEventRecord(e1) == cudaSuccess;
        }
        float ms = 0.f;
        if (ok) ok = cudaEventSynchronize(e1) == cudaSuccess;
        if (ok) ok = cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        if (!ok) {
            std::printf("bench k=%d %s: skipped (event timing failed)\n", k, label);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            return;
        }
        us.push_back(1e3 * static_cast<double>(ms));
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::sort(us.begin(), us.end());
    double sum = 0.0;
    for (const double v : us) sum += v;
    const double mean = sum / kReps;
    const double median = kReps % 2 ? us[kReps / 2] : 0.5 * (us[kReps / 2 - 1] + us[kReps / 2]);
    std::printf("bench k=%d %-4s: mean %.2f us (%.2f GB/s payload), median %.2f us, %d reps after %d warmup, %llu B/call\n",
                k, label, mean, static_cast<double>(bytes) / (mean * 1e3), median, kReps, kWarmup, bytes);
}

}  // namespace

int main() {
    srand(20261218);
    Fixture f;
    f.q.resize(static_cast<size_t>(kHeads) * kDim);
    for (auto& v : f.q) v = frand();
    const int npos = 4096;
    f.kc.resize(static_cast<size_t>(npos) * kDim);
    f.vc.resize(static_cast<size_t>(npos) * kDim);
    for (auto& v : f.kc) v = to_bf(frand());
    for (auto& v : f.vc) v = to_bf(frand());

    CHECK(cudaMalloc(&f.dkc, f.kc.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&f.dvc, f.vc.size() * 2) == cudaSuccess);
    constexpr int rows = 3;
    constexpr int width = kHeads * kDim;
    CHECK(cudaMalloc(&f.dq, rows * width * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&f.dout, rows * width * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&f.dref, rows * width * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&f.scratch, rows * kHeads * kMaxK * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&f.didx, rows * kMaxK * sizeof(int)) == cudaSuccess);
    CHECK(cudaMemcpy(f.dkc, f.kc.data(), f.kc.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(f.dvc, f.vc.data(), f.vc.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(f.dq, f.q.data(), f.q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);

    // Launchability is pinned by every arm below: sparse_attn sets the kernel's dynamic shared request and
    // aborts if the launch fails, and the parity arms compare real tile-kernel output. The tile kernel is
    // not named from here; CUDA 13.5 rejects a host declaration that shares its name.

    // Bitwise parity across k, unsorted duplicate-heavy indices: exact powers, every tile boundary of
    // C = 128, k = 1, and the k = 2048 ceiling.
    const int ks[] = {1, 2, 63, 64, 127, 128, 129, 255, 256, 257, 511, 513, 1023, 1024, 1025, 2047, 2048};
    std::vector<int> idx(kMaxK);
    for (const int k : ks) {
        for (int j = 0; j < k; ++j) idx[j] = static_cast<int>((static_cast<unsigned>(j) * 2654435761u) % npos);
        round(f, idx, k, "sweep");
    }

    // Dedicated shapes: exact duplicates (each position three times, so a de-duplicating kernel fails),
    // then sorted ascending.
    {
        const int k = 300;
        for (int j = 0; j < k; ++j) idx[j] = j % 100;
        round(f, idx, k, "dup3");
        for (int j = 0; j < k; ++j) idx[j] = j;
        round(f, idx, k, "sorted");
    }

    {
        using namespace halo::models::mistral5::kernels;
        std::vector<float> q(rows * width), got(q.size()), ref(q.size());
        for (auto& value : q) value = frand();
        std::vector<int> table(rows * kMaxK);
        for (auto& pos : table) pos = rand() % npos;
        const size_t bytes = q.size() * sizeof(float);
        CHECK(cudaMemcpy(f.dq, q.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(f.didx, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
        for (const bool indexed : {false, true}) {
            const int k = indexed ? kMaxK - 1 : 127;
            sparse_attn(f.dq, f.dkc, f.dvc, indexed ? f.didx : nullptr, k, rows, kHeads, kDim, kScale, f.dout, nullptr,
                        0, f.scratch);
            for (int r = 0; r < rows; ++r)
                sparse_attn_ref_for_test(f.dq + r * width, f.dkc, f.dvc, indexed ? f.didx + r * kMaxK : nullptr,
                                         std::min(k + r, kMaxK), kHeads, kDim, kScale, f.dref + r * width, nullptr);
            CHECK(cudaMemcpy(got.data(), f.dout, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(ref.data(), f.dref, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(got.data(), ref.data(), bytes) == 0);
        }
    }

    {
        using namespace halo::models::mistral5::kernels;
        SparseBatch batch{};
        batch.row[0] = {f.dkc, f.dvc, nullptr, 1};
        batch.row[1] = {f.dvc, f.dkc, f.didx + kMaxK, 2048};
        batch.row[2] = {f.dkc + 16 * kDim, f.dvc + 16 * kDim, nullptr, 129};
        sparse_attn_batch(f.dq, batch, rows, kHeads, kScale, f.dout, nullptr, f.scratch);
        for (int r = 0; r < rows; ++r) {
            const auto& src = batch.row[r];
            sparse_attn_ref_for_test(f.dq + r * width, src.keys, src.values, src.indices, src.count,
                                     kHeads, kDim, kScale, f.dref + r * width, nullptr);
        }
        std::vector<float> got(rows * width), ref(got.size());
        const size_t bytes = got.size() * sizeof(float);
        CHECK(cudaMemcpy(got.data(), f.dout, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(ref.data(), f.dref, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(got.data(), ref.data(), bytes) == 0);
    }

    // Large-row prompts take the online-softmax kernel; compare all rows with the per-head reference.
    {
        using namespace halo::models::mistral5::kernels;
        constexpr int online_rows = 32;
        float *oq = nullptr, *oout = nullptr, *oref = nullptr;
        int32_t* oidx = nullptr;
        CHECK(cudaMalloc(&oq, online_rows * width * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&oout, online_rows * width * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&oref, online_rows * width * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&oidx, online_rows * kMaxK * sizeof(int)) == cudaSuccess);
        std::vector<float> q(online_rows * width);
        for (auto& value : q) value = frand();
        CHECK(cudaMemcpy(oq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        std::vector<int> table(online_rows * kMaxK);
        for (auto& pos : table) pos = rand() % npos;
        CHECK(cudaMemcpy(oidx, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
        const size_t bytes = q.size() * sizeof(float);
        std::vector<float> got(q.size()), ref(q.size());
        for (const bool indexed : {false, true}) {
            const int k = indexed ? kMaxK - 1 : 1023;
            sparse_attn(oq, f.dkc, f.dvc, indexed ? oidx : nullptr, k, online_rows, kHeads, kDim, kScale, oout, nullptr);
            for (int r = 0; r < online_rows; ++r)
                sparse_attn_ref_for_test(oq + r * width, f.dkc, f.dvc, indexed ? oidx + r * kMaxK : nullptr,
                                         std::min(k + r, kMaxK), kHeads, kDim, kScale, oref + r * width, nullptr);
            CHECK(cudaMemcpy(got.data(), oout, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(ref.data(), oref, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            double max_abs = 0, max_rel = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                max_abs = std::fmax(max_abs, abs_error(got[i], ref[i]));
                max_rel = std::fmax(max_rel, rel_error(got[i], ref[i]));
            }
            std::printf("online rows=%d indexed=%d vs per-head reference: max abs %.3e, max rel(floor %g) %.3e\n",
                        online_rows, indexed ? 1 : 0, max_abs, kRelFloor, max_rel);
            CHECK(max_abs <= 1e-4 && max_rel <= kRelTolerance);
        }
        cudaFree(oidx);
        cudaFree(oref);
        cudaFree(oout);
        cudaFree(oq);
    }

    // The launcher guard (heads odd, k = 0, k > 2048) aborts by design, so it is not exercised here; the
    // sweep above pins every geometry the engine produces.
    // Timing-only microbench at representative decode/verify k; no failure on timing.
    {
        const int bench_ks[] = {1, 256, 2048};
        std::vector<int> bidx(kMaxK);
        for (const int k : bench_ks) {
            for (int j = 0; j < k; ++j)
                bidx[j] = static_cast<int>((static_cast<unsigned>(j) * 2654435761u) % npos);
            bench_one(f, k, bidx, true, "tile");
            bench_one(f, k, bidx, false, "ref");
        }
    }
    CHECK(cudaFree(f.scratch) == cudaSuccess);
    std::printf("max CPU-transcription drift across the fixture: abs %.3e, rel %.3e (tolerance abs %g, rel %g, floor %g)\n",
                worst_abs, worst_rel, kAbsTolerance, kRelTolerance, kRelFloor);
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
