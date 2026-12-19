// tests/models/mistral5/shared_kv_test.cpp
// Shared K/V tile sparse attention (GPU). The bitwise reference is the frozen per-head GPU kernel through
// sparse_attn_ref_for_test, not a CPU transcription: CPU expf and FMA contraction can differ from CUDA
// output. A CPU double-precision transcription runs too, with a documented ULP tolerance (CONTRIBUTING
// reference). The launcher runs the tile kernel for every k this model uses; this file pins that, the
// partial-tile and duplicate-position shapes, and the layout readback.
#include <cuda_runtime.h>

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
double worst_overall = 0;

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
// Documented drift tolerance of the fp32 CPU transcription against GPU output: the score dots contract
// differently (nvcc fuses FMA, the CPU build may not), expf may differ by 1 ULP per call, and every later
// sum inherits the drift. The bound carries no measured support yet: the CPU transcription is only proven
// self-consistent, and the fixture runs exceed it. Until the GPU drift is measured and the bound set from
// that measurement, this arm reports the drift and cannot pass.
constexpr float kUlpTolerance = 16.0f;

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
// float elsewhere; compared with the ULP tolerance above.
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

double ulp_dist(float a, float b) {
    if (a == b) return 0;
    auto ord = [](float x) { int32_t i; std::memcpy(&i, &x, 4); if (i < 0) i = 0x80000000 - i; return static_cast<double>(i); };
    return std::fabs(ord(a) - ord(b));
}

bool within_ulp(float a, float b) {
    if (a == b) return true;
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    const double denom = std::fabs(static_cast<double>(a)) < 1e-30 ? 1e-30 : std::fabs(static_cast<double>(a));
    return std::fabs(static_cast<double>(a - b)) / denom <= (kUlpTolerance * 1.192092896e-7);
}

struct Fixture {
    std::vector<float> q;
    std::vector<uint16_t> kc, vc;
    float* dq = nullptr;
    float* dout = nullptr;
    float* dref = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    int32_t* didx = nullptr;
};

// One comparison round: same buffers, both kernels, bitwise output equality; plus the CPU tolerance check.
void round(Fixture& f, const std::vector<int>& idx, int k, const char* label) {
    CHECK(cudaMemcpy(f.didx, idx.data(), static_cast<size_t>(k) * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemset(f.dout, 0, static_cast<size_t>(kHeads) * kDim * 4) == cudaSuccess);
    CHECK(cudaMemset(f.dref, 0, static_cast<size_t>(kHeads) * kDim * 4) == cudaSuccess);
    halo::models::mistral5::kernels::sparse_attn(f.dq, f.dkc, f.dvc, f.didx, k, kHeads, kDim, kScale, f.dout, nullptr);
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
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double u = ulp_dist(got[i], cpu[i]);
        if (u > worst) worst = u;
        off += within_ulp(got[i], cpu[i]) ? 0 : 1;
    }
    // Resource readback for the shared dynamic tile (restored per review 7849516516): the layout size for
    // the launched geometry (G = 2 heads per block, C = 128 rows per tile) is pinned, the launcher runs
    // successfully at every k (each round above launches with the request set), and the size fits the
    // device opt-in maximum.
    {
        int max_shared = 0;
        CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess);
        const size_t want = halo::models::mistral5::kernels::sparse_tile_shared_bytes(2, 128);
        CHECK(want == 84480u);
        CHECK(want <= static_cast<size_t>(max_shared));
        std::printf("resource: tile dynamic shared %zu B, device opt-in max %d B\n", want, max_shared);
    }

    if (worst > worst_overall) worst_overall = worst;  // reported once at the end
    CHECK(off == 0);
    if (off) std::printf("%s k=%d: %zu/%zu exceed %g ULP against the CPU reference\n", label, k, off, got.size(),
                         kUlpTolerance);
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
    CHECK(cudaMalloc(&f.dq, f.q.size() * 4) == cudaSuccess);
    CHECK(cudaMalloc(&f.dout, static_cast<size_t>(kHeads) * kDim * 4) == cudaSuccess);
    CHECK(cudaMalloc(&f.dref, static_cast<size_t>(kHeads) * kDim * 4) == cudaSuccess);
    CHECK(cudaMalloc(&f.didx, static_cast<size_t>(kMaxK) * 4) == cudaSuccess);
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

    // The launcher guard (heads odd, k = 0, k > 2048) aborts by design, so it is not exercised here; the
    // sweep above pins every geometry the engine produces.
    std::printf("max CPU-transcription drift: %.0f ULP across the fixture\n", worst_overall);
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
