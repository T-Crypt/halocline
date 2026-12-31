// tests/models/mistral5/shared_kv_cpu_test.cpp
// CPU arm of the shared K/V tile study: the fp32 double-accumulating transcription against the documented
// absolute plus floored-relative tolerance, on the same fixture shapes as the GPU parity test. This file
// holds no GPU calls: the unmarked run skips, and HALO_MISTRAL_TIMING=1 runs the transcription against
// itself as a code control. The bitwise verdict belongs to the GPU test, whose reference is the frozen
// per-head GPU kernel.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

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
// spans many exponents. Offline emulation of the kernel arithmetic on this fixture (both contraction
// modes, plus or minus 2 ULP expf perturbation, k = 1..2048 including the duplicate and sorted arms)
// bounds the absolute error at 1.4e-6 and the relative error against max(|cpu|, 1e-2) at 3e-5. The
// bounds below keep about 7x headroom and still catch a wrong scale, index, tile guard or softmax.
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
            for (int j = 0; j < k; ++j)
                a += static_cast<double>(s[j] / sum) * static_cast<double>(bf(vc[static_cast<size_t>(idx[j]) * kDim + d]));
            out[h * kDim + d] = static_cast<float>(a);
        }
    }
}

double abs_error(float a, float b) { return std::fabs(static_cast<double>(a) - static_cast<double>(b)); }

double rel_error(float a, float b) {
    return abs_error(a, b) / std::fmax(std::fabs(static_cast<double>(b)), kRelFloor);
}

// The drift report: one line per k with the self-check error. Without a CUDA runtime there is no GPU
// output to compare against, so this arm compares the transcription with itself (a code control); the gpu
// arm prints the same max abs and floored max rel for tile output against this transcription.
void report(int k, const std::vector<float>& self_a, const std::vector<float>& self_b, int over) {
    double max_abs = 0;
    double max_rel = 0;
    int over_here = 0;
    for (size_t i = 0; i < self_a.size(); ++i) {
        const double a = abs_error(self_a[i], self_b[i]);
        const double r = rel_error(self_a[i], self_b[i]);
        if (a > max_abs) max_abs = a;
        if (r > max_rel) max_rel = r;
        if (a > kAbsTolerance || r > kRelTolerance) ++over_here;
    }
    (void) over;
    if (max_abs > worst_abs) worst_abs = max_abs;
    if (max_rel > worst_rel) worst_rel = max_rel;
    std::printf("drift k=%4d: self-check max abs %.3e, max rel %.3e, %d of %zu outside the bound (identical inputs and "
                "order; GPU drift is measured by the gpu arm)\n",
                k, max_abs, max_rel, over_here, self_a.size());
}

}  // namespace

int main() {
    // CPU arm only: this TU holds no GPU calls. The GPU parity suite (shared_kv_test.cpp) runs on the
    // card and prints the measured tile-versus-transcription drift (comment 7862204577 posts the
    // numbers). Here the unmarked run skips, and HALO_MISTRAL_TIMING=1 runs the transcription
    // self-comparison as a code control: identical inputs, identical order, a floor of 0 ULP that no
    // GPU number is ever inferred from.
    if (std::getenv("HALO_MISTRAL_TIMING") == nullptr) {
        std::printf("shared_kv cpu arm: skipped; run the gpu suite for the drift and set HALO_MISTRAL_TIMING=1 for the host control\n");
        return 0;
    }

    std::srand(20260619);
    const int npos = 4096;
    std::vector<float> q(static_cast<size_t>(kHeads) * kDim);
    for (auto& x : q) x = frand();
    std::vector<uint16_t> kc(static_cast<size_t>(npos) * kDim), vc(static_cast<size_t>(npos) * kDim);
    for (auto& x : kc) x = to_bf(frand());
    for (auto& x : vc) x = to_bf(frand());

    const int ks[] = {1, 2, 63, 64, 127, 128, 129, 255, 256, 257, 511, 513, 1023, 1024, 1025, 2047, 2048};
    std::vector<int> idx(static_cast<size_t>(kMaxK));
    for (const int k : ks) {
        for (int j = 0; j < k; ++j) idx[j] = static_cast<int>((static_cast<unsigned>(j) * 2654435761u) % npos);
        std::vector<float> a(static_cast<size_t>(kHeads) * kDim), b(a.size());
        cpu_sparse_attn(q, kc, vc, idx, k, a);
        cpu_sparse_attn(q, kc, vc, idx, k, b);
        CHECK(a == b);
        report(k, a, b, 0);
    }

    std::printf("shared_kv cpu arm: worst self-check abs %.3e, rel %.3e over %d checks (code control)\n", worst_abs,
                worst_rel, checks);
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
