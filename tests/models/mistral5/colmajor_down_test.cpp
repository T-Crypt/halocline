// tests/models/mistral5/colmajor_down_test.cpp - column-major W_down parity for CPU, prompt and verify W2 kernels.
#include "halo/models/mistral5/kernels.hpp"
#include "models/mistral5/cpu_expert.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace halo::models::mistral5;
using namespace halo::models::mistral5::kernels;

constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kW1Bytes = kHidden * kLatent / 2;
constexpr int kW2Off = kW1Bytes + kHidden * (kLatent / 32);
constexpr int kW2Bytes = kLatent * kHidden / 2;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;
constexpr int kBlob = kW2ScalesOff + kLatent * (kHidden / 32);

bool fail(const char* what) {
    std::printf("FAIL %s\n", what);
    return false;
}

bool have_cuda() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        e += d * d;
        r += (double) a[i] * a[i];
    }
    return r > 0.0 ? std::sqrt(e / r) : (e == 0.0 ? 0.0 : 1.0);
}

bool test_cpu(const std::vector<uint8_t>& raw) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    for (int n : {1, 3, 8}) {
        std::vector<float> x((size_t) n * kLatent), dense((size_t) n * kLatent), sparse((size_t) n * kLatent);
        std::vector<int32_t> rows((size_t) n);
        for (float& v : x) v = dist(rng);
        for (int i = 0; i < n; ++i) rows[(size_t) i] = i;
        cpu_mxfp4_expert_once(raw.data(), x.data(), rows.data(), n, dense.data());
        std::vector<uint8_t> perm = raw;
        mxfp4_permute_down_colmajor_host(perm.data());
        CpuExpertPool pool(1, true);
        pool.set_colmajor_down(true);
        std::vector<float> h((size_t) n * kHidden);
        std::vector<CpuTask> w1{{perm.data(), x.data(), rows.data(), n, 0, kHidden, h.data(), nullptr, 0}};
        std::vector<CpuTask> w2{{perm.data(), nullptr, nullptr, n, 0, kLatent, h.data(), sparse.data(), 0}};
        pool.start(w1, w2);
        pool.wait();
        const double rel = rel_l2(dense, sparse);
        if (!(rel < 1e-5)) return fail("CPU column-major W2 relative L2 below 1e-5");
    }
    return true;
}

bool test_gpu(const std::vector<uint8_t>& raw) {
    std::mt19937 rng(777);
    std::vector<uint8_t> perm = raw;
    mxfp4_permute_down_colmajor_host(perm.data());
    uint8_t *draw = nullptr, *dperm = nullptr, *dtmp = nullptr;
    if (cudaMalloc((void**) &draw, kBlob) != cudaSuccess || cudaMalloc((void**) &dperm, kBlob) != cudaSuccess ||
        cudaMalloc((void**) &dtmp, kBlob / 2) != cudaSuccess)
        return fail("column-major GPU allocations");
    cudaMemcpy(draw, raw.data(), kBlob, cudaMemcpyHostToDevice);
    cudaMemcpy(dperm, perm.data(), kBlob, cudaMemcpyHostToDevice);
    cudaMemset(dtmp, 0, kBlob / 2);
    mxfp4_permute_down_colmajor_dev(draw + kBlob / 2, dtmp, nullptr);
    std::vector<uint8_t> got(kBlob / 2);
    if (cudaMemcpy(got.data(), dtmp, kBlob / 2, cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("column-major GPU permutation copy");
    if (std::memcmp(got.data(), perm.data() + kBlob / 2, got.size()) != 0)
        return fail("GPU W_down permutation matches host");
    constexpr int n = 4;
    std::vector<uint16_t> h((size_t) n * kHidden);
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < kHidden; ++i) {
            uint16_t bits = 0;
            if (rng() % 100 >= 86) {
                const float v = 0.125f + (float) (rng() % 64) / 32.0f;
                uint32_t u = 0;
                std::memcpy(&u, &v, 4);
                bits = (uint16_t) (u >> 16);
            }
            h[(size_t) t * kHidden + i] = bits;
        }
    uint16_t* dh = nullptr;
    float *dout_ref = nullptr, *dout_prompt = nullptr, *dout_dev = nullptr;
    uint64_t* task_blob = nullptr;
    int32_t *task_start = nullptr, *task_rows = nullptr, *count_dev = nullptr;
    if (cudaMalloc((void**) &dh, h.size() * 2) != cudaSuccess ||
        cudaMalloc((void**) &dout_ref, (size_t) n * kLatent * 4) != cudaSuccess ||
        cudaMalloc((void**) &dout_prompt, (size_t) n * kLatent * 4) != cudaSuccess ||
        cudaMalloc((void**) &dout_dev, (size_t) n * kLatent * 4) != cudaSuccess ||
        cudaMalloc((void**) &task_blob, 8) != cudaSuccess || cudaMalloc((void**) &task_start, 4) != cudaSuccess ||
        cudaMalloc((void**) &task_rows, 4) != cudaSuccess || cudaMalloc((void**) &count_dev, 4) != cudaSuccess)
        return fail("column-major GPU parity allocations");
    cudaMemcpy(dh, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
    uint64_t raw_ptr = (uint64_t) reinterpret_cast<uintptr_t>(draw);
    const uint64_t perm_ptr = (uint64_t) reinterpret_cast<uintptr_t>(dperm);
    const int32_t zero = 0, rows = n, count = 1;
    cudaMemcpy(task_blob, &raw_ptr, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(task_start, &zero, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(task_rows, &rows, 4, cudaMemcpyHostToDevice);
    bool ok = mxfp4_prefill_grouped_w2(task_blob, task_start, task_rows, 1, dh, dout_ref, nullptr, false);
    cudaMemcpy(task_blob, &perm_ptr, 8, cudaMemcpyHostToDevice);
    ok = ok && mxfp4_prefill_grouped_w2(task_blob, task_start, task_rows, 1, dh, dout_prompt, nullptr, true);
    cudaMemcpy(count_dev, &count, 4, cudaMemcpyHostToDevice);
    ok = ok && mxfp4_prefill_grouped_w2_dev(task_blob, task_start, task_rows, count_dev, dh, dout_dev, 1, nullptr,
                                            true);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) return fail("column-major GPU kernel launch");
    std::vector<float> ref((size_t) n * kLatent), prompt(ref.size()), dev(ref.size());
    cudaMemcpy(ref.data(), dout_ref, ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(prompt.data(), dout_prompt, prompt.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(dev.data(), dout_dev, dev.size() * 4, cudaMemcpyDeviceToHost);
    if (rel_l2(ref, prompt) > 1e-7) return fail("column-major prompt W2 matches row-major");
    if (rel_l2(ref, dev) > 1e-5) return fail("sparse verify W2 relative L2 below 1e-5");
    cudaFree(draw);
    cudaFree(dperm);
    cudaFree(dtmp);
    cudaFree(dh);
    cudaFree(dout_ref);
    cudaFree(dout_prompt);
    cudaFree(dout_dev);
    cudaFree(task_blob);
    cudaFree(task_start);
    cudaFree(task_rows);
    cudaFree(count_dev);
    return true;
}
}  // namespace

int main() {
    std::mt19937 rng(20261224);
    std::vector<uint8_t> raw(kBlob);
    for (size_t i = 0; i < (size_t) kW1Bytes; ++i) raw[i] = (uint8_t) rng();
    for (size_t i = 0; i < (size_t) kHidden * (kLatent / 32); ++i)
        raw[(size_t) kW1Bytes + i] = (uint8_t) (125 + rng() % 6);
    for (size_t i = 0; i < (size_t) kW2Bytes; ++i) raw[(size_t) kW2Off + i] = (uint8_t) rng();
    for (size_t i = 0; i < (size_t) kLatent * (kHidden / 32); ++i)
        raw[(size_t) kW2ScalesOff + i] = (uint8_t) (125 + rng() % 6);
    if (!test_cpu(raw)) return 1;
    if (!have_cuda()) return 77;
    if (!test_gpu(raw)) return 1;
    std::printf("column-major W_down parity passed\n");
    return 0;
}
