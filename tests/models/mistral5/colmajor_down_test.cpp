// tests/models/mistral5/colmajor_down_test.cpp - column-major W_down parity for CPU, prompt and verify W2 kernels.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/artifact/dequant.hpp"
#include "halo/models/mistral5/iq_avx512_m5.hpp"
#include "models/mistral5/cpu_expert.hpp"
#include "require_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
    if (!cpu_expert_usable()) {
        std::printf("skip: column-major CPU expert pool needs AVX-512\n");
        return true;
    }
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
        const CpuGroup group{perm.data(), rows.data(), n, sparse.data(), h.data(), nullptr};
        if (!pool.start({&group, 1}, {kHidden, kLatent}, x.data())) return fail("column-major pool start");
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
bool test_pool_batches(const std::vector<uint8_t>& raw) {
    if (!cpu_expert_usable()) return true;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::vector<uint8_t> perm = raw;
    mxfp4_permute_down_colmajor_host(perm.data());
    CpuExpertPool pool(4, true);
    if (!pool.usable()) return fail("CPU expert pool usable");
    for (int col = 0; col < 2; ++col) {
        pool.set_colmajor_down(col != 0);
        const std::vector<uint8_t>& blob = col ? perm : raw;
        for (int groups : {1, 2, 3}) {
            const int count = 1 + (groups % 4);
            std::vector<float> x((size_t) count * kLatent);
            for (float& v : x) v = dist(rng);
            std::vector<int32_t> rows((size_t) count);
            for (int i = 0; i < count; ++i) rows[(size_t) i] = i;
            std::vector<float> ref((size_t) count * kLatent);
            cpu_mxfp4_expert_once(raw.data(), x.data(), rows.data(), count, ref.data());
            std::vector<float> h((size_t) groups * count * kHidden);
            std::vector<float> out((size_t) groups * count * kLatent);
            std::vector<CpuGroup> jobs;
            for (int g = 0; g < groups; ++g) {
                float* hg = h.data() + (size_t) g * count * kHidden;
                float* og = out.data() + (size_t) g * count * kLatent;
                jobs.push_back({blob.data(), rows.data(), count, og, hg, nullptr});
            }
            for (int it = 0; it < 6; ++it) {
                if (it == 3) pool.set_active_workers(2);
                if (it == 4) pool.set_active_workers(4);
                std::fill(out.begin(), out.end(), 0.f);
                if (!pool.start(jobs, it % 2 ? CpuTiles{512, 128} : CpuTiles{256, 64}, x.data()))
                    return fail("MXFP4 pool start");
                pool.wait();
                for (int g = 0; g < groups; ++g) {
                    const float* got = out.data() + (size_t) g * count * kLatent;
                    if (!col && std::memcmp(ref.data(), got, ref.size() * sizeof(float)) != 0)
                        return fail("CPU expert pool split row-major bitwise parity");
                    const double rel = rel_l2(ref, std::vector<float>(got, got + ref.size()));
                    if (!(rel < (col ? 1e-5 : 1e-6))) return fail("CPU expert pool repeated batch parity");
                }
            }
        }
    }
    if (pool.start({}, {256, 64}, nullptr)) return fail("empty pool batch");
    pool.wait();
    return true;
}
bool test_native_pool() {
    if (!cpu_expert_usable()) return true;
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    struct Pair {
        int up, down;
        size_t up_block, down_block;
    };
    for (bool device : {true, false}) {
        for (int groups : {7, 8, 11, 12, 15, 16, 80}) {
            const int small = groups >= (device ? 8 : 16) ? 512 : 256;
            const auto mixed = native_decode_tiles(21, 18, groups, device);
            if (mixed.w1 != (groups >= 12 ? 1024 : small) || mixed.w2 != 64 ||
                native_decode_tiles(21, 22, groups, device).w1 != small ||
                native_decode_tiles(18, 18, groups, device).w1 != small)
                return fail("native decode tile boundary");
        }
    }
    constexpr Pair pairs[] = {{18, 18, 98, 98}, {21, 21, 110, 110}, {21, 18, 110, 98}, {16, 22, 66, 82},
                              {18, 22, 98, 82}, {18, 21, 98, 110}, {21, 22, 110, 82},
                              {39, 18, 136, 98}, {39, 17, 136, 74}};
    for (const auto& [up, down, up_block, down_block] : pairs) {
        if (!cpu_native_iq_supported(up, down)) return fail("missing native expert pair");
        const size_t w1_rb = 3 * up_block, w2_rb = 16 * down_block;
        const size_t w1_bytes = w1_rb * kHidden, w2_bytes = w2_rb * kLatent;
        std::vector<uint8_t> blob(w1_bytes + w2_bytes);
        for (uint8_t& v : blob) v = (uint8_t) rng();
        for (size_t off : {(size_t) 0, w1_bytes}) {
            const size_t len = off == 0 ? w1_bytes : w2_bytes;
            const size_t bs = off == 0 ? up_block : down_block;
            if (off == 0 && up == 39) {
                for (size_t p = 0; p < len; p += 17) blob[p] = (uint8_t) (117 + rng() % 7);
                continue;
            }
            for (size_t p = off; p + bs <= off + len; p += bs) {
                const uint16_t d = 0x3800;
                std::memcpy(blob.data() + p, &d, 2);
            }
        }
        CpuExpertPool pool(2, true);
        if (!pool.usable()) return fail("native CPU pool usable");
        for (int nt = 1; nt <= 8; ++nt) {
            std::vector<float> x((size_t) nt * kLatent);
            for (float& v : x) v = dist(rng);
            std::vector<uint8_t> xq((size_t) nt * kCpuNativeXqBytes);
            if (!cpu_native_quant_x(x.data(), nt, xq.data())) return fail("native quant x");
            std::vector<int32_t> rows((size_t) nt);
            for (int t = 0; t < nt; ++t) rows[(size_t) t] = t;

            std::vector<float> wrow((size_t) nt * kHidden);
            std::vector<uint8_t> hq_ref((size_t) nt * kCpuNativeHqBytes);
            const void* ap[8];
            float* wp[8];
            for (int t = 0; t < nt; ++t) {
                ap[t] = xq.data() + (size_t) t * kCpuNativeXqBytes;
                wp[t] = wrow.data() + (size_t) t * kHidden;
            }
            halo::mistral5::cpu::iq512_rows(up, blob.data(), w1_rb, kLatent, ap, nt, wp, 0, kHidden);
            if (up == 39) {
                for (int r = 0; r < kHidden; r += 127) {
                    float w[kLatent];
                    for (int b = 0; b < kLatent / 32; ++b)
                        halo::dequantize_mxfp4(blob.data() + r * w1_rb + b * 17, w + 32 * b);
                    for (int t = 0; t < nt; ++t) {
                        double ref = 0;
                        for (int b = 0; b < kLatent / 256; ++b) {
                            const auto* q = static_cast<const uint8_t*>(ap[t]) + b * 292;
                            float d;
                            std::memcpy(&d, q, sizeof(d));
                            for (int j = 0; j < 256; ++j)
                                ref += (double) w[256 * b + j] * d * (int8_t) q[4 + j];
                        }
                        if (!(std::abs(wp[t][r] - ref) < 2e-5 * (1 + std::abs(ref))))
                            return fail("MXFP4 x Q8_K reference");
                    }
                }
            }
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < kHidden; r += 256) {
                    float* blk = wrow.data() + (size_t) t * kHidden + r;
                    halo::mistral5::cpu::activate_clamped_relu2_avx512(blk, blk, 256);
                    halo::mistral5::cpu::quantize_q8_K_avx512(
                        blk, hq_ref.data() + (size_t) t * kCpuNativeHqBytes + (size_t) (r / 256) * 292, 256);
                }
            }
            std::vector<float> out_ref((size_t) nt * kLatent);
            const void* hq_ptr[8];
            float* op[8];
            for (int t = 0; t < nt; ++t) {
                hq_ptr[t] = hq_ref.data() + (size_t) t * kCpuNativeHqBytes;
                op[t] = out_ref.data() + (size_t) t * kLatent;
            }
            halo::mistral5::cpu::iq512_rows(down, blob.data() + w1_bytes, w2_rb, kHidden, hq_ptr, nt, op, 0,
                                           kLatent);

            std::vector<uint8_t> hq((size_t) nt * kCpuNativeHqBytes);
            std::vector<float> out((size_t) nt * kLatent);
            const CpuGroup job{blob.data(), rows.data(), nt, out.data(), nullptr, hq.data()};
            const CpuNativeFmt fmt{up, down, w1_rb, w2_rb, w1_bytes, xq.data()};
            if (up == 21 && down == 18 && nt == 8) {
                constexpr int counts[] = {1, 3, 2, 1, 1, 2, 5, 1, 7, 2, 1, 8, 17};
                std::vector<CpuGroup> jobs;
                std::vector<uint8_t> hidden(80 * kCpuNativeHqBytes, 0x5a);
                std::vector<float> partials(80 * kLatent, -1.f);
                int32_t indices[80];
                int used = 0;
                for (int n : counts) {
                    jobs.push_back({blob.data(), indices + used, n, partials.data() + used * kLatent, nullptr,
                                    hidden.data() + used * kCpuNativeHqBytes});
                    for (int i = 0; i < n; ++i, ++used) indices[used] = (used * 5 + 3) % nt;
                }
                for (int active : {1, 2}) {
                    pool.set_active_workers(active);
                    std::fill(hidden.begin(), hidden.end(), 0x5a);
                    std::fill(partials.begin(), partials.end(), -1.f);
                    if (!pool.start_native(jobs, native_decode_tiles(up, down, (int) jobs.size(), true), fmt))
                        return fail("mixed native scheduling");
                    pool.wait();
                    for (int j = 0; j < used; ++j) {
                        if (std::memcmp(hidden.data() + j * kCpuNativeHqBytes, hq_ptr[indices[j]], kCpuNativeHqBytes) ||
                            std::memcmp(partials.data() + j * kLatent, op[indices[j]], kLatent * sizeof(float)))
                            return fail("mixed native tile offsets");
                    }
                    if (hidden[used * kCpuNativeHqBytes] != 0x5a || partials[used * kLatent] != -1.f)
                        return fail("mixed native tile guard");
                }
            }
            if (nt == 1 && up == down) {
                for (CpuTiles shape : {CpuTiles{128, 64}, {768, 64}, {256, 55}, {256, 0}})
                    if (pool.start_native({&job, 1}, shape, fmt)) return fail("invalid native tile accepted");
                std::vector<CpuGroup> jobs;
                std::vector<float> partials(129 * kLatent, -1.f);
                std::vector<uint8_t> hidden(127 * kCpuNativeHqBytes);
                for (int g = 0; g < 127; ++g)
                    jobs.push_back({blob.data(), rows.data(), 1, partials.data() + (127 - g) * kLatent,
                                    nullptr, hidden.data() + g * kCpuNativeHqBytes});
                // Alternate wide and tiny publications. The next batch reuses the buffers immediately.
                for (int j = 0; j < 1024; ++j) {
                    const int n = j % 128 == 0 ? 127 : 1;
                    const int first = n == 1 ? j % 127 : 0;
                    auto selected = std::span(jobs).subspan(first, n);
                    const int begin = 128 - first - n;
                    float* dst = partials.data() + begin * kLatent;
                    std::fill(dst - kLatent, dst + (n + 1) * kLatent, -1.f);
                    if (!pool.start_native(selected, {512, 64}, fmt)) return fail("native batch rejected");
                    if (j % 13 == 0) pool.set_active_workers(1 + j % 2);
                    pool.wait();
                    for (int g = 0; g < n; ++g)
                        if (std::memcmp(dst + g * kLatent, out_ref.data(), kLatent * sizeof(float)))
                            return fail("native pool epoch isolation");
                    for (int r = 0; r < kLatent; ++r)
                        if (dst[r - kLatent] != -1.f || dst[n * kLatent + r] != -1.f)
                            return fail("native pool output guards");
                }
            }
            for (int active : {1, 2}) {
                pool.set_active_workers(active);
                std::fill(hq.begin(), hq.end(), 0);
                std::fill(out.begin(), out.end(), 0.f);
                if (!pool.start_native({&job, 1}, {256, active == 1 ? 256 : 64}, fmt))
                    return fail("native pool start");
                pool.wait();
                if (std::memcmp(hq.data(), hq_ref.data(), hq.size()) != 0)
                    return fail("native pool hq parity");
                if (std::memcmp(out.data(), out_ref.data(), out_ref.size() * sizeof(float)) != 0)
                    return fail("native pool output parity");
            }
        }
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(20261224);
    std::vector<uint8_t> raw(kBlob);
    for (size_t i = 0; i < (size_t) kW1Bytes; ++i) raw[i] = (uint8_t) rng();
    for (size_t i = 0; i < (size_t) kHidden * (kLatent / 32); ++i)
        raw[(size_t) kW1Bytes + i] = (uint8_t) (125 + rng() % 6);
    for (size_t i = 0; i < (size_t) kW2Bytes; ++i) raw[(size_t) kW2Off + i] = (uint8_t) rng();
    for (size_t i = 0; i < (size_t) kLatent * (kHidden / 32); ++i)
        raw[(size_t) kW2ScalesOff + i] = (uint8_t) (125 + rng() % 6);
    if (!test_cpu(raw)) return 1;
    if (!test_pool_batches(raw)) return 1;
    if (!test_native_pool()) return 1;
    if (argc > 1 && std::strcmp(argv[1], "--cpu-only") == 0) {
        std::printf("column-major W_down CPU parity passed\n");
        return 0;
    }
    if (const int status = halo::test::require_gpu()) return status;
    if (!test_gpu(raw)) return 1;
    std::printf("column-major W_down parity passed\n");
    return 0;
}
