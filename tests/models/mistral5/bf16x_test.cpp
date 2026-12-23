// tests/models/mistral5/bf16x_test.cpp - BF16X packing, lossless overflow table and GPU projections.
#include "halo/models/mistral5/bf16x.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace halo::models::mistral5;
using namespace halo::models::mistral5::kernels;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct Device {
    void* p = nullptr;
    size_t bytes = 0;
    Device() = default;
    explicit Device(size_t n) : bytes(n) {
        if (n && cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    void upload(const void* src, size_t n) {
        require(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    }
    void download(void* dst, size_t n) const {
        require(cudaMemcpy(dst, p, n, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
    }
};

void run() {
    constexpr int rows = 64, cols = 256, blocks = cols / 32;
    std::vector<uint16_t> src((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            for (int j = 0; j < 32; ++j) {
                const int k = b * 32 + j;
                uint16_t bits;
                if (j == 0) bits = (uint16_t) (200u << 7);
                else if (j == 1) bits = 0;
                else if (j == 2) bits = (uint16_t) ((1u << 15) | (5u << 7) | 3u);
                else if (j == 3) bits = (uint16_t) ((190u << 7) | (uint16_t) (r & 127));
                else {
                    const uint16_t sign = (uint16_t) ((r + k) & 1) << 15;
                    const uint16_t expo = (uint16_t) (100 + (r * 7 + k * 3) % 120);
                    const uint16_t mant = (uint16_t) (r * 13 + k * 5) & 0x7F;
                    bits = (uint16_t) (sign | (expo << 7) | mant);
                }
                src[(size_t) r * cols + k] = bits;
            }
        }
    }

    bf16x::HostTensor near, loss;
    std::string err;
    require(bf16x::encode_host(src.data(), cols, rows, false, near, err) == 0 && err.empty(), "near encode");
    const uint64_t n_ovf = bf16x::encode_host(src.data(), cols, rows, true, loss, err);
    require(err.empty() && n_ovf > 0 && loss.entry_count() == n_ovf, "lossless encode overflow count");
    check(near.blocks.size() == (size_t) rows * blocks * bf16x::kBlockBytes, "near block bytes");
    check(loss.blocks.size() == near.blocks.size(), "lossless block bytes");
    check(loss.row_off.size() == (size_t) rows + 1 && loss.row_off.back() == n_ovf, "lossless row offsets");

    // Host round trip: lossless exact; near matches everywhere except the clamped exponents.
    std::vector<uint16_t> dec_near((size_t) rows * cols), dec_loss((size_t) rows * cols);
    int mismatches = 0;
    for (int r = 0; r < rows; ++r) {
        bf16x::decode_row_host(near, r, dec_near.data() + (size_t) r * cols);
        bf16x::decode_row_host(loss, r, dec_loss.data() + (size_t) r * cols);
        for (int k = 0; k < cols; ++k) {
            const size_t at = (size_t) r * cols + k;
            if (dec_loss[at] != src[at]) ++failures;
            if (dec_near[at] != src[at]) ++mismatches;
        }
    }
    check(mismatches > 0, "synthetic tensor exercises near-lossless clamping");
    bool loss_exact = true;
    for (size_t i = 0; i < src.size(); ++i) loss_exact = loss_exact && dec_loss[i] == src[i];
    check(loss_exact, "lossless host round trip");

    Device dblocks(near.blocks.size() + 16);
    dblocks.upload(near.blocks.data(), near.blocks.size());
    Device drow_off((loss.row_off.size() * sizeof(uint32_t)));
    drow_off.upload(loss.row_off.data(), loss.row_off.size() * sizeof(uint32_t));
    Device dentries(loss.entries.empty() ? 4 : loss.entries.size() * sizeof(uint16_t));
    if (!loss.entries.empty()) dentries.upload(loss.entries.data(), loss.entries.size() * sizeof(uint16_t));
    Device dloss_blocks(loss.blocks.size() + 16);
    dloss_blocks.upload(loss.blocks.data(), loss.blocks.size());

    Bf16xWeight wn{};
    wn.blocks = reinterpret_cast<const uint8_t*>(dblocks.p);
    wn.row_blocks = blocks;
    Bf16xWeight wl{};
    wl.blocks = reinterpret_cast<const uint8_t*>(dloss_blocks.p);
    wl.row_blocks = blocks;
    wl.lossless = true;
    wl.row_off = reinterpret_cast<const uint32_t*>(drow_off.p);
    wl.entries = reinterpret_cast<const uint16_t*>(dentries.p);

    Device dout_src((size_t) rows * cols * 2);
    bf16x_to_bf16(wn, reinterpret_cast<uint16_t*>(dout_src.p), cols, rows, nullptr);
    require(cudaDeviceSynchronize() == cudaSuccess, "dequant near sync");
    std::vector<uint16_t> got((size_t) rows * cols);
    dout_src.download(got.data(), got.size() * 2);
    check(got == dec_near, "GPU near dequant matches host");
    bf16x_to_bf16(wl, reinterpret_cast<uint16_t*>(dout_src.p), cols, rows, nullptr);
    require(cudaDeviceSynchronize() == cudaSuccess, "dequant lossless sync");
    dout_src.download(got.data(), got.size() * 2);
    check(got == src, "GPU lossless dequant is exact");

    // Projections against a CPU reference over the decoded weights.
    constexpr int n_tok = 4;
    std::vector<float> x((size_t) n_tok * cols);
    for (int t = 0; t < n_tok; ++t)
        for (int k = 0; k < cols; ++k) x[(size_t) t * cols + k] = (float) (((t + 1) * (k + 3) % 19) - 9) * 0.03125f;
    Device dx(x.size() * sizeof(float)), dy((size_t) n_tok * rows * sizeof(float));
    dx.upload(x.data(), x.size() * sizeof(float));
    const auto cpu_proj = [&](const std::vector<uint16_t>& w, int n_out) {
        std::vector<float> y((size_t) n_tok * n_out, 0.f);
        for (int t = 0; t < n_tok; ++t)
            for (int o = 0; o < n_out; ++o) {
                double sum = 0.0;
                for (int k = 0; k < cols; ++k) {
                    uint32_t bits = (uint32_t) w[(size_t) o * cols + k] << 16;
                    float f;
                    std::memcpy(&f, &bits, sizeof f);
                    sum += (double) f * (double) x[(size_t) t * cols + k];
                }
                y[(size_t) t * n_out + o] = (float) sum;
            }
        return y;
    };
    const auto compare_y = [&](const std::vector<float>& got_y, const std::vector<float>& ref, const std::string& what) {
        float max_abs = 0.f, max_ref = 0.f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(got_y[i] - ref[i]));
            max_ref = std::max(max_ref, std::fabs(ref[i]));
        }
        check(max_ref > 1.f && max_abs < 2e-3f * max_ref, what + " relative error");
    };
    for (int mode = 0; mode < 2; ++mode) {
        const Bf16xWeight& w = mode == 0 ? wn : wl;
        const std::vector<uint16_t>& decoded = mode == 0 ? dec_near : src;
        bf16x_proj(w, reinterpret_cast<const float*>(dx.p), reinterpret_cast<float*>(dy.p), cols, rows, n_tok, false,
                   nullptr);
        require(cudaDeviceSynchronize() == cudaSuccess, "proj sync");
        std::vector<float> got_y((size_t) n_tok * rows);
        dy.download(got_y.data(), got_y.size() * sizeof(float));
        compare_y(got_y, cpu_proj(decoded, rows), mode == 0 ? "near proj" : "lossless proj");
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    try {
        run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bf16x_test: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::puts("bf16x_test: PASS");
    return 0;
}
