// Native Q8_0 rows against single-token ggml and dequantized double accumulation.
#include "halo/ggml/ggml.h"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/kq_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace cpu = halo::kernels::cpu;
using Bytes = std::vector<uint8_t>;
constexpr int T = 16;

int main() {
    if (!cpu::cpu_avx2_ok() || !cpu::cpu_avx512_ok()) return 77;
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto* op = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::mt19937 rng(401);
    std::normal_distribution<float> random;
    int checks = 0;
    double abs_max = 0, rel_max = 0;
    uint64_t hash = 14695981039346656037ULL;
    for (auto [width, inner] : {std::pair{2048,512}, {2560,640}, {5760,2304}, {96,32}}) {
        cpu::NativeFmt f;
        std::string error;
        if (!cpu::native_fmt(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, width, inner, f, error)) {
            std::printf("%s\n", error.c_str());
            return 1;
        }
        Bytes blob(f.bytes);
        for (bool gu : {true, false}) {
            const int n = gu ? width : inner, rows = gu ? inner : width;
            const size_t stride = gu ? f.gu_row : f.d_row;
            std::vector<float> src(n), w(n), x(n);
            std::vector<Bytes> acts(T, Bytes(stride));
            auto* weights = blob.data() + (gu ? 0 : f.down_off);
            for (int r = 0; r < rows * (gu ? 2 : 1); ++r) {
                for (float& v : src) v = random(rng) / std::sqrt(float(n));
                tr->from_float_ref(src.data(), weights + r * stride, n);
            }
            std::vector<float> ref(T * rows), got(T * rows);
            for (int t = 0; t < T; ++t) {
                for (float& v : src) v = t == 0 ? 0.f : t == 1 ? 1.f : t == 2 ? -1.f :
                    t == 3 ? (rng() % 2 ? 127.f : -127.f) : random(rng);
                op->from_float(src.data(), acts[t].data(), n);
                if (t == 4) {
                    // Underflowed blocks can contain -128 with a zero scale.
                    for (size_t b = 0; b < stride; b += tr->type_size) {
                        std::memset(acts[t].data() + b, 0, 2);
                        std::memset(acts[t].data() + b + 2, 0x80, 32);
                    }
                }
                tr->to_float(acts[t].data(), x.data(), n);
                for (int r = 0; r < rows; ++r) {
                    auto dot = [&](const uint8_t* row) {
                        float a;
                        op->vec_dot(n, &a, 0, row, 0, acts[t].data(), 0, 1);
                        tr->to_float(row, w.data(), n);
                        double b = 0;
                        for (int i = 0; i < n; ++i) b += double(w[i]) * x[i];
                        return std::pair{a, b};
                    };
                    auto [a, b] = dot(weights + r * stride);
                    if (gu) {
                        const auto [u, v] = dot(weights + f.up_off + r * stride);
                        a = (a / (1.f + std::exp(-a))) * u;
                        b = (b / (1. + std::exp(-b))) * v;
                    }
                    if (!std::isfinite(a) || !std::isfinite(b)) return 1;
                    ref[t * rows + r] = a;
                    abs_max = std::max(abs_max, std::abs(a - b));
                    rel_max = std::max(rel_max, std::abs(a - b) / std::max(1e-6, std::abs(b)));
                }
            }
            for (int nt : {1,2,3,4,5,6,7,8,9,16}) {
                for (int shift = 0; shift < T; ++shift) {
                    const void* act[T];
                    float* out[T];
                    for (int t = 0; t < nt; ++t) {
                        act[t] = acts[(shift + t) % T].data();
                        out[t] = got.data() + t * rows;
                    }
                    for (auto [lo, hi] : {std::pair{0,0}, {0,1}, {3,rows - 5}, {rows - 1,rows}, {0,rows}}) {
                        std::fill(got.begin(), got.end(), NAN);
                        if (gu) cpu::native_gu_rows(f, blob.data(), act, nt, out, lo, hi);
                        else cpu::native_down_rows(f, blob.data(), act, nt, out, lo, hi);
                        for (int t = 0; t < T; ++t) {
                            for (int r = 0; r < rows; ++r) {
                                const float& v = got[t * rows + r];
                                const float& expected = ref[((shift + t) % T) * rows + r];
                                const bool written = t < nt && lo <= r && r < hi;
                                if (written ? std::memcmp(&v, &expected, sizeof(v)) != 0 : !std::isnan(v)) {
                                    std::printf("mismatch gu=%d n=%d nt=%d shift=%d token=%d row=%d range=[%d,%d)\n",
                                                gu, n, nt, shift, t, r, lo, hi);
                                    return 1;
                                }
                            }
                        }
                        ++checks;
                    }
                }
            }
            // Last case writes every output. Hash its bytes in token order.
            const auto* bytes = reinterpret_cast<const unsigned char*>(got.data());
            for (size_t i = 0; i < got.size() * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ULL;
        }
    }
    std::printf("%d ranges, FNV1a %016llx, ggml bitwise equal, double max abs %.9g rel %.9g (floor 1e-6)\n",
                checks, (unsigned long long) hash, abs_max, rel_max);

    // Direct row callers need not have passed native_fmt's activation size check.
    const int n = int(cpu::kNativeActBytes / tr->type_size + 1) * int(tr->blck_size);
    const size_t bytes = ggml_row_size(GGML_TYPE_Q8_0, n);
    Bytes zeros(2 * bytes);
    const void* input = zeros.data();
    float sentinel = 42.f, *output = &sentinel;
    for (bool gu : {true, false}) {
        auto run = [&](int end) {
            if (gu) cpu::kq256_gu_rows(GGML_TYPE_Q8_0, zeros.data(), bytes, bytes, n, &input, 1, &output, 0, end);
            else cpu::kq256_rows(GGML_TYPE_Q8_0, zeros.data(), bytes, n, &input, 1, &output, 0, end);
        };
        run(0);
        try {
            run(1);
            std::printf("oversize Q8 row accepted gu=%d\n", gu);
            return 1;
        } catch (const std::invalid_argument&) {
            if (sentinel != 42.f) return 1;
        }
    }
    std::puts("oversize rejected");
}
