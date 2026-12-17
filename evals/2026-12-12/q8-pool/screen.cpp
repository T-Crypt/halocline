// CPU layer screen. The reference uses one token at a time, outside the timers.
#include "halo/core/model_file.hpp"
#include "halo/ggml/ggml.h"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace cpu = halo::kernels::cpu;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
constexpr int H = 2048, F = 512, T = 8, N = 112;

double us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    if (argc != 2 || !cpu::cpu_avx2_ok() || !cpu::cpu_avx512_ok()) return 2;
    halo::core::ModelFile pack;
    Bytes text;
    std::string err;
    if (!pack.open(argv[1], err) || !pack.read("experts.layout", text, err) ||
        !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 40, 256, err, H, F)) {
        std::printf("layout: %s\n", err.c_str());
        return 1;
    }
    const auto& layout = cpu::expert_layout();
    const auto range = pack.range("experts");
    if (layout.total != range.bytes || layout.n_expert != 256 || layout.fmt.empty()) return 1;
    const auto& f = layout.fmt.front();
    for (const auto& fmt : layout.fmt)
        if (fmt.gu_type != GGML_TYPE_Q8_0 || fmt.up_type != fmt.gu_type || fmt.d_type != fmt.gu_type ||
            fmt.bytes != f.bytes || fmt.swiglu_limit != 0.f) return 1;
    Bytes weights(N * f.bytes);
    for (int i = 0; i < N; ++i) {
        if (!halo::core::read_range_at(range, layout.blob_offset(i % 40, (37 * i + 5) % 256),
                                       weights.data() + i * f.bytes, f.bytes, err)) {
            std::printf("read: %s\n", err.c_str());
            return 1;
        }
    }
    std::mt19937 rng(17);
    std::normal_distribution<float> normal;
    Bytes act(T * f.act_bytes), hidden(T * f.h_bytes);
    const void *x[T], *h[T];
    float in[H], mid[T][F], *ff[T], out[T][H], *dst[T];
    for (int t = 0; t < T; ++t) {
        for (float& v : in) v = normal(rng);
        x[t] = act.data() + t * f.act_bytes;
        cpu::native_quant_act(f, in, act.data() + t * f.act_bytes);
        h[t] = hidden.data() + t * f.h_bytes;
        ff[t] = mid[t];
        dst[t] = out[t];
    }
    std::vector<float> ref(N * T * H);
    for (int i = 0; i < N; ++i) {
        const auto* blob = weights.data() + i * f.bytes;
        for (int t = 0; t < T; ++t) {
            float* expected = &ref[(i * T + t) * H];
            cpu::native_gu_rows(f, blob, x + t, 1, ff + t, 0, F);
            cpu::native_quant_h(f, mid[t], hidden.data() + t * f.h_bytes);
            cpu::native_down_rows(f, blob, h + t, 1, &expected, 0, H);
        }
    }
    if (!std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); })) return 1;
    const std::vector<int> skew{8,6,5,4,3,2,2,2,1,1,1,1,1,1};
    double gu = 0, quant = 0, down = 0;
    for (int i = 0; i < N; ++i) {
        const auto* blob = weights.data() + i * f.bytes;
        const int nt = skew[i % skew.size()];
        auto a = Clock::now();
        cpu::native_gu_rows(f, blob, x, nt, ff, 0, F);
        gu += us(a);
        a = Clock::now();
        for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, mid[t], hidden.data() + t * f.h_bytes);
        quant += us(a);
        a = Clock::now();
        cpu::native_down_rows(f, blob, h, nt, dst, 0, H);
        down += us(a);
        if (std::memcmp(out, &ref[i * T * H], nt * sizeof(out[0]))) return 1;
    }
    const auto cores = cpu::physical_cores(false);
    if (cores.size() < 2) return 2;
    cpu::ExpertPool pool((int) cores.size() - 1);
    std::printf("%d %zu %.1f %.2f %.1f", pool.active_workers(), weights.size(), gu / 8, quant / 8, down / 8);
    auto bench = [&](const std::vector<int>& shape) {
        const int n = (int) shape.size(), entries = std::accumulate(shape.begin(), shape.end(), 0);
        std::vector<cpu::ExpertJobMulti> jobs(n);
        std::vector<float> got(entries * H);
        std::vector<double> times;
        for (int it = 0; it < 432; ++it) {
            std::fill(got.begin(), got.end(), NAN);
            int k = 0;
            for (int e = 0; e < n; ++e) {
                auto& j = jobs[e];
                j.blob = weights.data() + ((it * n + e) % N) * f.bytes;
                j.nt = shape[e];
                for (int t = 0; t < j.nt; ++t) {
                    j.nact[t] = x[(t + e + it) % T];
                    j.out[t] = got.data() + k++ * H;
                }
            }
            const auto a = Clock::now();
            pool.run_split_multi_native(f, jobs.data(), n);
            const double elapsed = us(a);
            if (it >= 48) times.push_back(elapsed);
            for (int e = 0; e < n; ++e) {
                const int i = (it * n + e) % N;
                for (int t = 0; t < shape[e]; ++t) {
                    const int tok = (t + e + it) % T;
                    if (std::memcmp(jobs[e].out[t], &ref[(i * T + tok) * H], H * sizeof(float))) {
                        std::printf(" mismatch iteration %d expert %d token %d\n", it, e, t);
                        return false;
                    }
                }
            }
        }
        std::sort(times.begin(), times.end());
        std::printf(" %.1f/%.1f/%.1f", times[times.size()/2], times[times.size()*95/100], times[times.size()*99/100]);
        return true;
    };
    if (!bench(skew) || !bench({skew.rbegin(), skew.rend()}) || !bench({3,3,3,3,3,3,3,3,3,3,2,2,2,2}) ||
        !bench({2,1}) || !bench({1,1}) || !bench({3,1,4,2,7,1,5,2,2,1,2,2,3,3}) ||
        !bench(std::vector<int>(16, 2)) || !bench(std::vector<int>(8, 8)) || !bench({2})) return 1;
    std::puts(" equal");
}
