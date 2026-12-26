#include "mxfp4_host_model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

struct Errors {
    double absolute = 0, relative = 0, scaled = 0;
    int count = 0, different = 0;

    void add(double actual, double reference, double terms) {
        if (!std::isfinite(actual) || !std::isfinite(reference) || !std::isfinite(terms) || terms < 0) std::exit(1);
        const double error = std::abs(actual - reference);
        ++count;
        if (error == 0) return;
        if (reference == 0 || terms == 0) std::exit(1);
        ++different;
        absolute = std::max(absolute, error);
        relative = std::max(relative, error / std::abs(reference));
        scaled = std::max(scaled, error / terms);
    }

    void print(const char* field) const {
        std::printf("%s: %d values, %d differ, max abs %.10g, max rel %.10g, max scaled %.10g\n",
                    field, count, different, absolute, relative, scaled);
    }
};

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    constexpr int experts = 10, hidden = 4096, latent = 768;
    std::vector<float> gpu(experts * hidden + latent);
    std::ifstream input(argv[1], std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(gpu.data()), gpu.size() * sizeof(float)) || input.peek() != EOF) return 2;

    std::mt19937 rng(1419);
    std::vector<uint8_t> packed(experts * m5m::kBlobBytes);
    for (auto& value : packed) value = static_cast<uint8_t>(rng());
    for (size_t offset = 0; offset < packed.size(); offset += m5m::kW2Off)
        for (int j = m5m::kW1Bytes; j < m5m::kW2Off; ++j) packed[offset + j] = 120 + rng() % 6;
    std::vector<float> x(latent);
    for (auto& value : x) value = (static_cast<int>(rng() % 257) - 128) / 128.0f;

    Errors w1, w2;
    std::vector<double> sum(latent), scale(latent);
    for (int e = 0; e < experts; ++e) {
        const auto* blob = packed.data() + e * m5m::kBlobBytes;
        const float* h = gpu.data() + e * hidden;
        double terms = 0;
        for (int r = 0; r < hidden; ++r) {
            const double dot = m5m::dot_row_ref(blob + r * 384, blob + m5m::kW1Bytes + r * 24, 384, x.data(), &terms);
            const float expected = m5m::clamped_relu2(static_cast<float>(dot));
            w1.add(h[r], expected, expected);
            if (h[r] != expected) {
                float lanes[32];
                const float warp = m5m::dot_row(blob + r * 384, blob + m5m::kW1Bytes + r * 24, 384, x.data(), true, lanes);
                const float cl = 16.f * std::tanh(warp / 16.f);
                std::printf("expert %d row %d: dot %a, host warp %a, clamp bits %08x, CPU %g, GPU %g\n",
                            e, r, dot, warp, m5m::bits(cl), expected, h[r]);
            }
        }
        for (int r = 0; r < latent; ++r) {
            const double dot = m5m::dot_row_ref(blob + m5m::kW2Off + r * 2048, blob + m5m::kW2ScalesOff + r * 128,
                                                2048, h, &terms);
            sum[r] += 0.1f * dot;
            scale[r] += 0.1f * terms;
        }
    }
    for (int r = 0; r < latent; ++r) w2.add(gpu[experts * hidden + r], sum[r], scale[r]);
    w1.print("W1 after activation");
    w2.print("W2 after expert combination");
    return w1.different != 0 || w2.scaled >= 1e-5;
}
