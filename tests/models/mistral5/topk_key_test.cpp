// tests/models/mistral5/topk_key_test.cpp - the GPU indexer top-k's total-order key against the CPU comparator
// (score descending, ties to the lower index, -0 == +0), host only.
#include "models/mistral5/topk_key.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    std::mt19937 rng(12345);
    for (int round = 0; round < 200; ++round) {
        const int n = 1 + (int) (rng() % 5000);
        std::vector<float> s((size_t) n);
        std::uniform_int_distribution<int> kind(0, 3);
        for (int i = 0; i < n; ++i) {
            const int k = kind(rng);
            if (k == 0) s[(size_t) i] = (float) ((int) (rng() % 11) - 5);   // many ties
            else if (k == 1) s[(size_t) i] = (rng() & 1) ? 0.0f : -0.0f;    // signed zero ties
            else if (k == 2) s[(size_t) i] = (float) (int) rng() * 1e-3f;
            else s[(size_t) i] = std::uniform_real_distribution<float>(-10.f, 10.f)(rng);
        }
        std::vector<int32_t> host((size_t) n);
        std::iota(host.begin(), host.end(), 0);
        std::sort(host.begin(), host.end(), [&](int32_t a, int32_t b) {
            if (s[(size_t) a] != s[(size_t) b]) return s[(size_t) a] > s[(size_t) b];
            return a < b;
        });
        std::vector<uint64_t> keys((size_t) n);
        for (int i = 0; i < n; ++i) keys[(size_t) i] = topk_order_key(s[(size_t) i], i);
        std::vector<int32_t> gpu((size_t) n);
        std::iota(gpu.begin(), gpu.end(), 0);
        std::sort(gpu.begin(), gpu.end(), [&](int32_t a, int32_t b) {
            return keys[(size_t) a] > keys[(size_t) b];
        });
        check(host == gpu, "key order matches CPU comparator");
        const int k = std::min(n, 2048);
        std::vector<uint64_t> keyvals;
        for (int i = 0; i < n; ++i) keyvals.push_back(keys[(size_t) i]);
        std::partial_sort(keyvals.begin(), keyvals.begin() + k, keyvals.end(), std::greater<uint64_t>());
        for (int i = 0; i < k; ++i) {
            const int32_t id = (int32_t) (0xFFFFFFFFu - (uint32_t) (keyvals[(size_t) i] & 0xFFFFFFFFu));
            check(id == host[(size_t) i], "top-k key decodes to the CPU top-k index");
        }
        if (failures != 0) break;
    }
    if (failures != 0) return 1;
    std::printf("all topk key tests passed\n");
    return 0;
}
