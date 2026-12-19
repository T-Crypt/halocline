// tests/models/qwen4exp/kernels/proxy_list_check.hpp - the drawn drafts' proxy list kernels against the argmax ones.
//
// A list call (q5k/q6k/q80_proxy_list) on the inputs of an argmax call (..._proxy_top1) must give the same pick and
// probability bits, and a list of the rows it rescored: ascending head rows the map keeps, at most 64, the best of
// them the pick, and each score the row's exact logit (within 1e-4 relative of the head's own logits, which another
// kernel computed).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct ProxyListBufs {
    int32_t* rows = nullptr;
    float* ex = nullptr;
    int32_t* n = nullptr;
    int* id = nullptr;
    float* p = nullptr;
    bool alloc() {
        return cudaMalloc(&rows, 64 * 4) == cudaSuccess && cudaMalloc(&ex, 64 * 4) == cudaSuccess &&
               cudaMalloc(&n, 4) == cudaSuccess && cudaMalloc(&id, 4) == cudaSuccess && cudaMalloc(&p, 4) == cudaSuccess;
    }
    void release() { cudaFree(rows); cudaFree(ex); cudaFree(n); cudaFree(id); cudaFree(p); }
};

struct ProxyListCheck {
    int calls = 0, bad_pick = 0, bad_list = 0, max_n = 0;
    double max_rel = 0;
    // after the argmax call left (id, p) and the list call its outputs in b (the stream synced)
    void compare(const ProxyListBufs& b, int id, float p, const std::vector<int32_t>& map, const std::vector<float>& exact) {
        ++calls;
        int lid = 0, n = 0;
        float lp = 0;
        cudaMemcpy(&lid, b.id, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&lp, b.p, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&n, b.n, 4, cudaMemcpyDeviceToHost);
        bad_pick += lid != id || std::memcmp(&lp, &p, 4) != 0;
        if (n < 0 || n > 64) { ++bad_list; return; }
        max_n = std::max(max_n, n);
        std::vector<int32_t> rows((size_t) n);
        std::vector<float> ex((size_t) n);
        if (n > 0) {
            cudaMemcpy(rows.data(), b.rows, (size_t) n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ex.data(), b.ex, (size_t) n * 4, cudaMemcpyDeviceToHost);
        }
        int best = -1;
        for (int i = 0; i < n; ++i) {
            const int r = rows[(size_t) i];
            if (r < 0 || r >= (int) map.size() || map[(size_t) r] < 0 || (i > 0 && r <= rows[(size_t) i - 1])) { ++bad_list; return; }
            const double rel = std::fabs((double) ex[(size_t) i] - (double) exact[(size_t) r]) /
                               std::max(1.0, std::fabs((double) exact[(size_t) r]));
            max_rel = std::max(max_rel, rel);
            if (best < 0 || ex[(size_t) i] > ex[(size_t) best] || (ex[(size_t) i] == ex[(size_t) best] && r < rows[(size_t) best]))
                best = i;
        }
        if (n > 0 && map[(size_t) rows[(size_t) best]] != id) ++bad_list;
    }
    bool ok() const { return calls > 0 && bad_pick == 0 && bad_list == 0 && max_rel < 1e-4; }
    void report(const char* what) const {
        std::printf("%s list: %d calls, %d picks or probabilities differ from the argmax kernel's, %d bad lists, up to %d "
                    "rows, score rel diff max %.2e%s\n",
                    what, calls, bad_pick, bad_list, max_n, max_rel, ok() ? "" : "  FAIL");
    }
};
