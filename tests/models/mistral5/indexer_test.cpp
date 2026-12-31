// tests/models/mistral5/indexer_test.cpp - GPU parity of the mistral5 indexer score and top-k kernels.
// Run on the card: mistral5_indexer_test.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
float warp_sum_ref(const float* in) {
    float a[32];
    for (int i = 0; i < 32; ++i) a[i] = in[i];
    for (int off = 16; off > 0; off >>= 1) {
        float b[32];
        for (int l = 0; l < 32; ++l) b[l] = a[l] + ((l + off < 32) ? a[l + off] : 0.0f);
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
void check_topk_ws_host_case(const char* what, const std::vector<float>& scores, int n_rows, int row_stride,
                             int n_base, int n_inc, int k, void* ws, bool check_dynamic) {
    using namespace halo::models::mistral5::kernels;
    const size_t out_elems = (size_t) n_rows * (size_t) k;
    float* d_scores = nullptr;
    int32_t *d_ref = nullptr, *d_got = nullptr, *d_dyn = nullptr, *d_pos = nullptr;
    bool ok = cudaMalloc((void**) &d_scores, scores.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &d_ref, out_elems * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &d_got, out_elems * sizeof(int32_t)) == cudaSuccess;
    if (check_dynamic) {
        ok = ok && cudaMalloc((void**) &d_dyn, out_elems * sizeof(int32_t)) == cudaSuccess &&
             cudaMalloc((void**) &d_pos, sizeof(int32_t)) == cudaSuccess;
    }
    if (!ok) {
        check(false, what);
        cudaFree(d_scores);
        cudaFree(d_ref);
        cudaFree(d_got);
        cudaFree(d_dyn);
        cudaFree(d_pos);
        return;
    }
    int32_t zero = 0;
    ok = cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (check_dynamic) ok = ok && cudaMemcpy(d_pos, &zero, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
    indexer_topk(d_scores, n_rows, row_stride, n_base, n_inc, k, d_ref, nullptr);
    indexer_topk_ws_host(d_scores, n_rows, row_stride, n_base, n_inc, k, d_got, ws, nullptr);
    if (check_dynamic)
        indexer_topk_dyn_ws(d_scores, n_rows, d_pos, n_base, row_stride, n_inc, k, d_dyn, ws, nullptr);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    std::vector<int32_t> ref(out_elems, -7), got(out_elems, -7), dyn;
    if (check_dynamic) dyn.assign(out_elems, -7);
    if (ok) {
        ok = cudaMemcpy(ref.data(), d_ref, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(got.data(), d_got, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (check_dynamic)
            ok = ok && cudaMemcpy(dyn.data(), d_dyn, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (!ok) {
        check(false, what);
    } else {
        bool same = true;
        for (int r = 0; r < n_rows && same; ++r) {
            const int n = n_base + r * n_inc;
            const int take = std::min(n, k);
            for (int i = 0; i < take; ++i) {
                const size_t at = (size_t) r * (size_t) k + (size_t) i;
                if (ref[at] != got[at] || (check_dynamic && ref[at] != dyn[at])) {
                    same = false;
                    break;
                }
            }
        }
        check(same, what);
    }
    cudaFree(d_scores);
    cudaFree(d_ref);
    cudaFree(d_got);
    cudaFree(d_dyn);
    cudaFree(d_pos);
}
}  // namespace

int main() {
    using namespace halo::models::mistral5::kernels;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);

    // scores: same geometry and four-head formula; compare to a CPU transcription.
    for (int n : {1, 3, 16, 17, 300}) {
        std::vector<float> q(4 * 128), w(4), scores((size_t) n);
        std::vector<uint16_t> kc((size_t) n * 128);
        for (float& v : q) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
        float *dq = nullptr, *dw = nullptr, *ds = nullptr;
        uint16_t* dk = nullptr;
        check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "malloc q");
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "malloc w");
        check(cudaMalloc((void**) &ds, scores.size() * 4) == cudaSuccess, "malloc scores");
        check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "malloc kc");
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
        indexer_scores(dq, dw, 0.044194173824159216f, dk, n, 4, 128, ds, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(scores.data(), ds, scores.size() * 4, cudaMemcpyDeviceToHost);
        double max_err = 0.0;
        for (int s = 0; s < n; ++s) {
            float total = 0.f;
            for (int h = 0; h < 4; ++h) {
                float dot = 0.f;
                for (int seg = 0; seg < 4; ++seg) {
                    float prod[32];
                    for (int l = 0; l < 32; ++l) {
                        const int d = seg * 32 + l;
                        const float kv = halo::kernels::f32_from_bf16(kc[(size_t) s * 128 + d]);
                        prod[l] = q[(size_t) h * 128 + d] * kv;
                    }
                    dot += warp_sum_ref(prod);
                }
                total += std::max(dot, 0.f) * w[(size_t) h];
            }
            const float ref = total * 0.044194173824159216f;
            max_err = std::max(max_err, (double) std::fabs(ref - scores[(size_t) s]));
        }
        check(max_err < 1e-4, "indexer_scores parity");
        cudaFree(dq); cudaFree(dw); cudaFree(ds); cudaFree(dk);
    }

    {
        constexpr int rows = 7, width = 259, pitch = 277;
        std::vector<float> dots(rows * 4 * width), weights(rows * 4), got(rows * pitch, -777.f), expected = got;
        for (int i = 0; i < rows * 4; ++i) {
            weights[i] = (float) (i % 5 - 2);
            for (int j = 0; j < width; ++j) dots[i * width + j] = (float) ((i + j) % 17 - 8);
        }
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j <= width - rows + r; ++j) {
                float sum = 0.f;
                for (int h = 4 * r; h < 4 * r + 4; ++h)
                    sum += weights[h] * std::max(0.f, dots[h * width + j]);
                expected[r * pitch + j] = sum * 0.5f;
            }
        }
        float *dd = nullptr, *dw = nullptr, *ds = nullptr;
        if (cudaMalloc(&dd, dots.size() * 4) != cudaSuccess || cudaMalloc(&dw, weights.size() * 4) != cudaSuccess ||
            cudaMalloc(&ds, got.size() * 4) != cudaSuccess) return 1;
        check(cudaMemcpy(dd, dots.data(), dots.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "head dots");
        check(cudaMemcpy(dw, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "head weights");
        check(cudaMemcpy(ds, got.data(), got.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "head sentinel");
        indexer_sum_heads(dd, dw, width, rows, 0.5f, ds, pitch, nullptr);
        check(cudaMemcpy(got.data(), ds, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "head result");
        check(got == expected, "tensor scores preserve head order, causal limit and pitch");
        cudaFree(ds); cudaFree(dw); cudaFree(dd);
    }

    // top-k: exact indices and order against score-desc, index-asc.
    for (int n : {1, 2, 17, 32, 33, 128, 512, 1023, 1024, 2047, 2048, 2049, 5000, 65536, 65537}) {
        std::vector<float> s((size_t) n);
        for (int i = 0; i < n; ++i) {
            const int kind = n == 65537 ? 1 : (int) (rng() % 4);
            if (kind == 0) s[(size_t) i] = (float) ((int) (rng() % 9) - 4);
            else if (kind == 1) s[(size_t) i] = (rng() & 1) ? 0.f : -0.f;
            else s[(size_t) i] = dist(rng);
        }
        std::vector<int32_t> ref((size_t) n);
        std::iota(ref.begin(), ref.end(), 0);
        std::sort(ref.begin(), ref.end(), [&](int32_t a, int32_t b) {
            if (s[(size_t) a] != s[(size_t) b]) return s[(size_t) a] > s[(size_t) b];
            return a < b;
        });
        const int k = 2048;
        const int kk = std::min(k, n);
        float* dsc = nullptr;
        int32_t* dout = nullptr;
        check(cudaMalloc((void**) &dsc, s.size() * 4) == cudaSuccess, "malloc scores");
        check(cudaMalloc((void**) &dout, (size_t) k * 4) == cudaSuccess, "malloc out");
        cudaMemcpy(dsc, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dout, 0xFF, (size_t) k * 4);
        indexer_topk(dsc, 1, 0, n, 0, k, dout, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> got((size_t) k, -1);
        cudaMemcpy(got.data(), dout, (size_t) k * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int i = 0; i < kk; ++i) ok = ok && got[(size_t) i] == ref[(size_t) i];
        if (!ok) std::printf("FAIL top-k n=%d\n", n);
        if (!ok) ++failures;
        cudaFree(dsc);
        cudaFree(dout);
    }
    {
        constexpr int count[] = {0, 2049, 1, 17, 128, 65537, 16383, 8193};
        constexpr int pitch = 65541, rows = 8, k = 2048;
        std::vector<float> scores(pitch * rows, 1e9f);
        std::vector<int> expected(k * rows, 0x52525252), actual(k * rows);
        float* device = nullptr;
        int* selected = nullptr;
        void* ws = nullptr;
        if (cudaMalloc(&device, scores.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&selected, actual.size() * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&ws, indexer_topk_workspace_bytes()) != cudaSuccess) return 1;
        TopkBatch batch{};
        for (int i = 0; i < rows; ++i) {
            const int n = count[i];
            if (n == 0) continue;
            const size_t start = (rows - 1 - i) * pitch;
            batch.row[i] = {device + start, n};
            float* sc = scores.data() + start;
            for (int j = 0; j < n; ++j) {
                sc[j] = j % 7 == 0 ? dist(rng) : (j & 1) ? -0.f : 0.f;
                if (i == 5) sc[j] = j < k - 2 ? 1.f : j >= 65534 ? 0.f : -1.f;
            }
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [sc](int a, int b) { return sc[a] > sc[b]; });
            std::copy_n(order.begin(), std::min(n, k), expected.begin() + i * k);
        }
        check(cudaMemcpy(device, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload independent scores");
        for (bool large : {false, true}) {
            check(cudaMemset(selected, 0x52, actual.size() * sizeof(int)) == cudaSuccess, "poison session selection");
            indexer_topk_sessions(batch, rows, k, selected, large ? ws : nullptr, nullptr);
            check(cudaMemcpy(actual.data(), selected, actual.size() * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      actual == expected, "session top-k preserves bypassed rows, tails and position ties");
        }
        cudaFree(ws);
        cudaFree(selected);
        cudaFree(device);
    }
    {
        void* topk_ws = nullptr;
        check(cudaMalloc(&topk_ws, indexer_topk_workspace_bytes()) == cudaSuccess, "topk workspace malloc");
        if (topk_ws == nullptr) return 1;
        constexpr int k = 2048;
        for (int n : {1, 2, 17, 2047, 2048, 2049, 4096, 6143, 6144, 6145, 8191, 8192, 8193, 16383, 16384, 16385}) {
            std::vector<float> s((size_t) n);
            for (int i = 0; i < n; ++i) s[(size_t) i] = 1.0f + (float) (i % 1000) * 0.0005f;
            char label[96];
            std::snprintf(label, sizeof label, "topk ws host parity n=%d", n);
            check_topk_ws_host_case(label, s, 1, n, n, 0, k, topk_ws, true);
        }
        {
            const int n = 5000;
            std::vector<float> s((size_t) n);
            for (int i = 0; i < n; ++i) {
                if (i < 100) s[(size_t) i] = 2.0f + (float) i * 0.001f;
                else s[(size_t) i] = (i % 7 == 0) ? -1.0f : 1.0f;
            }
            check_topk_ws_host_case("topk ws host ties at cutoff", s, 1, n, n, 0, k, topk_ws, false);
        }
        {
            const int n = 3000;
            std::vector<float> s((size_t) n);
            for (int i = 0; i < n; ++i) {
                if (i < 10) s[(size_t) i] = 1.0f;
                else s[(size_t) i] = (i & 1) ? 0.0f : -0.0f;
            }
            check_topk_ws_host_case("topk ws host signed zeros at cutoff", s, 1, n, n, 0, k, topk_ws, false);
        }
        {
            const int n = 65537;
            std::vector<float> s((size_t) n);
            for (int i = 0; i < n; ++i) s[(size_t) i] = (i & 1) ? 0.0f : -0.0f;
            check_topk_ws_host_case("topk ws host signed-zero ties n=65537", s, 1, n, n, 0, k, topk_ws, true);
        }
        {
            const int n = 100000;
            std::vector<float> s((size_t) n);
            for (int i = 0; i < n; ++i) s[(size_t) i] = 1.0f + (float) (i % 1000) * 0.0005f;
            check_topk_ws_host_case("topk ws host repeated scores n=100000", s, 1, n, n, 0, k, topk_ws, true);
        }
        {
            constexpr int high = 2047, selected = 6144, n = high + selected;
            std::vector<float> s((size_t) n);
            for (int i = 0; i < high; ++i) s[(size_t) i] = 2.0f + (float) i * 0.0001f;
            for (int i = high; i < n; ++i) s[(size_t) i] = 1.0f + (float) (i % 1000) * 0.0005f;
            check_topk_ws_host_case("topk ws isolated boundary n=8191", s, 1, n, n, 0, k, topk_ws, true);
        }
        {
            constexpr int n = 131077;
            std::vector<float> s(n, -1.f);
            for (int i = 0; i < k - 2; ++i) s[i] = 1.f;
            for (int i : {65535, 131072, n - 1}) s[i] = i & 1 ? 0.f : -0.f;
            check_topk_ws_host_case("topk ws late cutoff tie across blocks", s, 1, n, n, 0, k, topk_ws, true);
        }
        {
            constexpr int rows = 8, stride = 2700, n_base = 500, n_inc = 300;
            std::vector<float> s((size_t) rows * stride);
            for (int r = 0; r < rows; ++r) {
                const int n = n_base + r * n_inc;
                for (int c = 0; c < stride; ++c) s[(size_t) r * stride + c] = 1000.0f;
                for (int c = 0; c < n; ++c) {
                    const int t = (c + r * 37) % 11;
                    float v;
                    if (t == 0) v = (c & 1) ? 0.0f : -0.0f;
                    else if (t == 1) v = 1.0f + (float) ((c * 13 + r * 7) % 97) * 0.001f;
                    else v = (float) t - 5.0f;
                    s[(size_t) r * stride + c] = v;
                }
            }
            check_topk_ws_host_case("topk ws mixed causal widths", s, rows, stride, n_base, n_inc, k, topk_ws, true);
        }
        {
            constexpr int rows = 128, stride = 5000, n_base = 4000, n_inc = 2;
            std::vector<float> s((size_t) rows * stride);
            for (int r = 0; r < rows; ++r) {
                const int n = n_base + r * n_inc;
                for (int c = 0; c < stride; ++c) s[(size_t) r * stride + c] = 2000.0f;
                for (int c = 0; c < n; ++c)
                    s[(size_t) r * stride + c] = 1.0f + (float) ((c * (r + 3) + r * 19) % 997) * 0.0005f;
            }
            check_topk_ws_host_case("topk ws host 128-row batch", s, rows, stride, n_base, n_inc, k, topk_ws, false);
        }
        {
            constexpr int rows = 16, stride = 200000, n_base = 180000, n_inc = 7;
            std::vector<float> s((size_t) rows * stride);
            for (int r = 0; r < rows; ++r) {
                const int n = n_base + r * n_inc;
                for (int c = 0; c < stride; ++c) s[(size_t) r * stride + c] = 900.0f;
                for (int c = 0; c < n; ++c)
                    s[(size_t) r * stride + c] = 1.0f + (float) ((c * (r + 7) + r * 29) % 1009) * 0.0005f;
            }
            check_topk_ws_host_case("topk ws host 16-row long batch", s, rows, stride, n_base, n_inc, k, topk_ws,
                                    false);
        }
        {
            constexpr int rows = 256, stride = 2500, n_base = 2000, n_inc = 1;
            std::vector<float> s((size_t) rows * stride);
            for (int r = 0; r < rows; ++r) {
                const int n = n_base + r * n_inc;
                for (int c = 0; c < stride; ++c) s[(size_t) r * stride + c] = 1500.0f;
                for (int c = 0; c < n; ++c)
                    s[(size_t) r * stride + c] = 1.0f + (float) ((c * (r + 5) + r * 23) % 991) * 0.0005f;
            }
            check_topk_ws_host_case("topk ws host 256-row batch", s, rows, stride, n_base, n_inc, k, topk_ws, false);
        }
        {
            constexpr int rows = 4, stride = 5008, n_base = 5000;
            std::vector<float> s((size_t) rows * stride);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < stride; ++c) s[(size_t) r * stride + c] = 1000.0f;
                for (int c = 0; c < n_base; ++c)
                    s[(size_t) r * stride + c] = 1.0f + (float) ((c * (r + 1) + r * 17) % 1000) * 0.0005f;
            }
            check_topk_ws_host_case("topk ws host multi-row n_inc=0", s, rows, stride, n_base, 0, k, topk_ws,
                                    false);
        }
        for (int kk : {1, 16, 256}) {
            const int n = 5000;
            std::vector<float> s((size_t) n);
            for (int i = 0; i < n; ++i) s[(size_t) i] = 1.0f + (float) (i % 1000) * 0.0005f;
            char label[96];
            std::snprintf(label, sizeof label, "topk ws host k=%d", kk);
            check_topk_ws_host_case(label, s, 1, n, n, 0, kk, topk_ws, false);
        }
        cudaFree(topk_ws);
    }

    // BF16 multi-row scores tile parity against per-row indexer_scores across kQueryTile=16 boundaries.
    for (int rows : {16, 17, 31, 33, 128, 256}) {
        constexpr int n_base = 40, n_inc = 2;
        const int n_max = n_base + (rows - 1) * n_inc;
        const int pitch = n_max + 5;
        std::vector<float> q((size_t) rows * 512), w((size_t) rows * 4);
        std::vector<uint16_t> kc((size_t) n_max * 128);
        for (float& v : q) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
        float *dq = nullptr, *dw = nullptr, *dref = nullptr, *drows = nullptr;
        uint16_t* dk = nullptr;
        const size_t score_elems = (size_t) rows * pitch;
        check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess &&
                  cudaMalloc((void**) &dref, score_elems * 4) == cudaSuccess &&
                  cudaMalloc((void**) &drows, score_elems * 4) == cudaSuccess,
              "rows tile malloc");
        std::vector<float> pre(score_elems, 12345.678f);
        check(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dref, pre.data(), score_elems * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(drows, pre.data(), score_elems * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "rows tile upload");
        for (int r = 0; r < rows; ++r)
            indexer_scores(dq + (size_t) r * 512, dw + (size_t) r * 4, 0.044194173824159216f, dk,
                           n_base + r * n_inc, 4, 128, dref + (size_t) r * pitch, nullptr);
        indexer_scores_rows(dq, dw, 512, 4, 0.044194173824159216f, dk, n_base, n_inc, rows, 4, 128, drows,
                            pitch, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "rows tile sync");
        std::vector<float> ref(score_elems), got(score_elems);
        check(cudaMemcpy(ref.data(), dref, score_elems * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(got.data(), drows, score_elems * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
              "rows tile readback");
        bool same = true, space = true;
        for (int r = 0; r < rows; ++r)
            for (int s = 0; s < pitch; ++s) {
                const float a = ref[(size_t) r * pitch + s], b = got[(size_t) r * pitch + s];
                if (s < n_base + r * n_inc) same = same && same_bits(a, b);
                else space = space && same_bits(b, 12345.678f);
            }
        check(same, "indexer_scores_rows tile16 bitwise parity");
        check(space, "indexer_scores_rows tile16 leaves causal padding untouched");
        cudaFree(dq);
        cudaFree(dw);
        cudaFree(dk);
        cudaFree(dref);
        cudaFree(drows);
    }

    if (failures != 0) return 1;
    std::printf("all indexer parity tests passed\n");
    return 0;
}
