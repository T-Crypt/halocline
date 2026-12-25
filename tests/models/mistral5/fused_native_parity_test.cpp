// Fused producer/Q8_1 and dynamic sparse-attention kernels against the separate reference launches.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace k = halo::models::mistral5::kernels;

#define CK(expr)                                                                                                       \
    do {                                                                                                               \
        const cudaError_t e_ = (expr);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                       \
            std::printf("CUDA error %s at line %d: %s\n", #expr, __LINE__, cudaGetErrorString(e_));                    \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

namespace {

template<typename T>
T* dev_alloc(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

template<typename T>
bool upload(T* d, const std::vector<T>& h) {
    return cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

template<typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

}  // namespace

int main() {
    std::uint32_t seed = 1234567u;
    auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (float) ((int32_t) (seed >> 8) - (1 << 23)) / (float) (1 << 23);
    };
    constexpr int H = 3072, R = 3;
    std::vector<uint16_t> streams(R * 3 * H), read_logit(3), write_logit(3), ret_logit(3), norm_w(H);
    std::vector<float> update(R * H), add(R * H);
    for (auto& v : streams) v = (uint16_t) (rnd() < 0.0f ? 0x3c00 : 0x0000);
    for (auto& v : norm_w) v = 0x3f80;  // 1.0 bf16
    for (int i = 0; i < 3; ++i) read_logit[i] = write_logit[i] = ret_logit[i] = 0x3f00;
    for (auto& v : update) v = rnd();
    for (auto& v : add) v = rnd();

    uint16_t* d_streams = dev_alloc(streams);
    uint16_t *d_rl = dev_alloc(read_logit), *d_wl = dev_alloc(write_logit), *d_ret = dev_alloc(ret_logit),
             *d_nw = dev_alloc(norm_w);
    float *d_update = dev_alloc(update), *d_add = dev_alloc(add);
    float *d_out = nullptr, *d_ref = nullptr;
    uint8_t *d_q8 = nullptr, *d_q8_ref = nullptr;
    const size_t q8_blocks = (size_t) R * (H / 32);
    CK(cudaMalloc((void**) &d_out, (size_t) R * H * sizeof(float)));
    CK(cudaMalloc((void**) &d_ref, (size_t) R * H * sizeof(float)));
    CK(cudaMalloc((void**) &d_q8, q8_blocks * 36));
    CK(cudaMalloc((void**) &d_q8_ref, q8_blocks * 36));

    std::vector<float> out(R * H), ref(R * H);
    std::vector<uint8_t> q8(q8_blocks * 36), q8_ref(q8_blocks * 36);
    bool ok = true;
    auto check = [&](const char* name) -> int {
        CK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q8.data(), d_q8, q8.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q8_ref.data(), d_q8_ref, q8_ref.size(), cudaMemcpyDeviceToHost));
        const bool good = same_bits(out, ref) && same_bits(q8, q8_ref);
        std::printf("%s: %s\n", name, good ? "ok" : "MISMATCH");
        ok = ok && good;
        return 0;
    };

    k::wide_read_rms(d_streams, d_rl, d_nw, H, R, 1e-5f, d_ref, nullptr);
    halo::kernels::quantize_q8_1_rows(d_ref, R, H, d_q8_ref, nullptr);
    k::wide_read_rms(d_streams, d_rl, d_nw, H, R, 1e-5f, d_out, nullptr, d_q8);
    check("wide_read_rms q8");

    k::wide_write_read(d_streams, d_update, d_wl, d_ret, H, R, 0.25f, d_add, d_rl, d_nw, 1e-5f, d_ref, nullptr);
    halo::kernels::quantize_q8_1_rows(d_ref, R, H, d_q8_ref, nullptr);
    CK(upload(d_streams, streams) ? cudaSuccess : cudaErrorUnknown);
    k::wide_write_read(d_streams, d_update, d_wl, d_ret, H, R, 0.25f, d_add, d_rl, d_nw, 1e-5f, d_out, nullptr, d_q8);
    if (check("wide_write_read q8") != 0) return 1;

    {
        constexpr int N = 768;
        std::vector<float> x(R * N), yref(R * N), yout(R * N);
        std::vector<uint16_t> w(N, 0x3f80);
        for (auto& v : x) v = rnd();
        float* dx = dev_alloc(x);
        float *dyref = nullptr, *dyout = nullptr;
        uint16_t* dw = dev_alloc(w);
        const size_t blocks = (size_t) R * (N / 32);
        uint8_t *dqref = nullptr, *dqout = nullptr;
        CK(cudaMalloc((void**) &dyref, yref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dyout, yout.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dqref, blocks * 36));
        CK(cudaMalloc((void**) &dqout, blocks * 36));
        k::rmsnorm_rows(dx, dw, N, R, 1e-5f, dyref, nullptr);
        halo::kernels::quantize_q8_1_rows(dyref, R, N, dqref, nullptr);
        k::rmsnorm_rows(dx, dw, N, R, 1e-5f, dyout, nullptr, dqout);
        CK(cudaMemcpy(yref.data(), dyref, yref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yout.data(), dyout, yout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> qr(blocks * 36), qo(blocks * 36);
        CK(cudaMemcpy(qr.data(), dqref, qr.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qo.data(), dqout, qo.size(), cudaMemcpyDeviceToHost));
        const bool good = same_bits(yref, yout) && same_bits(qr, qo);
        std::printf("rmsnorm_rows q8: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(dx); cudaFree(dyref); cudaFree(dyout); cudaFree(dw); cudaFree(dqref); cudaFree(dqout);
    }

    {
        constexpr int G = 24, GS = 64, T = 3;
        std::vector<float> x(T * G * GS), gate(T * G * GS), oref(T * G * GS), oout(T * G * GS);
        std::vector<uint16_t> w(G * GS, 0x3f80);
        for (auto& v : x) v = rnd();
        for (auto& v : gate) v = rnd();
        float *dx = dev_alloc(x), *dg = dev_alloc(gate), *doref = nullptr, *dout = nullptr;
        uint16_t* dw = dev_alloc(w);
        const size_t blocks = (size_t) T * (G * GS / 32);
        uint8_t *dqref = nullptr, *dqout = nullptr;
        CK(cudaMalloc((void**) &doref, oref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dout, oout.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dqref, blocks * 36));
        CK(cudaMalloc((void**) &dqout, blocks * 36));
        k::rmsnorm_gated_groups_window(dx, dg, dw, G, GS, 1e-5f, T, G * GS, doref, G * GS, nullptr);
        halo::kernels::quantize_q8_1_rows(doref, T, G * GS, dqref, nullptr);
        k::rmsnorm_gated_groups_window(dx, dg, dw, G, GS, 1e-5f, T, G * GS, dout, G * GS, nullptr, dqout);
        CK(cudaMemcpy(oref.data(), doref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oout.data(), dout, oout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> qr(blocks * 36), qo(blocks * 36);
        CK(cudaMemcpy(qr.data(), dqref, qr.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qo.data(), dqout, qo.size(), cudaMemcpyDeviceToHost));
        const bool good = same_bits(oref, oout) && same_bits(qr, qo);
        std::printf("rmsnorm_gated q8: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(dx); cudaFree(dg); cudaFree(doref); cudaFree(dout); cudaFree(dw); cudaFree(dqref); cudaFree(dqout);
    }

    {
        constexpr int N = 4096;
        std::vector<float> in(N);
        for (auto& v : in) v = rnd() * 8.0f;
        float *din = dev_alloc(in), *doref = nullptr, *dout = nullptr;
        const size_t blocks = N / 32;
        uint8_t *dqref = nullptr, *dqout = nullptr;
        CK(cudaMalloc((void**) &doref, in.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dout, in.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dqref, blocks * 36));
        CK(cudaMalloc((void**) &dqout, blocks * 36));
        k::clamped_relu2(din, N, doref, nullptr);
        halo::kernels::quantize_q8_1_rows(doref, 1, N, dqref, nullptr);
        halo::kernels::iq_clamped_relu2_quant(din, N, dout, dqout, nullptr);
        std::vector<float> oref(N), oout(N);
        std::vector<uint8_t> qr(blocks * 36), qo(blocks * 36);
        CK(cudaMemcpy(oref.data(), doref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oout.data(), dout, oout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qr.data(), dqref, qr.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qo.data(), dqout, qo.size(), cudaMemcpyDeviceToHost));
        const bool good = same_bits(oref, oout) && same_bits(qr, qo);
        std::printf("clamped_relu2 q8: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(din); cudaFree(doref); cudaFree(dout); cudaFree(dqref); cudaFree(dqout);
    }

    {
        constexpr int heads = 4, dim = 256, npos = 64;
        std::vector<float> q(heads * dim), oref(heads * dim), oout(heads * dim);
        std::vector<uint16_t> kc(npos * dim), vc(npos * dim);
        std::vector<int32_t> idx(npos);
        for (auto& v : q) v = rnd();
        for (auto& v : kc) v = (uint16_t) (0x3f80 + (uint16_t) ((int) (rnd() * 16)));
        for (auto& v : vc) v = (uint16_t) (0x3f80 + (uint16_t) ((int) (rnd() * 16)));
        for (int i = 0; i < npos; ++i) idx[(size_t) i] = i;
        float *dq = dev_alloc(q), *doref = nullptr, *dout = nullptr;
        uint16_t *dk = dev_alloc(kc), *dv = dev_alloc(vc);
        int32_t* di = dev_alloc(idx);
        int32_t* dkdev = nullptr;
        const int32_t npos_m1 = npos - 1;
        CK(cudaMalloc((void**) &doref, oref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dout, oout.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dkdev, sizeof(int32_t)));
        CK(cudaMemcpy(dkdev, &npos_m1, sizeof(int32_t), cudaMemcpyHostToDevice));
        k::sparse_attn(dq, dk, dv, di, npos, 1, heads, dim, 1.0f / 16.0f, doref, nullptr);
        k::sparse_attn_dyn_k(dq, dk, dv, di, dkdev, 1, heads, dim, 1.0f / 16.0f, dout, nullptr);
        CK(cudaMemcpy(oref.data(), doref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oout.data(), dout, oout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool good = same_bits(oref, oout);
        std::printf("sparse_attn_dyn_k: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(dq); cudaFree(doref); cudaFree(dout); cudaFree(dk); cudaFree(dv); cudaFree(di); cudaFree(dkdev);
    }

    {
        constexpr int n_in = 768, T = 3, n_m = 4;
        const int types[n_m] = {8, 12, 18, 23};
        const int outs[n_m] = {37, 64, 96, 128};
        std::vector<float> x(T * n_in);
        for (auto& v : x) v = rnd();
        std::vector<uint8_t> xq((size_t) T * (n_in / 32) * 36);
        float *dx = dev_alloc(x);
        uint8_t* dxq = nullptr;
        CK(cudaMalloc((void**) &dxq, xq.size()));
        halo::kernels::quantize_q8_1_rows(dx, T, n_in, dxq, nullptr);
        std::vector<uint8_t*> dw(n_m);
        std::vector<float*> dyr(n_m), dyo(n_m);
        halo::kernels::MmvqBatchDesc desc[n_m];
        bool alloc_ok = true;
        for (int i = 0; i < n_m; ++i) {
            const size_t rb = halo::kernels::iq_row_bytes(types[i], n_in);
            std::vector<uint8_t> w(rb * (size_t) outs[i]);
            for (auto& v : w) v = (uint8_t) (rnd() * 127.0f + 128.0f);
            dw[i] = dev_alloc(w);
            if (dw[i] == nullptr || cudaMalloc((void**) &dyr[i], (size_t) T * outs[i] * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &dyo[i], (size_t) T * outs[i] * sizeof(float)) != cudaSuccess) {
                alloc_ok = false;
                break;
            }
            halo::kernels::iq_mmvq(types[i], dw[i], dxq, dyr[i], n_in, outs[i], T, nullptr);
            desc[i] = {dw[i], dyo[i], types[i], outs[i]};
        }
        bool good = alloc_ok && halo::kernels::iq_mmvq_batch(dxq, n_in, T, desc, n_m, nullptr);
        if (good) CK(cudaDeviceSynchronize());
        for (int i = 0; i < n_m && alloc_ok; ++i) {
            std::vector<float> yr((size_t) T * outs[i]), yo((size_t) T * outs[i]);
            CK(cudaMemcpy(yr.data(), dyr[i], yr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yo.data(), dyo[i], yo.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const bool eq = same_bits(yr, yo);
            if (!eq) {
                float maxd = 0.0f;
                int nd = 0;
                for (size_t j = 0; j < yr.size(); ++j)
                    if (std::memcmp(&yr[j], &yo[j], sizeof(float)) != 0) {
                        ++nd;
                        const float d = std::fabs(yr[j] - yo[j]);
                        if (d > maxd) maxd = d;
                    }
                std::printf("  type %d diff=%d/%zu max=%g ref0=%g got0=%g\n", types[i], nd, yr.size(), maxd,
                            yr[0], yo[0]);
            }
            good = good && eq;
        }
        std::printf("iq_mmvq_batch mixed types: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(dx);
        cudaFree(dxq);
        for (int i = 0; i < n_m; ++i) {
            if (dw[i] != nullptr) cudaFree(dw[i]);
            if (dyr[i] != nullptr) cudaFree(dyr[i]);
            if (dyo[i] != nullptr) cudaFree(dyo[i]);
        }
    }

    {
        constexpr int D = 128, H = 4, WN = 128;
        std::vector<float> rawd(D), q(H * D), wgt(H), scores(64), scores_ref(64);
        std::vector<uint16_t> nw(D, 0x3f80), nb(D, 0), cache(WN * D), cache2(WN * D);
        for (auto& v : rawd) v = rnd();
        for (auto& v : q) v = rnd();
        for (auto& v : wgt) v = rnd();
        for (auto& v : cache) v = (uint16_t) (0x3f80 + (uint16_t) ((int) (rnd() * 16)));
        float *draw = dev_alloc(rawd), *dq = dev_alloc(q), *dwgt = dev_alloc(wgt), *dtmp = nullptr;
        float *dsc = nullptr, *dsc_ref = nullptr;
        uint16_t *dnw = dev_alloc(nw), *dnb = dev_alloc(nb), *dc = dev_alloc(cache), *dc2 = dev_alloc(cache2);
        int32_t *dcell = nullptr, *dnpos = nullptr;
        CK(cudaMalloc((void**) &dtmp, D * sizeof(float)));
        CK(cudaMalloc((void**) &dsc, scores.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dsc_ref, scores_ref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dcell, sizeof(int32_t)));
        CK(cudaMalloc((void**) &dnpos, sizeof(int32_t)));
        const int32_t slot = 5, cells = WN, window = WN;
        CK(cudaMemcpy(dcell, &slot, sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemset(dc, 0, cache.size() * sizeof(uint16_t)));
        CK(cudaMemset(dc2, 0, cache2.size() * sizeof(uint16_t)));
        k::layernorm_vec(draw, dnw, dnb, D, 1e-5f, dtmp, nullptr);
        k::store_indexer_k(dc, slot, dtmp, D, nullptr);
        k::store_indexer_k_norm_bf16_cell_mod(dc2, dcell, 0, cells, draw, dnw, dnb, 1e-5f, nullptr);
        std::vector<uint16_t> cref(WN * D), cgot(WN * D);
        CK(cudaMemcpy(cref.data(), dc, cref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cgot.data(), dc2, cgot.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        bool good = same_bits(cref, cgot);
        const int32_t cell = 63;
        CK(cudaMemcpy(dcell, &cell, sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dc, cache.data(), cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        k::indexer_scores(dq, dwgt, 0.125f, dc, 64, H, D, dsc_ref, nullptr);
        k::mtp_indexer_scores_bf16_ring_dyn(dq, dwgt, 0.125f, dc, dcell, 0, window, cells, dsc, dnpos, nullptr);
        CK(cudaMemcpy(scores.data(), dsc, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(scores_ref.data(), dsc_ref, scores_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int32_t npos = -1;
        CK(cudaMemcpy(&npos, dnpos, sizeof(int32_t), cudaMemcpyDeviceToHost));
        good = good && npos == 63 && same_bits(scores, scores_ref);
        std::printf("bf16 MTP ring graph kernels: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(draw); cudaFree(dq); cudaFree(dwgt); cudaFree(dtmp); cudaFree(dsc); cudaFree(dsc_ref);
        cudaFree(dnw); cudaFree(dnb); cudaFree(dc); cudaFree(dc2); cudaFree(dcell); cudaFree(dnpos);
    }

    {
        constexpr int NIN = 3072, NT = 3, NM = 4;
        const int outs[NM] = {24, 72, 256, 128};
        std::vector<float> x(NT * NIN);
        for (auto& v : x) v = rnd();
        std::vector<std::vector<uint16_t>> wts(NM);
        std::vector<float*> dyr(NM, nullptr), dyo(NM, nullptr);
        std::vector<uint16_t*> dw(NM, nullptr);
        for (int i = 0; i < NM; ++i) {
            wts[i].resize((size_t) outs[i] * NIN);
            for (auto& v : wts[i]) v = (uint16_t) (0x3c00 + (uint16_t) ((int) (rnd() * 128.0f + 128.0f)));
        }
        float* dx = dev_alloc(x);
        bool alloc_ok = dx != nullptr;
        for (int i = 0; i < NM && alloc_ok; ++i) {
            dw[i] = dev_alloc(wts[i]);
            if (dw[i] == nullptr ||
                cudaMalloc((void**) &dyr[i], (size_t) outs[i] * NT * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &dyo[i], (size_t) outs[i] * NT * sizeof(float)) != cudaSuccess) {
                alloc_ok = false;
                break;
            }
            k::bf16_proj_small_rows(dw[i], dx, dyr[i], NIN, outs[i], NT, nullptr);
        }
        k::BF16BatchDesc desc[NM];
        for (int i = 0; i < NM; ++i) desc[i] = {dw[i], dyo[i], outs[i]};
        const bool ran = alloc_ok && k::bf16_proj_batch(dx, NIN, NT, desc, NM, nullptr);
        if (ran) CK(cudaDeviceSynchronize());
        bool good = alloc_ok && ran;
        for (int i = 0; i < NM && good; ++i) {
            std::vector<float> yr((size_t) outs[i] * NT), yo((size_t) outs[i] * NT);
            CK(cudaMemcpy(yr.data(), dyr[i], yr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yo.data(), dyo[i], yo.size() * sizeof(float), cudaMemcpyDeviceToHost));
            good = same_bits(yr, yo);
        }
        std::printf("bf16_proj_batch: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(dx);
        for (int i = 0; i < NM; ++i) {
            if (dw[i] != nullptr) cudaFree(dw[i]);
            if (dyr[i] != nullptr) cudaFree(dyr[i]);
            if (dyo[i] != nullptr) cudaFree(dyo[i]);
        }
    }

    cudaFree(d_streams); cudaFree(d_rl); cudaFree(d_wl); cudaFree(d_ret); cudaFree(d_nw);
    cudaFree(d_update); cudaFree(d_add); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_q8); cudaFree(d_q8_ref);
    std::printf("fused native parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
