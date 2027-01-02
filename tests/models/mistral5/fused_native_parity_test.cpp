// Fused producer/Q8_1 and dynamic sparse-attention kernels against the separate reference launches.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/models/mistral5/iq_native_m5.hpp"
#include "halo/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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
        // Fused write/read register path with an optional second norm output, against separate calls.
        constexpr int maxR = 4;
        std::vector<uint16_t> s0((size_t) maxR * 3 * H);
        std::vector<uint16_t> logits(12), nw1(H), nw2(H);
        std::vector<float> upd((size_t) maxR * H), add((size_t) maxR * H);
        for (auto& v : s0) v = halo::kernels::bf16_from_f32(rnd());
        for (auto& v : logits) v = halo::kernels::bf16_from_f32(rnd());
        for (auto& v : nw1) v = halo::kernels::bf16_from_f32(0.5f + rnd());
        for (auto& v : nw2) v = halo::kernels::bf16_from_f32(0.5f + rnd());
        for (auto& v : upd) v = rnd();
        for (auto& v : add) v = rnd();
        uint16_t *dsa = nullptr, *dsb = nullptr, *dl = nullptr, *dn1 = nullptr, *dn2 = nullptr;
        float *dup = nullptr, *dad = nullptr, *do1r = nullptr, *do2r = nullptr, *do1 = nullptr, *do2 = nullptr;
        uint8_t *dq1r = nullptr, *dq2r = nullptr, *dq1 = nullptr, *dq2 = nullptr;
        const size_t qbytes = (size_t) maxR * (H / 32) * 36;
        CK(cudaMalloc((void**) &dsa, s0.size() * 2));
        CK(cudaMalloc((void**) &dsb, s0.size() * 2));
        CK(cudaMalloc((void**) &dl, logits.size() * 2));
        CK(cudaMalloc((void**) &dn1, H * 2));
        CK(cudaMalloc((void**) &dn2, H * 2));
        CK(cudaMalloc((void**) &dup, upd.size() * 4));
        CK(cudaMalloc((void**) &dad, add.size() * 4));
        CK(cudaMalloc((void**) &do1r, (size_t) maxR * H * 4));
        CK(cudaMalloc((void**) &do2r, (size_t) maxR * H * 4));
        CK(cudaMalloc((void**) &do1, (size_t) maxR * H * 4));
        CK(cudaMalloc((void**) &do2, (size_t) maxR * H * 4));
        CK(cudaMalloc((void**) &dq1r, qbytes));
        CK(cudaMalloc((void**) &dq2r, qbytes));
        CK(cudaMalloc((void**) &dq1, qbytes));
        CK(cudaMalloc((void**) &dq2, qbytes));
        CK(cudaMemcpy(dl, logits.data(), logits.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dn1, nw1.data(), nw1.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dn2, nw2.data(), nw2.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dup, upd.data(), upd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dad, add.data(), add.size() * 4, cudaMemcpyHostToDevice));
        bool good = true;
        for (int rows : {1, maxR}) {
            for (bool use_add : {false, true}) {
                for (int qmode = 0; qmode < 3; ++qmode) {
                    const size_t sbytes = (size_t) rows * 3 * H * 2;
                    const size_t fbytes = (size_t) rows * H * 4;
                    const size_t qb = (size_t) rows * (H / 32) * 36;
                    CK(cudaMemcpy(dsa, s0.data(), sbytes, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dsb, s0.data(), sbytes, cudaMemcpyHostToDevice));
                    const float* addp = use_add ? dad : nullptr;
                    k::wide_write(dsa, dup, dl, dl + 3, H, rows, 0.25f, addp, nullptr);
                    k::wide_read_rms(dsa, dl + 6, dn1, H, rows, 1e-5f, do1r, nullptr);
                    k::wide_read_rms(dsa, dl + 9, dn2, H, rows, 1e-5f, do2r, nullptr);
                    halo::kernels::quantize_q8_1_rows(do1r, rows, H, dq1r, nullptr);
                    halo::kernels::quantize_q8_1_rows(do2r, rows, H, dq2r, nullptr);
                    CK(cudaMemset(dq1, 0xA5, qbytes));
                    CK(cudaMemset(dq2, 0xA5, qbytes));
                    void* q1p = qmode == 1 ? (void*) dq1 : nullptr;
                    void* q2p = (qmode == 1 || qmode == 2) ? (void*) dq2 : nullptr;
                    k::wide_write_read(dsb, dup, dl, dl + 3, H, rows, 0.25f, addp, dl + 6, dn1, 1e-5f, do1,
                                       nullptr, q1p, dl + 9, dn2, do2, q2p);
                    std::vector<uint16_t> sa(sbytes / 2), sb(sbytes / 2);
                    CK(cudaMemcpy(sa.data(), dsa, sbytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(sb.data(), dsb, sbytes, cudaMemcpyDeviceToHost));
                    good = good && std::memcmp(sa.data(), sb.data(), sbytes) == 0;
                    std::vector<float> o1r(fbytes / 4), o1(fbytes / 4), o2r(fbytes / 4), o2(fbytes / 4);
                    CK(cudaMemcpy(o1r.data(), do1r, fbytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(o1.data(), do1, fbytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(o2r.data(), do2r, fbytes, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(o2.data(), do2, fbytes, cudaMemcpyDeviceToHost));
                    good = good && same_bits(o1r, o1) && same_bits(o2r, o2);
                    if (qmode == 1) {
                        std::vector<uint8_t> q1r(qb), q1(qb), q2r(qb), q2(qb);
                        CK(cudaMemcpy(q1r.data(), dq1r, qb, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(q1.data(), dq1, qb, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(q2r.data(), dq2r, qb, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(q2.data(), dq2, qb, cudaMemcpyDeviceToHost));
                        good = good && std::memcmp(q1r.data(), q1.data(), qb) == 0 &&
                               std::memcmp(q2r.data(), q2.data(), qb) == 0;
                    } else if (qmode == 2) {
                        std::vector<uint8_t> q1(qb), q2r(qb), q2(qb);
                        CK(cudaMemcpy(q1.data(), dq1, qb, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(q2r.data(), dq2r, qb, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(q2.data(), dq2, qb, cudaMemcpyDeviceToHost));
                        bool untouched = true;
                        for (uint8_t v : q1) untouched = untouched && v == 0xA5;
                        good = good && untouched && std::memcmp(q2r.data(), q2.data(), qb) == 0;
                    }
                }
            }
        }
        // The model passes the MoE branch output (add) as the next shortcut norm output buffer.
        bool alias_good = true;
        for (int alias_first = 0; alias_first < 2; ++alias_first) {
            const int rows = maxR;
            const size_t sbytes = (size_t) rows * 3 * H * 2;
            const size_t fbytes = (size_t) rows * H * 4;
            CK(cudaMemcpy(dsa, s0.data(), sbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsb, s0.data(), sbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(do2, add.data(), fbytes, cudaMemcpyHostToDevice));
            k::wide_write(dsa, dup, dl, dl + 3, H, rows, 0.25f, dad, nullptr);
            k::wide_read_rms(dsa, dl + 6, dn1, H, rows, 1e-5f, do1r, nullptr);
            k::wide_read_rms(dsa, dl + 9, dn2, H, rows, 1e-5f, do2r, nullptr);
            if (alias_first)
                k::wide_write_read(dsb, dup, dl, dl + 3, H, rows, 0.25f, do2, dl + 6, dn1, 1e-5f, do2, nullptr,
                                   nullptr, dl + 9, dn2, do1, nullptr);
            else
                k::wide_write_read(dsb, dup, dl, dl + 3, H, rows, 0.25f, do2, dl + 6, dn1, 1e-5f, do1, nullptr,
                                   nullptr, dl + 9, dn2, do2, nullptr);
            std::vector<uint16_t> sa(sbytes / 2), sb(sbytes / 2);
            CK(cudaMemcpy(sa.data(), dsa, sbytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), dsb, sbytes, cudaMemcpyDeviceToHost));
            std::vector<float> o1r(fbytes / 4), o1(fbytes / 4), o2r(fbytes / 4), o2(fbytes / 4);
            CK(cudaMemcpy(o1r.data(), do1r, fbytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o1.data(), do1, fbytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o2r.data(), do2r, fbytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o2.data(), do2, fbytes, cudaMemcpyDeviceToHost));
            const bool out_good = alias_first ? (same_bits(o1r, o2) && same_bits(o2r, o1))
                                              : (same_bits(o1r, o1) && same_bits(o2r, o2));
            alias_good = alias_good && std::memcmp(sa.data(), sb.data(), sbytes) == 0 && out_good;
        }
        std::printf("wide_write_read second norm (register path, q8 variants): %s\n", good ? "ok" : "MISMATCH");
        std::printf("wide_write_read second norm (register path, aliased add output): %s\n",
                    alias_good ? "ok" : "MISMATCH");
        ok = ok && good && alias_good;
        cudaFree(dsa); cudaFree(dsb); cudaFree(dl); cudaFree(dn1); cudaFree(dn2);
        cudaFree(dup); cudaFree(dad); cudaFree(do1r); cudaFree(do2r); cudaFree(do1); cudaFree(do2);
        cudaFree(dq1r); cudaFree(dq2r); cudaFree(dq1); cudaFree(dq2);
    }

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
        constexpr int N = 768;
        std::vector<float> x(R * N), yref(R * N), yout(R * N);
        std::vector<uint16_t> w(N, 0x3f80), bias(N, 0x3f00);
        for (auto& v : x) v = rnd();
        float* dx = dev_alloc(x);
        float *dyref = nullptr, *dyout = nullptr;
        uint16_t *dw = dev_alloc(w), *db = dev_alloc(bias);
        const size_t row_blocks = (size_t) R * (N / 32);
        const size_t vec_blocks = (size_t) (N / 32);
        uint8_t *dqref = nullptr, *dqout = nullptr;
        CK(cudaMalloc((void**) &dyref, yref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dyout, yout.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dqref, row_blocks * 36));
        CK(cudaMalloc((void**) &dqout, row_blocks * 36));
        bool good = true;
        {
            k::layernorm_vec(dx, dw, db, N, 1e-5f, dyref, nullptr);
            halo::kernels::quantize_q8_1_rows(dyref, 1, N, dqref, nullptr);
            k::layernorm_vec(dx, dw, db, N, 1e-5f, dyout, nullptr, dqout);
            CK(cudaMemcpy(yref.data(), dyref, N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yout.data(), dyout, N * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<uint8_t> qr(vec_blocks * 36), qo(vec_blocks * 36);
            CK(cudaMemcpy(qr.data(), dqref, qr.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qo.data(), dqout, qo.size(), cudaMemcpyDeviceToHost));
            good = std::memcmp(yref.data(), yout.data(), N * sizeof(float)) == 0 && same_bits(qr, qo);
        }
        {
            k::layernorm_rows(dx, dw, db, N, R, 1e-5f, dyref, nullptr);
            halo::kernels::quantize_q8_1_rows(dyref, R, N, dqref, nullptr);
            k::layernorm_rows(dx, dw, db, N, R, 1e-5f, dyout, nullptr, dqout);
            CK(cudaMemcpy(yref.data(), dyref, yref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yout.data(), dyout, yout.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<uint8_t> qr(row_blocks * 36), qo(row_blocks * 36);
            CK(cudaMemcpy(qr.data(), dqref, qr.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qo.data(), dqout, qo.size(), cudaMemcpyDeviceToHost));
            good = good && same_bits(yref, yout) && same_bits(qr, qo);
        }
        std::printf("layernorm vec/rows q8: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(dx); cudaFree(dyref); cudaFree(dyout); cudaFree(dw); cudaFree(db); cudaFree(dqref); cudaFree(dqout);
    }

    {
        constexpr int N = 768;
        constexpr int ER = 2;
        std::vector<float> embed(ER * N), hidden(ER * N), cat_ref(ER * 2 * N), cat_out(ER * 2 * N);
        std::vector<uint16_t> we(N, 0x3f80), wh(N, 0x3f00);
        for (auto& v : embed) v = rnd();
        for (auto& v : hidden) v = rnd();
        float *de = dev_alloc(embed), *dh = dev_alloc(hidden);
        float *dcr = nullptr, *dco = nullptr;
        uint16_t *dwe = dev_alloc(we), *dwh = dev_alloc(wh);
        uint8_t *dqr = nullptr, *dqo = nullptr;
        const size_t row_blocks = (size_t) (2 * N / 32);
        const size_t blocks = (size_t) ER * row_blocks;
        CK(cudaMalloc((void**) &dcr, cat_ref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dco, cat_out.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dqr, blocks * 36));
        CK(cudaMalloc((void**) &dqo, blocks * 36));
        for (int r = 0; r < ER; ++r) {
            uint8_t* qrow = dqr + (size_t) r * row_blocks * 36;
            k::rmsnorm_vec(de + (size_t) r * N, dwe, N, 1e-5f, dcr + (size_t) r * 2 * N, nullptr, qrow, 0);
            k::rmsnorm_vec(dh + (size_t) r * N, dwh, N, 1e-5f, dcr + (size_t) r * 2 * N + N, nullptr, qrow,
                           N / 32);
        }
        k::embed_rmsnorm2_f32_rows(de, dh, N, ER, 1e-5f, dwe, dwh, dco, nullptr, dqo);
        CK(cudaMemcpy(cat_ref.data(), dcr, cat_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cat_out.data(), dco, cat_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> qr(blocks * 36), qo(blocks * 36);
        CK(cudaMemcpy(qr.data(), dqr, qr.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qo.data(), dqo, qo.size(), cudaMemcpyDeviceToHost));
        const bool good = same_bits(cat_ref, cat_out) && same_bits(qr, qo);
        std::printf("embed_rmsnorm2 f32 q8: %s\n", good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaFree(de); cudaFree(dh); cudaFree(dcr); cudaFree(dco); cudaFree(dwe); cudaFree(dwh);
        cudaFree(dqr); cudaFree(dqo);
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
        ::halo::mistral5::kernels::iq_clamped_relu2_quant(din, N, dout, dqout, nullptr);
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
        constexpr int n_in = 768, max_T = 8, n_m = 8;
        const int types[n_m] = {8, 12, 17, 18, 21, 23, 42, 40};
        const int outs[n_m] = {37, 64, 128, 24, 55, 73, 33, 48};
        std::vector<float> x((size_t) max_T * n_in);
        for (auto& v : x) v = rnd();
        std::vector<uint8_t> xq((size_t) max_T * (n_in / 32) * 36);
        float* dx = dev_alloc(x);
        uint8_t* dxq = nullptr;
        CK(cudaMalloc((void**) &dxq, xq.size()));
        halo::kernels::quantize_q8_1_rows(dx, max_T, n_in, dxq, nullptr);
        std::vector<uint8_t*> dw(n_m);
        std::vector<float*> dyr(n_m), dyo(n_m);
        bool alloc_ok = true;
        for (int i = 0; i < n_m; ++i) {
            const size_t rb = halo::kernels::iq_row_bytes(types[i], n_in);
            std::vector<uint8_t> w(rb * (size_t) outs[i]);
            for (auto& v : w) v = (uint8_t) (rnd() * 127.0f + 128.0f);
            dw[i] = dev_alloc(w);
            if (dw[i] == nullptr ||
                cudaMalloc((void**) &dyr[i], (size_t) max_T * outs[i] * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &dyo[i], (size_t) max_T * outs[i] * sizeof(float)) != cudaSuccess) {
                alloc_ok = false;
                break;
            }
        }
        bool good = alloc_ok;
        for (int T = 1; T <= max_T && good; ++T) {
            ::halo::mistral5::kernels::MmvqBatchDesc desc[n_m];
            for (int i = 0; i < n_m; ++i) {
                halo::kernels::iq_mmvq(types[i], dw[i], dxq, dyr[i], n_in, outs[i], T, nullptr);
                desc[i] = {dw[i], dyo[i], types[i], outs[i]};
            }
            good = ::halo::mistral5::kernels::iq_mmvq_batch(dxq, n_in, T, desc, n_m, nullptr);
            if (!good) {
                std::printf("  iq_mmvq_batch refused T=%d\n", T);
                break;
            }
            CK(cudaDeviceSynchronize());
            for (int i = 0; i < n_m && good; ++i) {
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
                    std::printf("  type %d T=%d diff=%d/%zu max=%g ref0=%g got0=%g\n", types[i], T, nd, yr.size(),
                                maxd, yr[0], yo[0]);
                }
                good = good && eq;
            }
        }
        std::printf("iq_mmvq_batch mixed types T=1..8: %s%s\n", good ? "ok" : "MISMATCH",
                    alloc_ok ? "" : " (allocation failed)");
        ok = ok && good;
        cudaFree(dx);
        cudaFree(dxq);
        for (int i = 0; i < n_m; ++i) {
            if (dw[i] != nullptr) cudaFree(dw[i]);
            if (dyr[i] != nullptr) cudaFree(dyr[i]);
            if (dyo[i] != nullptr) cudaFree(dyo[i]);
        }
    }

    for (const int type : {13, 14}) {
        const int n_in = type == 13 ? 768 : 3072;
        constexpr int n_out = 64, max_rows = 8;
        const size_t rb = halo::kernels::iq_row_bytes(type, n_in);
        std::mt19937 rng(97);
        std::vector<uint8_t> wh(rb * n_out);
        for (auto& b : wh)
            b = (uint8_t) (rng() & 0xff);
        for (int row = 0; row < n_out; ++row)
            for (int blk = 0; blk < n_in / 256; ++blk) {
                const size_t at = (size_t) row * rb + (size_t) blk * (type == 13 ? 176 : 210);
                const uint16_t d = (uint16_t) (0x2000u + (rng() & 0x1ffu));
                const uint16_t m = (uint16_t) (0x2000u + (rng() & 0x1ffu));
                std::memcpy(&wh[at + (type == 13 ? 0 : 208)], &d, 2);
                if (type == 13) std::memcpy(&wh[at + 2], &m, 2);
            }
        std::vector<float> xh((size_t) max_rows * n_in);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : xh) v = nd(rng);
        uint8_t* dw = dev_alloc(wh);
        float* dx = dev_alloc(xh);
        uint8_t* dxq = nullptr;
        float *dy_ref = nullptr, *dy_nat = nullptr;
        CK(cudaMalloc((void**) &dxq, (size_t) max_rows * (n_in / 32) * 36));
        CK(cudaMalloc((void**) &dy_ref, (size_t) max_rows * n_out * sizeof(float)));
        CK(cudaMalloc((void**) &dy_nat, (size_t) max_rows * n_out * sizeof(float)));
        cudaStream_t s = nullptr;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        halo::kernels::quantize_q8_1_rows(dx, max_rows, n_in, dxq, s);
        bool good = true;
        for (int T = 1; T <= max_rows && good; ++T) {
            ::halo::mistral5::kernels::iq_mmvq(type, dw, dxq, dy_ref, n_in, n_out, T, s);
            if (type == 13) halo::kernels::native_q5_k_mmvq(dw, dxq, dy_nat, n_in, n_out, T, s);
            else halo::kernels::native_q6_k_mmvq(dw, dxq, dy_nat, n_in, n_out, T, s, false);
            CK(cudaStreamSynchronize(s));
            std::vector<float> a((size_t) T * n_out), b(a.size());
            CK(cudaMemcpy(a.data(), dy_ref, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dy_nat, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (type == 13) good = same_bits(a, b);
            else {
                // The Q6_K head partitions one row over multiple warps.
                for (size_t i = 0; i < a.size(); ++i)
                    good &= std::abs(a[i] - b[i]) < 0.002f * (1 + std::abs(a[i]));
                const ::halo::mistral5::kernels::MmvqBatchDesc batch{dw, dy_nat, type, n_out};
                good &= ::halo::mistral5::kernels::iq_mmvq_batch(dxq, n_in, T, &batch, 1, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(b.data(), dy_nat, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
                good &= same_bits(a, b);
            }
        }
        std::printf("native Q%d_K vs iq_mmvq T=1..%d: %s\n", type - 8, max_rows, good ? "ok" : "MISMATCH");
        ok = ok && good;
        cudaStreamDestroy(s);
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy_ref); cudaFree(dy_nat);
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
        constexpr int NIN = 3072, max_T = 8, NM = 4;
        const int outs[NM] = {24, 72, 256, 128};
        std::vector<float> x((size_t) max_T * NIN);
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
                cudaMalloc((void**) &dyr[i], (size_t) outs[i] * max_T * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &dyo[i], (size_t) outs[i] * max_T * sizeof(float)) != cudaSuccess) {
                alloc_ok = false;
                break;
            }
        }
        k::BF16BatchDesc desc[NM];
        for (int i = 0; i < NM; ++i) desc[i] = {dw[i], dyo[i], outs[i]};
        bool good = alloc_ok;
        for (int T = 1; T <= max_T && good; ++T) {
            const bool ran = alloc_ok && k::bf16_proj_batch(dx, NIN, T, desc, NM, nullptr);
            if (!ran) {
                good = false;
                break;
            }
            for (int i = 0; i < NM; ++i)
                halo::kernels::bf16_proj(dw[i], dx, dyr[i], NIN, outs[i], T, nullptr);
            CK(cudaDeviceSynchronize());
            for (int i = 0; i < NM && good; ++i) {
                std::vector<float> yr((size_t) outs[i] * T), yo((size_t) outs[i] * T);
                CK(cudaMemcpy(yr.data(), dyr[i], yr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(yo.data(), dyo[i], yo.size() * sizeof(float), cudaMemcpyDeviceToHost));
                good = same_bits(yr, yo);
                if (!good) std::printf("  bf16_proj_batch matrix %d T=%d differs\n", i, T);
            }
        }
        std::printf("bf16_proj_batch T=1..8: %s%s\n", good ? "ok" : "MISMATCH",
                    alloc_ok ? "" : " (allocation failed)");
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
