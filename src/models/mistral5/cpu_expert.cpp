#include "cpu_expert.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace halo::models::mistral5 {
namespace {

constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kW1Bytes = kHidden * kLatent / 2;
constexpr int kW2Off = kW1Bytes + kHidden * (kLatent / 32);
constexpr int kW2Bytes = kLatent * kHidden / 2;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define CPU_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#else
#define CPU_AVX512
#endif

CPU_AVX512 inline float bf16_to_f32(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    if ((i & 0x7fffffffU) > 0x7f800000U) return (uint16_t) ((i >> 16) | 64U);
    i = (i + ((i >> 16) & 1U) + 0x7fffU) & 0xffff0000U;
    return (uint16_t) (i >> 16);
}

CPU_AVX512 inline float scale_f(uint8_t b) {
    return bf16_to_f32(b ? (uint16_t) ((uint16_t) b << 7) : 0x40U);
}

CPU_AVX512 inline __m512 e2m1_lut() {
    return _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}

CPU_AVX512 inline void decode32(const uint8_t* codes, __m512 lut, __m512& r0, __m512& r1) {
    const __m128i c = _mm_loadu_si128((const __m128i*) codes);
    const __m128i lo = _mm_and_si128(c, _mm_set1_epi8(0x0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(c, 4), _mm_set1_epi8(0x0f));
    const __m128i p0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i p1 = _mm_unpackhi_epi8(lo, hi);
    r0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(p0), lut);
    r1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(p1), lut);
}

CPU_AVX512 inline void decode_row(const uint8_t* codes, const uint8_t* scales, int width, float* row, __m512 lut) {
    for (int b = 0; b < width / 32; ++b) {
        __m512 x0, x1;
        decode32(codes + b * 16, lut, x0, x1);
        const __m512 s = _mm512_set1_ps(scale_f(scales[b]));
        _mm512_storeu_ps(row + b * 32, _mm512_mul_ps(x0, s));
        _mm512_storeu_ps(row + b * 32 + 16, _mm512_mul_ps(x1, s));
    }
}

CPU_AVX512 inline float activate(float s) {
    const float cl = 16.f * std::tanh(s / 16.f);
    const float cb = bf16_to_f32(f32_to_bf16(cl));
    const float r = cb > 0.f ? cb : 0.f;
    return bf16_to_f32(f32_to_bf16(r * r));
}

template <int NT>
CPU_AVX512 inline void w1_tile(const float* wrow, const float* x, const int32_t* rows, int t, int r, float* h,
                               __m512* accs) {
    for (int j = 0; j < NT; ++j) accs[j] = _mm512_setzero_ps();
    const float* xp[NT];
    for (int j = 0; j < NT; ++j) xp[j] = x + (size_t) rows[t + j] * kLatent;
    for (int k = 0; k < kLatent; k += 16) {
        const __m512 wv = _mm512_loadu_ps(wrow + k);
        for (int j = 0; j < NT; ++j)
            accs[j] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xp[j] + k), accs[j]);
    }
    for (int j = 0; j < NT; ++j) h[(size_t) (t + j) * kHidden + r] = activate(_mm512_reduce_add_ps(accs[j]));
}

template <int NT>
CPU_AVX512 inline void w2_tile(const float* wrow, const float* h, int t, float* out, int r, __m512* accs) {
    for (int j = 0; j < NT; ++j) accs[j] = _mm512_setzero_ps();
    for (int k = 0; k < kHidden; k += 16) {
        const __m512 wv = _mm512_loadu_ps(wrow + k);
        for (int j = 0; j < NT; ++j)
            accs[j] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(h + (size_t) (t + j) * kHidden + k), accs[j]);
    }
    for (int j = 0; j < NT; ++j) out[(size_t) (t + j) * kLatent + r] = _mm512_reduce_add_ps(accs[j]);
}

template <int TB>
CPU_AVX512 inline void w1_block8(const float* wrow, const float* x, const int32_t* rows, int t, float* h, int r) {
    __m512 acc[8][TB];
    const float* xp[TB];
    for (int j = 0; j < TB; ++j) xp[j] = x + (size_t) rows[t + j] * kLatent;
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kLatent; k += 16) {
        __m512 xv[TB];
        for (int j = 0; j < TB; ++j) xv[j] = _mm512_loadu_ps(xp[j] + k);
        for (int q = 0; q < 8; ++q) {
            const __m512 wv = _mm512_loadu_ps(wrow + (size_t) q * kLatent + k);
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_fmadd_ps(wv, xv[j], acc[q][j]);
        }
    }
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j)
            h[(size_t) (t + j) * kHidden + r + q] = activate(_mm512_reduce_add_ps(acc[q][j]));
}

template <int TB>
CPU_AVX512 inline void w2_block8(const float* wrow, const float* h, int t, float* out, int r) {
    __m512 acc[8][TB];
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kHidden; k += 16) {
        __m512 xv[TB];
        for (int j = 0; j < TB; ++j) xv[j] = _mm512_loadu_ps(h + (size_t) (t + j) * kHidden + k);
        for (int q = 0; q < 8; ++q) {
            const __m512 wv = _mm512_loadu_ps(wrow + (size_t) q * kHidden + k);
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_fmadd_ps(wv, xv[j], acc[q][j]);
        }
    }
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j)
            out[(size_t) (t + j) * kLatent + r + q] = _mm512_reduce_add_ps(acc[q][j]);
}

CPU_AVX512 void w1_range(const uint8_t* blob, const float* x, const int32_t* rows, int n, int r0, int r1,
                         float* wrow, float* h) {
    const __m512 lut = e2m1_lut();
    __m512 accs[8];
    if (n == 1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* codes = blob + (size_t) r * (kLatent / 2);
            const uint8_t* scales = blob + kW1Bytes + (size_t) r * (kLatent / 32);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            const float* xp = x + (size_t) rows[0] * kLatent;
            for (int b = 0; b < kLatent / 32; ++b) {
                __m512 q0, q1;
                decode32(codes + b * 16, lut, q0, q1);
                const __m512 s = _mm512_set1_ps(scale_f(scales[b]));
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(q0, s), _mm512_loadu_ps(xp + b * 32), a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(q1, s), _mm512_loadu_ps(xp + b * 32 + 16), a1);
            }
            h[r] = activate(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
        }
        return;
    }
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        for (int q = 0; q < 8; ++q)
            decode_row(blob + (size_t) (r + q) * (kLatent / 2),
                       blob + kW1Bytes + (size_t) (r + q) * (kLatent / 32), kLatent, wrow + (size_t) q * kLatent,
                       lut);
        int t = 0;
        for (; t + 3 <= n; t += 3) w1_block8<3>(wrow, x, rows, t, h, r);
        if (t + 2 <= n) { w1_block8<2>(wrow, x, rows, t, h, r); t += 2; }
        if (t < n) w1_block8<1>(wrow, x, rows, t, h, r);
    }
    for (; r < r1; ++r) {
        decode_row(blob + (size_t) r * (kLatent / 2), blob + kW1Bytes + (size_t) r * (kLatent / 32), kLatent, wrow,
                   lut);
        int t = 0;
        for (; t + 8 <= n; t += 8) w1_tile<8>(wrow, x, rows, t, r, h, accs);
        if (t + 4 <= n) { w1_tile<4>(wrow, x, rows, t, r, h, accs); t += 4; }
        if (t + 2 <= n) { w1_tile<2>(wrow, x, rows, t, r, h, accs); t += 2; }
        for (; t < n; ++t) w1_tile<1>(wrow, x, rows, t, r, h, accs);
    }
}

CPU_AVX512 void w2_range(const uint8_t* blob, const float* h, int n, int r0, int r1, float* wrow, float* out) {
    const __m512 lut = e2m1_lut();
    __m512 accs[8];
    if (n == 1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* codes = blob + kW2Off + (size_t) r * (kHidden / 2);
            const uint8_t* scales = blob + kW2ScalesOff + (size_t) r * (kHidden / 32);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            for (int b = 0; b < kHidden / 32; ++b) {
                __m512 q0, q1;
                decode32(codes + b * 16, lut, q0, q1);
                const __m512 s = _mm512_set1_ps(scale_f(scales[b]));
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(q0, s), _mm512_loadu_ps(h + b * 32), a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(q1, s), _mm512_loadu_ps(h + b * 32 + 16), a1);
            }
            out[r] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        }
        return;
    }
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        for (int q = 0; q < 8; ++q)
            decode_row(blob + kW2Off + (size_t) (r + q) * (kHidden / 2),
                       blob + kW2ScalesOff + (size_t) (r + q) * (kHidden / 32), kHidden,
                       wrow + (size_t) q * kHidden, lut);
        int t = 0;
        for (; t + 3 <= n; t += 3) w2_block8<3>(wrow, h, t, out, r);
        if (t + 2 <= n) { w2_block8<2>(wrow, h, t, out, r); t += 2; }
        if (t < n) w2_block8<1>(wrow, h, t, out, r);
    }
    for (; r < r1; ++r) {
        decode_row(blob + kW2Off + (size_t) r * (kHidden / 2), blob + kW2ScalesOff + (size_t) r * (kHidden / 32),
                   kHidden, wrow, lut);
        int t = 0;
        for (; t + 8 <= n; t += 8) w2_tile<8>(wrow, h, t, out, r, accs);
        if (t + 4 <= n) { w2_tile<4>(wrow, h, t, out, r, accs); t += 4; }
        if (t + 2 <= n) { w2_tile<2>(wrow, h, t, out, r, accs); t += 2; }
        for (; t < n; ++t) w2_tile<1>(wrow, h, t, out, r, accs);
    }
}

CPU_AVX512 void expert_kernel(const uint8_t* blob, const float* x, const int32_t* rows, int n, float* out,
                              float* wrow, float* h) {
    w1_range(blob, x, rows, n, 0, kHidden, wrow, h);
    w2_range(blob, h, n, 0, kLatent, wrow, out);
}

struct Scratch {
    std::vector<float> wrow;
};

bool host_avx512_ok() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    return ok;
#else
    return false;
#endif
}

}  // namespace

struct CpuExpertPool::Impl {
    bool usable = false;
    int workers = 0;
    std::vector<std::thread> threads;
    std::vector<Scratch> scratch;
    std::mutex mu;
    std::condition_variable wake, done;
    bool stop = false;
    uint64_t epoch = 0;
    bool running = false;
    std::vector<CpuTask> w1, w2;
    std::atomic<int> next1{0}, next2{0}, phase1_done{0};
    std::atomic<int> active{0};
    int idle = 0;

    void worker(int id) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                wake.wait(lock, [&] { return stop || epoch != seen; });
                if (stop) return;
                seen = epoch;
            }
            const int active_now = active.load(std::memory_order_acquire);
            if (id >= active_now) {
                std::lock_guard<std::mutex> lock(mu);
                ++idle;
                if (idle == workers) done.notify_all();
                continue;
            }
            for (;;) {
                const int i = next1.fetch_add(1, std::memory_order_relaxed);
                if (i >= (int) w1.size()) break;
                const CpuTask& task = w1[(size_t) i];
                Scratch& s = scratch[(size_t) id];
                w1_range(task.blob, task.x, task.rows, task.n, task.row0, task.row1, s.wrow.data(), task.h);
            }
            phase1_done.fetch_add(1, std::memory_order_release);
            int spins = 0;
            while (phase1_done.load(std::memory_order_acquire) < active_now) {
                if (++spins >= 1024) {
                    std::this_thread::yield();
                    spins = 0;
                } else {
                    _mm_pause();
                }
            }
            for (;;) {
                const int i = next2.fetch_add(1, std::memory_order_relaxed);
                if (i >= (int) w2.size()) break;
                const CpuTask& task = w2[(size_t) i];
                Scratch& s = scratch[(size_t) id];
                w2_range(task.blob, task.h, task.n, task.row0, task.row1, s.wrow.data(), task.out);
            }
            std::lock_guard<std::mutex> lock(mu);
            ++idle;
            if (idle == workers) done.notify_all();
        }
    }
};

CpuExpertPool::CpuExpertPool(int workers, bool enabled) : impl_(std::make_unique<Impl>()) {
    const char* off = std::getenv("HALO_MISTRAL_CPU");
    if (!enabled || (off != nullptr && *off != '\0' && std::strcmp(off, "0") == 0)) return;
    if (!host_avx512_ok()) return;
    const int count = std::max(1, std::min(workers, 64));
    impl_->workers = count;
    impl_->active.store(count, std::memory_order_relaxed);
    impl_->scratch.resize((size_t) count);
    for (int i = 0; i < count; ++i) impl_->scratch[(size_t) i].wrow.resize(8 * kHidden);
    impl_->threads.reserve((size_t) count);
    for (int i = 0; i < count; ++i)
        impl_->threads.emplace_back([this, i] { impl_->worker(i); });
    impl_->usable = true;
}

CpuExpertPool::~CpuExpertPool() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->stop = true;
        impl_->epoch++;
    }
    impl_->wake.notify_all();
    for (std::thread& t : impl_->threads)
        if (t.joinable()) t.join();
}

bool CpuExpertPool::usable() const { return impl_->usable; }
int CpuExpertPool::workers() const { return impl_->workers; }
int CpuExpertPool::active_workers() const { return impl_->active.load(std::memory_order_relaxed); }

void CpuExpertPool::set_active_workers(int workers) {
    if (!impl_->usable) return;
    const int value = std::max(1, std::min(workers, impl_->workers));
    std::unique_lock<std::mutex> lock(impl_->mu);
    if (impl_->running) {
        impl_->done.wait(lock, [&] { return impl_->idle == impl_->workers; });
        impl_->running = false;
    }
    impl_->active.store(value, std::memory_order_release);
}

bool cpu_expert_usable() { return host_avx512_ok(); }

void cpu_mxfp4_expert_once(const uint8_t* blob, const float* x, const int32_t* rows, int n, float* out) {
    if (!cpu_expert_usable() || n <= 0) return;
    std::vector<float> wrow(8 * kHidden), h((size_t) n * kHidden);
    expert_kernel(blob, x, rows, n, out, wrow.data(), h.data());
}

double cpu_mxfp4_probe_us(CpuExpertPool& pool, const uint8_t* const* blobs, size_t n_blobs, int entries) {
    if (!pool.usable() || blobs == nullptr || n_blobs == 0 || entries < 1) return -1.0;
    constexpr int kIters = 24;
    std::vector<float> x(kLatent);
    for (int i = 0; i < kLatent; ++i) x[(size_t) i] = (float) ((i % 17) - 8) / 32.0f;
    std::vector<float> h((size_t) entries * kHidden);
    std::vector<float> out((size_t) entries * kLatent);
    const int32_t rows = 0;
    std::vector<double> us;
    us.reserve(kIters);
    size_t pick = 0;
    for (int it = 0; it < kIters + 2; ++it) {
        std::vector<CpuTask> w1, w2;
        w1.reserve((size_t) entries * 8);
        w2.reserve((size_t) entries * 6);
        for (int j = 0; j < entries; ++j) {
            const uint8_t* blob = blobs[pick++ % n_blobs];
            float* hj = h.data() + (size_t) j * kHidden;
            float* oj = out.data() + (size_t) j * kLatent;
            for (int r0 = 0; r0 < kHidden; r0 += 512)
                w1.push_back({blob, x.data(), &rows, 1, r0, std::min(kHidden, r0 + 512), hj, nullptr});
            for (int r0 = 0; r0 < kLatent; r0 += 128)
                w2.push_back({blob, nullptr, nullptr, 1, r0, std::min(kLatent, r0 + 128), hj, oj});
        }
        const auto t0 = std::chrono::steady_clock::now();
        pool.start(w1, w2);
        pool.wait();
        if (it >= 2)
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

void CpuExpertPool::start(const std::vector<CpuTask>& w1, const std::vector<CpuTask>& w2) {
    if (!impl_->usable || (w1.empty() && w2.empty())) return;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->w1 = w1;
        impl_->w2 = w2;
        impl_->next1.store(0, std::memory_order_relaxed);
        impl_->next2.store(0, std::memory_order_relaxed);
        impl_->phase1_done.store(0, std::memory_order_relaxed);
        impl_->idle = 0;
        impl_->epoch++;
        impl_->running = true;
    }
    impl_->wake.notify_all();
}

void CpuExpertPool::wait() {
    if (!impl_->usable || !impl_->running) return;
    std::unique_lock<std::mutex> lock(impl_->mu);
    impl_->done.wait(lock, [&] { return impl_->idle == impl_->workers; });
    impl_->running = false;
}

}  // namespace halo::models::mistral5
