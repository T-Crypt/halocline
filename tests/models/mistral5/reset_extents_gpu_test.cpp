// tests/models/mistral5/reset_extents_gpu_test.cpp - the session reset's bounded cache clear, on the card.
//
// It poisons the sparse caches, queues the cudaMemsetAsync spans Session::clear_state_gpu queues, and requires
// zeroes through the dirty interval with the poison intact in the guard rows after it, layer by layer. Three
// scenarios per cache mode: the full clear of init, a bounded clear that ends inside a rejected verify window's
// rows, and the reset of a much shorter next sequence.
//
// Needs a device: run it on the card with `ctest --test-dir build -L gpu -R mistral5_reset_extents_gpu_test`.
#include "models/mistral5/reset_extents.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using namespace halo::models::mistral5;
namespace f8 = halo::models::mistral5::fp8;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// The session's sparse-cache geometry, spelled out here because the session keeps its own private. These match the
// constants in src/models/mistral5/model.cpp.
constexpr int kSparseLayers = 8;
constexpr int kSparseHeadDim = 256;
constexpr int kIdxDim = 128;
constexpr int64_t kCapacity = 4096;
constexpr int64_t kDirtyRows = 777;  // the rows one sequence wrote, ending inside its own rejected verify window
constexpr int64_t kNextRows = 8;     // the next, much shorter, sequence
constexpr uint8_t kPoison = 0xA5;    // a row that holds a written cell

/// One cache class on the card, with the geometry Session::clear_state_gpu gives it. `dev` is the class base, where
/// its spans start. The BF16 K and V classes share one allocation, so the download runs from `dev` to its end.
struct Class {
    const char* name = "";
    void* dev = nullptr;
    size_t span_bytes = 0;
    CacheBuffer buf;
    int64_t rows_in_layer = 0;  // the rows this class owns inside one capacity stride: half for a BF16 KV pair
};

struct CacheModel {
    std::vector<std::pair<void*, size_t>> allocs;  // every allocation, to poison and to free
    std::vector<Class> target;                     // the classes walked against the target mark
    std::vector<Class> drafter;                    // the classes walked against the drafter mark
    bool ok = true;
};

bool new_alloc(CacheModel& m, size_t bytes, void** out) {
    void* p = nullptr;
    *out = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        m.ok = false;
        return false;
    }
    m.allocs.push_back({p, bytes});
    *out = p;
    return cudaMemset(p, kPoison, bytes) == cudaSuccess;
}
void add(std::vector<Class>& to, void* alloc, size_t alloc_bytes, size_t offset, int layers, size_t stride,
         size_t row_bytes, int64_t rows_in_layer, const char* name) {
    void* dev = static_cast<char*>(alloc) + offset;
    to.push_back({name, dev, alloc_bytes - offset, CacheBuffer{dev, layers, stride, row_bytes}, rows_in_layer});
}

/// The cache classes of one mode, laid out as the session lays them out: target KV (BF16 keeps K and V apart inside
/// one capacity stride, an FP8 row packs them), target index keys, drafter KV (BF16 in both modes), drafter indexer.
void build(CacheModel& m, bool fp8) {
    if (fp8) {
        void* kv = nullptr;
        const size_t kv_stride = (size_t) kCapacity * f8::kKvRowBytes;
        m.ok = new_alloc(m, (size_t) kSparseLayers * kv_stride, &kv) && m.ok;
        add(m.target, kv, (size_t) kSparseLayers * kv_stride, 0, kSparseLayers, kv_stride, (size_t) f8::kKvRowBytes,
            kCapacity, "target KV fp8");
        void* ik = nullptr;
        const size_t ik_stride = (size_t) kCapacity * f8::kIndexerRowBytes;
        m.ok = new_alloc(m, (size_t) kSparseLayers * ik_stride, &ik) && m.ok;
        add(m.target, ik, (size_t) kSparseLayers * ik_stride, 0, kSparseLayers, ik_stride,
            (size_t) f8::kIndexerRowBytes, kCapacity, "target index fp8");
    } else {
        void* kv = nullptr;
        const size_t kv_stride = (size_t) 2 * kCapacity * kSparseHeadDim * 2;
        m.ok = new_alloc(m, (size_t) kSparseLayers * kv_stride, &kv) && m.ok;
        add(m.target, kv, (size_t) kSparseLayers * kv_stride, 0, kSparseLayers, kv_stride,
            (size_t) kSparseHeadDim * 2, kCapacity, "target KV bf16 K");
        add(m.target, kv, (size_t) kSparseLayers * kv_stride, kv_stride / 2, kSparseLayers, kv_stride,
            (size_t) kSparseHeadDim * 2, kCapacity, "target KV bf16 V");
        void* ik = nullptr;
        const size_t ik_stride = (size_t) kCapacity * kIdxDim * 2;
        m.ok = new_alloc(m, (size_t) kSparseLayers * ik_stride, &ik) && m.ok;
        add(m.target, ik, (size_t) kSparseLayers * ik_stride, 0, kSparseLayers, ik_stride, (size_t) kIdxDim * 2,
            kCapacity, "target index bf16");
    }
    void* mtp_kv = nullptr;
    const size_t mtp_kv_stride = (size_t) kCapacity * kSparseHeadDim * 2;
    m.ok = new_alloc(m, mtp_kv_stride * 2, &mtp_kv) && m.ok;
    add(m.drafter, mtp_kv, mtp_kv_stride * 2, 0, 1, mtp_kv_stride, (size_t) kSparseHeadDim * 2, kCapacity,
        "drafter KV bf16 K");
    add(m.drafter, mtp_kv, mtp_kv_stride * 2, mtp_kv_stride, 1, mtp_kv_stride, (size_t) kSparseHeadDim * 2, kCapacity,
        "drafter KV bf16 V");
    void* mtp_ik = nullptr;
    const size_t mtp_ik_stride = fp8 ? (size_t) kCapacity * f8::kIndexerRowBytes : (size_t) kCapacity * kIdxDim * 2;
    const size_t mtp_ik_row = fp8 ? (size_t) f8::kIndexerRowBytes : (size_t) kIdxDim * 2;
    m.ok = new_alloc(m, mtp_ik_stride, &mtp_ik) && m.ok;
    add(m.drafter, mtp_ik, mtp_ik_stride, 0, 1, mtp_ik_stride, mtp_ik_row, kCapacity,
        fp8 ? "drafter index fp8" : "drafter index bf16");
}

bool poison_all(CacheModel& m) {
    bool ok = true;
    for (const auto& a : m.allocs) ok = cudaMemset(a.first, kPoison, a.second) == cudaSuccess && ok;
    return ok;
}

// What the write paths of a sequence do to one class: its rows [0, rows) hold written cells, in every layer at once.
bool write_rows(Class& c, int64_t rows, cudaStream_t stream) {
    const size_t width = (size_t) rows * c.buf.row_bytes;
    return cudaMemset2DAsync(c.dev, c.buf.stride, kPoison, width, (size_t) c.buf.layers, stream) == cudaSuccess;
}

/// Rows [0, rows) of every class of one mark, the way the session queues them: the span walk, cudaMemsetAsync on a
/// stream. The marks stay as they are, as they do in the session. `bytes` totals what the walk actually queued.
bool clear_mark(std::vector<Class>& cls, int64_t rows, cudaStream_t stream, size_t& spans, size_t& bytes) {
    std::vector<CacheBuffer> bufs;
    for (const Class& c : cls) bufs.push_back(c.buf);
    const auto enqueue = [&stream, &spans, &bytes](void* span, size_t n) {
        if (cudaMemsetAsync(span, 0, n, stream) != cudaSuccess) return false;
        ++spans;
        bytes += n;
        return true;
    };
    return for_each_clear_span(bufs.data(), (int) bufs.size(), rows, enqueue);
}

// The bytes a walk of `rows` rows queues over a class list: one span of rows times the row size per layer.
size_t expected_bytes(const std::vector<Class>& cls, int64_t rows) {
    size_t total = 0;
    for (const Class& c : cls) total += (size_t) c.buf.layers * (size_t) rows * c.buf.row_bytes;
    return total;
}

/// Rows below `zero_below` must read zero, the rows from there to the capacity the class owns must still hold the
/// poison. A clear that missed a row, or ran past its interval into the next class, shows up here with its byte.
void check_class(Class& c, int64_t zero_below, const char* what) {
    std::vector<uint8_t> host(c.span_bytes);
    if (cudaMemcpy(host.data(), c.dev, c.span_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        check(false, "download a cache class");
        return;
    }
    size_t missed = 0, overrun = 0, first = (size_t) -1;
    for (int layer = 0; layer < c.buf.layers; ++layer) {
        const size_t begin = (size_t) layer * c.buf.stride;
        for (int64_t row = 0; row < c.rows_in_layer; ++row) {
            const uint8_t* p = host.data() + begin + (size_t) row * c.buf.row_bytes;
            const uint8_t want = row < zero_below ? uint8_t{0} : kPoison;
            for (size_t i = 0; i < c.buf.row_bytes; ++i) {
                if (p[i] == want) continue;
                if (first == (size_t) -1) first = begin + (size_t) row * c.buf.row_bytes + i;
                if (row < zero_below) ++missed;
                else ++overrun;
            }
        }
    }
    std::printf("%-20s layers %2d zero below %5lld: %10zu bytes checked, %zu uncleared, %zu overrun, "
                "first wrong byte %zu\n",
                c.name, c.buf.layers, (long long) zero_below,
                (size_t) c.buf.layers * (size_t) c.rows_in_layer * c.buf.row_bytes, missed, overrun,
                first == (size_t) -1 ? 0 : first);
    check(missed == 0 && overrun == 0, what);
}
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("starting reset extents GPU test (capacity %lld rows, dirty %lld rows)\n", (long long) kCapacity,
                (long long) kDirtyRows);
    for (const bool fp8 : {false, true}) {
        CacheModel m;
        build(m, fp8);
        std::printf("cache mode %s: %zu target classes, %zu drafter classes\n", fp8 ? "fp8" : "bf16", m.target.size(),
                    m.drafter.size());
        check(m.ok, "allocate and poison the sparse caches");
        if (!m.ok) continue;

        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream) == cudaSuccess, "create the reset stream");

        // The full clear of init: every row of every class.
        {
            size_t spans = 0, bytes = 0;
            check(clear_mark(m.target, kCapacity, stream, spans, bytes) &&
                      clear_mark(m.drafter, kCapacity, stream, spans, bytes),
                  "full clear: every span queued");
            size_t allocated_bytes = 0;
            for (const auto& a : m.allocs) allocated_bytes += a.second;
            check(bytes == allocated_bytes, "full clear: queues the whole allocation, nothing more");
            check(cudaStreamSynchronize(stream) == cudaSuccess, "full clear: the stream reported success");
            for (Class& c : m.target) check_class(c, kCapacity, "full clear: the whole allocation reads zero");
            for (Class& c : m.drafter) check_class(c, kCapacity, "full clear: the whole allocation reads zero");
        }

        // A bounded clear: the caches written again to their worst state, then one sequence's rows cleared. The rows
        // past its mark are the guard and stay written. Its mark ends inside a rejected verify window, so the reset
        // clears the rejected rows together with the accepted ones.
        {
            check(poison_all(m), "write every cache row again");
            CacheMarks target{kCapacity}, drafter{kCapacity};
            target.raise(kDirtyRows);
            drafter.raise(kDirtyRows);
            size_t spans = 0, bytes = 0;
            check(clear_mark(m.target, target.end(), stream, spans, bytes) &&
                      clear_mark(m.drafter, drafter.end(), stream, spans, bytes),
                  "bounded clear: the marks' spans queued");
            const size_t want = expected_bytes(m.target, kDirtyRows) + expected_bytes(m.drafter, kDirtyRows);
            check(spans == m.target.size() * (size_t) kSparseLayers + m.drafter.size(),
                  "bounded clear: one span per layer and class");
            check(bytes == want, "bounded clear: queues the dirty interval, not the capacity");
            check(cudaStreamSynchronize(stream) == cudaSuccess, "bounded clear: the stream reported success");
            for (Class& c : m.target) check_class(c, kDirtyRows, "bounded clear: dirty rows zero, guard rows intact");
            for (Class& c : m.drafter) check_class(c, kDirtyRows, "bounded clear: dirty rows zero, guard rows intact");
            check(target.end() == kDirtyRows && drafter.end() == kDirtyRows, "a clear leaves both marks alone");
            target.cleared();
            drafter.cleared();
        }

        // The next sequence is much shorter. It writes its own 8 rows and its reset queues only those: the same
        // classes and layers as above, 8 rows deep instead of 777, and the rows cleared before stay cleared.
        {
            bool wrote = true;
            for (Class& c : m.target) wrote = write_rows(c, kNextRows, stream) && wrote;
            for (Class& c : m.drafter) wrote = write_rows(c, kNextRows, stream) && wrote;
            check(wrote && cudaStreamSynchronize(stream) == cudaSuccess, "the short sequence wrote its rows");
            size_t spans = 0, bytes = 0;
            check(clear_mark(m.target, kNextRows, stream, spans, bytes) &&
                      clear_mark(m.drafter, kNextRows, stream, spans, bytes),
                  "short sequence: the small spans queued");
            const size_t want = expected_bytes(m.target, kNextRows) + expected_bytes(m.drafter, kNextRows);
            check(bytes == want, "short sequence: queues 8 rows per class, not the previous 777");
            check(cudaStreamSynchronize(stream) == cudaSuccess, "short sequence: the stream reported success");
            for (Class& c : m.target)
                check_class(c, kDirtyRows, "short sequence: its own rows cleared, the rest intact");
            for (Class& c : m.drafter)
                check_class(c, kDirtyRows, "short sequence: its own rows cleared, the rest intact");
        }

        cudaStreamDestroy(stream);
        for (const auto& a : m.allocs) cudaFree(a.first);
    }
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all reset extents GPU checks passed\n");
    return 0;
}
