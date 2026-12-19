// tests/models/mistral5/verify_state_test.cpp - the verify window's state-slot schedule and the session reset's
// cache clear extents, host only.
// Slot 0 is the state before row 0; slot row + 1 is the state after row `row`; the primary state is after row T - 1.
// A window that keeps `n` rows commits slot n, or the primary state when n == T.
// The reset checks drive the session's own interval walk (for_each_clear_span, CacheMarks) over a host stand-in for
// the sparse caches: the same classes, the same capacity strides, one stand-in byte per cache byte.
#include "models/mistral5/state_slots.hpp"
#include "models/mistral5/reset_extents.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace halo::models::mistral5;
namespace f8 = halo::models::mistral5::fp8;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// The session's sparse-cache geometry, spelled out so the test sees the layout a reset must clear. These match the
// constants in src/models/mistral5/model.cpp.
constexpr int kSparseLayers = 8;
constexpr int kSparseHeadDim = 256;
constexpr int kIdxDim = 128;
constexpr int64_t kCapacity = 512;
constexpr uint8_t kPoison = 0xA5;  // a row that holds a written cell
constexpr size_t kNoFailure = (size_t) -1;

size_t kv_row_bytes(bool fp8) { return fp8 ? (size_t) f8::kKvRowBytes : (size_t) kSparseHeadDim * 2; }
size_t ik_row_bytes(bool fp8) { return fp8 ? (size_t) f8::kIndexerRowBytes : (size_t) kIdxDim * 2; }

/// The bytes a reset queues: `target_rows` of the target classes over the 8 sparse layers, plus `drafter_rows` of
/// the drafter's classes once. BF16 clears K and V separately; an FP8 row packs them into one span.
size_t cleared_bytes(int64_t target_rows, int64_t drafter_rows, bool fp8) {
    const size_t per_target_row =
        fp8 ? kv_row_bytes(fp8) + ik_row_bytes(fp8) : kv_row_bytes(fp8) * 2 + ik_row_bytes(fp8);
    return (size_t) kSparseLayers * (size_t) target_rows * per_target_row +
           (size_t) drafter_rows * ((size_t) kSparseHeadDim * 2 * 2 + ik_row_bytes(fp8));
}

/// A host stand-in for one session's sparse caches: one byte array holds every class, the reference state sits
/// beside it, and the classes carry the capacity strides Session::clear_state_gpu gives them.
struct FakeCache {
    struct Buffer {
        size_t at = 0;         // where the class starts in `store`
        int layers = 1;
        size_t stride = 0;     // the capacity stride the session allocates
        size_t row_bytes = 0;
        bool drafter = false;  // one of the drafter's MTP classes, cleared against the drafter's mark
    };
    std::vector<uint8_t> store;  // the cache bytes: kPoison a written cell, 0 cleared
    std::vector<uint8_t> want;   // the reference state, independent of what the walk below did
    std::vector<Buffer> buffers;
    CacheMarks target{kCapacity}, drafter{kCapacity};

    size_t add_alloc(size_t size) {
        const size_t at = store.size();
        store.resize(at + size, kPoison);
        want.resize(at + size, kPoison);
        return at;
    }
    void add(size_t at, int layers, size_t stride, size_t row_bytes, bool is_drafter) {
        buffers.push_back({at, layers, stride, row_bytes, is_drafter});
    }

    /// What the write paths do: raise the mark, then those rows hold a written cell. A session cannot write past
    /// its capacity, so the poisoned range follows the raised mark, not the requested row count.
    void write(bool is_drafter, int64_t rows, CacheMarks& marks) {
        marks.raise(rows);
        const size_t len = (size_t) marks.end();
        for (const Buffer& b : buffers) {
            if (b.drafter != is_drafter) continue;
            for (int layer = 0; layer < b.layers; ++layer) {
                const size_t begin = b.at + (size_t) layer * b.stride;
                for (size_t i = 0; i < len * b.row_bytes; ++i) store[begin + i] = kPoison;
            }
        }
    }

    /// A reset's walk over one mark's classes, using the session's own interval helper. `fail_at` makes the span
    /// with that sequence number fail to queue, standing in for a cudaMemsetAsync the driver refuses.
    bool clear(bool is_drafter, int64_t rows, size_t& spans, size_t& bytes, size_t& seen, size_t fail_at) {
        std::vector<CacheBuffer> cls;
        for (const Buffer& b : buffers)
            if (b.drafter == is_drafter) cls.push_back({store.data() + b.at, b.layers, b.stride, b.row_bytes});
        const auto visit = [&](void* span, size_t n) {
            if (seen++ == fail_at) return false;
            std::memset(span, 0, n);
            ++spans;
            bytes += n;
            return true;
        };
        return for_each_clear_span(cls.data(), (int) cls.size(), rows, visit);
    }

    /// What the bytes must hold once a reset has covered rows [0, rows) of one mark. It states the contract
    /// whichever way the walk went, so a walk that cleared too little or too much shows in `first_mismatch`.
    void expect_cleared(bool is_drafter, int64_t rows) {
        for (const Buffer& b : buffers) {
            if (b.drafter != is_drafter) continue;
            for (int layer = 0; layer < b.layers; ++layer) {
                const size_t begin = b.at + (size_t) layer * b.stride;
                for (size_t i = 0; i < (size_t) rows * b.row_bytes; ++i) want[begin + i] = 0;
            }
        }
    }
    size_t first_mismatch() const {
        for (size_t i = 0; i < store.size(); ++i)
            if (store[i] != want[i]) return i;
        return store.size();
    }
};

/// The same cache classes as the Session, with the same capacity strides. BF16 keeps K and V apart inside one layer
/// stride; an FP8 row packs them, so it needs one class per layer. The drafter's KV stays BF16 in both modes.
void build_fake(FakeCache& f, bool fp8, bool draft) {
    if (fp8) {
        const size_t kv = f.add_alloc((size_t) kSparseLayers * kCapacity * f8::kKvRowBytes);
        f.add(kv, kSparseLayers, (size_t) kCapacity * f8::kKvRowBytes, kv_row_bytes(fp8), false);
        const size_t ik = f.add_alloc((size_t) kSparseLayers * kCapacity * f8::kIndexerRowBytes);
        f.add(ik, kSparseLayers, (size_t) kCapacity * f8::kIndexerRowBytes, ik_row_bytes(fp8), false);
    } else {
        const size_t kv_stride = (size_t) 2 * kCapacity * kSparseHeadDim * 2;
        const size_t kv = f.add_alloc((size_t) kSparseLayers * kv_stride);
        f.add(kv, kSparseLayers, kv_stride, kv_row_bytes(fp8), false);
        f.add(kv + (size_t) kCapacity * kSparseHeadDim * 2, kSparseLayers, kv_stride, kv_row_bytes(fp8), false);
        const size_t ik = f.add_alloc((size_t) kSparseLayers * kCapacity * kIdxDim * 2);
        f.add(ik, kSparseLayers, (size_t) kCapacity * kIdxDim * 2, ik_row_bytes(fp8), false);
    }
    if (!draft) return;
    const size_t mtp_kv = f.add_alloc((size_t) kCapacity * kSparseHeadDim * 2 * 2);
    f.add(mtp_kv, 1, (size_t) kCapacity * kSparseHeadDim * 2, (size_t) kSparseHeadDim * 2, true);
    f.add(mtp_kv + (size_t) kCapacity * kSparseHeadDim * 2, 1, (size_t) kCapacity * kSparseHeadDim * 2,
          (size_t) kSparseHeadDim * 2, true);
    if (fp8) {
        const size_t mtp_ik = f.add_alloc((size_t) kCapacity * f8::kIndexerRowBytes);
        f.add(mtp_ik, 1, (size_t) kCapacity * f8::kIndexerRowBytes, ik_row_bytes(fp8), true);
    } else {
        const size_t mtp_ik = f.add_alloc((size_t) kCapacity * kIdxDim * 2);
        f.add(mtp_ik, 1, (size_t) kCapacity * kIdxDim * 2, ik_row_bytes(fp8), true);
    }
}

/// reset_state's order: the target classes first, and their failure stops the drafter's walk as well. Both marks
/// drop to zero only when both walks queued every span.
bool reset(FakeCache& f, size_t& spans, size_t& bytes, size_t fail_at = kNoFailure, bool fp8 = false) {
    const int64_t target_rows = f.target.end();
    const int64_t drafter_rows = f.drafter.end();
    size_t seen = 0;
    bool ok = f.clear(false, target_rows, spans, bytes, seen, fail_at);
    if (ok) ok = f.clear(true, drafter_rows, spans, bytes, seen, fail_at);
    if (!ok) return false;
    f.expect_cleared(false, target_rows);
    f.expect_cleared(true, drafter_rows);
    if (bytes != cleared_bytes(target_rows, drafter_rows, fp8)) return false;
    f.target.cleared();
    f.drafter.cleared();
    return true;
}
}  // namespace

int main() {
    for (int T = 1; T <= 4; ++T) {
        for (int row = 0; row < T - 1; ++row) check(state_slot_after_row(row) == row + 1, "slot after row");
        check(state_slot_after_row(T - 1) == T, "the last row stays primary");
        for (int kept = 0; kept <= T; ++kept) {
            const int slot = state_restore_slot(kept, T);
            if (kept == T) check(slot == -1, "all rows kept: primary state");
            else check(slot == kept, "partial window: slot kept");
        }
    }

    // An empty cache takes no clear: a fresh session's first sequence start reuses the full clear of init.
    {
        FakeCache f;
        build_fake(f, false, true);
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes), "empty marks: the reset queues nothing");
        check(spans == 0 && bytes == 0, "empty marks: no cache row is cleared");
        check(f.first_mismatch() == f.store.size(), "empty marks: nothing is zeroed beyond init");
    }

    // A full clear: every row of every class, which is what init does and what a session that filled the context
    // has to do. K, V and the index keys each take one span per sparse layer, plus the drafter's three classes.
    {
        FakeCache f;
        build_fake(f, false, true);
        f.write(false, kCapacity, f.target);
        f.write(true, kCapacity, f.drafter);
        check(cleared_bytes(kCapacity, kCapacity, false) == f.store.size(),
              "full clear: the queued spans are the whole allocation");
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes, kNoFailure, false), "full marks: the reset queues every span");
        check(spans == (size_t) 3 * kSparseLayers + 3, "full clear: one span per layer and class");
        check(f.first_mismatch() == f.store.size(), "full clear: every cache byte is zero");
    }

    // The window the review asked for first: 8 rows written at position 96, the engine keeps 3 of them. The rows the
    // rejected tail wrote stay dirty, so the reset must still clear them.
    {
        FakeCache f;
        build_fake(f, false, true);
        f.write(false, 96, f.target);    // the prompt and the accepted rows before the window
        f.write(false, 104, f.target);   // the whole window, five of its rows rejected afterwards
        f.write(true, 100, f.drafter);   // the drafter's rows, including the drafts that were rejected
        check(f.target.end() == 104, "a rejected tail never lowers the target mark");
        check(f.drafter.end() == 100, "a rejected draft never lowers the drafter mark");
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes), "aborted window: the reset clears to the marks");
        check(f.first_mismatch() == f.store.size(), "aborted window: the rejected rows are cleared too");

        // The control the test must fail: the same caches, cleared to the committed length (99) instead of the mark.
        FakeCache wrong;
        build_fake(wrong, false, true);
        wrong.write(false, 96, wrong.target);
        wrong.write(false, 104, wrong.target);
        size_t seen = 0, spans_w = 0, bytes_w = 0;
        check(wrong.clear(false, 99, spans_w, bytes_w, seen, kNoFailure), "control: a committed-length clear queues");
        // The reference state is the contract (clear to the mark), not the 99 rows this walk queued.
        wrong.expect_cleared(false, wrong.target.end());
        check(wrong.first_mismatch() == wrong.buffers[0].at + 99 * kv_row_bytes(false),
              "control: a committed-length tracker leaves the rejected rows written");
    }

    // Repeated resets: each sequence clears its own rows only. A 500-row sequence, then an 8-row one.
    {
        FakeCache f;
        build_fake(f, false, true);
        f.write(false, 500, f.target);
        f.write(true, 500, f.drafter);
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes), "first prefix: the reset clears to the marks");
        check(bytes == cleared_bytes(500, 500, false), "first prefix: 500 rows of both classes");
        check(f.target.end() == 0 && f.drafter.end() == 0, "first prefix: both marks are back to zero");
        check(f.first_mismatch() == f.store.size(), "first prefix: 500 rows cleared, the rest untouched");

        f.write(false, 8, f.target);  // the next, much shorter, sequence
        f.write(true, 4, f.drafter);
        const size_t spans_before = spans, bytes_before = bytes;
        spans = 0;
        bytes = 0;
        check(reset(f, spans, bytes), "second prefix: the reset succeeds");
        check(bytes == cleared_bytes(8, 4, false), "second prefix: 8 target rows and 4 drafter rows, not the old 500");
        check(spans == (size_t) 3 * kSparseLayers + 3, "second prefix: still one span per layer and class");
        check(bytes_before > 60 * bytes && spans_before == spans,
              "second prefix: the short reset does 1/60 of the work");
        check(f.first_mismatch() == f.store.size(), "second prefix: the uncleared rows stay as they were");
    }

    // A restore of a shorter conversation, then a request that reaches past it: the mark stays at the far end.
    {
        FakeCache f;
        build_fake(f, false, true);
        f.write(false, 300, f.target);
        f.write(true, 300, f.drafter);
        f.write(false, 20, f.target);   // a restore of a 20-cell conversation
        f.write(true, 4, f.drafter);
        check(f.target.end() == 300 && f.drafter.end() == 300, "a shorter restore never lowers a mark");
        f.write(false, kCapacity + 1000, f.target);  // out of range: clamped, never a clear past the allocation
        check(f.target.end() == kCapacity, "a mark is clamped to the cache capacity");
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes), "the clamped prefix: the reset queues every row");
        check(f.first_mismatch() == f.store.size(), "the clamped prefix: the clamped clear covers every row");
    }

    // The layout per cache mode. BF16: K and V separately at their capacity strides, index keys separately.
    {
        FakeCache f;
        build_fake(f, false, true);
        f.write(false, 64, f.target);
        f.write(true, 64, f.drafter);
        const size_t kv_stride = (size_t) 2 * kCapacity * kSparseHeadDim * 2;
        check(f.buffers[0].at + (size_t) kCapacity * kSparseHeadDim * 2 == f.buffers[1].at,
              "bf16: V follows K in one layer");
        check(f.buffers[0].stride == kv_stride && f.buffers[1].stride == kv_stride,
              "bf16: K and V keep the capacity stride they were allocated with");
        check(f.buffers[2].stride == (size_t) kCapacity * kIdxDim * 2,
              "bf16: index keys keep their own capacity stride");
        check(f.buffers[0].row_bytes == kv_row_bytes(false) && f.buffers[1].row_bytes == kv_row_bytes(false) &&
                  f.buffers[2].row_bytes == ik_row_bytes(false),
              "bf16: 512-byte K and V rows, 256-byte index rows");
        check(f.buffers[0].layers == kSparseLayers && f.buffers[2].layers == kSparseLayers && f.buffers[3].layers == 1,
              "bf16: 8 sparse layers, the drafter one");
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes, kNoFailure, false), "bf16: the reset clears both marks");
        check(bytes == cleared_bytes(64, 64, false), "bf16: K, V and index keys, draft KV BF16-sized");
        check(f.first_mismatch() == f.store.size(), "bf16: cleared inside the interval, guards outside intact");
    }

    // FP8: the packed 528-byte KV row and 132-byte indexer row; the drafter's KV stays BF16.
    {
        FakeCache f;
        build_fake(f, true, true);
        f.write(false, 64, f.target);
        f.write(true, 64, f.drafter);
        check(f.buffers.size() == 5, "fp8: two target classes, a KV pair and an indexer for the drafter");
        check(f.buffers[0].row_bytes == (size_t) f8::kKvRowBytes &&
                  f.buffers[1].row_bytes == (size_t) f8::kIndexerRowBytes,
              "fp8: kKvRowBytes and kIndexerRowBytes drive the clears");
        check(f.buffers[2].row_bytes == (size_t) kSparseHeadDim * 2 &&
                  f.buffers[4].row_bytes == (size_t) f8::kIndexerRowBytes,
              "fp8: draft KV stays BF16 while its index keys are FP8");
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes, kNoFailure, true), "fp8: the reset clears both marks");
        check(spans == (size_t) 2 * kSparseLayers + 3, "fp8: one packed span per layer, three for the drafter");
        check(bytes == cleared_bytes(64, 64, true), "fp8: covers each class at its own row size");
        check(f.first_mismatch() == f.store.size(), "fp8: cleared inside the interval, guards outside intact");
    }

    // A session with no drafter clears no MTP class.
    {
        FakeCache f;
        build_fake(f, false, false);
        check(f.buffers.size() == 3, "no drafter: three target classes only");
        f.write(false, 40, f.target);
        size_t spans = 0, bytes = 0;
        check(reset(f, spans, bytes), "no drafter: the reset succeeds");
        check(spans == (size_t) 3 * kSparseLayers, "no drafter: no MTP span is queued");
        check(bytes == cleared_bytes(40, 0, false), "no drafter: target rows only");
    }

    // A clear the driver refuses stops the walk, leaves both marks alone, and the next reset covers the same rows.
    {
        FakeCache f;
        build_fake(f, false, true);
        f.write(false, 100, f.target);
        f.write(true, 100, f.drafter);
        size_t spans = 0, bytes = 0;
        check(!reset(f, spans, bytes, 5), "a refused span fails the reset");
        check(spans == 5, "a refused span stops the walk there");
        check(f.target.end() == 100 && f.drafter.end() == 100, "a failed reset keeps both marks");
        spans = 0;
        bytes = 0;
        check(reset(f, spans, bytes), "the retry queues every span");
        check(f.target.end() == 0 && f.drafter.end() == 0, "the retry clears both marks");
        check(f.first_mismatch() == f.store.size(), "the retry clears the rows the failed reset covered");
    }

    // The hook a cache restore raises through (PR #142's restore_cells): both marks, and never back down.
    {
        CacheMarks target{kCapacity}, drafter{kCapacity};
        const auto raise_both = [&](int64_t row_end) {
            target.raise(row_end);
            drafter.raise(row_end);
        };
        raise_both(30);
        check(target.end() == 30 && drafter.end() == 30, "the hook raises both marks");
        raise_both(12);
        check(target.end() == 30 && drafter.end() == 30, "the hook never lowers a mark");
        raise_both(kCapacity + 1);
        check(target.end() == kCapacity && drafter.end() == kCapacity, "the hook clamps to the capacity");
        target.cleared();
        check(target.end() == 0 && drafter.end() == kCapacity, "only a completed reset clears a mark");
    }

    if (failures != 0) return 1;
    std::printf("all verify state slot tests passed\n");
    return 0;
}
