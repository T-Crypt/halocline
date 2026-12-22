// tests/models/mistral5/parked_cells_test.cpp
// The parked-cell image the Mistral 5 session answers for sparse cells. The byte math, the field mapping and the
// accept rule are production code in src/models/mistral5/parked_cells.hpp, which save_cells and restore_cells in
// src/models/mistral5/model.cpp read, so this host test runs the same code the engine runs. The store that carries
// the image is src/core/conversation_store.cpp; its own block and pooled rules are restated here. No GPU, no model
// and no store file: branches/halo-mistral/PARKED-CELLS.md keeps the card gate.
#include "halo/core/conversation_cache.hpp"
#include "models/mistral5/parked_cells.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace parked = halo::models::mistral5::parked;
namespace fp8 = halo::models::mistral5::fp8;

int failures = 0;
int checks = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        ++checks;                                                                                                      \
        if (!(cond)) {                                                                                                 \
            ++failures;                                                                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                                                 \
        }                                                                                                              \
    } while (0)

// The session's constants (src/models/mistral5/model.cpp:61,86,89). The engine passes the same values.
constexpr int kSparseLayers = 8;
constexpr int kSparseHeadDim = 256;
constexpr int kIdxDim = 128;
constexpr int64_t kPositions = 4096;
constexpr int64_t kStoreBlockCells = 4096;  // src/core/conversation_store.cpp:56

// One layer's image exactly as save_cells fills it.
halo::core::ConversationKv make_layer(int64_t positions) {
    halo::core::ConversationKv k;
    k.format = parked::kFormat16Bit;
    k.cells = positions;
    k.heads = parked::kHeads;
    k.head_dim = kSparseHeadDim;
    k.page_size = parked::kPageSize;
    k.idx_dim = kIdxDim;
    k.k.resize_for_overwrite(parked::kv_plane_bytes(kSparseHeadDim, positions));
    k.v.resize_for_overwrite(parked::kv_plane_bytes(kSparseHeadDim, positions));
    k.k_scale.resize_for_overwrite(parked::scale_bytes(kIdxDim, positions));
    return k;
}

std::vector<halo::core::ConversationKv> make_image(int layers, int64_t positions) {
    std::vector<halo::core::ConversationKv> kv;
    for (int si = 0; si < layers; ++si) kv.push_back(make_layer(positions));
    return kv;
}

// True when the store writes `kv` as whole blocks: its own rule for a K/V image
// (src/core/conversation_store.cpp:1270-1281). A per-cell buffer is read as bytes per cell, so its bytes must
// divide by the cell count, and `pooled` is a per-pooled-row buffer that must be empty when `pooled_rows` is 0.
// `n_ids` is the token count the store matches.
bool store_writes_as_blocks(const std::vector<halo::core::ConversationKv>& kv, int64_t n_ids) {
    if (kv.empty()) return false;
    for (const halo::core::ConversationKv& k : kv) {
        const std::array<const halo::core::ConversationBuffer*, 4> cell_bufs = {&k.k, &k.v, &k.k_scale, &k.v_scale};
        for (const halo::core::ConversationBuffer* b : cell_bufs)
            if (k.cells <= 0 || b->size() % (uint64_t) k.cells) return false;
        if ((k.pooled_rows > 0 && k.pooled.size() % (uint64_t) k.pooled_rows) ||
            (k.pooled_rows == 0 && k.pooled.size() != 0))
            return false;
        if (k.page_size <= 0 || kStoreBlockCells % k.page_size || k.cells < n_ids) return false;
    }
    return true;
}

// The byte at `at` of a buffer.
int byte_at(const halo::core::ConversationBuffer& buf, size_t at) {
    int v = -1;
    buf.visit(at, 1, [&](const uint8_t* p, size_t, size_t) {
        v = p[0];
        return true;
    });
    return v;
}

// The image's sizes: the whole committed prefix, every sparse layer once.
void test_sizes() {
    CHECK(parked::kv_plane_bytes(kSparseHeadDim, kPositions) == (size_t) kPositions * 512);
    CHECK(parked::kv_bytes(kSparseHeadDim, kPositions) == (size_t) kPositions * 1024);
    CHECK(parked::scale_bytes(kIdxDim, kPositions) == (size_t) kPositions * 256);
    CHECK(parked::cells_bytes(kSparseLayers, kSparseHeadDim, kIdxDim, kPositions) ==
          (size_t) kSparseLayers * (parked::kv_bytes(kSparseHeadDim, kPositions) +
                                    parked::scale_bytes(kIdxDim, kPositions)));
    CHECK(parked::cells_bytes(kSparseLayers, kSparseHeadDim, kIdxDim, 0) == 0);
    CHECK(parked::cells_bytes(0, kSparseHeadDim, kIdxDim, kPositions) == 0);
    CHECK(parked::cells_bytes(kSparseLayers, kSparseHeadDim, kIdxDim, -1) == 0);
    // The engine's own estimate for a parked session.
    CHECK(parked::cells_bytes(kSparseLayers, kSparseHeadDim, kIdxDim, 1) ==
          (size_t) kSparseLayers * (2 * kSparseHeadDim * 2 + kIdxDim * 2));
}

// The store accepts the image, and it refuses the placement that puts the indexer rows in `pooled`.
void test_store_rule() {
    CHECK(store_writes_as_blocks(make_image(kSparseLayers, kPositions), kPositions));
    CHECK(store_writes_as_blocks(make_image(1, 1), 1));
    // One layer's rows moved to `pooled` with no pooled rows: the store reads `pooled` as a per-pooled-row buffer
    // of float elements (src/core/conversation_store.cpp:703-708) and refuses it with `pooled_rows` 0, so those
    // bytes would never be written. This is the placement the first version of this branch used.
    std::vector<halo::core::ConversationKv> wrong = make_image(kSparseLayers, kPositions);
    wrong[0].pooled.resize_for_overwrite(parked::scale_bytes(kIdxDim, kPositions));
    wrong[0].k_scale = halo::core::ConversationBuffer{};
    CHECK(!store_writes_as_blocks(wrong, kPositions));
    CHECK(!parked::image_matches(wrong[0], kSparseHeadDim, kIdxDim, kPositions));
}

// The accept rule the session runs before any device write, and the images it must refuse.
void test_matches_and_refusals() {
    const std::vector<halo::core::ConversationKv> kv = make_image(kSparseLayers, kPositions);
    for (const halo::core::ConversationKv& k : kv)
        CHECK(parked::image_matches(k, kSparseHeadDim, kIdxDim, kPositions));
    // A store cut shorter than the image keeps the rule: the same buffers describe fewer positions
    // (src/core/conversation_store.cpp:935 rewrites the cell count, not the bytes).
    CHECK(parked::image_matches(kv[0], kSparseHeadDim, kIdxDim, kPositions - 1));
    // A match longer than the image is not this image.
    CHECK(!parked::image_matches(kv[0], kSparseHeadDim, kIdxDim, kPositions + 1));

    auto refuses = [&](const char* what, void (*change)(halo::core::ConversationKv&)) {
        halo::core::ConversationKv k = make_layer(kPositions);
        change(k);
        ++checks;
        if (parked::image_matches(k, kSparseHeadDim, kIdxDim, kPositions)) {
            ++failures;
            std::printf("FAIL %s:%d the rule accepted %s\n", __FILE__, __LINE__, what);
        }
    };
    refuses("a quantized format", [](halo::core::ConversationKv& k) { k.format = 2; });
    refuses("the unset format", [](halo::core::ConversationKv& k) { k.format = 0; });
    refuses("a truncated K block", [](halo::core::ConversationKv& k) { k.k.resize(k.k.size() - 1); });
    refuses("a truncated V block", [](halo::core::ConversationKv& k) { k.v.resize(k.v.size() - 1); });
    refuses("a truncated indexer block", [](halo::core::ConversationKv& k) { k.k_scale.resize(k.k_scale.size() - 2); });
    refuses("an index block in pooled", [](halo::core::ConversationKv& k) {
        k.k_scale = halo::core::ConversationBuffer{};
        k.pooled.resize_for_overwrite(parked::scale_bytes(kIdxDim, kPositions));
    });
    refuses("pooled rows it cannot describe", [](halo::core::ConversationKv& k) { k.pooled_rows = 1; });
    refuses("a scale block it did not write", [](halo::core::ConversationKv& k) { k.v_scale.resize_for_overwrite(2); });
    refuses("a page of several cells", [](halo::core::ConversationKv& k) { k.page_size = 4; });
    refuses("no page size", [](halo::core::ConversationKv& k) { k.page_size = 0; });
    refuses("a split head", [](halo::core::ConversationKv& k) { k.heads = 2; });
    refuses("a row of another width", [](halo::core::ConversationKv& k) { k.head_dim = 128; });
    refuses("another indexer width", [](halo::core::ConversationKv& k) { k.idx_dim = 64; });
}

// The rows keep their place when the store cuts the image shorter: row `cell` starts with its own ordinal.
void test_row_marks_survive_a_cut() {
    const int64_t p = 777;
    std::vector<halo::core::ConversationKv> kv = make_image(kSparseLayers, p);
    for (int si = 0; si < kSparseLayers; ++si) {
        const size_t kv_row = (size_t) kSparseHeadDim * 2, sc_row = (size_t) kIdxDim * 2;
        kv[si].k.visit(0, kv[si].k.size(), [&](uint8_t* d, size_t n, size_t at) {
            for (size_t i = 0; i < n; ++i) d[i] = (uint8_t) (((at + i) % kv_row == 0) ? (at + i) / kv_row : 0);
            return true;
        });
        kv[si].v.visit(0, kv[si].v.size(), [&](uint8_t* d, size_t n, size_t at) {
            for (size_t i = 0; i < n; ++i) d[i] = (uint8_t) (((at + i) % kv_row == 0) ? (at + i) / kv_row : 0);
            return true;
        });
        kv[si].k_scale.visit(0, kv[si].k_scale.size(), [&](uint8_t* d, size_t n, size_t at) {
            for (size_t i = 0; i < n; ++i) d[i] = (uint8_t) (((at + i) % sc_row == 0) ? (at + i) / sc_row : 0);
            return true;
        });
    }
    const int64_t cut = 333;
    const int64_t cells_after_cut = (cut + parked::kPageSize - 1) / parked::kPageSize * parked::kPageSize;
    bool marks_ok = true;
    for (int si = 0; si < kSparseLayers; ++si) {
        halo::core::ConversationKv shorter = kv[si];
        shorter.cells = cells_after_cut;
        if (!parked::image_matches(shorter, kSparseHeadDim, kIdxDim, cut)) marks_ok = false;
        for (int64_t cell = 0; cell < cut; ++cell) {
            const size_t kv_row = (size_t) kSparseHeadDim * 2;
            if (byte_at(shorter.k, (size_t) cell * kv_row) != cell % 256) marks_ok = false;
            if (byte_at(shorter.v, (size_t) cell * kv_row) != cell % 256) marks_ok = false;
            if (byte_at(shorter.k_scale, (size_t) cell * (size_t) kIdxDim * 2) != cell % 256) marks_ok = false;
        }
    }
    CHECK(marks_ok);
}

halo::core::ConversationKv make_fp8_layer(int64_t positions) {
    halo::core::ConversationKv k;
    k.format = parked::kFormatFp8Rows;
    k.cells = positions;
    k.heads = parked::kHeads;
    k.head_dim = kSparseHeadDim;
    k.page_size = parked::kPageSize;
    k.idx_dim = kIdxDim;
    k.k.resize_for_overwrite((size_t) positions * (size_t) fp8::kKvRowBytes);
    k.k_scale.resize_for_overwrite((size_t) positions * (size_t) fp8::kIndexerRowBytes);
    return k;
}

halo::core::ConversationKv make_drafter_layer(int64_t positions, bool fp8_index) {
    halo::core::ConversationKv k;
    k.format = fp8_index ? parked::kFormat16BitFp8Index : parked::kFormat16Bit;
    k.cells = positions;
    k.heads = parked::kHeads;
    k.head_dim = kSparseHeadDim;
    k.page_size = parked::kPageSize;
    k.idx_dim = kIdxDim;
    k.k.resize_for_overwrite(parked::kv_plane_bytes(kSparseHeadDim, positions));
    k.v.resize_for_overwrite(parked::kv_plane_bytes(kSparseHeadDim, positions));
    k.k_scale.resize_for_overwrite(fp8_index ? (size_t) positions * (size_t) fp8::kIndexerRowBytes
                                            : parked::scale_bytes(kIdxDim, positions));
    return k;
}

void test_fp8_and_drafter() {
    CHECK(parked::fp8_layer_bytes(kPositions) ==
          (size_t) kPositions * (size_t) (fp8::kKvRowBytes + fp8::kIndexerRowBytes));
    const auto f = make_fp8_layer(kPositions);
    CHECK(parked::image_matches_fp8(f, kSparseHeadDim, kIdxDim, kPositions));
    CHECK(!parked::image_matches(f, kSparseHeadDim, kIdxDim, kPositions));
    CHECK(!parked::image_matches_fp8(f, kSparseHeadDim, kIdxDim, kPositions + 1));
    auto wrong = f;
    wrong.v.resize_for_overwrite(1);
    CHECK(!parked::image_matches_fp8(wrong, kSparseHeadDim, kIdxDim, kPositions));
    wrong = f;
    wrong.k.resize(wrong.k.size() - 1);
    CHECK(!parked::image_matches_fp8(wrong, kSparseHeadDim, kIdxDim, kPositions));
    const auto d = make_drafter_layer(kPositions, false);
    const auto df = make_drafter_layer(kPositions, true);
    CHECK(parked::image_matches_drafter(d, kSparseHeadDim, kIdxDim, kPositions, false));
    CHECK(!parked::image_matches_drafter(d, kSparseHeadDim, kIdxDim, kPositions, true));
    CHECK(parked::image_matches_drafter(df, kSparseHeadDim, kIdxDim, kPositions, true));
    CHECK(!parked::image_matches_drafter(df, kSparseHeadDim, kIdxDim, kPositions, false));
    auto short_idx = df;
    short_idx.k_scale.resize(short_idx.k_scale.size() - 1);
    CHECK(!parked::image_matches_drafter(short_idx, kSparseHeadDim, kIdxDim, kPositions, true));

    std::vector<halo::core::ConversationKv> mixed;
    for (int si = 0; si < kSparseLayers; ++si) mixed.push_back(make_fp8_layer(kPositions));
    mixed.push_back(df);
    CHECK(store_writes_as_blocks(mixed, kPositions));
}

}  // namespace

int main() {
    test_sizes();
    test_store_rule();
    test_matches_and_refusals();
    test_row_marks_survive_a_cut();
    test_fp8_and_drafter();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
