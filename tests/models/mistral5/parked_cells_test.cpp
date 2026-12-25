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
#include <cstring>
#include <string>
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

halo::core::ConversationKvShape target_shape(bool fp8) {
    halo::core::ConversationKvShape s;
    s.heads = parked::kHeads;
    s.head_dim = kSparseHeadDim;
    s.idx_dim = kIdxDim;
    s.page_size = parked::kPageSize;
    if (fp8) {
        s.format = parked::kFormatFp8Rows;
        s.row_bytes = {(size_t) fp8::kKvRowBytes, 0, (size_t) fp8::kIndexerRowBytes, 0, 0};
    } else {
        s.format = parked::kFormat16Bit;
        s.row_bytes = {(size_t) kSparseHeadDim * 2, (size_t) kSparseHeadDim * 2, (size_t) kIdxDim * 2, 0, 0};
    }
    return s;
}

halo::core::ConversationKvShape drafter_shape(bool fp8) {
    halo::core::ConversationKvShape s;
    s.format = fp8 ? parked::kFormat16BitFp8Index : parked::kFormat16Bit;
    s.heads = parked::kHeads;
    s.head_dim = kSparseHeadDim;
    s.idx_dim = kIdxDim;
    s.page_size = parked::kPageSize;
    s.row_bytes = {(size_t) kSparseHeadDim * 2, (size_t) kSparseHeadDim * 2,
                   fp8 ? (size_t) fp8::kIndexerRowBytes : (size_t) kIdxDim * 2, 0, 0};
    return s;
}

struct LayerSource {
    std::array<std::vector<uint8_t>, 5> buf;
};

LayerSource make_source(const halo::core::ConversationKvShape& shape, int64_t cells, uint8_t salt) {
    LayerSource s;
    for (size_t i = 0; i < 5; ++i) {
        const size_t n = shape.row_bytes[i] * (size_t) cells;
        s.buf[i].resize(n);
        for (size_t j = 0; j < n; ++j) s.buf[i][j] = (uint8_t) (salt + i * 37 + j * 7 + j / 251);
    }
    return s;
}

auto fill_from(const LayerSource& src) {
    return [&src](int buf, halo::core::ConversationBuffer& dst, size_t off, size_t bytes) {
        if (bytes == 0) return true;
        return dst.visit(off, bytes, [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, src.buf[(size_t) buf].data() + at, n);
            return true;
        });
    };
}

size_t payload_bytes(const halo::core::ConversationKvShape& shape, int64_t cells) {
    size_t n = 0;
    for (size_t i = 0; i < 5; ++i) n += shape.row_bytes[i] * (size_t) cells;
    return n;
}

bool same_layer(const halo::core::ConversationKv& a, const halo::core::ConversationKv& b) {
    return a.format == b.format && a.cells == b.cells && a.heads == b.heads && a.head_dim == b.head_dim &&
           a.page_size == b.page_size && a.pooled_rows == b.pooled_rows && a.idx_dim == b.idx_dim && a.k == b.k &&
           a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled;
}

bool layer_bytes_equal(const halo::core::ConversationBuffer& a, const std::vector<uint8_t>& b, size_t from,
                       size_t to) {
    if (a.size() != b.size() || to > a.size()) return false;
    bool ok = true;
    a.visit(from, to - from, [&](const uint8_t* p, size_t n, size_t at) {
        if (std::memcmp(p, b.data() + at, n) != 0) ok = false;
        return true;
    });
    return ok;
}

const uint8_t* first_byte(const halo::core::ConversationBuffer& b) {
    const uint8_t* p = nullptr;
    if (!b.empty()) b.visit(0, 1, [&](const uint8_t* q, size_t, size_t) { p = q; return true; });
    return p;
}

void test_reuse_save_layers() {
    struct Case {
        halo::core::ConversationKvShape shape;
        bool target;
        bool fp8;
    };
    const Case cases[] = {{target_shape(false), true, false},
                          {target_shape(true), true, true},
                          {drafter_shape(false), false, false},
                          {drafter_shape(true), false, true}};
    const int64_t old_pos = 100, new_pos = 120, unchanged = 80;
    for (const Case& c : cases) {
        const auto& shape = c.shape;
        const LayerSource old_src = make_source(shape, old_pos, 11);
        halo::core::ConversationKv retained;
        size_t reused = 0;
        CHECK(halo::core::conversation_kv_save_layer(retained, false, shape, old_pos, 0, fill_from(old_src),
                                                     &reused) == halo::core::ConversationKvSave::fresh);
        CHECK(reused == 0);
        CHECK(retained.cells == old_pos && retained.format == shape.format && retained.heads == parked::kHeads &&
              retained.head_dim == kSparseHeadDim && retained.page_size == parked::kPageSize &&
              retained.idx_dim == kIdxDim && retained.pooled_rows == 0);
        // The layout still passes the parked-image rules.
        if (c.target)
            CHECK(c.fp8 ? parked::image_matches_fp8(retained, kSparseHeadDim, kIdxDim, old_pos)
                        : parked::image_matches(retained, kSparseHeadDim, kIdxDim, old_pos));
        else
            CHECK(parked::image_matches_drafter(retained, kSparseHeadDim, kIdxDim, old_pos, c.fp8));

        // Unchanged full extent: nothing is copied and the image equals a fresh full capture.
        halo::core::ConversationKv same = retained;
        int fills = 0;
        const auto count_fill = [&](int buf, halo::core::ConversationBuffer& dst, size_t off, size_t bytes) {
            ++fills;
            return fill_from(old_src)(buf, dst, off, bytes);
        };
        reused = 0;
        CHECK(halo::core::conversation_kv_save_layer(same, true, shape, old_pos, old_pos, count_fill, &reused) ==
              halo::core::ConversationKvSave::reused);
        CHECK(fills == 0);
        CHECK(reused == payload_bytes(shape, old_pos));
        halo::core::ConversationKv fresh_full;
        CHECK(halo::core::conversation_kv_save_layer(fresh_full, false, shape, old_pos, 0, fill_from(old_src)) ==
              halo::core::ConversationKvSave::fresh);
        CHECK(same_layer(same, fresh_full));

        // Partial suffix after growth: the retained prefix stays byte-identical, only its suffix is copied.
        const LayerSource new_src = make_source(shape, new_pos, 41);
        halo::core::ConversationKv grown = retained;
        const uint8_t* k_before = first_byte(grown.k);
        size_t copied = 0, kept = 0;
        const auto log_fill = [&](int buf, halo::core::ConversationBuffer& dst, size_t off, size_t bytes) {
            const size_t keep_bytes = (size_t) unchanged * shape.row_bytes[(size_t) buf];
            if (off < keep_bytes) return false;
            copied += bytes;
            return fill_from(new_src)(buf, dst, off, bytes);
        };
        reused = 0;
        CHECK(halo::core::conversation_kv_save_layer(grown, true, shape, new_pos, unchanged, log_fill, &reused) ==
              halo::core::ConversationKvSave::reused);
        CHECK(grown.cells == new_pos && grown.format == shape.format);
        CHECK(reused == (size_t) unchanged * (shape.row_bytes[0] + shape.row_bytes[1] + shape.row_bytes[2]));
        CHECK(copied == payload_bytes(shape, new_pos) - payload_bytes(shape, unchanged));
        kept = payload_bytes(shape, unchanged);
        CHECK(kept > 0 && reused == kept);
        const halo::core::ConversationBuffer* gb[5] = {&grown.k, &grown.v, &grown.k_scale, &grown.v_scale,
                                                       &grown.pooled};
        for (size_t i = 0; i < 5; ++i) {
            const size_t row = shape.row_bytes[i];
            const size_t keep = (size_t) unchanged * row;
            const size_t total = (size_t) new_pos * row;
            CHECK(gb[i]->size() == total);
            if (row == 0) continue;
            bool prefix_same_as_new = true, suffix_ok = true, old_prefix_ok = true;
            gb[i]->visit(0, keep, [&](const uint8_t* p, size_t n, size_t at) {
                if (std::memcmp(p, new_src.buf[i].data() + at, n) != 0) prefix_same_as_new = false;
                if (std::memcmp(p, old_src.buf[i].data() + at, n) != 0) old_prefix_ok = false;
                return true;
            });
            gb[i]->visit(keep, total - keep, [&](const uint8_t* p, size_t n, size_t at) {
                if (std::memcmp(p, new_src.buf[i].data() + at, n) != 0) suffix_ok = false;
                return true;
            });
            CHECK(!prefix_same_as_new && old_prefix_ok && suffix_ok);   // not overwritten by the differing source prefix
        }
        CHECK(grown.k.empty() || first_byte(grown.k) == k_before);   // growth keeps retained payload storage
        // With the source's prefix equal to the retained image, the incremental image equals a full capture.
        LayerSource aligned = new_src;
        for (size_t i = 0; i < 5; ++i) {
            const size_t keep = (size_t) unchanged * shape.row_bytes[i];
            const halo::core::ConversationBuffer* ob2[5] = {&retained.k, &retained.v, &retained.k_scale,
                                                            &retained.v_scale, &retained.pooled};
            if (keep > 0) ob2[i]->read(aligned.buf[i].data(), 0, keep);
        }
        halo::core::ConversationKv reference;
        CHECK(halo::core::conversation_kv_save_layer(reference, false, shape, new_pos, 0, fill_from(aligned)) ==
              halo::core::ConversationKvSave::fresh);
        CHECK(same_layer(grown, reference));
        if (c.target)
            CHECK(c.fp8 ? parked::image_matches_fp8(grown, kSparseHeadDim, kIdxDim, new_pos)
                        : parked::image_matches(grown, kSparseHeadDim, kIdxDim, new_pos));
        else
            CHECK(parked::image_matches_drafter(grown, kSparseHeadDim, kIdxDim, new_pos, c.fp8));
        CHECK(layer_bytes_equal(grown.k, aligned.buf[0], 0, aligned.buf[0].size()));
    }
}

void test_reuse_dirty_and_invalidation() {
    halo::core::ConversationKvReuseState st;
    st.restored(100);
    CHECK(st.matches_restore(100) && !st.matches_restore(99));
    CHECK(st.target_prefix(50) == 50 && st.drafter_prefix(50) == 50);
    st.mark_target_rows(80);
    CHECK(st.target_prefix(90) == 80 && st.target_dirty() == 80);
    st.mark_target_rows(30);
    CHECK(st.target_prefix(90) == 30);   // earliest rewrite wins
    st.mark_target_rows(70);
    CHECK(st.target_prefix(90) == 30);   // a later rewrite does not raise the floor
    st.mark_drafter_rows(99);
    CHECK(st.drafter_prefix(100) == 99 && st.target_prefix(100) == 30);
    st.restored(100);
    st.mark_target_rows(60);
    st.mark_drafter_rows(99);
    CHECK(st.target_prefix(80) == 60 && st.drafter_prefix(80) == 80);
    st.reset();
    CHECK(!st.matches_restore(100) && st.target_prefix(100) == 0 && st.drafter_prefix(100) == 0);
    st.restored(40);   // a shorter image restore rebases the extent
    CHECK(!st.matches_restore(100) && st.matches_restore(40));
    st.mark_target_rows(0);
    CHECK(st.target_prefix(30) == 0);

    // A rewrite from row 0 invalidates the prefix: the whole image is copied, matching a fresh capture.
    const auto shape = target_shape(false);
    const int64_t old_pos = 20, new_pos = 24;
    const LayerSource old_src = make_source(shape, old_pos, 5);
    halo::core::ConversationKv retained;
    CHECK(halo::core::conversation_kv_save_layer(retained, false, shape, old_pos, 0, fill_from(old_src)) ==
          halo::core::ConversationKvSave::fresh);
    st.restored(old_pos);
    st.mark_target_rows(0);
    const int64_t keep = st.target_prefix(10);
    CHECK(keep == 0);
    const LayerSource new_src = make_source(shape, new_pos, 77);
    halo::core::ConversationKv dirtied = retained;
    size_t copied = 0, reused = 0;
    const auto count_fill = [&](int buf, halo::core::ConversationBuffer& dst, size_t off, size_t bytes) {
        if (off != 0) return false;
        copied += bytes;
        return fill_from(new_src)(buf, dst, off, bytes);
    };
    CHECK(halo::core::conversation_kv_save_layer(dirtied, true, shape, new_pos, keep, count_fill, &reused) ==
          halo::core::ConversationKvSave::reused);
    CHECK(reused == 0 && copied == payload_bytes(shape, new_pos));
    halo::core::ConversationKv fresh;
    CHECK(halo::core::conversation_kv_save_layer(fresh, false, shape, new_pos, 0, fill_from(new_src)) ==
          halo::core::ConversationKvSave::fresh);
    CHECK(same_layer(dirtied, fresh));
    const halo::core::ConversationBuffer* db[5] = {&dirtied.k, &dirtied.v, &dirtied.k_scale, &dirtied.v_scale,
                                                   &dirtied.pooled};
    for (size_t i = 0; i < 5; ++i) CHECK(layer_bytes_equal(*db[i], new_src.buf[i], 0, new_src.buf[i].size()));
    // Reset invalidates the baseline used by reuse-aware capture.
    st.reset();
    CHECK(!st.matches_restore(old_pos));
}

void test_reuse_accounting() {
    const auto tshape = target_shape(false);
    const auto dshape = drafter_shape(false);
    const std::vector<halo::core::ConversationKvShape> shapes = {tshape, tshape, dshape};
    const int64_t captured = 64, positions = 80;
    std::vector<halo::core::ConversationKv> kv(3);
    for (size_t i = 0; i < shapes.size(); ++i) {
        const LayerSource src = make_source(shapes[i], captured, (uint8_t) (i * 13 + 3));
        CHECK(halo::core::conversation_kv_save_layer(kv[i], false, shapes[i], captured, 0, fill_from(src)) ==
              halo::core::ConversationKvSave::fresh);
    }
    halo::core::ConversationKvReuse reuse;
    reuse.kv = std::move(kv);
    reuse.captured_tokens = captured;
    reuse.unchanged_tokens = captured;
    size_t peak = 0;
    CHECK(halo::core::conversation_kv_reuse_peak(reuse, shapes, positions, peak));
    const size_t dir_bytes = reuse.kv.capacity() * sizeof(halo::core::ConversationKv);
    size_t expected = dir_bytes;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const halo::core::ConversationBuffer* b[5] = {&reuse.kv[i].k, &reuse.kv[i].v, &reuse.kv[i].k_scale,
                                                      &reuse.kv[i].v_scale, &reuse.kv[i].pooled};
        for (size_t j = 0; j < 5; ++j)
            expected += b[j]->allocation_peak(shapes[i].row_bytes[j] * (size_t) positions);
    }
    CHECK(peak == expected);
    CHECK(peak >= (size_t) captured * (shapes[0].row_bytes[0] + shapes[0].row_bytes[1] + shapes[0].row_bytes[2]));

    // Malformed retained images are refused by the admission helper.
    {
        auto bad = reuse;
        bad.unchanged_tokens = positions + 1;
        size_t n = 0;
        CHECK(!halo::core::conversation_kv_reuse_peak(bad, shapes, positions, n));
        bad = reuse;
        bad.kv[0].format = 99;
        CHECK(!halo::core::conversation_kv_reuse_peak(bad, shapes, positions, n));
        bad = reuse;
        bad.kv.back().k.resize(bad.kv.back().k.size() - 1);
        CHECK(!halo::core::conversation_kv_reuse_peak(bad, shapes, positions, n));
    }

    // The cache retains the restored buffers, limits the reusable prefix, and releases their accounting on take.
    int owner = 0, other = 1;
    const size_t held = reuse.bytes();
    halo::core::ConversationCache cache(peak + held, 2);
    cache.retain(std::move(reuse.kv), captured, &owner);
    CHECK(cache.retained_bytes() == held);
    cache.limit_reuse(48);
    auto got = cache.take_reuse(&other);
    CHECK(got.kv.empty() && cache.retained_bytes() == 0);
    cache.retain(std::move(got.kv), captured, &owner);
    CHECK(cache.retained_bytes() == 0);
    // retain with owner and take it back with a clamped prefix
    std::vector<halo::core::ConversationKv> again(3);
    for (size_t i = 0; i < shapes.size(); ++i) {
        const LayerSource src = make_source(shapes[i], captured, 9);
        CHECK(halo::core::conversation_kv_save_layer(again[i], false, shapes[i], captured, 0, fill_from(src)) ==
              halo::core::ConversationKvSave::fresh);
    }
    cache.retain(std::move(again), captured, &owner);
    CHECK(cache.retained_bytes() > 0);
    cache.limit_reuse(48);
    auto r = cache.take_reuse(&owner);
    CHECK(r.unchanged_tokens == 48 && r.captured_tokens == captured && r.kv.size() == 3);
    CHECK(cache.retained_bytes() == 0);
}

}  // namespace

int main() {
    test_sizes();
    test_store_rule();
    test_matches_and_refusals();
    test_row_marks_survive_a_cut();
    test_fp8_and_drafter();
    test_reuse_save_layers();
    test_reuse_dirty_and_invalidation();
    test_reuse_accounting();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
