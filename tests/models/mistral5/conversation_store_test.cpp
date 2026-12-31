// tests/models/mistral5/conversation_store_test.cpp
// The Mistral 5 parked-conversation image through the RAM cache and the disk store: the 8 sparse-MQA layers the
// session writes (one ConversationKv each, page_size 1, pooled_rows 0; BF16 format 1 with 512*pos bytes of K and V
// and 256*pos of indexer rows, FP8 format 5 with 528+132 bytes per cell; the BF16 drafter layer format 1 or its FP8
// indexer form 6) and the 31,666,192 B RunningState checkpoints (16 B head, 32*786,432 B GDP, 32*202,752 B conv,
// 12,288 B tail; src/models/mistral5/model.cpp:91-135,5722-5765,6107-6330).  The image is driven through
// core::SavedConversation, core::ConversationCache and core::ConversationStore: put, queued and file loads, cuts at
// checkpoints and block edges, a restart, the root + three turn-end retention rule, live-end folding, corruption and
// malformed-image refusals, checked against the parked_cells.hpp image_matches* rules and the store's block rule.
// Host only: no GPU, no model library.  The Qwen int8 format-2 case lives in tests/core/conversation_store_test.cpp.
#include "halo/core/checkpoint_regions.hpp"
#include "halo/core/conversation_store.hpp"
#include "halo/platform/file.hpp"
#include "halo/platform/system.hpp"
#include "models/mistral5/parked_cells.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace halo::core;
namespace parked = halo::models::mistral5::parked;
namespace fp8 = halo::models::mistral5::fp8;
namespace platform = halo::platform;

namespace {

int failures = 0;
int checks = 0;

#define CHECK(c)                                                                      \
    do {                                                                              \
        ++checks;                                                                     \
        if (!(c)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);         \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

// The session's constants (src/models/mistral5/model.cpp:91-135). The parked_cells_test restates the cell ones.
constexpr int kSparseLayers = 8;
constexpr int kSparseHeadDim = 256;
constexpr int kIdxDim = 128;
constexpr int64_t kStoreBlockCells = 4096;  // src/core/conversation_store.cpp:51
constexpr int kH = 3072;
constexpr int kGdpLayers = 32;
constexpr int kGdpHeads = 24, kGdpK = 128, kGdpV = 64, kHouse = 3, kConvCh = 16896;
constexpr size_t kGdpLayerBytes = (size_t) kGdpHeads * kGdpK * kGdpV * 4;  // 786,432
constexpr size_t kConvLayerBytes = (size_t) kHouse * kConvCh * 4;           // 202,752
constexpr size_t kRunningBytes = 16 + (size_t) kGdpLayers * kGdpLayerBytes +
                                 (size_t) kGdpLayers * kConvLayerBytes + (size_t) kH * 4;
static_assert(kGdpLayerBytes == 786432, "the per-layer GDP state is 786,432 B (model.cpp:5722-5724)");
static_assert(kConvLayerBytes == 202752, "the per-layer conv state is 202,752 B (model.cpp:5722-5724)");
static_assert(kRunningBytes == 31666192, "the Mistral 5 running state is 31,666,192 B (model.cpp:5722-5724)");
static_assert(kConversationFormat == 2, "the stored conversation format changed");

int32_t tail_cell(int64_t pos) { return (int32_t) ((pos * 7 + 5) % 97); }

void fill_pattern(uint8_t* p, size_t n, uint64_t salt) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) (salt + i * 131u + (i >> 8) + (i >> 17));
}

// One RunningState as session_engine.cpp:468-477 packs it: the 16-byte host head first, then the regions.
void fill_state(CheckpointBytes& b, int64_t pos, uint64_t salt) {
    CHECK(b.size() == 0 || b.size() == kRunningBytes);
    b.resize(kRunningBytes);
    const int64_t head[2] = {pos, tail_cell(pos)};
    std::memcpy(b.data(), head, sizeof head);
    fill_pattern(b.data() + 16, kRunningBytes - 16, salt);
}

void check_head(const CheckpointBytes& b, int64_t pos) {
    CHECK(b.size() == kRunningBytes);
    if (b.size() < 16) return;
    int64_t h[2] = {0, 0};
    std::memcpy(h, b.data(), sizeof h);
    CHECK(h[0] == pos);
    CHECK(h[1] == tail_cell(pos));
}

void fill_buffer(ConversationBuffer& b, size_t n, uint64_t salt) {
    b.resize_for_overwrite(n);
    if (n == 0) return;
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        fill_pattern(p, c, salt + at);
        return true;
    });
}

ConversationKv make_target_layer(int64_t positions, bool fp8_kv, uint64_t salt) {
    ConversationKv k;
    k.format = fp8_kv ? parked::kFormatFp8Rows : parked::kFormat16Bit;
    k.cells = positions;
    k.heads = parked::kHeads;
    k.head_dim = kSparseHeadDim;
    k.page_size = parked::kPageSize;
    k.idx_dim = kIdxDim;
    k.pooled_rows = 0;
    if (fp8_kv) {
        fill_buffer(k.k, (size_t) positions * (size_t) fp8::kKvRowBytes, salt);
        fill_buffer(k.k_scale, (size_t) positions * (size_t) fp8::kIndexerRowBytes, salt + 1);
    } else {
        fill_buffer(k.k, parked::kv_plane_bytes(kSparseHeadDim, positions), salt);
        fill_buffer(k.v, parked::kv_plane_bytes(kSparseHeadDim, positions), salt + 1);
        fill_buffer(k.k_scale, parked::scale_bytes(kIdxDim, positions), salt + 2);
    }
    return k;
}

ConversationKv make_drafter_layer(int64_t positions, bool fp8_index, uint64_t salt) {
    ConversationKv k;
    k.format = fp8_index ? parked::kFormat16BitFp8Index : parked::kFormat16Bit;
    k.cells = positions;
    k.heads = parked::kHeads;
    k.head_dim = kSparseHeadDim;
    k.page_size = parked::kPageSize;
    k.idx_dim = kIdxDim;
    k.pooled_rows = 0;
    fill_buffer(k.k, parked::kv_plane_bytes(kSparseHeadDim, positions), salt);
    fill_buffer(k.v, parked::kv_plane_bytes(kSparseHeadDim, positions), salt + 1);
    fill_buffer(k.k_scale, fp8_index ? (size_t) positions * (size_t) fp8::kIndexerRowBytes
                                     : parked::scale_bytes(kIdxDim, positions),
                salt + 2);
    return k;
}

using Source = ConversationCheckpoint::Source;

std::vector<int32_t> make_ids(size_t n, int32_t base = 3) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + (size_t) base);
    return ids;
}

// `ids[0 .. len)` then a token no stored conversation ends with: best() matches at most len.
std::vector<int32_t> prompt_of(const std::vector<int32_t>& ids, size_t len) {
    std::vector<int32_t> p(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    p.push_back(-5);
    return p;
}

ConversationStore::Match best_of(const ConversationStore& st, const std::vector<int32_t>& prompt, bool cvec) {
    return st.best(prompt.data(), prompt.size(), {}, cvec);
}

SavedConversation build_image(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Source>>& checks,
                              const std::vector<bool>& fp8_layers, bool drafter, bool drafter_fp8_index) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i * 17 + 5;
    s.layer_lo = 0;
    s.layer_hi = 40;
    s.cvec = true;
    const int64_t n = (int64_t) ids.size();
    s.live.ids = ids;
    fill_state(s.live.state_a, n, 9000 + (uint64_t) n);
    for (const auto& c : checks) {
        ConversationCheckpoint cp;
        cp.source = c.second;
        cp.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) c.first);
        fill_state(cp.state_a, (int64_t) c.first, 1000 + (uint64_t) c.first);
        s.checkpoints.push_back(std::move(cp));
    }
    for (size_t i = 0; i < fp8_layers.size(); ++i)
        s.kv.push_back(make_target_layer(n, fp8_layers[i], 100 + i * 7));
    if (drafter) s.kv.push_back(make_drafter_layer(n, drafter_fp8_index, 700));
    return s;
}

// The store's write_job block rule (src/core/conversation_store.cpp:1270-1281), restated as in parked_cells_test.
bool store_writes_as_blocks(const std::vector<ConversationKv>& kv, int64_t n_ids) {
    if (kv.empty()) return false;
    for (const ConversationKv& k : kv) {
        const std::array<const ConversationBuffer*, 4> cell_bufs = {&k.k, &k.v, &k.k_scale, &k.v_scale};
        for (const ConversationBuffer* b : cell_bufs)
            if (k.cells <= 0 || b->size() % (uint64_t) k.cells) return false;
        if ((k.pooled_rows > 0 && k.pooled.size() % (uint64_t) k.pooled_rows) ||
            (k.pooled_rows == 0 && k.pooled.size() != 0))
            return false;
        if (k.page_size <= 0 || kStoreBlockCells % k.page_size || k.cells < n_ids) return false;
    }
    return true;
}

bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

bool same_kv(const ConversationKv& a, const ConversationKv& b) {
    return a.format == b.format && a.cells == b.cells && a.heads == b.heads && a.head_dim == b.head_dim &&
           a.page_size == b.page_size && a.pooled_rows == b.pooled_rows && a.idx_dim == b.idx_dim && a.k == b.k &&
           a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled;
}

bool same_checkpoint(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.source == b.source && a.ids == b.ids && a.imgs == b.imgs && a.state_a == b.state_a &&
           a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e;
}

// Two loaded cuts must be identical field for field and byte for byte.
bool same_cut(const SavedConversation& a, const SavedConversation& b) {
    if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi || a.cvec != b.cvec)
        return false;
    if (!same_checkpoint(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() || a.kv.size() != b.kv.size())
        return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!same_checkpoint(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i)
        if (!same_kv(a.kv[i], b.kv[i])) return false;
    return true;
}

void check_layer_cut(const ConversationKv& k, const ConversationKv& src, int64_t positions, bool fp8_kv) {
    CHECK(k.format == (fp8_kv ? parked::kFormatFp8Rows : parked::kFormat16Bit));
    CHECK(k.cells == positions);  // page_size 1: one position per cell
    CHECK(k.heads == parked::kHeads && k.head_dim == kSparseHeadDim && k.page_size == parked::kPageSize);
    CHECK(k.idx_dim == kIdxDim && k.pooled_rows == 0 && k.pooled.empty() && k.v_scale.empty());
    if (fp8_kv) {
        CHECK(k.k.size() == (size_t) positions * (size_t) fp8::kKvRowBytes);
        CHECK(k.k_scale.size() == (size_t) positions * (size_t) fp8::kIndexerRowBytes);
        CHECK(k.v.empty());
        CHECK(parked::image_matches_fp8(k, kSparseHeadDim, kIdxDim, positions));
        CHECK(!parked::image_matches(k, kSparseHeadDim, kIdxDim, positions));
        CHECK(!parked::image_matches_fp8(k, kSparseHeadDim, kIdxDim, positions + 1));
    } else {
        CHECK(k.k.size() == parked::kv_plane_bytes(kSparseHeadDim, positions));
        CHECK(k.v.size() == parked::kv_plane_bytes(kSparseHeadDim, positions));
        CHECK(k.k_scale.size() == parked::scale_bytes(kIdxDim, positions));
        CHECK(k.k_scale.size() == (size_t) positions * (size_t) kIdxDim * 2);
        CHECK(parked::image_matches(k, kSparseHeadDim, kIdxDim, positions));
        CHECK(!parked::image_matches_fp8(k, kSparseHeadDim, kIdxDim, positions));
        CHECK(!parked::image_matches(k, kSparseHeadDim, kIdxDim, positions + 1));
    }
    CHECK(prefix_of(k.k, src.k));
    CHECK(prefix_of(k.v, src.v));
    CHECK(prefix_of(k.k_scale, src.k_scale));
}

void check_drafter_cut(const ConversationKv& k, const ConversationKv& src, int64_t positions, bool fp8_index) {
    CHECK(k.format == (fp8_index ? parked::kFormat16BitFp8Index : parked::kFormat16Bit));
    CHECK(k.cells == positions && k.heads == parked::kHeads && k.head_dim == kSparseHeadDim);
    CHECK(k.page_size == parked::kPageSize && k.idx_dim == kIdxDim);
    CHECK(k.pooled_rows == 0 && k.pooled.empty() && k.v_scale.empty());
    CHECK(k.k.size() == parked::kv_plane_bytes(kSparseHeadDim, positions));
    CHECK(k.v.size() == parked::kv_plane_bytes(kSparseHeadDim, positions));
    CHECK(k.k_scale.size() == (fp8_index ? (size_t) positions * (size_t) fp8::kIndexerRowBytes
                                         : parked::scale_bytes(kIdxDim, positions)));
    CHECK(parked::image_matches_drafter(k, kSparseHeadDim, kIdxDim, positions, fp8_index));
    CHECK(!parked::image_matches_drafter(k, kSparseHeadDim, kIdxDim, positions, !fp8_index));
    CHECK(prefix_of(k.k, src.k));
    CHECK(prefix_of(k.v, src.v));
    CHECK(prefix_of(k.k_scale, src.k_scale));
}

// Every loaded image: the cut live tokens and state, the geometry and layer carve, each layer's shape and bytes.
void check_loaded(const SavedConversation& got, const SavedConversation& src, int64_t positions,
                  const CheckpointBytes& state) {
    CHECK((int64_t) got.live.ids.size() == positions);
    CHECK(got.live.ids.size() <= src.live.ids.size() &&
          std::equal(got.live.ids.begin(), got.live.ids.end(), src.live.ids.begin()));
    CHECK(got.live.imgs.empty() && src.live.imgs.empty());
    CHECK(got.live.state_a == state);
    check_head(got.live.state_a, positions);
    CHECK(got.geometry == src.geometry);
    CHECK(got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.cvec == src.cvec);
    CHECK(got.kv.size() == src.kv.size() && got.kv.size() == (size_t) kSparseLayers + 1);
    for (int i = 0; i < kSparseLayers; ++i) {
        const bool fp8_kv = src.kv[(size_t) i].format == parked::kFormatFp8Rows;
        check_layer_cut(got.kv[(size_t) i], src.kv[(size_t) i], positions, fp8_kv);
    }
    const bool fp8_index = src.kv[(size_t) kSparseLayers].format == parked::kFormat16BitFp8Index;
    check_drafter_cut(got.kv[(size_t) kSparseLayers], src.kv[(size_t) kSparseLayers], positions, fp8_index);
}

void check_single_at(const SavedConversation& got, const SavedConversation& src, size_t src_idx) {
    CHECK(got.checkpoints.size() == 1);
    if (got.checkpoints.size() != 1) return;
    const ConversationCheckpoint& c = got.checkpoints[0];
    const ConversationCheckpoint& s = src.checkpoints[src_idx];
    CHECK(c.ids == s.ids);
    CHECK(c.source == s.source);
    CHECK(c.state_a == s.state_a);
}

void check_root(const SavedConversation& got, const SavedConversation& src, size_t root_idx) {
    CHECK(!got.checkpoints.empty());
    if (got.checkpoints.empty()) return;
    const ConversationCheckpoint& c = got.checkpoints.front();
    const ConversationCheckpoint& s = src.checkpoints[root_idx];
    CHECK(c.ids == s.ids);
    CHECK(c.source == ConversationCheckpoint::kRoot);
    CHECK(c.state_a == s.state_a);
}

void check_two(const SavedConversation& got, const SavedConversation& src, size_t root_idx, size_t at_idx) {
    CHECK(got.checkpoints.size() == 2);
    if (got.checkpoints.size() != 2) return;
    check_root(got, src, root_idx);
    const ConversationCheckpoint& c = got.checkpoints[1];
    const ConversationCheckpoint& s = src.checkpoints[at_idx];
    CHECK(c.ids == s.ids);
    CHECK(c.source == s.source);
    CHECK(c.state_a == s.state_a);
}

std::vector<platform::DirFile> list_dir(const std::string& dir) {
    std::vector<platform::DirFile> files;
    platform::list_files(dir, files);
    return files;
}

size_t count_conversations(const std::string& dir) {
    size_t n = 0;
    for (const auto& f : list_dir(dir))
        if (f.name.size() == 37 && f.name[16] == '-' && f.name.compare(f.name.size() - 4, 4, ".bcs") == 0) ++n;
    return n;
}

size_t count_parts(const std::string& dir, char kind) {
    size_t n = 0;
    for (const auto& f : list_dir(dir))
        if (f.name.size() == 38 && f.name[16] == '-' && f.name[17] == kind &&
            f.name.compare(f.name.size() - 4, 4, ".bcs") == 0)
            ++n;
    return n;
}

std::string find_part(const std::string& dir, char kind, uint64_t* bytes = nullptr) {
    for (const auto& f : list_dir(dir))
        if (f.name.size() == 38 && f.name[16] == '-' && f.name[17] == kind &&
            f.name.compare(f.name.size() - 4, 4, ".bcs") == 0) {
            if (bytes != nullptr) *bytes = f.bytes;
            return dir + "/" + f.name;
        }
    return {};
}

bool flip_byte(const std::string& path, uint64_t at) {
    std::FILE* f = platform::open_file_utf8(path, "r+b");
    if (f == nullptr) return false;
    if (platform::fseek64(f, (int64_t) at, SEEK_SET) != 0) {
        std::fclose(f);
        return false;
    }
    const int c = std::fgetc(f);
    if (c == EOF) {
        std::fclose(f);
        return false;
    }
    platform::fseek64(f, (int64_t) at, SEEK_SET);
    std::fputc(c ^ 0x5a, f);
    std::fclose(f);
    return true;
}

void remove_dir(const std::string& dir) {
    for (const auto& f : list_dir(dir)) platform::remove_file(dir + "/" + f.name);
    platform::remove_file(dir);
}

// The parked_cells.hpp accept rules and the store's block rule over the shapes the session writes and refuses.
void test_shapes_and_refusals() {
    const int64_t pos = 4096;
    for (bool fp8_kv : {false, true}) {
        const ConversationKv good = make_target_layer(pos, fp8_kv, 3);
        const ConversationKv good_short = make_target_layer(pos - 1, fp8_kv, 3);
        CHECK(store_writes_as_blocks({good}, pos));
        CHECK(store_writes_as_blocks({good}, pos - 1));
        if (fp8_kv) {
            CHECK(parked::image_matches_fp8(good, kSparseHeadDim, kIdxDim, pos));
            CHECK(!parked::image_matches(good, kSparseHeadDim, kIdxDim, pos));
            CHECK(parked::image_matches_fp8(good, kSparseHeadDim, kIdxDim, pos - 1));
            CHECK(!parked::image_matches_fp8(good, kSparseHeadDim, kIdxDim, pos + 1));
        } else {
            CHECK(parked::image_matches(good, kSparseHeadDim, kIdxDim, pos));
            CHECK(!parked::image_matches_fp8(good, kSparseHeadDim, kIdxDim, pos));
            CHECK(parked::image_matches(good_short, kSparseHeadDim, kIdxDim, pos - 1));
            CHECK(!parked::image_matches(good, kSparseHeadDim, kIdxDim, pos + 1));
        }
        // a page of several cells, pooled rows without bytes, or an indexer block put in pooled is not this image
        ConversationKv bad = good;
        bad.page_size = 64;
        CHECK(!parked::image_matches(bad, kSparseHeadDim, kIdxDim, pos));
        CHECK(!parked::image_matches_fp8(bad, kSparseHeadDim, kIdxDim, pos));
        bad = good;
        bad.pooled_rows = 1;
        CHECK(!parked::image_matches(bad, kSparseHeadDim, kIdxDim, pos));
        CHECK(!parked::image_matches_fp8(bad, kSparseHeadDim, kIdxDim, pos));
        if (!fp8_kv) {
            bad = good;
            bad.pooled = std::move(bad.k_scale);
            bad.k_scale = ConversationBuffer{};
            CHECK(!parked::image_matches(bad, kSparseHeadDim, kIdxDim, pos));
            CHECK(!store_writes_as_blocks({bad}, pos));
        }
        bad = good;
        bad.format = 2;  // the Qwen int8 layout is not a Mistral 5 parked image
        CHECK(!parked::image_matches(bad, kSparseHeadDim, kIdxDim, pos));
        CHECK(!parked::image_matches_fp8(bad, kSparseHeadDim, kIdxDim, pos));
        CHECK(store_writes_as_blocks({bad}, pos));  // the store's block rule is format-agnostic; restore refuses
        bad = good;
        bad.k.resize(bad.k.size() - 1);
        CHECK(!parked::image_matches(bad, kSparseHeadDim, kIdxDim, pos));
        CHECK(!parked::image_matches_fp8(bad, kSparseHeadDim, kIdxDim, pos));
        CHECK(!store_writes_as_blocks({bad}, pos));
    }
    for (bool fp8_index : {false, true}) {
        const ConversationKv d = make_drafter_layer(pos, fp8_index, 9);
        const ConversationKv df = make_drafter_layer(pos, !fp8_index, 9);
        CHECK(parked::image_matches_drafter(d, kSparseHeadDim, kIdxDim, pos, fp8_index));
        CHECK(!parked::image_matches_drafter(d, kSparseHeadDim, kIdxDim, pos, !fp8_index));
        CHECK(!parked::image_matches_drafter(df, kSparseHeadDim, kIdxDim, pos, fp8_index));
        CHECK(store_writes_as_blocks({d}, pos));
        ConversationKv bad = d;
        bad.page_size = 4;
        CHECK(!parked::image_matches_drafter(bad, kSparseHeadDim, kIdxDim, pos, fp8_index));
        bad = d;
        bad.k_scale.resize(bad.k_scale.size() - 1);
        CHECK(!parked::image_matches_drafter(bad, kSparseHeadDim, kIdxDim, pos, fp8_index));
        CHECK(!store_writes_as_blocks({bad}, pos));
    }
}

// The RAM tier: a Mistral 5 image parked, matched at its live end and a checkpoint, and taken back byte for byte.
void test_cache() {
    const std::vector<int32_t> ids = make_ids(6000);
    const Source R = ConversationCheckpoint::kRoot, T = ConversationCheckpoint::kTurnEnd;
    const SavedConversation src = build_image(ids, {{1024, R}, {4096, T}}, std::vector<bool>(kSparseLayers, false),
                                              true, false);
    CHECK(src.kv.size() == (size_t) kSparseLayers + 1);
    CHECK(store_writes_as_blocks(src.kv, (int64_t) ids.size()));
    for (int i = 0; i < kSparseLayers; ++i)
        CHECK(parked::image_matches(src.kv[(size_t) i], kSparseHeadDim, kIdxDim, (int64_t) ids.size()));
    CHECK(parked::image_matches_drafter(src.kv[(size_t) kSparseLayers], kSparseHeadDim, kIdxDim, (int64_t) ids.size(),
                                        false));

    ConversationCache cache(1ull << 32, 2);
    SavedConversation copy = src;
    const size_t copy_bytes = copy.bytes();
    CHECK(cache.put(std::move(copy)));
    CHECK(cache.size() == 1 && cache.bytes() == copy_bytes);
    const std::vector<int32_t> full = prompt_of(ids, ids.size());
    auto live = cache.best(full, {}, true);
    CHECK(live.tokens == (int64_t) ids.size() && live.live);
    auto mid = cache.best(prompt_of(ids, 5000), {}, true);
    CHECK(mid.tokens == 4096 && !mid.live);  // the turn end at 4096, not the live end
    CHECK(cache.best(full, {}, false).tokens == 0);  // another control-vector mode never matches
    SavedConversation got = cache.take(live.index);
    CHECK(got.live.ids == src.live.ids && got.live.state_a == src.live.state_a);
    CHECK(got.geometry == src.geometry && got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.cvec == src.cvec && got.checkpoints.size() == src.checkpoints.size());
    for (size_t i = 0; i < src.checkpoints.size() && i < got.checkpoints.size(); ++i)
        CHECK(same_checkpoint(got.checkpoints[i], src.checkpoints[i]));
    CHECK(got.kv.size() == src.kv.size());
    for (size_t i = 0; i < src.kv.size() && i < got.kv.size(); ++i) CHECK(same_kv(got.kv[i], src.kv[i]));
    CHECK(cache.size() == 0);

    // Budgeted slots: a second image pushes the first out; the newer one still matches.
    ConversationCache small(2 * copy_bytes, 1);
    SavedConversation a = src;
    CHECK(small.put(std::move(a)));
    const std::vector<int32_t> ids2 = make_ids(6000, 11);
    SavedConversation b = build_image(ids2, {{1024, R}, {4096, T}}, std::vector<bool>(kSparseLayers, false), true, false);
    CHECK(small.put(std::move(b)));
    CHECK(small.size() == 1 && small.evictions() == 1);
    CHECK(small.best(full, {}, true).tokens == 0);
    CHECK(small.best(prompt_of(ids2, ids2.size()), {}, true).tokens == (int64_t) ids2.size());
}

// BF16 target layers (format 1) and a BF16 drafter layer (format 1): put, queued and file reads, cuts at a block
// edge and inside blocks, root/live ends, retention (root + last three turn ends; periodic and tail dropped),
// restart, and a corrupted block file refused.
void test_bf16_store(const std::string& dir) {
    const std::vector<int32_t> ids = make_ids(10000);
    const Source R = ConversationCheckpoint::kRoot, T = ConversationCheckpoint::kTurnEnd,
                 P = ConversationCheckpoint::kPeriodic, Tail = ConversationCheckpoint::kTail;
    const int64_t n = (int64_t) ids.size();
    const SavedConversation src =
        build_image(ids, {{2048, R}, {3000, P}, {3500, T}, {4096, T}, {4500, T}, {4800, Tail}, {5000, T}},
                    std::vector<bool>(kSparseLayers, false), true, false);
    // only the root and the last three turn ends are kept; the periodic, the older turn end and the tail are not
    const ConversationDiskPlan plan = conversation_disk_plan(src.checkpoints, (size_t) n);
    CHECK(plan.keep == std::vector<size_t>({0, 3, 4, 6}));
    CHECK(plan.live_cut == 0);
    for (int i = 0; i < kSparseLayers; ++i)
        CHECK(parked::image_matches(src.kv[(size_t) i], kSparseHeadDim, kIdxDim, n));
    CHECK(parked::image_matches_drafter(src.kv[(size_t) kSparseLayers], kSparseHeadDim, kIdxDim, n, false));
    CHECK(store_writes_as_blocks(src.kv, n));

    const uint64_t id = 21;
    SavedConversation queued;
    {
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 32));
        CHECK(st.holds(ids, {}, true));
        // still queued: cut at 4500 comes out of the RAM job
        const auto m = best_of(st, prompt_of(ids, 4500), true);
        CHECK(m.tokens == 4500);
        CHECK(st.load(m, queued, err));
        check_loaded(queued, src, 4500, src.checkpoints[4].state_a);
        check_two(queued, src, 0, 4);
        st.flush();
        CHECK(st.stats().written == 1 && st.stats().files == 1);
        CHECK(st.stats().written_bytes >= kRunningBytes);
    }
    // 9 layers, 2 whole 4096-cell blocks (0..8191) and the 1808-cell tail; root + three turn-end state files
    CHECK(count_conversations(dir) == 1);
    CHECK(count_parts(dir, 'b') == 2);
    CHECK(count_parts(dir, 's') == 4);
    {
        ConversationStore st;  // a restart: only the files
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        CHECK(st.stats().files == 1);

        // cut at a block's first cell: 4096 is the second kept turn end
        auto m = best_of(st, prompt_of(ids, 4096), true);
        CHECK(m.tokens == 4096);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_loaded(got, src, 4096, src.checkpoints[3].state_a);
        check_two(got, src, 0, 3);

        // cut inside a block at 4500; the loader reads both blocks for 4500 cells
        m = best_of(st, prompt_of(ids, 4500), true);
        CHECK(m.tokens == 4500);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));
        check_loaded(got2, src, 4500, src.checkpoints[4].state_a);
        check_two(got2, src, 0, 4);
        CHECK(same_cut(got2, queued));  // the file read equals the queued read byte for byte

        // the deepest kept turn end: 5000
        m = best_of(st, prompt_of(ids, 5000), true);
        CHECK(m.tokens == 5000);
        SavedConversation got3;
        CHECK(st.load(m, got3, err));
        check_loaded(got3, src, 5000, src.checkpoints[6].state_a);
        check_two(got3, src, 0, 6);

        // the root alone: 2048 is the shallowest checkpoint, so the chain holds only the state at the match
        m = best_of(st, prompt_of(ids, 2048), true);
        CHECK(m.tokens == 2048);
        SavedConversation root;
        CHECK(st.load(m, root, err));
        check_loaded(root, src, 2048, src.checkpoints[0].state_a);
        check_single_at(root, src, 0);

        // the live end: root chain, live state from the conversation file, tail cells past the blocks
        m = best_of(st, prompt_of(ids, ids.size()), true);
        CHECK(m.tokens == n);
        SavedConversation live;
        CHECK(st.load(m, live, err));
        check_loaded(live, src, n, src.live.state_a);
        check_root(live, src, 0);
        CHECK(live.checkpoints.size() == 1);

        // dropped states never match: 5200 goes back to 5000, 4700 to 4500, 3600 to the root 2048
        CHECK(best_of(st, prompt_of(ids, 5200), true).tokens == 5000);
        CHECK(best_of(st, prompt_of(ids, 4700), true).tokens == 4500);
        CHECK(best_of(st, prompt_of(ids, 3600), true).tokens == 2048);
        CHECK(best_of(st, prompt_of(ids, 4500), false).tokens == 0);
    }
    {
        // another identity on the same directory sees none of these files
        ConversationStore other;
        other.set_space_floor(0);
        other.set_row_cells(1);
        std::string err;
        CHECK(other.open(dir, id + 1, 1ull << 32, err));
        CHECK(best_of(other, prompt_of(ids, 4500), true).tokens == 0);
        CHECK(other.stats().files == 0);
    }
    {
        // a flipped payload byte of a shared block file: the read fails, the conversation and the block go
        uint64_t bytes = 0;
        const std::string block = find_part(dir, 'b', &bytes);
        CHECK(!block.empty() && bytes > 8192);
        CHECK(!block.empty() && flip_byte(block, bytes - 8192));
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        CHECK(st.stats().files == 1);
        const auto m = best_of(st, prompt_of(ids, 5000), true);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        uint64_t sz = 0;
        CHECK(!platform::file_size(block, sz));
        CHECK(count_conversations(dir) == 0);
    }
    remove_dir(dir);
}

// FP8 target layers (format 5: 528 B KV + 132 B indexer per cell) and an FP8-indexer BF16 drafter (format 6):
// round trip, cut at 4096 and 3500, live end with the tail, and every state file corrupted refused.
void test_fp8_store(const std::string& dir) {
    const std::vector<int32_t> ids = make_ids(9000, 5);
    const Source R = ConversationCheckpoint::kRoot, T = ConversationCheckpoint::kTurnEnd;
    const int64_t n = (int64_t) ids.size();
    const SavedConversation src = build_image(ids, {{1024, R}, {2048, T}, {3500, T}, {4096, T}, {4500, T}},
                                              std::vector<bool>(kSparseLayers, true), true, true);
    const ConversationDiskPlan plan = conversation_disk_plan(src.checkpoints, (size_t) n);
    CHECK(plan.keep == std::vector<size_t>({0, 2, 3, 4}));  // the turn end at 2048 drops
    CHECK(plan.live_cut == 0);
    for (int i = 0; i < kSparseLayers; ++i)
        CHECK(parked::image_matches_fp8(src.kv[(size_t) i], kSparseHeadDim, kIdxDim, n));
    CHECK(src.kv[0].format == 5 && src.kv[0].k.size() == (size_t) n * fp8::kKvRowBytes &&
          src.kv[0].k_scale.size() == (size_t) n * fp8::kIndexerRowBytes && src.kv[0].v.empty());
    CHECK(src.kv[(size_t) kSparseLayers].format == 6);
    CHECK(parked::image_matches_drafter(src.kv[(size_t) kSparseLayers], kSparseHeadDim, kIdxDim, n, true));
    CHECK(store_writes_as_blocks(src.kv, n));

    const uint64_t id = 22;
    {
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 32));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    CHECK(count_conversations(dir) == 1);
    CHECK(count_parts(dir, 'b') == 2);  // 9000 = 2 * 4096 + 808 tail
    CHECK(count_parts(dir, 's') == 4);  // root 1024, turn ends 3500, 4096, 4500

    {
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        CHECK(st.stats().files == 1);
        CHECK(best_of(st, prompt_of(ids, 2500), true).tokens == 1024);  // the dropped 2048 turn end goes to the root

        auto m = best_of(st, prompt_of(ids, 3500), true);
        CHECK(m.tokens == 3500);
        SavedConversation cut;
        CHECK(st.load(m, cut, err));
        check_loaded(cut, src, 3500, src.checkpoints[2].state_a);
        check_two(cut, src, 0, 2);
        CHECK(cut.kv[0].format == 5 && cut.kv[0].k.size() == (size_t) 3500 * fp8::kKvRowBytes &&
              cut.kv[0].k_scale.size() == (size_t) 3500 * fp8::kIndexerRowBytes);
        CHECK(cut.kv[(size_t) kSparseLayers].format == 6 &&
              cut.kv[(size_t) kSparseLayers].k_scale.size() == (size_t) 3500 * fp8::kIndexerRowBytes);

        m = best_of(st, prompt_of(ids, 4096), true);
        CHECK(m.tokens == 4096);
        SavedConversation edge;
        CHECK(st.load(m, edge, err));
        check_loaded(edge, src, 4096, src.checkpoints[3].state_a);
        check_two(edge, src, 0, 3);

        m = best_of(st, prompt_of(ids, 4500), true);
        CHECK(m.tokens == 4500);
        SavedConversation inner;
        CHECK(st.load(m, inner, err));
        check_loaded(inner, src, 4500, src.checkpoints[4].state_a);
        check_two(inner, src, 0, 4);

        m = best_of(st, prompt_of(ids, ids.size()), true);
        CHECK(m.tokens == n);
        SavedConversation live;
        CHECK(st.load(m, live, err));
        check_loaded(live, src, n, src.live.state_a);
        check_root(live, src, 0);
    }
    {
        // a flipped payload byte in every state file is caught on the read through the root state
        size_t flipped = 0;
        for (const auto& f : list_dir(dir)) {
            if (f.name.size() != 38 || f.name[17] != 's' || f.bytes <= 8192) continue;
            CHECK(flip_byte(dir + "/" + f.name, f.bytes - 8192));
            ++flipped;
        }
        CHECK(flipped == 4);
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        CHECK(st.stats().files == 1);
        const auto m = best_of(st, prompt_of(ids, ids.size()), true);
        CHECK(m.tokens == n);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        CHECK(count_conversations(dir) == 0);
    }
    remove_dir(dir);
}

// Mixed image: four BF16 layers (format 1) and four FP8 layers (format 5) plus an FP8-indexer drafter (format 6).
// The live end lies within kConversationDiskLiveSlack of the deepest turn end, so the disk image folds it onto that
// checkpoint (head position 5000, not 6000) and the restored state is the checkpoint's.
void test_mixed_and_live_cut(const std::string& dir) {
    const std::vector<int32_t> ids = make_ids(6000, 9);
    const Source R = ConversationCheckpoint::kRoot, T = ConversationCheckpoint::kTurnEnd;
    const int64_t n = (int64_t) ids.size();
    std::vector<bool> fp8_layers(kSparseLayers, false);
    for (int i = 4; i < kSparseLayers; ++i) fp8_layers[(size_t) i] = true;
    const SavedConversation src = build_image(ids, {{1024, R}, {4096, T}, {4500, T}, {5000, T}}, fp8_layers, true, true);
    const ConversationDiskPlan plan = conversation_disk_plan(src.checkpoints, (size_t) n);
    CHECK(plan.keep == std::vector<size_t>({0, 1, 2, 3}));
    CHECK(plan.live_cut == 5000);  // 6000 - 5000 = 1000 <= 4096: stored as of the deepest turn end
    CHECK(store_writes_as_blocks(src.kv, n));

    const uint64_t id = 23;
    {
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 32));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    CHECK(count_conversations(dir) == 1);
    CHECK(count_parts(dir, 'b') == 1);  // only 4096 live tokens reach the disk: one block and a 904-cell tail
    CHECK(count_parts(dir, 's') == 4);

    {
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 32, err));
        CHECK(st.stats().files == 1);
        const std::vector<int32_t> full = prompt_of(ids, ids.size());
        const auto m = best_of(st, full, true);
        CHECK(m.tokens == 5000);  // the live end was stored as the 5000 checkpoint
        SavedConversation got;
        CHECK(st.load(m, got, err));
        // the state is the checkpoint's (head pos 5000), never the original 6000 live state
        CHECK(got.live.state_a == src.checkpoints[3].state_a);
        CHECK(got.live.state_a != src.live.state_a);
        check_loaded(got, src, 5000, src.checkpoints[3].state_a);
        check_two(got, src, 0, 3);
        // the mixed formats survive the cut
        for (int i = 0; i < 4; ++i) CHECK(got.kv[(size_t) i].format == 1);
        for (int i = 4; i < kSparseLayers; ++i) CHECK(got.kv[(size_t) i].format == 5);
        CHECK(got.kv[(size_t) kSparseLayers].format == 6);

        // the 4096 checkpoint cuts at the block edge, with all four formats
        auto m2 = best_of(st, prompt_of(ids, 4096), true);
        CHECK(m2.tokens == 4096);
        SavedConversation edge;
        CHECK(st.load(m2, edge, err));
        check_loaded(edge, src, 4096, src.checkpoints[1].state_a);
        check_two(edge, src, 0, 1);
    }
    remove_dir(dir);
}

// Put refusals: a checkpoint that is not a prefix of the live tokens and an over-cap queue leave the caller's image
// untouched; a malformed sparse image (indexer rows in pooled) is never written as blocks and never restores.
void test_put_and_malformed(const std::string& dir) {
    const std::vector<int32_t> ids = make_ids(9000, 13);
    const Source R = ConversationCheckpoint::kRoot, T = ConversationCheckpoint::kTurnEnd;
    const int64_t n = (int64_t) ids.size();
    const SavedConversation src = build_image(ids, {{1024, R}, {4500, T}}, std::vector<bool>(kSparseLayers, false),
                                              true, false);
    const uint64_t id = 24;
    {
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir + "-put", id, 1ull << 32, err));
        // over-cap queue: refused, nothing queued, image unchanged (including its live-log state)
        SavedConversation capped = src;
        CHECK(!st.put(std::move(capped), 1));
        CHECK(st.queued_bytes() == 0);
        CHECK(capped.live.ids == src.live.ids);
        CHECK(capped.live.state_a == src.live.state_a);
        CHECK(capped.checkpoints.size() == src.checkpoints.size());
        CHECK(capped.checkpoints[0].state_a == src.checkpoints[0].state_a);
        // checkpoint ids that are not a prefix of the live tokens: refused before any move
        SavedConversation bad = src;
        bad.checkpoints[0].ids[0] ^= 1;
        const uint8_t state_byte = bad.checkpoints[0].state_a[0];
        CHECK(!st.put(std::move(bad), 1ull << 32));
        CHECK(st.queued_bytes() == 0);
        CHECK(bad.live.ids == src.live.ids);
        CHECK(bad.checkpoints.size() == src.checkpoints.size());
        CHECK(bad.checkpoints[0].ids[0] == (src.checkpoints[0].ids[0] ^ 1));
        CHECK(bad.checkpoints[0].state_a[0] == state_byte);
        CHECK(bad.live.state_a == src.live.state_a);
    }
    remove_dir(dir + "-put");

    // malformed: layer 0's indexer rows sit in `pooled` with pooled_rows 0 (the placement parked_cells_test refuses)
    {
        SavedConversation malformed = src;
        malformed.kv[0].pooled = std::move(malformed.kv[0].k_scale);
        malformed.kv[0].k_scale = ConversationBuffer{};
        CHECK(!store_writes_as_blocks(malformed.kv, n));
        CHECK(!parked::image_matches(malformed.kv[0], kSparseHeadDim, kIdxDim, n));
        ConversationStore st;
        st.set_space_floor(0);
        st.set_row_cells(1);
        std::string err;
        CHECK(st.open(dir + "-bad", id, 1ull << 32, err));
        SavedConversation copy = malformed;
        CHECK(st.put(std::move(copy), 1ull << 32));
        st.flush();
        CHECK(count_parts(dir + "-bad", 'b') == 0);  // not blocky: written into the conversation file only
        CHECK(count_conversations(dir + "-bad") == 1);
        const auto m = best_of(st, prompt_of(ids, ids.size()), true);
        CHECK(m.tokens == n);
        SavedConversation got;
        const bool loaded = st.load(m, got, err);
        // either the read fails or the image it returns fails the parked-cell rule the session checks before restore
        CHECK(!loaded || !parked::image_matches(got.kv[0], kSparseHeadDim, kIdxDim, n));
        if (loaded) CHECK(got.kv[0].k_scale.empty());
    }
    remove_dir(dir + "-bad");
}

}  // namespace

int main() {
    // The RunningState sizes the checkpoints hold match the session's running_bytes() (model.cpp:5722-5724).
    {
        RunningState rs;
        rs.head.assign(16, 0);
        rs.regions.push_back({nullptr, (size_t) kGdpLayers * kGdpLayerBytes});
        rs.regions.push_back({nullptr, (size_t) kGdpLayers * kConvLayerBytes});
        rs.regions.push_back({nullptr, (size_t) kH * 4});
        CHECK(rs.bytes() == kRunningBytes);
        CHECK(rs.regions_bytes() == 31666176);
    }
    const std::string base = platform::temp_dir() + "/halo-m5-store-test-" +
                             std::to_string((long long) platform::process_id());
    test_shapes_and_refusals();
    test_cache();
    test_bf16_store(base + "-bf16");
    test_fp8_store(base + "-fp8");
    test_mixed_and_live_cut(base + "-mixed");
    test_put_and_malformed(base + "-refuse");
    if (failures != 0) {
        std::fprintf(stderr, "mistral5_conversation_store_test: %d failures (%d checks)\n", failures, checks);
        return 1;
    }
    std::printf("mistral5_conversation_store_test: PASSED (%d checks)\n", checks);
    return 0;
}
