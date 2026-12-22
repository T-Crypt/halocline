// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget, and only a chat's root and last three turn-end states
// written (a cut at a state not written goes back to the nearest one before it, refcounts of a shared root kept).
#include "halo/core/conversation_store.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/platform/file.hpp"
#include "halo/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace halo::core;

namespace {
int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

std::mt19937_64 rng(7);

void fill(CheckpointBytes& b, size_t n) {
    b.resize(n);
    for (auto& x : b) x = (uint8_t) rng();
}
void fill(ConversationBuffer& b, size_t n) {
    b.resize(n);
    b.visit(0, n, [](uint8_t* p, size_t c, size_t) { for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) rng(); return true; });
}
ConversationCheckpoint state(const std::vector<int32_t>& ids, size_t len) {
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    fill(c.state_a, (3u << 20) + 123);
    fill(c.state_b, 1024);
    fill(c.state_c, 12 * 3 * 512);
    fill(c.state_d, 12 * 512);
    fill(c.state_e, 12 * 4);
    return c;
}

constexpr int64_t kPage = 64, kHeads = 2, kDim = 128, kIdx = 128;

ConversationKv kv_layer(int64_t tokens, bool index) {
    ConversationKv k;
    k.format = 1;
    k.cells = (tokens + kPage - 1) / kPage * kPage;
    k.heads = kHeads;
    k.head_dim = kDim;
    k.page_size = kPage;
    k.idx_dim = kIdx;
    k.pooled_rows = index ? tokens / halo::kernels::qsa_real_shapes().idx_block + 1 : 0;
    fill(k.k, (size_t) (k.cells * kHeads * kDim));
    fill(k.v, (size_t) (k.cells * kHeads * kDim));
    fill(k.k_scale, (size_t) (k.cells * kHeads * 4));
    fill(k.v_scale, (size_t) (k.cells * kHeads * 4));
    if (index) fill(k.pooled, (size_t) (k.pooled_rows * kIdx * 4));
    return k;
}

SavedConversation image(const std::vector<int32_t>& ids, const std::vector<size_t>& checks) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i + 1;
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.live = state(ids, ids.size());
    for (size_t c : checks) s.checkpoints.push_back(state(ids, c));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), false));   // the draft layer: no indexer
    return s;
}

bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

uint64_t dir_bytes(const std::string& dir, size_t* count = nullptr) {
    std::vector<halo::platform::DirFile> files;
    uint64_t n = 0;
    if (halo::platform::list_files(dir, files))
        for (const auto& f : files) n += f.bytes;
    if (count) *count = files.size();
    return n;
}

bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.state_a == b.state_a && a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e;
}

// the checks every cut image passes: live = the state at `at`, K/V the prefix up to it
void check_cut(const SavedConversation& got, const SavedConversation& src, int64_t at, const ConversationCheckpoint& want) {
    CHECK((int64_t) got.live.ids.size() == at);
    CHECK(std::equal(got.live.ids.begin(), got.live.ids.end(), src.live.ids.begin()));
    CHECK(same_state(got.live, want));
    CHECK(got.geometry == src.geometry && got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.kv.size() == src.kv.size());
    for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
        const ConversationKv& k = got.kv[i];
        CHECK(k.cells == (at + kPage - 1) / kPage * kPage);
        CHECK(k.k.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.k, src.kv[i].k));
        CHECK(k.v.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.v, src.kv[i].v));
        CHECK(prefix_of(k.k_scale, src.kv[i].k_scale) && prefix_of(k.v_scale, src.kv[i].v_scale));
        const int64_t rows = src.kv[i].pooled_rows > 0 ? at / halo::kernels::qsa_real_shapes().idx_block + 1 : 0;
        CHECK(k.pooled_rows == rows && k.pooled.size() == (size_t) (rows * kIdx * 4) && prefix_of(k.pooled, src.kv[i].pooled));
    }
    // the chain: the root, then the state at the match once more when it is a checkpoint
    CHECK(!got.checkpoints.empty() && got.checkpoints.front().ids.size() == src.checkpoints.front().ids.size() &&
          same_state(got.checkpoints.front(), src.checkpoints.front()));
    if (at == (int64_t) src.live.ids.size()) {
        CHECK(got.checkpoints.size() == 1);
    } else {
        CHECK(got.checkpoints.size() == 2 && (int64_t) got.checkpoints[1].ids.size() == at &&
              same_state(got.checkpoints[1], want));
    }
}

using Src = ConversationCheckpoint::Source;

// a chat of `ids` with a checkpoint of the given source at each length
SavedConversation chat(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Src>>& checks) {
    SavedConversation s = image(ids, {});
    for (const auto& c : checks) {
        s.checkpoints.push_back(state(ids, c.first));
        s.checkpoints.back().source = c.second;
    }
    return s;
}

void copy_state_bytes(ConversationCheckpoint& to, const ConversationCheckpoint& from) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
}

// state files in `dir` ("<identity>-s<key>.bcs")
size_t state_files(const std::string& dir) {
    std::vector<halo::platform::DirFile> files;
    size_t n = 0;
    if (halo::platform::list_files(dir, files))
        for (const auto& f : files) n += f.name.size() > 18 && f.name[17] == 's';
    return n;
}

void remove_dir(const std::string& dir) {
    std::vector<halo::platform::DirFile> left;
    if (halo::platform::list_files(dir, left))
        for (const auto& f : left) halo::platform::remove_file(dir + "/" + f.name);
    halo::platform::remove_file(dir);
}
}  // namespace

// A model with compressed caches: its layers hold rows of `page_size` cells, no scales or pooled rows, and only one
// part of running state.
void compressed_rows(const std::string& dir) {
    constexpr uint64_t kLatentRow = 1024, kKeyRow = 256;
    std::vector<int32_t> ids(9000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 5);
    const auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5000));
    for (int ratio : {1, 2, 2, 1}) {
        ConversationKv k;
        const int64_t rows = (int64_t) ids.size() / ratio + 1;
        k.page_size = ratio;
        k.cells = rows * ratio;
        fill(k.k, (size_t) rows * kLatentRow);
        fill(k.v, (size_t) rows * kKeyRow);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            const int64_t r = src.kv[i].page_size, rows = (at + r - 1) / r;
            CHECK(got.kv[i].page_size == r);
            CHECK(got.kv[i].cells == rows * r);
            CHECK(got.kv[i].k.size() == (size_t) rows * kLatentRow);
            CHECK(got.kv[i].v.size() == (size_t) rows * kKeyRow);
            CHECK(prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(prefix_of(got.kv[i].v, src.kv[i].v));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(1);
        CHECK(st.open(dir, 77, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // a restart: only the files
    st.set_row_cells(1);
    CHECK(st.open(dir, 77, 1ull << 30, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 4200);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 4097);
    SavedConversation got;
    CHECK(st.load(m, got, err));   // odd: the last row of a ratio 2 layer is only half under the match
    check_at(got, 4097, src.checkpoints[0]);
    p.assign(ids.begin(), ids.begin() + 7000);
    p.push_back(-5);
    m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5000);
    SavedConversation got2;
    CHECK(st.load(m, got2, err));
    check_at(got2, 5000, src.checkpoints[1]);
}

void hash_parity_tests() {
    namespace fmt = conversation_store_format;
    auto ref_xxh64 = [](const void* data, size_t n, uint64_t seed) {
        constexpr uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P3 = 1609587929392839161ull,
                           P4 = 9650029242287828579ull, P5 = 2870177450012600261ull;
        auto rl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        auto ld64 = [](const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; };
        auto ld32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
        auto rd = [&](uint64_t acc, uint64_t in) { return rl(acc + in * P2, 31) * P1; };
        auto mg = [&](uint64_t acc, uint64_t v) { return (acc ^ rd(0, v)) * P1 + P4; };
        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t rem = n;
        uint64_t h;
        if (rem >= 32) {
            uint64_t a = seed + P1 + P2, b = seed + P2, c = seed, d = seed - P1;
            while (rem >= 32) {
                a = rd(a, ld64(p));
                b = rd(b, ld64(p + 8));
                c = rd(c, ld64(p + 16));
                d = rd(d, ld64(p + 24));
                p += 32;
                rem -= 32;
            }
            h = rl(a, 1) + rl(b, 7) + rl(c, 12) + rl(d, 18);
            h = mg(h, a);
            h = mg(h, b);
            h = mg(h, c);
            h = mg(h, d);
        } else {
            h = seed + P5;
        }
        h += static_cast<uint64_t>(n);
        while (rem >= 8) { h = rl(h ^ rd(0, ld64(p)), 27) * P1 + P4; p += 8; rem -= 8; }
        if (rem >= 4) { h = rl(h ^ static_cast<uint64_t>(ld32(p)) * P1, 23) * P2 + P3; p += 4; rem -= 4; }
        while (rem > 0) { h = rl(h ^ static_cast<uint64_t>(*p) * P5, 11) * P1; ++p; --rem; }
        h ^= h >> 33;
        h *= P2;
        h ^= h >> 29;
        h *= P3;
        h ^= h >> 32;
        return h;
    };

    const uint64_t seeds[] = {0ull, 1ull, 2ull, 7ull, 131ull, 0x9e3779b185ebca87ull, UINT64_MAX};
    CHECK(conversation_store_hash(nullptr, 0, 0) == 0xef46db3751d8e999ull);
    for (uint64_t seed : seeds) {
        CHECK(conversation_store_hash(nullptr, 0, seed) == ref_xxh64(nullptr, 0, seed));
        fmt::Xxh64Stream s(seed);
        CHECK(s.digest() == ref_xxh64(nullptr, 0, seed));
        s.update(nullptr, 0);
        CHECK(s.digest() == ref_xxh64(nullptr, 0, seed));
    }

    std::vector<uint8_t> buf(600);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 223 + 37) ^ (i >> 3));
    for (uint64_t seed : seeds) {
        for (size_t len = 0; len <= 512; ++len)
            CHECK(conversation_store_hash(buf.data(), len, seed) == ref_xxh64(buf.data(), len, seed));
        for (size_t off = 1; off < 16; ++off)
            for (size_t len : {size_t(0), size_t(1), size_t(4), size_t(7), size_t(8), size_t(15), size_t(31),
                               size_t(32), size_t(33), size_t(63), size_t(64), size_t(65), size_t(95), size_t(96),
                               size_t(127), size_t(128), size_t(129), size_t(257)})
                CHECK(conversation_store_hash(buf.data() + off, len, seed) == ref_xxh64(buf.data() + off, len, seed));
    }

    for (uint64_t seed : {uint64_t(0), uint64_t(1), uint64_t(0x123456789abcdef0ull)}) {
        fmt::Xxh64Stream byte_stream(seed);
        CHECK(byte_stream.digest() == ref_xxh64(buf.data(), 0, seed));
        for (size_t i = 0; i < 256; ++i) {
            byte_stream.update(buf.data() + i, 1);
            CHECK(byte_stream.digest() == ref_xxh64(buf.data(), i + 1, seed));
        }
        for (size_t step : {size_t(3), size_t(7), size_t(13), size_t(31), size_t(32), size_t(33),
                            size_t(63), size_t(64), size_t(65), size_t(97)}) {
            byte_stream.reset(seed);
            size_t pos = 0;
            while (pos < 512) {
                const size_t n = std::min(step, size_t(512) - pos);
                byte_stream.update(buf.data() + pos, n);
                pos += n;
                CHECK(byte_stream.digest() == ref_xxh64(buf.data(), pos, seed));
            }
        }
    }

    {
        const size_t big_n = (3u << 20) + 137;
        std::vector<uint8_t> big(big_n);
        for (size_t i = 0; i < big_n; ++i) big[i] = static_cast<uint8_t>((i * 131 + 19) ^ (i >> 11));
        const uint64_t want = ref_xxh64(big.data(), big_n, 42);
        CHECK(conversation_store_hash(big.data(), big_n, 42) == want);
        fmt::Xxh64Stream s(42);
        size_t pos = 0;
        for (size_t chunk : {size_t(17), size_t(32), size_t(65537), size_t(1u << 20), size_t(500000), big_n}) {
            const size_t n = std::min(chunk, big_n - pos);
            s.update(big.data() + pos, n);
            pos += n;
            CHECK(s.digest() == ref_xxh64(big.data(), pos, 42));
            if (pos == big_n) break;
        }
        CHECK(s.digest() == want);
    }

    // Prefix keys over 64..512 blocks: streaming digest matches one-shot XXH64 and key_of.
    {
        constexpr size_t kPrefixBlock = 4096, kPrefixBlocks = 512;
        std::vector<int32_t> ids(kPrefixBlock * kPrefixBlocks);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i * 37 - 11);
        const std::vector<std::vector<ConversationImageKey>> img_sets = {
            {},
            {{100, 0xaaa1ull}, {4096, 0xbbb2ull}, {12287, 0xccc3ull}, {20000, 0xddd4ull}},
            {{20000, 0xddd4ull}, {100, 0xaaa1ull}, {12288, 0xeee5ull}, {4095, 0xfff6ull}},
        };
        for (bool cvec : {true, false}) {
            for (const auto& imgs : img_sets) {
                fmt::Xxh64Stream stream(cvec ? 1 : 2);
                for (size_t b = 1; b <= kPrefixBlocks; ++b) {
                    const size_t c0 = (b - 1) * kPrefixBlock;
                    stream.update(ids.data() + c0, kPrefixBlock * sizeof(int32_t));
                    const size_t len = b * kPrefixBlock;
                    if (b >= 64 && cvec && imgs.empty())
                        CHECK(stream.digest() == ref_xxh64(ids.data(), len * sizeof(int32_t), 1));
                    CHECK(fmt::key_from_ids_hash(stream.digest(), len, imgs) == fmt::key_of(ids.data(), len, imgs, cvec));
                }
            }
        }
    }

    // hash_srcs equals the sequential scalar reference on viewable, copy-only and mixed sources.
    {
        constexpr uint64_t kBlockSize = 1ull << 20;
        const size_t sizes[6] = {(2u << 20) + 17, (3u << 20), 65539, (4u << 20) + 511, 13, (1u << 20) + 1};
        std::vector<std::vector<uint8_t>> bufs(6);
        for (size_t i = 0; i < 6; ++i) {
            bufs[i].resize(sizes[i]);
            for (size_t j = 0; j < sizes[i]; ++j) bufs[i][j] = static_cast<uint8_t>((i * 53 + j * 19) ^ (j >> 7));
        }
        auto add_src = [](fmt::Srcs& v, uint32_t kind, uint32_t index, const uint8_t* p, size_t n, bool every_other = false) {
            fmt::Src s;
            s.s.kind = kind;
            s.s.index = index;
            s.s.bytes = n;
            s.copy = [p](uint64_t o, uint8_t* d, uint64_t c) { std::memcpy(d, p + o, static_cast<size_t>(c)); };
            s.view = [p, every_other](uint64_t o, uint64_t) -> const uint8_t* {
                return (!every_other || ((o / (1ull << 20)) % 2) == 0) ? p + o : nullptr;
            };
            v.push_back(std::move(s));
        };
        auto check_srcs = [&](fmt::Srcs& srcs) {
            const uint64_t total = fmt::number_blocks(srcs);
            std::vector<uint64_t> got;
            std::vector<uint8_t> stage(1ull << 20);
            fmt::hash_srcs(srcs, stage.data(), got);
            CHECK(got.size() == total);
            for (const auto& s : srcs) {
                const uint64_t seed = s.s.kind * 131u + s.s.index;
                for (uint64_t from = 0; from < s.s.bytes; from += kBlockSize) {
                    const uint64_t n = std::min(kBlockSize, s.s.bytes - from);
                    const uint8_t* p = s.view ? s.view(from, n) : nullptr;
                    std::vector<uint8_t> tmp;
                    if (p == nullptr) {
                        tmp.resize(static_cast<size_t>(n));
                        s.copy(from, tmp.data(), n);
                        p = tmp.data();
                    }
                    CHECK(got[s.s.first_hash + from / kBlockSize] == ref_xxh64(p, static_cast<size_t>(n), seed));
                }
            }
        };
        fmt::Srcs srcs;
        for (size_t i = 0; i < 6; ++i)
            add_src(srcs, 21, static_cast<uint32_t>(i == 4 ? 0 : i), bufs[i].data(), sizes[i]);
        add_src(srcs, 20, 0, bufs[2].data(), sizes[2]);   // a live-indexed state source
        check_srcs(srcs);

        fmt::Srcs single;
        add_src(single, 10, 0, bufs[3].data(), sizes[3]);
        check_srcs(single);

        fmt::Srcs mixed;
        add_src(mixed, 21, 0, bufs[3].data(), sizes[3]);
        add_src(mixed, 22, 0, bufs[1].data(), sizes[1], true);
        check_srcs(mixed);
    }
}

int main() {
    hash_parity_tests();
    const std::string dir = halo::platform::temp_dir() + "/halo-store-test-" +
                            std::to_string((long long) halo::platform::process_id());
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation src = [&] {   // its live end far past the last checkpoint
        SavedConversation c = image(ids, {2048, 4096, 5000});
        c.checkpoints[0].source = ConversationCheckpoint::kRoot;
        return c;
    }();
    const uint64_t id = 42;
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        CHECK(st.holds(src.live.ids, src.live.imgs, src.cvec));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(st.load(m, got, err));   // possibly still queued: out of RAM
        check_cut(got, src, 5000, src.checkpoints[2]);
        st.flush();
        CHECK(st.stats().written == 1);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));   // from the files: a whole block and part of the next
        check_cut(got2, src, 5000, src.checkpoints[2]);
        // a cut on the first block's edge: its cells from one block, the pooled row past them from the next
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another control-vector state or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, false).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, true).tokens == 4096);
    }
    {
        // a fresh store on the same directory: the index comes from the file (as after a restart)
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(other.open(dir, id + 1, 1ull << 30, err));
        CHECK(other.best(p.data(), p.size(), {}, true).tokens == 0);
    }
    {
        // the same conversation a turn on, with the bytes it had: only its new state and its tail are written; its live
        // end a reply past the turn's checkpoint, it is stored as of that checkpoint
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> ids2 = ids;
        for (int i = 0; i < 300; ++i) ids2.push_back(91 + i);
        SavedConversation next = src;
        next.live = state(ids2, ids2.size());
        next.checkpoints.push_back(state(ids2, ids.size()));
        next.checkpoints.back().state_a = src.live.state_a;   // the turn's checkpoint: the state the conversation had
        next.checkpoints.back().state_b = src.live.state_b;
        next.checkpoints.back().state_c = src.live.state_c;
        next.checkpoints.back().state_d = src.live.state_d;
        next.checkpoints.back().state_e = src.live.state_e;
        next.live.ids = ids2;
        SavedConversation longer = image(ids2, {});
        for (size_t i = 0; i < next.kv.size(); ++i) {   // the old cells' bytes, then new ones
            ConversationKv k = longer.kv[i];
            const ConversationKv& old = src.kv[i];
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
            for (int b = 0; b < 5; ++b) {
                std::vector<uint8_t> tmp(from[b]->size());
                from[b]->read(tmp.data(), 0, tmp.size());
                to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
            }
            next.kv[i] = std::move(k);
        }
        const uint64_t before = dir_bytes(dir);
        const SavedConversation keep = next;
        CHECK(st.put(std::move(next), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        CHECK(dir_bytes(dir) < before + s.written_bytes);   // the old conversation file is gone
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 5000);
        SavedConversation got2;
        CHECK(st.load(m2, got2, err));
        check_cut(got2, src, 5000, src.checkpoints[2]);
    }
    {
        // a fresh store again: the conversation stored as of its checkpoint reads back from the checkpoint's state file
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
    }
    {
        // one changed payload byte of a shared block: the read fails, the conversation and the block go
        std::vector<halo::platform::DirFile> files;
        CHECK(halo::platform::list_files(dir, files));
        std::string block;
        uint64_t block_bytes = 0;
        for (const auto& f : files)
            if (f.name.size() > 18 && f.name[17] == 'b') { block = f.name; block_bytes = f.bytes; }
        CHECK(!block.empty());
        const std::string path = dir + "/" + block;
        std::FILE* f = block.empty() ? nullptr : halo::platform::open_file_utf8(path, "r+b");
        CHECK(f != nullptr);
        if (f) {
            halo::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            const int c = std::fgetc(f);
            halo::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            std::fputc(c ^ 0x5a, f);
            std::fclose(f);
        }
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens > 0);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        uint64_t sz = 0;
        CHECK(!halo::platform::file_size(path, sz));
    }
    {
        // the budget: a second conversation pushes the least recently used one out
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        SavedConversation a = src;
        const uint64_t one = a.bytes();
        CHECK(st.open(dir, id, one + one / 2, err));
        CHECK(st.put(std::move(a), 1ull << 30));
        st.flush();
        std::vector<int32_t> ids2(ids.size());
        for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 5 + 1);
        SavedConversation b = image(ids2, {4096});
        CHECK(st.put(std::move(b), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);
        std::vector<int32_t> p = ids2;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);
        // the same conversation a turn later supersedes it
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);   // as of its checkpoint, 300 tokens back
    }
    {
        // only the root and the last three turn ends are written; strides and older turn ends are not
        const std::string d2 = dir + "-keep";
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(d2, id, 1ull << 30, err));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            st.flush();
            CHECK(st.stats().written == 1);
            CHECK(state_files(d2) == 4);   // root 1000, turn ends 7000, 8000, 9000
            // a cut at a state that was not written goes back to the nearest one before it
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 1000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 1000 && same_state(got.live, sa.checkpoints[0]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the turn end before it, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 9000);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[7]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == T);
            // the live end is a reply past the last turn end: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, true).tokens == 9000);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file
            CHECK(st.open(d2, id, 1ull << 30, err));
            std::vector<int32_t> p(a.begin(), a.begin() + 8200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 8000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[6]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == T);
        }
        remove_dir(d2);
        // two chats that share a root: its state file is shared, and stays while either chat is stored
        const std::string d3 = dir + "-share";
        std::vector<int32_t> b = a;
        for (size_t i = 1500; i < b.size(); ++i) b[i] = (int32_t) (i * 13 + 2);
        SavedConversation sb = chat(b, {{1000, R}, {7000, T}, {8000, T}, {9000, T}});
        copy_state_bytes(sb.checkpoints[0], sa.checkpoints[0]);
        {
            SavedConversation first = sa;
            ConversationStore probe;
            CHECK(probe.open(d3, id, 1ull << 30, err));
            CHECK(probe.put(std::move(first), 1ull << 30));
            probe.flush();
        }
        const uint64_t one = dir_bytes(d3);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(d3, id, one + one / 4, err));
        CHECK(st.stats().files == 1 && state_files(d3) == 4);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK(state_files(d3) == 4);   // its three turn ends are gone; the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    {
        const std::string dir2 = dir + "-rows";
        compressed_rows(dir2);
        std::vector<halo::platform::DirFile> rows_left;
        if (halo::platform::list_files(dir2, rows_left))
            for (const auto& f : rows_left) halo::platform::remove_file(dir2 + "/" + f.name);
        halo::platform::remove_file(dir2);
    }
    std::vector<halo::platform::DirFile> left;
    if (halo::platform::list_files(dir, left))
        for (const auto& f : left) halo::platform::remove_file(dir + "/" + f.name);
    halo::platform::remove_file(dir);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
