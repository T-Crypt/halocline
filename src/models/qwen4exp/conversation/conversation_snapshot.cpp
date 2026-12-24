#include "halo/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "halo/models/qwen4exp/decode/mflashkv.hpp"
#include "halo/models/qwen4exp/kernels/kv_q4.hpp"
#include "halo/models/qwen4exp/decode/kv_arena.hpp"
#include "conversation_checked.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <limits>
#include <vector>

namespace halo::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = halo::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8)) {
        error = "conversation snapshot: hybrid K8V4 requires an identity layout and distinct format flags";
        return false;
    }
    const auto s = halo::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_q4 ? (size_t) halo::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                              : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V
    // (KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid ? 16 : 0;
    l = {(st.kv_hybrid ? 3 : qsa_kv_format(st)) + rotated, cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) halo::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid) return {st.k_q, st.v_q4, st.k_scale, nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                                    : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// An elastic state backs only a prefix of its cells; a copy past it would fault inside the driver.
bool backed(const QsaState& st, const Layout& l, std::string& error) {
    if (!st.kv_arena || st.kv_arena->cells() >= l.cells) return true;
    error = "conversation snapshot: " + std::to_string((long long) l.cells) + " cells to copy, " +
            std::to_string((long long) st.kv_arena->cells()) + " backed";
    return false;
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = cudaMemcpy(dst, src, n, cudaMemcpyDefault);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

struct MflashTemp {
    std::vector<void*> allocations;
    int64_t chunk_blocks = 0;
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    int32_t* table = nullptr;

    ~MflashTemp() {
        for (void* p : allocations) (void) cudaFree(p);
    }

    template <typename T> T* alloc(size_t n, std::string& error, const char* what) {
        T* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
            error = std::string("conversation snapshot: ") + what + " allocation failed";
            return nullptr;
        }
        allocations.push_back(p);
        return p;
    }

    bool init(const QsaState& st, const ModelGeometry& g, const halo::kernels::QsaShapes& s, int64_t chunk,
              int64_t total, std::string& error) {
        chunk_blocks = chunk;
        const uint64_t rows = (uint64_t) chunk * g.n_head_kv * s.page_size;
        if (st.kv_q4) {
            const uint64_t n = rows * halo::kernels::kv_q4_bytes_per_head((int) g.head_dim);
            k_q4 = alloc<uint8_t>((size_t) n, error, "K");
            v_q4 = alloc<uint8_t>((size_t) n, error, "V");
        } else if (st.kv_int8) {
            const uint64_t codes = rows * (uint64_t) g.head_dim;
            const uint64_t scales = rows * (uint64_t) (g.head_dim / 64);
            k_q = alloc<int8_t>((size_t) codes, error, "K");
            v_q = alloc<int8_t>((size_t) codes, error, "V");
            k_scale = alloc<uint16_t>((size_t) scales, error, "K scale");
            v_scale = alloc<uint16_t>((size_t) scales, error, "V scale");
        } else {
            const uint64_t n = rows * (uint64_t) g.head_dim;
            k_pool = alloc<uint16_t>((size_t) n, error, "K");
            v_pool = alloc<uint16_t>((size_t) n, error, "V");
        }
        const bool ok = st.kv_q4 ? (k_q4 && v_q4)
                       : st.kv_int8 ? (k_q && v_q && k_scale && v_scale)
                                    : (k_pool && v_pool);
        if (!ok) return false;
        table = alloc<int32_t>((size_t) total, error, "page table");
        if (!table) return false;
        std::vector<int32_t> host((size_t) total);
        for (int64_t i = 0; i < total; ++i) host[(size_t) i] = (int32_t) (i % chunk);
        if (cudaMemcpy(table, host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            error = "conversation snapshot: page table copy failed";
            return false;
        }
        return true;
    }

    halo::kernels::QsaAttnPools pools() const {
        halo::kernels::QsaAttnPools p;
        p.k_pool = k_pool;
        p.v_pool = v_pool;
        p.k_q = k_q;
        p.v_q = v_q;
        p.k_scale = k_scale;
        p.v_scale = v_scale;
        p.k_q4 = k_q4;
        p.v_q4 = v_q4;
        p.page_table = table;
        return p;
    }

    halo::kernels::KvHostPools host() const {
        halo::kernels::KvHostPools h;
        h.k_pool = k_pool;
        h.v_pool = v_pool;
        h.k_q = k_q;
        h.v_q = v_q;
        h.k_scale = k_scale;
        h.v_scale = v_scale;
        h.k_q4 = k_q4;
        h.v_q4 = v_q4;
        return h;
    }
};

halo::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    auto s = halo::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

bool mflash_save_image(ConversationKv& image, const QsaState& st, const ModelGeometry& g, const Layout& l,
                       const std::array<size_t, 5>& sizes, const std::array<ConversationBuffer*, 5>& dst,
                       std::string& error, int64_t unchanged_tokens, size_t* reused_bytes) {
    (void) image;
    (void) unchanged_tokens;
    if (st.kv_hybrid) {
        error = "conversation snapshot: MFlashKV does not support hybrid K8V4";
        return false;
    }
    for (size_t i = 0; i < dst.size(); ++i) dst[i]->resize_for_overwrite(sizes[i]);
    if (reused_bytes) *reused_bytes = 0;
    if (sizes[4] && !dst[4]->visit(0, sizes[4], [&](uint8_t* p, size_t n, size_t at) {
            return transfer(p, reinterpret_cast<const uint8_t*>(st.idx_pooled) + at, n, error);
        })) return false;
    const int64_t blocks = l.cells / l.page_size;
    if (blocks == 0) return true;
    const int64_t chunk = std::min<int64_t>(st.n_slots, blocks);
    MflashTemp temp;
    if (!temp.init(st, g, shapes_of(g), chunk, blocks, error)) return false;
    const size_t data = l.data / (size_t) blocks;
    const size_t value = l.value_data / (size_t) blocks;
    const size_t scales = l.scales / (size_t) blocks;
    const size_t value_scales = l.value_scales / (size_t) blocks;
    const void* kdev = temp.k_q4 ? static_cast<const void*>(temp.k_q4)
                     : temp.k_q ? static_cast<const void*>(temp.k_q) : static_cast<const void*>(temp.k_pool);
    const void* vdev = temp.v_q4 ? static_cast<const void*>(temp.v_q4)
                     : temp.v_q ? static_cast<const void*>(temp.v_q) : static_cast<const void*>(temp.v_pool);
    for (int64_t first = 0; first < blocks; first += chunk) {
        const int64_t n = std::min<int64_t>(chunk, blocks - first);
        mflashkv_read_range(st, shapes_of(g), first, n, temp.pools(), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "conversation snapshot: MFlashKV read failed";
            return false;
        }
        auto copy = [&](int index, const void* dev, size_t per_block) {
            if (!per_block) return true;
            return dst[index]->visit((size_t) first * per_block, (size_t) n * per_block,
                                     [&](uint8_t* p, size_t len, size_t at) {
                const size_t off = at - (size_t) first * per_block;
                return transfer(p, static_cast<const uint8_t*>(dev) + off, len, error);
            });
        };
        if (!copy(0, kdev, data) || !copy(1, vdev, value) || !copy(2, temp.k_scale, scales) ||
            !copy(3, temp.v_scale, value_scales))
            return false;
    }
    return true;
}

bool mflash_restore_image(const ConversationKv& image, const QsaState& st, const ModelGeometry& g, const Layout& l,
                          const std::array<const ConversationBuffer*, 5>& src, std::string& error) {
    (void) image;
    if (st.kv_hybrid) {
        error = "conversation snapshot: MFlashKV does not support hybrid K8V4";
        return false;
    }
    if (src[4]->size() && !src[4]->visit(0, src[4]->size(), [&](const uint8_t* p, size_t n, size_t at) {
            return transfer(reinterpret_cast<uint8_t*>(st.idx_pooled) + at, p, n, error);
        })) return false;
    const int64_t blocks = l.cells / l.page_size;
    if (blocks == 0) return true;
    const int64_t chunk = std::min<int64_t>(st.n_slots, blocks);
    MflashTemp temp;
    if (!temp.init(st, g, shapes_of(g), chunk, blocks, error)) return false;
    const size_t data = l.data / (size_t) blocks;
    const size_t value = l.value_data / (size_t) blocks;
    const size_t scales = l.scales / (size_t) blocks;
    const size_t value_scales = l.value_scales / (size_t) blocks;
    void* kdev = temp.k_q4 ? static_cast<void*>(temp.k_q4)
               : temp.k_q ? static_cast<void*>(temp.k_q) : static_cast<void*>(temp.k_pool);
    void* vdev = temp.v_q4 ? static_cast<void*>(temp.v_q4)
               : temp.v_q ? static_cast<void*>(temp.v_q) : static_cast<void*>(temp.v_pool);
    for (int64_t first = 0; first < blocks; first += chunk) {
        const int64_t n = std::min<int64_t>(chunk, blocks - first);
        auto load = [&](int index, void* dev, size_t per_block) {
            if (!per_block) return true;
            return src[index]->visit((size_t) first * per_block, (size_t) n * per_block,
                                     [&](const uint8_t* p, size_t len, size_t at) {
                const size_t off = at - (size_t) first * per_block;
                return transfer(static_cast<uint8_t*>(dev) + off, p, len, error);
            });
        };
        if (!load(0, kdev, data) || !load(1, vdev, value) || !load(2, temp.k_scale, scales) ||
            !load(3, temp.v_scale, value_scales))
            return false;
        mflashkv_write_range(st, shapes_of(g), temp.host(), 0, first, n, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "conversation snapshot: MFlashKV write failed";
            return false;
        }
    }
    return true;
}

bool mflash_copy_state(const QsaState& from, const QsaState& to, const ModelGeometry& g, const Layout& l,
                       std::string& error) {
    if (!from.mflashkv || !to.mflashkv) {
        error = "conversation snapshot: MFlashKV copy requires both sessions to use MFlashKV";
        return false;
    }
    if (l.pooled && !transfer(to.idx_pooled, from.idx_pooled, l.pooled, error)) return false;
    const int64_t blocks = l.cells / l.page_size;
    if (blocks == 0) return true;
    const int64_t chunk = std::min<int64_t>(std::min<int64_t>(from.n_slots, to.n_slots), blocks);
    MflashTemp temp;
    if (!temp.init(from, g, shapes_of(g), chunk, blocks, error)) return false;
    for (int64_t first = 0; first < blocks; first += chunk) {
        const int64_t n = std::min<int64_t>(chunk, blocks - first);
        mflashkv_read_range(from, shapes_of(g), first, n, temp.pools(), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "conversation snapshot: MFlashKV read failed";
            return false;
        }
        mflashkv_write_range(to, shapes_of(g), temp.host(), 0, first, n, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            error = "conversation snapshot: MFlashKV write failed";
            return false;
        }
    }
    return true;
}
} // namespace

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    return true;
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return conversation_kv_capture_bytes({}, st, g, upto, index, bytes, error) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (st.mflashkv)
        return mflash_save_image(image, st, g, l, sizes, dst, error, unchanged_tokens, reused_bytes);
    const auto src = pools(st);
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / halo::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        dst[i]->resize_for_overwrite(sizes[i]);   // every new byte is copied in below
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr, n, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

namespace {
// After the authoritative pools are written: the resident copies refill from them before any attention reads.
bool settle_resident(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if (st.kv_mode == 1) halo::kernels::kv_stream_reset(st.map, nullptr);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = halo::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        halo::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}
}  // namespace

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !backed(st, l, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (st.mflashkv) {
        if (!mflash_restore_image(image, st, g, l, src, error)) return false;
        return settle_resident(st, g, upto, error);
    }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    return settle_resident(st, g, upto, error);
}

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, bool index,
                          std::string& error) {
    Layout a{}, b{};
    if (!layout(from, g, upto, index, a, error) || !valid(from, a, upto, error) || !backed(from, a, error) ||
        !layout(to, g, upto, index, b, error) || !valid(to, b, upto, error) || !backed(to, b, error))
        return false;
    if (a.format != b.format || a.cells != b.cells || a.pooled_rows != b.pooled_rows || a.page_size != b.page_size ||
        a.data != b.data || a.scales != b.scales || a.pooled != b.pooled || a.value_data != b.value_data ||
        a.value_scales != b.value_scales) {
        error = "conversation snapshot: the two sessions' K/V layouts differ";
        return false;
    }
    if (from.mflashkv || to.mflashkv) {
        if (!mflash_copy_state(from, to, g, a, error)) return false;
        return settle_resident(to, g, upto, error);
    }
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {a.data, a.value_data, a.scales, a.value_scales, a.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
        if (!transfer(dst[i], src[i], sizes[i], error)) return false;
    }
    return settle_resident(to, g, upto, error);
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!transfer(buffer.data(), static_cast<const uint8_t*>(device) + offset, n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (st.mflashkv) {
        if (st.kv_hybrid) {
            error = "conversation snapshot: MFlashKV does not support hybrid K8V4";
            return false;
        }
        Layout l{};
        if (!layout(st, g, upto, index, l, error)) return false;
        const int64_t blocks = l.cells / l.page_size;
        if (saved[4]->size() && !saved[4]->visit(0, saved[4]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(reinterpret_cast<const uint8_t*>(st.idx_pooled) + at, p, n, true);
            })) return false;
        if (blocks > 0) {
            const int64_t chunk = std::min<int64_t>(st.n_slots, blocks);
            MflashTemp temp;
            if (!temp.init(st, g, shapes_of(g), chunk, blocks, error)) return false;
            const size_t data = l.data / (size_t) blocks;
            const size_t value = l.value_data / (size_t) blocks;
            const size_t scales = l.scales / (size_t) blocks;
            const size_t value_scales = l.value_scales / (size_t) blocks;
            const void* kdev = temp.k_q4 ? static_cast<const void*>(temp.k_q4)
                             : temp.k_q ? static_cast<const void*>(temp.k_q) : static_cast<const void*>(temp.k_pool);
            const void* vdev = temp.v_q4 ? static_cast<const void*>(temp.v_q4)
                             : temp.v_q ? static_cast<const void*>(temp.v_q) : static_cast<const void*>(temp.v_pool);
            for (int64_t first = 0; first < blocks; first += chunk) {
                const int64_t n = std::min<int64_t>(chunk, blocks - first);
                mflashkv_read_range(st, shapes_of(g), first, n, temp.pools(), nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    error = "conversation snapshot: MFlashKV read failed";
                    return false;
                }
                auto cmp = [&](int idx, const void* dev, size_t per_block) {
                    if (!per_block) return true;
                    return saved[idx]->visit((size_t) first * per_block, (size_t) n * per_block,
                                             [&](const uint8_t* p, size_t len, size_t at) {
                        const size_t off = at - (size_t) first * per_block;
                        return compare(static_cast<const uint8_t*>(dev) + off, p, len, true);
                    });
                };
                if (!cmp(0, kdev, data) || !cmp(1, vdev, value) || !cmp(2, temp.k_scale, scales) ||
                    !cmp(3, temp.v_scale, value_scales))
                    return false;
            }
        }
        fingerprint = hash;
        return true;
    }
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i)
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(static_cast<const uint8_t*>(authoritative[i]) + at, p, n, true);
            })) return false;
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

} // namespace halo::core
