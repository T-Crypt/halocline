// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "halo/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace halo::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
};

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t at = p.blocks.size();   // a locked block of this size first, else any
            for (size_t i = 0; i < p.blocks.size(); ++i) {
                if (p.blocks[i].bytes != bytes) continue;
                if (p.locked.count(p.blocks[i].ptr) > 0) { at = i; break; }
                if (at == p.blocks.size()) at = i;
            }
            if (at < p.blocks.size()) {
                T* r = static_cast<T*>(p.blocks[at].ptr);
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                return r;
            }
            return static_cast<T*>(::operator new(bytes, std::align_val_t(kAlign)));
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += p.reserved.count(b.ptr) == 0;
        if (p.reserved.count(ptr) > 0 || kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.insert(x.first);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (p.reserved.count(p.blocks[i].ptr) > 0) continue;
            n += p.blocks[i].bytes;
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Pool {
        std::mutex mu;
        std::vector<Block> blocks;
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::set<void*> reserved;   // the blocks reserved for checkpoints: always kept, never freed
    };
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    /// A nearby tail is a resident text anchor, not a turn end for disk retention.
    enum Source : uint8_t { kTurnEnd = 0, kPeriodic = 1, kRoot = 2, kTail = 3 };
    Source source = kTurnEnd;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// The model's running state, its parts as the model names them.
    CheckpointBytes state_a, state_b, state_c, state_d, state_e;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention

    bool text_anchor() const { return (source == kTurnEnd || source == kTail) && imgs.empty(); }

    size_t bytes() const {
        return ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               state_a.capacity() + state_b.capacity() + state_c.capacity() + state_d.capacity() + state_e.capacity();
    }
};

/// The disk tier keeps a chat's root and the states of its last turn ends.  A live end this close past the deepest
/// stored checkpoint is stored as of that checkpoint instead.
inline constexpr int kConversationDiskTurnStates = 3;
inline constexpr int64_t kConversationDiskLiveSlack = 4096;

/// The checkpoints of `checkpoints` the disk tier stores, as indices into the source in original order.
inline std::vector<size_t> conversation_disk_checkpoint_indices(const std::vector<ConversationCheckpoint>& checkpoints) {
    std::vector<size_t> turns;
    for (size_t j = 0; j < checkpoints.size(); ++j)
        if (checkpoints[j].source == ConversationCheckpoint::kTurnEnd) turns.push_back(j);
    std::sort(turns.begin(), turns.end(), [&](size_t a, size_t b) {
        return checkpoints[a].ids.size() > checkpoints[b].ids.size();
    });
    if (turns.size() > (size_t) kConversationDiskTurnStates) turns.resize((size_t) kConversationDiskTurnStates);
    std::vector<size_t> keep;
    for (size_t j = 0; j < checkpoints.size(); ++j)
        if (checkpoints[j].source == ConversationCheckpoint::kRoot ||
            std::find(turns.begin(), turns.end(), j) != turns.end())
            keep.push_back(j);
    return keep;
}

/// The disk tier's capture and retention plan for `checkpoints` at `live_tokens`: the kept indices, the bytes of
/// the filtered checkpoint vector (`bytes`, whose capacity is the kept count), and the stored live cut (0: keep live).
struct ConversationDiskPlan {
    std::vector<size_t> keep;
    size_t bytes = 0;
    int64_t live_cut = 0;
};

inline int64_t conversation_disk_live_cut(size_t deepest, size_t live_tokens) {
    if (deepest >= 2 && deepest < live_tokens && live_tokens - deepest <= (size_t) kConversationDiskLiveSlack)
        return (int64_t) deepest;
    return 0;
}

inline ConversationDiskPlan conversation_disk_plan(const std::vector<ConversationCheckpoint>& checkpoints,
                                                  size_t live_tokens) {
    ConversationDiskPlan plan;
    plan.keep = conversation_disk_checkpoint_indices(checkpoints);
    plan.bytes = plan.keep.size() * sizeof(ConversationCheckpoint);
    size_t deepest = 0;
    for (size_t j : plan.keep) {
        plan.bytes += checkpoints[j].bytes();
        deepest = std::max(deepest, checkpoints[j].ids.size());
    }
    plan.live_cut = conversation_disk_live_cut(deepest, live_tokens);
    return plan;
}

/// Moves the kept checkpoints of `checkpoints` into a newly sized vector, preserving their order and metadata.
inline void conversation_keep_disk_checkpoints(std::vector<ConversationCheckpoint>& checkpoints) {
    const std::vector<size_t> keep = conversation_disk_checkpoint_indices(checkpoints);
    std::vector<ConversationCheckpoint> out;
    out.reserve(keep.size());
    for (size_t j : keep) out.push_back(std::move(checkpoints[j]));
    checkpoints = std::move(out);
}

/// Copies only the indexed checkpoints, preserving their order, metadata and state bytes.
inline std::vector<ConversationCheckpoint> conversation_copy_checkpoints(
    const std::vector<ConversationCheckpoint>& checkpoints, const std::vector<size_t>& keep) {
    std::vector<ConversationCheckpoint> out;
    out.reserve(keep.size());
    for (size_t j : keep) out.push_back(checkpoints[j]);
    return out;
}

/// Bytes of a checkpoint chain in a `SavedConversation`: its directory capacity and every checkpoint's bytes.
inline size_t conversation_checkpoint_bytes(const std::vector<ConversationCheckpoint>& checkpoints) {
    size_t n = checkpoints.capacity() * sizeof(ConversationCheckpoint);
    for (const auto& c : checkpoints) n += c.bytes();
    return n;
}

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv);
        for (const auto& layer : kv) n += layer.bytes();
        return n;
    }
};

// One layer's image geometry: the five ConversationKv buffers hold `row_bytes[b]` bytes per cell.
// A zero row_bytes keeps that buffer empty. Mistral5's per-cell parked images use page_size 1.
struct ConversationKvShape {
    int format = 0;
    int64_t heads = 0, head_dim = 0, idx_dim = 0, page_size = 1;
    std::array<size_t, 5> row_bytes{};
};

inline bool conversation_kv_shape_cells(const ConversationKvShape& shape, int64_t positions, int64_t& cells) {
    if (positions < 0 || shape.page_size <= 0) return false;
    if (positions == 0) { cells = 0; return true; }
    if (positions > INT64_MAX - (shape.page_size - 1)) return false;
    cells = (positions + shape.page_size - 1) / shape.page_size * shape.page_size;
    return true;
}

inline bool conversation_kv_buffer_bytes(size_t row_bytes, int64_t cells, size_t& bytes) {
    if (row_bytes == 0) { bytes = 0; return true; }
    if (cells < 0 || (uint64_t) cells > SIZE_MAX / row_bytes) return false;
    bytes = (size_t) cells * row_bytes;
    return true;
}

// Whether a retained layer is exactly an image of `captured_tokens` cells in `shape`'s layout.
inline bool conversation_kv_reuse_matches(const ConversationKv& layer, const ConversationKvShape& shape,
                                          int64_t captured_tokens) {
    int64_t cells = 0;
    if (!conversation_kv_shape_cells(shape, captured_tokens, cells)) return false;
    if (layer.format != shape.format || layer.cells < cells || layer.heads != shape.heads ||
        layer.head_dim != shape.head_dim || layer.page_size != shape.page_size || layer.idx_dim != shape.idx_dim ||
        layer.pooled_rows != 0)
        return false;
    const ConversationBuffer* b[5] = {&layer.k, &layer.v, &layer.k_scale, &layer.v_scale, &layer.pooled};
    for (size_t i = 0; i < 5; ++i) {
        size_t n = 0;
        if (!conversation_kv_buffer_bytes(shape.row_bytes[i], layer.cells, n) || b[i]->size() != n) return false;
    }
    return true;
}

// Peak host bytes of an image saved at `positions` with `reuse`'s retained buffers, including the vector
// directory capacity and each buffer's growth reserve. False when `reuse` does not match `shapes` or overflows.
inline bool conversation_kv_reuse_peak(const ConversationKvReuse& reuse, const std::vector<ConversationKvShape>& shapes,
                                       int64_t positions, size_t& bytes) {
    if (reuse.kv.size() != shapes.size() || reuse.captured_tokens <= 0 || reuse.unchanged_tokens <= 0 ||
        reuse.unchanged_tokens > positions || reuse.unchanged_tokens > reuse.captured_tokens)
        return false;
    auto add = [](size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    };
    bytes = 0;
    if (reuse.kv.capacity() > SIZE_MAX / sizeof(ConversationKv) ||
        !add(bytes, reuse.kv.capacity() * sizeof(ConversationKv)))
        return false;
    int64_t cells = 0;
    for (size_t i = 0; i < shapes.size(); ++i) {
        if (!conversation_kv_reuse_matches(reuse.kv[i], shapes[i], reuse.captured_tokens) ||
            !conversation_kv_shape_cells(shapes[i], positions, cells))
            return false;
        const ConversationBuffer* b[5] = {&reuse.kv[i].k, &reuse.kv[i].v, &reuse.kv[i].k_scale,
                                         &reuse.kv[i].v_scale, &reuse.kv[i].pooled};
        for (size_t j = 0; j < 5; ++j) {
            size_t total = 0;
            if (!conversation_kv_buffer_bytes(shapes[i].row_bytes[j], cells, total)) return false;
            const size_t peak = b[j]->allocation_peak(total);
            if (peak == SIZE_MAX || !add(bytes, peak)) return false;
        }
    }
    return true;
}

// The session's baseline for retained cell buffers: the last restored extent and the earliest rewritten
// row since then, per target and drafter cache. Reset and a shorter or failed restore clear the baseline.
class ConversationKvReuseState {
public:
    void restored(int64_t cells) {
        base_ = cells > 0 ? cells : 0;
        target_dirty_ = base_;
        drafter_dirty_ = base_;
    }
    void reset() { base_ = target_dirty_ = drafter_dirty_ = 0; }
    void mark_target_rows(int64_t first) {
        if (base_ > 0) target_dirty_ = std::min(target_dirty_, first < 0 ? int64_t(0) : first);
    }
    void mark_drafter_rows(int64_t first) {
        if (base_ > 0) drafter_dirty_ = std::min(drafter_dirty_, first < 0 ? int64_t(0) : first);
    }
    bool matches_restore(int64_t captured_cells) const { return base_ > 0 && captured_cells == base_; }
    int64_t target_prefix(int64_t unchanged_tokens) const {
        return std::max<int64_t>(0, std::min(unchanged_tokens, target_dirty_));
    }
    int64_t drafter_prefix(int64_t unchanged_tokens) const {
        return std::max<int64_t>(0, std::min(unchanged_tokens, drafter_dirty_));
    }
    int64_t base() const { return base_; }
    int64_t target_dirty() const { return target_dirty_; }
    int64_t drafter_dirty() const { return drafter_dirty_; }

private:
    int64_t base_ = 0, target_dirty_ = 0, drafter_dirty_ = 0;
};

enum class ConversationKvSave { failed, fresh, reused };

// Writes one layer into `layer`: with `reuse`, its existing buffers are kept and only rows after
// `unchanged_tokens` are copied through `fill`; otherwise a fresh empty layer receives every byte.
// `fill(buffer, destination, offset, bytes)` copies [offset, offset + bytes) of that buffer's image.
template<class Fill>
ConversationKvSave conversation_kv_save_layer(ConversationKv& layer, bool reuse, const ConversationKvShape& shape,
                                              int64_t positions, int64_t unchanged_tokens, Fill&& fill,
                                              size_t* reused_bytes = nullptr) {
    int64_t cells = 0, keep_cells = 0;
    if (!conversation_kv_shape_cells(shape, positions, cells)) return ConversationKvSave::failed;
    if (reuse) {
        if (unchanged_tokens < 0 || unchanged_tokens > positions || shape.page_size <= 0)
            reuse = false;
        else {
            keep_cells = unchanged_tokens / shape.page_size * shape.page_size;
            if (keep_cells > cells || keep_cells > layer.cells || layer.format != shape.format ||
                layer.heads != shape.heads || layer.head_dim != shape.head_dim ||
                layer.page_size != shape.page_size || layer.idx_dim != shape.idx_dim || layer.pooled_rows != 0)
                reuse = false;
        }
        if (reuse) {
            const ConversationBuffer* b[5] = {&layer.k, &layer.v, &layer.k_scale, &layer.v_scale, &layer.pooled};
            for (size_t i = 0; i < 5; ++i) {
                size_t n = 0;
                if (!conversation_kv_buffer_bytes(shape.row_bytes[i], layer.cells, n) || b[i]->size() != n) {
                    reuse = false;
                    break;
                }
            }
        }
    }
    if (reuse) {
        const auto set_meta = [&] {
            layer.format = shape.format;
            layer.cells = cells;
            layer.heads = shape.heads;
            layer.head_dim = shape.head_dim;
            layer.page_size = shape.page_size;
            layer.idx_dim = shape.idx_dim;
            layer.pooled_rows = 0;
        };
        set_meta();
        ConversationBuffer* b[5] = {&layer.k, &layer.v, &layer.k_scale, &layer.v_scale, &layer.pooled};
        for (size_t i = 0; i < 5; ++i) {
            size_t total = 0, keep = 0;
            if (!conversation_kv_buffer_bytes(shape.row_bytes[i], cells, total) ||
                !conversation_kv_buffer_bytes(shape.row_bytes[i], keep_cells, keep) || keep > b[i]->size()) {
                return ConversationKvSave::failed;
            }
            b[i]->resize_for_overwrite(total);
            if (total > keep && !fill((int) i, *b[i], keep, total - keep)) return ConversationKvSave::failed;
            if (reused_bytes != nullptr) *reused_bytes += keep;
        }
        return ConversationKvSave::reused;
    }
    layer = ConversationKv{};
    layer.format = shape.format;
    layer.cells = cells;
    layer.heads = shape.heads;
    layer.head_dim = shape.head_dim;
    layer.page_size = shape.page_size;
    layer.idx_dim = shape.idx_dim;
    layer.pooled_rows = 0;
    ConversationBuffer* b[5] = {&layer.k, &layer.v, &layer.k_scale, &layer.v_scale, &layer.pooled};
    for (size_t i = 0; i < 5; ++i) {
        size_t total = 0;
        if (!conversation_kv_buffer_bytes(shape.row_bytes[i], cells, total)) return ConversationKvSave::failed;
        b[i]->resize_for_overwrite(total);
        if (total > 0 && !fill((int) i, *b[i], 0, total)) return ConversationKvSave::failed;
    }
    return ConversationKvSave::fresh;
}

// Optional session capability: capture parked cells reusing retained buffers and estimate that capture.
class ConversationCellReuse {
public:
    virtual ~ConversationCellReuse() = default;
    virtual bool capture_cells_reuse(std::vector<ConversationKv>& kv, int64_t positions, ConversationKvReuse reuse,
                                     size_t& reused_bytes, std::string& error) = 0;
    virtual bool capture_cells_reuse_bytes(const ConversationKvReuse& reuse, int64_t positions, size_t& bytes,
                                           std::string& error) const = 0;
};

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    /// an idle batch slot's conversation moved out of VRAM (ConversationCache::put_slot): outside the byte budget
    bool from_slot = false;
    /// how many times the RAM tier restored this conversation (ConversationCache::take after best() matched it)
    uint32_t restores = 0;

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

/// Element-by-element token equality, any token width.  Every caller only asks "equal or not", so this is the shape
/// the bulk path below has to agree with.
template<class Token>
bool conversation_ids_equal_linear(const int32_t* ids, size_t n, const Token* prompt) {
    for (size_t i = 0; i < n; ++i)
        if (!(ids[i] == prompt[i])) return false;
    return true;
}

/// The same answer as `conversation_ids_equal_linear`.  A key is `int32`, and a prompt is `int32` in the serving path,
/// so that case compares in bulk (`memcmp` over the slice); any other token width falls back to the element-wise loop.
template<class Token>
bool conversation_ids_equal(const int32_t* ids, size_t n, const Token* prompt) {
    if constexpr (std::is_same_v<Token, int32_t>) return std::memcmp(ids, prompt, n * sizeof(int32_t)) == 0;
    else return conversation_ids_equal_linear(ids, n, prompt);
}

// FNV-1a over one token prefix: the cache keeps only the hash of a restored conversation's tokens while it waits
// for the conversation to park again, so a long restore does not copy its token list a second time.
inline uint64_t conversation_tokens_hash(const int32_t* ids, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) ids[i];
        h *= 1099511628211ull;
    }
    h ^= (uint64_t) n;
    h *= 1099511628211ull;
    return h;
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !conversation_ids_equal(c.ids.data(), n, prompt.data())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
    };

    ConversationCache(size_t budget, size_t slots) : budget_(budget), slots_(slots) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    size_t size() const { return entries_.size(); }
    /// the idle slots' conversations among them (put_slot) and their bytes
    size_t slot_size() const { return slot_count_; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t evictions() const { return evictions_; }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `owner`: the session the buffers were restored into; only that session's own state may be captured with them.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens, const void* owner = nullptr) {
        ConversationKvReuse candidate{std::move(kv), tokens, tokens};
        if (!enabled() || bytes_ < slot_bytes_) return;
        const size_t used = bytes_ - slot_bytes_;
        if (used > budget_ || candidate.bytes() > budget_ - used) return;   // keep any valid retained buffers
        reuse_ = std::move(candidate);
        reuse_owner_ = owner;
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) clear_reuse();
    }
    // Buffers retained for another session (a batch slot's, or the one a slot's copy has since overwritten) hold
    // another conversation's K/V: they are dropped, never handed to this session's capture.
    void drop_reuse_unless(const void* owner) {
        if (owner != reuse_owner_) clear_reuse();
    }
    ConversationKvReuse take_reuse(const void* owner = nullptr) {
        drop_reuse_unless(owner);
        ConversationKvReuse out = std::move(reuse_);
        clear_reuse();
        return out;
    }
    /// Returns buffers taken before a parking or admission check that then failed; their accounting returns with them.
    void restore_reuse(ConversationKvReuse&& reuse, const void* owner = nullptr) {
        if (reuse.kv.empty()) return;
        reuse_ = std::move(reuse);
        reuse_owner_ = owner;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() - slot_count_ < slots_ && budgeted_bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        forget(out);
        if (out.restores < UINT32_MAX) ++out.restores;
        remember_restore(out);
        return out;
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    // The idle slots' conversations are outside the budget: they stay.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        const size_t limit = budget_ - held - incoming;
        while (entries_.size() - slot_count_ >= slots_ || budgeted_bytes() > limit) {
            if (evict_oldest(false)) continue;
            if (reuse_.bytes() > 0 && budgeted_bytes() > limit) {
                clear_reuse();
                continue;
            }
            break;
        }
        return entries_.size() - slot_count_ < slots_ && budgeted_bytes() <= limit;
    }

    /// An idle batch slot's conversation, out of VRAM: kept whatever the byte budget (the caller has admitted its
    /// RAM), at most `keep` of them; the longest parked leaves first (to the tier below when spilling).
    void put_slot(SavedConversation&& image, size_t keep) {
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        while (slot_count_ > 0 && slot_count_ >= keep && evict_oldest(true)) {}
        inherit_restores(image);
        image.from_slot = true;
        const size_t n = image.bytes();
        entries_.push_back(std::move(image));
        bytes_ += n;
        slot_bytes_ += n;
        ++slot_count_;
    }

    /// With spilling on, what make_room evicts waits in take_spilled() for the tier below (the disk) instead of going.
    void set_spill(bool on) { spill_ = on; }
    std::vector<SavedConversation> take_spilled() { return std::exchange(spilled_, {}); }

    // Drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (e.cvec == cvec && deepest && !deepest->ids.empty() && held(*deepest)) {
                SavedConversation gone = std::move(entries_[i]);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                forget(gone);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    size_t superseded() const { return superseded_; }

    // Drop every parked conversation and the retained K/V buffers, to give their RAM back; returns their bytes.  With
    // spilling on, the conversations wait in take_spilled() for the tier below, as make_room's evictions do.
    size_t clear() {
        const size_t freed = bytes();
        if (spill_)
            for (auto& e : entries_) spilled_.push_back(std::move(e));
        entries_.clear();
        bytes_ = 0;
        slot_bytes_ = 0;
        slot_count_ = 0;
        clear_reuse();
        hints_.clear();
        return freed;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        if (!make_room(n, held)) return false;
        inherit_restores(image);
        image.from_slot = false;
        entries_.push_back(std::move(image));
        bytes_ += n;
        return true;
    }

private:
    void clear_reuse() {
        reuse_ = ConversationKvReuse{};
        reuse_owner_ = nullptr;
    }
    size_t budgeted_bytes() const { return bytes_ - slot_bytes_ + reuse_.bytes(); }
    // the bookkeeping of an entry that has left `entries_`
    void forget(const SavedConversation& e) {
        const size_t n = e.bytes();
        bytes_ -= n;
        if (e.from_slot) { slot_bytes_ -= n; --slot_count_; }
    }
    // Evidence from a restored entry: its live prefix and restore count wait for the conversation it continues
    // to park again. A continuing turn grows the token list, so the fresh image carries the restored prefix.
    struct RestoreHint {
        uint64_t hash = 0;
        size_t tokens = 0;
        std::vector<ConversationImageKey> imgs;
        uint32_t restores = 0;
        bool cvec = true;
    };
    static constexpr size_t kMaxRestoreHints = 16;
    void remember_restore(const SavedConversation& e) {
        if (e.live.ids.empty()) return;
        if (hints_.size() >= kMaxRestoreHints) hints_.pop_front();
        RestoreHint h;
        h.hash = conversation_tokens_hash(e.live.ids.data(), e.live.ids.size());
        h.tokens = e.live.ids.size();
        h.imgs = e.live.imgs;
        h.restores = e.restores;
        h.cvec = e.cvec;
        hints_.push_back(std::move(h));
    }
    // Carry the longest matching restore hint onto a parking conversation and consume it.
    void inherit_restores(SavedConversation& image) {
        if (hints_.empty()) return;
        size_t best = hints_.size(), best_len = 0;
        for (size_t i = 0; i < hints_.size(); ++i) {
            const RestoreHint& h = hints_[i];
            if (h.tokens == 0 || h.tokens > image.live.ids.size() || h.cvec != image.cvec) continue;
            if (best != hints_.size() && h.tokens <= best_len) continue;
            size_t j = 0;
            bool ok = true;
            for (const auto& img : image.live.imgs) {
                if (img.start >= (int64_t) h.tokens) continue;
                if (j == h.imgs.size() || !(h.imgs[j++] == img)) { ok = false; break; }
            }
            if (!ok || j != h.imgs.size()) continue;
            if (conversation_tokens_hash(image.live.ids.data(), h.tokens) != h.hash) continue;
            best = i;
            best_len = h.tokens;
        }
        if (best == hints_.size()) return;
        const RestoreHint h = std::move(hints_[best]);
        hints_.erase(hints_.begin() + (std::ptrdiff_t) best);
        image.restores = std::max(image.restores, h.restores);
    }
    // Prefill tokens a restore can return: the live conversation, or the longest checkpoint it holds.
    static uint64_t saved_tokens(const SavedConversation& e) {
        uint64_t n = e.live.ids.size();
        for (const auto& c : e.checkpoints) n = std::max<uint64_t>(n, c.ids.size());
        return n;
    }
    // Priority: a never-restored entry has 0, so a cold cache still evicts by park order. Otherwise a restored
    // entry ranks by saved prefill tokens per byte, scaled by 1 + restores. True when `a` leaves before `b`;
    // equal priorities keep the earlier entry's place, so the oldest one leaves first.
    static bool lower_priority(const SavedConversation& a, const SavedConversation& b) {
        auto num = [](const SavedConversation& e) -> unsigned __int128 {
            return e.restores == 0 ? 0 : ((unsigned __int128) e.restores + 1) * saved_tokens(e);
        };
        const unsigned __int128 an = num(a), bn = num(b);
        if (an == 0 && bn == 0) return false;
        const unsigned __int128 ab = std::max<size_t>(a.bytes(), 1);
        const unsigned __int128 bb = std::max<size_t>(b.bytes(), 1);
        return an * bb < bn * ab;
    }
    // One entry of a kind leaves (an idle slot's or a budgeted one); false when there is none. Slot entries
    // leave in park order. Budgeted entries leave by lowest eviction priority.
    bool evict_oldest(bool from_slot) {
        size_t pick = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].from_slot != from_slot) continue;
            if (from_slot) { pick = i; break; }
            if (pick == entries_.size() || lower_priority(entries_[i], entries_[pick])) pick = i;
        }
        if (pick == entries_.size()) return false;
        SavedConversation gone = std::move(entries_[pick]);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) pick);
        forget(gone);
        if (spill_) spilled_.push_back(std::move(gone));
        ++evictions_;
        return true;
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0;
    size_t slot_bytes_ = 0, slot_count_ = 0;
    std::deque<SavedConversation> entries_; // least recently active first
    bool spill_ = false;
    std::vector<SavedConversation> spilled_;
    std::deque<RestoreHint> hints_;
    ConversationKvReuse reuse_;
    const void* reuse_owner_ = nullptr;
};

} // namespace halo::core
