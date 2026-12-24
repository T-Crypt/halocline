#include "halo/models/qwen4exp/decode/mflashkv.hpp"
#include "halo/models/qwen4exp/kernels/kv_q4.hpp"
#include "halo/models/qwen4exp/kernels/kv_q8.hpp"
#include "halo/log.hpp"
#include "mflashkv/cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace halo::core {
namespace {

using namespace halo::kernels;

bool g_enabled = false;
std::mutex g_mutex;
mflashkv::cuda::IoLink g_link;
int g_refs = 0;
uint64_t g_total_blocks = 0;
uint64_t g_next_block = 0;
struct Region { uint64_t base, count; };
std::vector<Region> g_free;

struct MflashKvLayer {
    uint8_t* device = nullptr;
    mflashkv::cuda::IoLink* link = nullptr;
    uint64_t base_block = 0, region_blocks = 0;
    uint8_t* append_pages = nullptr;
    uint8_t* read_pages = nullptr;
    mflashkv::IoRequest* append_requests = nullptr;
    mflashkv::IoRequest* read_requests = nullptr;
    mflashkv::IoStatus* append_results = nullptr;
    mflashkv::IoStatus* read_results = nullptr;
    uint32_t* append_count = nullptr;
    uint32_t* read_count = nullptr;
    int32_t* stage_ctl = nullptr;
    mflashkv::IoBatch* append_batch = nullptr;
    mflashkv::IoBatch* read_batch = nullptr;
};

[[noreturn]] void die(const char* what, int rc = 0) {
    if (rc) halo::log::error("halo", "mflashkv: %s: %s", what, std::strerror(-rc));
    else halo::log::error("halo", "mflashkv: %s", what);
    std::exit(1);
}
void check_rc(int rc, const char* what) { if (rc) die(what, rc); }
void check_cuda(cudaError_t e, const char* what) { if (e != cudaSuccess) die(what, e); }

bool open_link() {
    if (g_refs > 0) { ++g_refs; return true; }
    mflashkv::cuda::LocalLinkOptions options{};
    options.gpu = 0;
    options.index = 0;
    options.qid = 1;
    options.first_block = 0;
    options.block_count = 0;
    const int rc = mflashkv::cuda::open_local_link(options, &g_link);
    if (rc) {
        halo::log::error("halo", "mflashkv: open_local_link: %s", std::strerror(-rc));
        return false;
    }
    const auto& nv = g_link.remote.nvme;
    const uint64_t per = mflashkv::kBlockBytes / nv.lba_bytes;
    if (!per || nv.ns_lbas % per) {
        halo::log::error("halo", "mflashkv: invalid NVMe geometry");
        (void) mflashkv::cuda::close_link(&g_link);
        return false;
    }
    g_total_blocks = nv.ns_lbas / per;
    g_refs = 1;
    return true;
}

void close_link() {
    if (g_refs <= 0) return;
    if (--g_refs == 0) {
        const int rc = mflashkv::cuda::close_link(&g_link);
        if (rc) halo::log::error("halo", "mflashkv: close_link: %s", std::strerror(-rc));
        g_total_blocks = 0;
    }
}

uint64_t allocate_region(uint64_t count) {
    for (size_t i = 0; i < g_free.size(); ++i) {
        if (g_free[i].count < count) continue;
        const uint64_t base = g_free[i].base;
        g_free[i].base += count;
        g_free[i].count -= count;
        if (!g_free[i].count) g_free.erase(g_free.begin() + i);
        return base;
    }
    if (count > g_total_blocks || g_next_block > g_total_blocks - count) return ~0ull;
    const uint64_t base = g_next_block;
    g_next_block += count;
    return base;
}

void free_region(uint64_t base, uint64_t count) {
    if (count) g_free.push_back({base, count});
}

void free_layer(MflashKvLayer* l) {
    if (!l) return;
    if (l->device) check_cuda(cudaFree(l->device), "cudaFree");
    free_region(l->base_block, l->region_blocks);
    delete l;
    close_link();
}

struct Cursor {
    uint8_t* p;
    uint64_t used = 0;
    void* take(uint64_t bytes, uint64_t align) {
        const uint64_t at = (used + align - 1) & ~(align - 1);
        used = at + bytes;
        return p + at;
    }
};

__global__ void prepare_append(const int32_t* step, uint64_t base, int page_size,
                               mflashkv::IoRequest* req, uint8_t* pages) {
    const int64_t block = (long long) __ldg(step + kStepPos) / page_size;
    const uint64_t id = base + (uint64_t) block * kKvNVMePagesPerBlock;
    req[0] = {id, pages, 0};
    req[1] = {id + 1, pages + kKvNVMePageBytes, 0};
}

__global__ void prepare_read(KvStreamMap m, uint64_t base, mflashkv::IoRequest* req, uint8_t* pages,
                             uint32_t* count) {
    const int need = m.ctl[2];
    for (int k = threadIdx.x; k < need; k += blockDim.x) {
        const uint64_t id = base + (uint64_t) m.miss_block[k] * kKvNVMePagesPerBlock;
        uint8_t* dst = pages + (long long) k * (kKvNVMePagesPerBlock * kKvNVMePageBytes);
        req[2 * k] = {id, dst, 0};
        req[2 * k + 1] = {id + 1, dst + kKvNVMePageBytes, 0};
    }
    if (!threadIdx.x) *count = 2 * need;
}

__global__ void prepare_range(uint64_t base, int64_t first, int count, mflashkv::IoRequest* req, uint8_t* pages,
                              uint32_t* count_out) {
    for (int k = threadIdx.x; k < count; k += blockDim.x) {
        const uint64_t id = base + (first + k) * kKvNVMePagesPerBlock;
        uint8_t* dst = pages + (long long) k * (kKvNVMePagesPerBlock * kKvNVMePageBytes);
        req[2 * k] = {id, dst, 0};
        req[2 * k + 1] = {id + 1, dst + kKvNVMePageBytes, 0};
    }
    if (!threadIdx.x) *count_out = 2 * count;
}

}  // namespace

void qsa_set_mflashkv(bool enabled) { g_enabled = enabled; }
bool qsa_mflashkv_enabled() { return g_enabled; }

bool mflashkv_layer_init(QsaState& st, const QsaShapes& s) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!open_link()) return false;
    if (kv_block_bytes(s, qsa_kv_format(st)) > kKvNVMePagesPerBlock * kKvNVMePageBytes) {
        halo::log::error("halo", "mflashkv: a KV block exceeds two 4 KiB pages");
        close_link();
        return false;
    }
    auto* l = new MflashKvLayer;
    l->link = &g_link;
    l->region_blocks = (uint64_t) st.n_pages * kKvNVMePagesPerBlock;
    l->base_block = allocate_region(l->region_blocks);
    if (l->base_block == ~0ull) {
        halo::log::error("halo", "mflashkv: the Optane namespace is full");
        delete l;
        close_link();
        return false;
    }

    const uint64_t append_bytes = kKvNVMePagesPerBlock * kKvNVMePageBytes;
    const uint64_t read_bytes = (uint64_t) st.n_slots * append_bytes;
    const uint64_t total = append_bytes + read_bytes +
                           2 * sizeof(mflashkv::IoRequest) + (uint64_t) st.n_slots * 2 * sizeof(mflashkv::IoRequest) +
                           2 * sizeof(mflashkv::IoStatus) + (uint64_t) st.n_slots * 2 * sizeof(mflashkv::IoStatus) +
                           2 * sizeof(uint32_t) + kKvCtlInts * sizeof(uint32_t) + 2 * sizeof(mflashkv::IoBatch) + 4096;
    uint8_t* raw = nullptr;
    check_cuda(cudaMalloc(&raw, total), "cudaMalloc");
    l->device = raw;
    Cursor c{reinterpret_cast<uint8_t*>(((uintptr_t) raw + 4095) & ~4095ull)};
    l->append_pages = (uint8_t*) c.take(append_bytes, 4096);
    l->read_pages = (uint8_t*) c.take(read_bytes, 4096);
    l->append_requests = (mflashkv::IoRequest*) c.take(2 * sizeof(mflashkv::IoRequest), 64);
    l->read_requests = (mflashkv::IoRequest*) c.take((uint64_t) st.n_slots * 2 * sizeof(mflashkv::IoRequest), 64);
    l->append_results = (mflashkv::IoStatus*) c.take(2 * sizeof(mflashkv::IoStatus), 64);
    l->read_results = (mflashkv::IoStatus*) c.take((uint64_t) st.n_slots * 2 * sizeof(mflashkv::IoStatus), 64);
    l->append_count = (uint32_t*) c.take(sizeof(uint32_t), 64);
    l->read_count = (uint32_t*) c.take(sizeof(uint32_t), 64);
    l->stage_ctl = (int32_t*) c.take(kKvCtlInts * sizeof(int32_t), 64);
    l->append_batch = (mflashkv::IoBatch*) c.take(sizeof(mflashkv::IoBatch), 64);
    l->read_batch = (mflashkv::IoBatch*) c.take(sizeof(mflashkv::IoBatch), 64);

    check_cuda(cudaMemset(l->append_count, 0, sizeof(uint32_t)), "clear append count");
    check_cuda(cudaMemset(l->read_count, 0, sizeof(uint32_t)), "clear read count");
    const uint32_t two = 2;
    check_cuda(cudaMemcpy(l->append_count, &two, sizeof(two), cudaMemcpyHostToDevice), "set append count");
    const uint64_t needed = kv_host_pools_single_block(l->append_pages, qsa_kv_format(st), s, st.host);
    if (needed > append_bytes) {
        halo::log::error("halo", "mflashkv: single-block staging is too small");
        st.host = KvHostPools{};
        free_layer(l);
        return false;
    }

    mflashkv::IoBatch ab{};
    ab.link = l->link->device;
    ab.requests.items = l->append_requests;
    ab.requests.count = l->append_count;
    ab.requests.capacity = 2;
    ab.results = l->append_results;
    check_cuda(cudaMemcpy(l->append_batch, &ab, sizeof(ab), cudaMemcpyHostToDevice), "append batch");
    mflashkv::IoBatch rb{};
    rb.link = l->link->device;
    rb.requests.items = l->read_requests;
    rb.requests.count = l->read_count;
    rb.requests.capacity = (uint32_t) st.n_slots * 2;
    rb.results = l->read_results;
    check_cuda(cudaMemcpy(l->read_batch, &rb, sizeof(rb), cudaMemcpyHostToDevice), "read batch");
    check_cuda(cudaMemset(l->append_pages, 0, append_bytes), "zero append pages");
    for (uint64_t first = 0; first < l->region_blocks; first += 2 * (uint64_t) st.n_slots) {
        const uint64_t count = std::min<uint64_t>(2 * (uint64_t) st.n_slots, l->region_blocks - first);
        std::vector<mflashkv::IoRequest> requests(count);
        for (uint64_t j = 0; j < count; ++j) requests[j] = {l->base_block + first + j, l->append_pages, 0};
        check_cuda(cudaMemcpy(l->read_requests, requests.data(), count * sizeof(mflashkv::IoRequest),
                              cudaMemcpyHostToDevice),
                   "zero requests");
        const uint32_t n = (uint32_t) count;
        check_cuda(cudaMemcpy(l->read_count, &n, sizeof(n), cudaMemcpyHostToDevice), "zero count");
        check_rc(mflashkv::cuda::submit_batches(l->read_batch, 1, nullptr, mflashkv::Operation::Write), "zero write");
        check_rc(mflashkv::cuda::finish_batches(l->read_batch, 1, nullptr), "zero finish");
    }
    check_cuda(cudaMemset(l->read_count, 0, sizeof(uint32_t)), "clear read count");
    st.mflashkv = l;
    return true;
}

void mflashkv_layer_release(QsaState& st) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!st.mflashkv) return;
    auto* l = static_cast<MflashKvLayer*>(st.mflashkv);
    st.mflashkv = nullptr;
    st.host = KvHostPools{};
    free_layer(l);
}

void mflashkv_append(const QsaState& st, const QsaShapes& s, const QsaBuffers& b, void* stream,
                     const int32_t* step_override) {
    auto* l = static_cast<MflashKvLayer*>(st.mflashkv);
    if (!l) die("append without a layer");
    const int32_t* step = step_override ? step_override : st.step;
    prepare_append<<<1, 32, 0, (cudaStream_t) stream>>>(step, l->base_block, (int) s.page_size,
                                                        l->append_requests, l->append_pages);
    check_cuda(cudaGetLastError(), "prepare append");
    check_rc(mflashkv::cuda::submit_batches(l->append_batch, 1, (cudaStream_t) stream, mflashkv::Operation::Read),
             "submit append read");
    check_rc(mflashkv::cuda::finish_batches(l->append_batch, 1, (cudaStream_t) stream), "finish append read");
    if (st.kv_q4) {
        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step, b.kcur, b.vcur, s, stream, &st.host, true);
    } else if (st.kv_int8) {
        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step, b.kcur, b.vcur, s, stream,
                          &st.host, true);
    } else {
        kv_append_step(st.k_pool, st.v_pool, st.page_table, step, b.kcur, b.vcur, s, stream, &st.host, true);
    }
    check_rc(mflashkv::cuda::submit_batches(l->append_batch, 1, (cudaStream_t) stream, mflashkv::Operation::Write),
             "submit append write");
    check_rc(mflashkv::cuda::finish_batches(l->append_batch, 1, (cudaStream_t) stream), "finish append write");
}

void mflashkv_resolve(const QsaState& st, const QsaShapes& s, const int32_t* ids, const int32_t* steps, int64_t n_q,
                      int64_t cap, void* stream) {
    auto* l = static_cast<MflashKvLayer*>(st.mflashkv);
    if (!l) die("resolve without a layer");
    kv_stream_resolve_map(st.map, ids, steps, n_q, cap, s, stream);
    prepare_read<<<128, 128, 0, (cudaStream_t) stream>>>(st.map, l->base_block, l->read_requests, l->read_pages,
                                                          l->read_count);
    check_cuda(cudaGetLastError(), "prepare read");
    check_rc(mflashkv::cuda::submit_batches(l->read_batch, 1, (cudaStream_t) stream, mflashkv::Operation::Read),
             "submit resolve read");
    check_rc(mflashkv::cuda::finish_batches(l->read_batch, 1, (cudaStream_t) stream), "finish resolve read");
    kv_stream_copy_pages(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), s, l->read_pages, stream);
}

void mflashkv_read_range(const QsaState& st, const QsaShapes& s, int64_t first_block, int64_t count,
                         const QsaAttnPools& destinations, void* stream) {
    auto* l = static_cast<MflashKvLayer*>(st.mflashkv);
    if (!l) die("read range without a layer");
    if (!destinations.page_table) die("read range without a destination page table");
    for (int64_t first = 0; first < count; first += st.n_slots) {
        const int64_t n = std::min<int64_t>(st.n_slots, count - first);
        KvStreamMap view = st.map;
        view.miss_block = nullptr;
        view.miss_slot = const_cast<int32_t*>(destinations.page_table) + first_block + first;
        view.ctl = l->stage_ctl;
        const uint32_t n32 = (uint32_t) n;
        check_cuda(cudaMemcpy(l->stage_ctl + 2, &n32, sizeof(n32), cudaMemcpyHostToDevice), "range count");
        prepare_range<<<128, 128, 0, (cudaStream_t) stream>>>(l->base_block, first_block + first, (int) n,
                                                               l->read_requests, l->read_pages, l->read_count);
        check_cuda(cudaGetLastError(), "prepare range read");
        check_rc(mflashkv::cuda::submit_batches(l->read_batch, 1, (cudaStream_t) stream, mflashkv::Operation::Read),
                 "submit range read");
        check_rc(mflashkv::cuda::finish_batches(l->read_batch, 1, (cudaStream_t) stream), "finish range read");
        kv_stream_copy_pages(view, destinations, st.host, qsa_kv_format(st), s, l->read_pages, stream);
    }
}

void mflashkv_write_range(const QsaState& st, const QsaShapes& s, const KvHostPools& source,
                          int64_t source_first_block, int64_t first_block, int64_t count, void* stream) {
    auto* l = static_cast<MflashKvLayer*>(st.mflashkv);
    if (!l) die("write range without a layer");
    for (int64_t first = 0; first < count; first += st.n_slots) {
        const int64_t n = std::min<int64_t>(st.n_slots, count - first);
        kv_pack_blocks(l->read_pages, source, qsa_kv_format(st), s, source_first_block + first, n, stream);
        prepare_range<<<128, 128, 0, (cudaStream_t) stream>>>(l->base_block, first_block + first, (int) n,
                                                               l->read_requests, l->read_pages, l->read_count);
        check_cuda(cudaGetLastError(), "prepare range write");
        check_rc(mflashkv::cuda::submit_batches(l->read_batch, 1, (cudaStream_t) stream, mflashkv::Operation::Write),
                 "submit range write");
        check_rc(mflashkv::cuda::finish_batches(l->read_batch, 1, (cudaStream_t) stream), "finish range write");
    }
}

}  // namespace halo::core
