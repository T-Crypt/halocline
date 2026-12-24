#include "halo/models/qwen4exp/decode/mflashkv.hpp"
#include "halo/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace k = halo::kernels;
namespace core = halo::core;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}
bool same(const void* a, const void* b, size_t bytes, const char* what) {
    std::vector<uint8_t> x(bytes), y(bytes);
    ck(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost), what);
    ck(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost), what);
    if (std::memcmp(x.data(), y.data(), bytes) == 0) return true;
    std::fprintf(stderr, "%s differs\n", what);
    return false;
}
}

int main() {
    std::FILE* target = std::fopen("/dev/mflashkv_target", "rb");
    if (target == nullptr) {
        std::puts("mflashkv_kv_parity: target absent, skipping");
        return 77;
    }
    std::fclose(target);
    core::qsa_set_mflashkv(true);
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t pages = 8, slots = k::kKvStreamMinSlots;
    const int64_t rows = s.n_head_kv * s.page_size;
    const int64_t heads = s.n_head_kv, dim = s.head_dim;

    core::QsaState st{};
    st.n_pages = pages;
    st.n_slots = slots;
    st.max_cells = pages * s.page_size;
    st.kv_int8 = true;
    st.page_table = dalloc<int32_t>(pages);
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = slots;
    st.map.slot_block = dalloc<int32_t>(slots);
    st.map.slot_stamp = dalloc<int32_t>(slots);
    st.map.slot_ref = dalloc<int32_t>(slots);
    st.map.miss_block = dalloc<int32_t>(slots);
    st.map.miss_slot = dalloc<int32_t>(slots);
    st.map.ctl = dalloc<int32_t>(k::kKvCtlInts);
    st.k_q = dalloc<int8_t>(slots * rows * dim);
    st.v_q = dalloc<int8_t>(slots * rows * dim);
    st.k_scale = dalloc<uint16_t>(slots * rows * (dim / 64));
    st.v_scale = dalloc<uint16_t>(slots * rows * (dim / 64));
    st.step = dalloc<int32_t>(k::kStepCount);
    k::kv_stream_reset(st.map, nullptr);
    if (!core::mflashkv_layer_init(st, s)) {
        std::fprintf(stderr, "mflashkv_layer_init failed\n");
        return 1;
    }

    int8_t* ref_k = dalloc<int8_t>(pages * rows * dim);
    int8_t* ref_v = dalloc<int8_t>(pages * rows * dim);
    uint16_t* ref_ks = dalloc<uint16_t>(pages * rows * (dim / 64));
    uint16_t* ref_vs = dalloc<uint16_t>(pages * rows * (dim / 64));
    int32_t* ref_table = dalloc<int32_t>(pages);
    {
        std::vector<int32_t> identity(pages);
        std::iota(identity.begin(), identity.end(), 0);
        ck(cudaMemcpy(ref_table, identity.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "identity");
    }
    float* kc = dalloc<float>(heads * dim);
    float* vc = dalloc<float>(heads * dim);
    core::QsaBuffers buffers{};
    buffers.kcur = kc;
    buffers.vcur = vc;

    for (int64_t pos = 0; pos < 8; ++pos) {
        std::vector<float> hk(heads * dim), hv(heads * dim);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = (float) (pos + 1) * 0.25f + (float) i * 0.001f;
            hv[i] = -(float) (pos + 1) * 0.5f - (float) i * 0.002f;
        }
        ck(cudaMemcpy(kc, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "kc");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "vc");
        int32_t host_step[k::kStepCount];
        k::qsa_step_fill(host_step, pos, s);
        ck(cudaMemcpy(st.step, host_step, sizeof(host_step), cudaMemcpyHostToDevice), "step");
        core::mflashkv_append(st, s, buffers, nullptr);
        k::kv_append_q8_step(ref_k, ref_v, ref_ks, ref_vs, ref_table, st.step, kc, vc, s, nullptr, nullptr);
    }

    int32_t* ids = dalloc<int32_t>(8);
    int32_t* steps = dalloc<int32_t>(k::kStepCount);
    {
        std::vector<int32_t> selected(8);
        std::iota(selected.begin(), selected.end(), 0);
        ck(cudaMemcpy(ids, selected.data(), selected.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
        int32_t host_step[k::kStepCount];
        k::qsa_step_fill(host_step, 7, s);
        host_step[k::kStepWidth] = 8;
        ck(cudaMemcpy(steps, host_step, sizeof(host_step), cudaMemcpyHostToDevice), "resolve steps");
    }
    core::mflashkv_resolve(st, s, ids, steps, 1, 8, nullptr);
    ck(cudaDeviceSynchronize(), "resolve sync");

    std::vector<int32_t> table(pages);
    ck(cudaMemcpy(table.data(), st.page_table, pages * sizeof(int32_t), cudaMemcpyDeviceToHost), "page table");
    const size_t codes = (size_t) rows * dim;
    const size_t scales = (size_t) rows * (dim / 64) * sizeof(uint16_t);
    for (int64_t block = 0; block < 2; ++block) {
        const int64_t slot = table[block];
        if (slot < 0) {
            std::fprintf(stderr, "block %lld is not resident\n", (long long) block);
            return 1;
        }
        if (!same(st.k_q + slot * codes, ref_k + block * codes, codes, "K codes") ||
            !same(st.v_q + slot * codes, ref_v + block * codes, codes, "V codes") ||
            !same(st.k_scale + slot * rows * (dim / 64), ref_ks + block * rows * (dim / 64), scales, "K scales") ||
            !same(st.v_scale + slot * rows * (dim / 64), ref_vs + block * rows * (dim / 64), scales, "V scales"))
            return 1;
    }

    int8_t* stage_k = dalloc<int8_t>(pages * rows * dim);
    int8_t* stage_v = dalloc<int8_t>(pages * rows * dim);
    uint16_t* stage_ks = dalloc<uint16_t>(pages * rows * (dim / 64));
    uint16_t* stage_vs = dalloc<uint16_t>(pages * rows * (dim / 64));
    k::QsaAttnPools range{};
    range.k_q = stage_k;
    range.v_q = stage_v;
    range.k_scale = stage_ks;
    range.v_scale = stage_vs;
    range.page_table = ref_table;
    core::mflashkv_read_range(st, s, 0, pages, range, nullptr);
    ck(cudaDeviceSynchronize(), "range read sync");
    for (int64_t block = 0; block < 2; ++block) {
        if (!same(stage_k + block * codes, ref_k + block * codes, codes, "range K codes") ||
            !same(stage_v + block * codes, ref_v + block * codes, codes, "range V codes") ||
            !same(stage_ks + block * rows * (dim / 64), ref_ks + block * rows * (dim / 64), scales,
                  "range K scales") ||
            !same(stage_vs + block * rows * (dim / 64), ref_vs + block * rows * (dim / 64), scales,
                  "range V scales"))
            return 1;
    }
    k::KvHostPools source{};
    source.k_q = stage_k;
    source.v_q = stage_v;
    source.k_scale = stage_ks;
    source.v_scale = stage_vs;
    core::mflashkv_write_range(st, s, source, 0, 0, 2, nullptr);
    ck(cudaDeviceSynchronize(), "range write sync");
    ck(cudaMemset(stage_k, 0, pages * rows * dim), "clear stage K");
    ck(cudaMemset(stage_v, 0, pages * rows * dim), "clear stage V");
    ck(cudaMemset(stage_ks, 0, pages * rows * (dim / 64) * sizeof(uint16_t)), "clear stage K scales");
    ck(cudaMemset(stage_vs, 0, pages * rows * (dim / 64) * sizeof(uint16_t)), "clear stage V scales");
    core::mflashkv_read_range(st, s, 0, pages, range, nullptr);
    ck(cudaDeviceSynchronize(), "range reread sync");
    for (int64_t block = 0; block < 2; ++block) {
        if (!same(stage_k + block * codes, ref_k + block * codes, codes, "rewrite K codes") ||
            !same(stage_v + block * codes, ref_v + block * codes, codes, "rewrite V codes") ||
            !same(stage_ks + block * rows * (dim / 64), ref_ks + block * rows * (dim / 64), scales,
                  "rewrite K scales") ||
            !same(stage_vs + block * rows * (dim / 64), ref_vs + block * rows * (dim / 64), scales,
                  "rewrite V scales"))
            return 1;
    }

    core::mflashkv_layer_release(st);
    core::qsa_set_mflashkv(false);
    std::puts("mflashkv_kv_parity: pass");
    return 0;
}
