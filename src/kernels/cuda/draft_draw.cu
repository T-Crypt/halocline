// src/kernels/cuda/draft_draw.cu - see include/halo/kernels/draft_draw.hpp.
#include "halo/kernels/draft_draw.hpp"
#include "halo/log.hpp"
#include "philox.cuh"

#include <cuda_runtime.h>

#include <cstdlib>

namespace halo::kernels {
namespace {

// One thread: the list is at most a few dozen entries, and the draw is one Philox value.
__global__ void draft_draw_kernel(DraftDrawArgs a) {
    if (threadIdx.x != 0) return;
    const DraftDrawParams p = *a.params;
    const float u = philox_uniform(p.seed, p.counter + (uint64_t) a.step, kPhiloxDraft);
    if (a.u_out != nullptr) *a.u_out = u;
    const int id = draft_q_draw(*a.n_rows, a.rows, [&](int i) { return a.scores[i]; }, a.map, p.temperature, u,
                                a.q_ids, a.q_p);
    if (id >= 0) *a.out_id = id;
    else {
        a.q_ids[0] = *a.out_id;
        a.q_p[0] = 1.0f;
    }
    // q may be host memory the host reads once a later kernel has published the draft: ours first
    __threadfence_system();
}

}  // namespace

void draft_draw(const DraftDrawArgs& a, void* stream) {
    if (!a.rows || !a.scores || !a.n_rows || !a.params || !a.out_id || !a.q_ids || !a.q_p) {
        halo::log::error("halo", "draft_draw: a required pointer is null");
        std::exit(1);
    }
    draft_draw_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo", "draft_draw: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace halo::kernels
