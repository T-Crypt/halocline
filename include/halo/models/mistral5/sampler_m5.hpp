// include/halo/models/mistral5/sampler_m5.hpp - Mistral 5's private sample_independent_rows (src/models/mistral5/kernels/sampler_rows.cu).
#pragma once

#include "halo/kernels/sampler.hpp"

namespace halo::mistral5::kernels {

/// One row per independent request, with a separate seed and counter. `params` is a host array.
/// Returns false without launching when the rows need different passes, histories or draft proposals.
bool sample_independent_rows(const float* logits, int rows, int n_vocab,
                             const ::halo::kernels::SamplerParams* const* params, int* out, void* stream);

}  // namespace halo::mistral5::kernels
