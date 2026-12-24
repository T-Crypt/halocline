#pragma once

#include "halo/models/qwen4exp/decode/layer.hpp"
#include "halo/models/qwen4exp/kernels/kv_stream.hpp"

namespace halo::core {

void qsa_set_mflashkv(bool enabled);
bool qsa_mflashkv_enabled();

bool mflashkv_layer_init(QsaState& st, const halo::kernels::QsaShapes& s);
void mflashkv_layer_release(QsaState& st);

void mflashkv_append(const QsaState& st, const halo::kernels::QsaShapes& s, const QsaBuffers& b, void* stream,
                     const int32_t* step = nullptr);
void mflashkv_resolve(const QsaState& st, const halo::kernels::QsaShapes& s, const int32_t* ids,
                      const int32_t* steps, int64_t n_q, int64_t cap, void* stream);
void mflashkv_read_range(const QsaState& st, const halo::kernels::QsaShapes& s, int64_t first_block,
                         int64_t count, const halo::kernels::QsaAttnPools& destinations, void* stream);
void mflashkv_write_range(const QsaState& st, const halo::kernels::QsaShapes& s,
                          const halo::kernels::KvHostPools& source, int64_t source_first_block,
                          int64_t first_block, int64_t count, void* stream);

}  // namespace halo::core
