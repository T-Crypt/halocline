// src/models/qwen4exp/kernels/s2_expert_grouped.cu - see include/halo/models/qwen4exp/kernels/s2_expert_grouped.hpp.
// The kernels are built once per shape (s2_expert_grouped.cuh, the _fn and _a3b files); these pick the active one.
#include "halo/models/qwen4exp/kernels/s2_expert_grouped.hpp"

#include "halo/models/qwen4exp/kernels/dims.hpp"

namespace halo::kernels {
namespace v_fn {
uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff);
void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits,
                        int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream,
                        const float* x_scales);
void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream);
void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales);
void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream);
void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream);
void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream);
void moe_grouped_select_old(int old);
int moe_grouped_last_path();
}  // namespace v_fn

namespace v_a3b {
uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff);
void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits,
                        int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream,
                        const float* x_scales);
void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream);
void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales);
void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream);
void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream);
void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream);
void moe_grouped_select_old(int old);
int moe_grouped_last_path();
}  // namespace v_a3b

namespace {
// The variant of the active shape.  The 27B routes no experts, so a call here with it active is refused by name.
bool a3b() {
    switch (active_shape()) {
    case Qwen4Shape::FlashNext: return false;
    case Qwen4Shape::A3B: return true;
    case Qwen4Shape::Q27: break;
    }
    refuse_active_shape("the grouped expert kernels (s2_expert_grouped)");
}
}  // namespace

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    return a3b() ? v_a3b::moe_hit_grouped_scratch_bytes(n_hits, n_embd, n_ff)
                 : v_fn::moe_hit_grouped_scratch_bytes(n_hits, n_embd, n_ff);
}

void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits,
                        int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream,
                        const float* x_scales) {
    if (a3b()) v_a3b::moe_hit_grouped_s2(blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out,
                                         stream, x_scales);
    else v_fn::moe_hit_grouped_s2(blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out, stream,
                                  x_scales);
}

void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream) {
    if (a3b()) v_a3b::moe_hit_select(ids, res_row, k, n_expert, slot, dst, count, stream);
    else v_fn::moe_hit_select(ids, res_row, k, n_expert, slot, dst, count, stream);
}

void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales) {
    if (a3b()) v_a3b::moe_hit_grouped_s2_dev(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0,
                                              scratch, out, stream, x_scales);
    else v_fn::moe_hit_grouped_s2_dev(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out,
                                      stream, x_scales);
}

void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream) {
    if (a3b()) v_a3b::moe_hit_add(parts, hit_out, dst, count, cap, n_embd, stream);
    else v_fn::moe_hit_add(parts, hit_out, dst, count, cap, n_embd, stream);
}

void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    if (a3b()) v_a3b::moe_grouped_s2(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0,
                                      x_scales, scratch, out, stream);
    else v_fn::moe_grouped_s2(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales,
                              scratch, out, stream);
}

void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream) {
    if (a3b()) v_a3b::moe_group_resident(ids, n, k_per_tok, base, blob, grp_ptr, grp_start, counts, ent_dst, ent_tok,
                                         stream);
    else v_fn::moe_group_resident(ids, n, k_per_tok, base, blob, grp_ptr, grp_start, counts, ent_dst, ent_tok, stream);
}

void moe_grouped_select_old(int old) {
    // The choice is process-wide state; forward it to both builds so a later switch of shape sees it.
    v_fn::moe_grouped_select_old(old);
    v_a3b::moe_grouped_select_old(old);
}

int moe_grouped_last_path() { return a3b() ? v_a3b::moe_grouped_last_path() : v_fn::moe_grouped_last_path(); }

}  // namespace halo::kernels
