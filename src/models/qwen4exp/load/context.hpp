#pragma once

#include "halo/models/qwen4exp/shared_names.hpp"
#include "helpers.hpp"

namespace halo::models::qwen4exp::generate {

// Startup phases keep their resources on the stack until the following phases return.
// This view borrows those resources without changing their construction or destruction order.
struct Context {
    Options* o = nullptr;
    std::string* ppl_base = nullptr;
    std::string* ppl_out = nullptr;
    std::vector<halo::program::GpuCard>* chosen_cards = nullptr;
    halo::core::ModelSources* srcs = nullptr;
    halo::core::ModelFile* model_file = nullptr;
    const halo::core::PackFiles* pack_files = nullptr;
    const halo::core::ExpertFiles* expert_files = nullptr;
    const bool* no_spec = nullptr;
    halo::kernels::RopeScaling* rope_cfg = nullptr;
    std::string* err = nullptr;
    bool ple_optional = false;   // the pack has no PLE table and no blk.*.ple_* tensors
    halo::core::ModelGeometry* g = nullptr;
    int64_t* K = nullptr;
    std::set<std::string>* skip = nullptr;
    std::vector<std::pair<int32_t, int32_t>>* profile = nullptr;
    std::vector<std::pair<int32_t, int32_t>>* profile_loaded = nullptr;
    const bool* pf_borrow = nullptr;
    const int64_t* kWindowMib = nullptr;
    const std::set<std::string>* skip_base = nullptr;
    std::function<void (int64_t, int64_t, std::set<std::string> &)> add_foreign;
    std::set<std::string>* hc8_names = nullptr;
    uint64_t* pool_bytes = nullptr;
    uint64_t* model_bytes = nullptr;
    uint64_t* expert_total_bytes = nullptr;
    uint64_t* cuda0_fixed_bytes = nullptr;
    void ** arena = nullptr;
    halo::core::WeightTable* wt = nullptr;
    int32_t ** d_mrope = nullptr;
    std::vector<int32_t>* mrope_host = nullptr;
    std::string* cvec_summary = nullptr;
    halo::core::SessionState* ss = nullptr;
    void ** sbuf = nullptr;
    cudaStream_t* main_stream = nullptr;
    void *const* main_cs = nullptr;
    halo::core::Doorbell* db = nullptr;
    halo::kernels::PleTable* ple_table = nullptr;
    halo::vision::CudaEncoder* vis_enc = nullptr;
    float ** d_parts = nullptr;
    const int64_t* kv_floor = nullptr;
    std::vector<std::vector<SlotSession>>* bslot_ss = nullptr;
    std::vector<int64_t>* slot_cap = nullptr;
    uint64_t* slot_kv_cuda0 = nullptr;
    bool* slot0_is_solo = nullptr;
    halo::core::MtpDrafter* mtp = nullptr;
    const bool* mtp_on = nullptr;
    const halo::core::QsaState *const* mtp_kv = nullptr;
    const int64_t* n_vocab = nullptr;
    std::optional<halo::program::grammar::PackVocab>* grammar_vocab = nullptr;
    halo::core::NativeHead* native_head = nullptr;
    float ** d_logits = nullptr;
    halo::core::FileExpertSource* src = nullptr;
    halo::core::ArenaExpertSource* arena_src = nullptr;
    halo::core::ExpertSource ** srcp = nullptr;
    std::optional<halo::kernels::cpu::ExpertPool>* pool_store = nullptr;
    uint64_t* auto_resident_bytes = nullptr;
    const halo::core::FileCache* file_cache = nullptr;
    halo::core::ExpertCache* xcache = nullptr;
    const int64_t* kv_tail_slots = nullptr;
    uint64_t* cache_fill_bytes = nullptr;
    Drive* drive = nullptr;
    std::FILE ** routing = nullptr;
    halo::core::SessionGraphs* gr = nullptr;
    float ** d_emb = nullptr;
    int ** d_next = nullptr;
    const halo::kernels::SamplerParams* sp = nullptr;
    std::vector<int64_t>* produced = nullptr;
    double* total_ms = nullptr;
    double* prefill_ms = nullptr;
    const Clock::time_point* t_start = nullptr;
    double* ttft_ms = nullptr;
    const int64_t* n_prompt = nullptr;
    int64_t* tok = nullptr;
    halo::core::TokenGraph* tgraph = nullptr;
    std::vector<int32_t>* host_res = nullptr;
    std::function<cudaError_t(int32_t *)> res_put;
    int32_t ** d_res = nullptr;
    halo::core::TokenHits* thits = nullptr;
    const bool* graph_hits = nullptr;
    double* ms_ple = nullptr;
    double* ms_embed = nullptr;
    double* ms_layers = nullptr;
    double* ms_head = nullptr;
    double* ms_readback = nullptr;
    double* ms_sample = nullptr;
    int64_t* phase_tokens = nullptr;
    std::function<void ()> measure_pinned_share;
    std::function<int64_t()> lend_pct_for_share;
    int64_t* auto_lend_pct = nullptr;
    const int64_t* kMaxAutoChunk = nullptr;
    int64_t* auto_ceiling = nullptr;
    const bool* adapt_fast_on = nullptr;
    int64_t* lend_from = nullptr;
    halo::kernels::cpu::ExpertPool* pool = nullptr;
    std::function<int64_t()> read_cap;
    int64_t* spec_pos = nullptr;
};

int model(Context& context);
int layer_plan(Context& context);
int weights(Context& context);
int vision(Context& context);
int sessions(Context& context);
int sources(Context& context);
int cache_size(Context& context);
int cache_fill(Context& context);
int token_path(Context& context);
int resident_plan(Context& context);
int resident_load(Context& context);
int dispatch(Context& context);
int prefill(Context& context);
int decode(Context& context);

}
