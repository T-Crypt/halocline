#include "common.hpp"
#include "halo/models/qwen4exp/kernels/q80_vhead.hpp"

namespace halo::core {

using namespace mtp_detail;

namespace {
// Cache sizing and binding must agree on the head's format, tiers and working storage.
struct DraftHeadLayout {
    std::vector<uint8_t> raw;
    int64_t count = 0, base = 0, context = 0;
    bool mapped = false;
    size_t logits = 0, copy = 0, proxy = 0, scratch = 0, top = 0;

    DraftHeadLayout(const FileRange& subset, int type, int64_t width, int64_t vocab, uint64_t row_bytes) {
        // Only the full layer writes logits, one step at a time. The subset may contain repeated IDs.
        logits = (size_t) vocab * sizeof(float);
        if (type == 13 && width == 2560) top = halo::kernels::q5k_head_top1_scratch_bytes();
        if (!read_file(subset, raw) || raw.empty() || raw.size() % sizeof(int32_t) != 0) return;
        count = (int64_t) (raw.size() / sizeof(int32_t));
        const auto* ids = (const int32_t*) raw.data();
        base = count;
        for (int64_t i = 1; i < count; ++i)
            if (ids[i] < ids[i - 1]) { base = i; break; }
        if (type == 13 || type == GGML_Q8_0) context = kDraftCtxRows;
        mapped = type == 14 || type == GGML_Q8_0;
        if (!mapped) copy = (size_t) (count + context) * row_bytes;
        logits = (size_t) (count + context) * sizeof(float);
        if (type == GGML_Q8_0 ? halo::kernels::q80p_supported((int) width, 1)
                              : (type == 13 || type == 14) && width == 2560) {
            proxy = halo::kernels::q5k_proxy_bytes(base + context);
            scratch = halo::kernels::q5k_proxy_scratch_bytes(base + context);
        }
    }
    size_t rows_bytes() const { return (count + 2 * context) * sizeof(int32_t) + copy; }
    size_t subset_bytes() const { return rows_bytes() + proxy + scratch; }
};
}  // namespace

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int head_type, int64_t n_vocab) const {
    if (head_logits_) return 0;
    const DraftHeadLayout layout(draft_vocab_, head_type, g_->n_embd, n_vocab, head_row_bytes);
    return layout.logits + layout.top + layout.subset_bytes();
}

namespace {
// What to change when the draft head's token subset does not fit the VRAM left.  Text only, after the failure.
void draft_head_hint(int64_t n_tokens, uint64_t bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    halo::log::warn("halo mtp", "the draft head over %lld tokens needs %.0f MiB of VRAM%s.",
                 (long long) n_tokens, (double) bytes / 1048576.0, free_s.c_str());
    halo::log::info("halo mtp", "hint: a smaller draft vocabulary (--draft-vocab when converting the model), "
                         "a smaller --max-context, or closing what else uses the GPU leaves it room.");
}
}  // namespace

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err) {
    const OnDevice on_device(device_);
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head"; return false; }
    if (head_ && (head_ != head || wo->ne1 != n_vocab_)) { err = "mtp: cannot replace the bound head"; return false; }
    if ((!head_ && head_logits_) || (own_R_ && !relay_)) { err = "mtp: incomplete prior bind"; return false; }
    n_vocab_ = wo->ne1;
    wt_ = &wt;
    window_R_ = window_R;
    relay_src_ = nullptr;
    if (window_R != nullptr) {
        cudaPointerAttributes pa{};
        if (cudaPointerGetAttributes(&pa, window_R) == cudaSuccess && pa.type == cudaMemoryTypeDevice &&
            pa.device != device_) {
            const size_t row = (size_t) (g_->hc * g_->n_embd) * sizeof(float);
            if (own_R_ == nullptr) {
                if (cudaMalloc((void**) &own_R_, (size_t) max_t_ * row) != cudaSuccess ||
                    cudaMalloc((void**) &relay_, (size_t) kRelayRows * row) != cudaSuccess) {
                    err = "mtp: the row relay does not fit";
                    return false;
                }
                vram_ += (uint64_t) (max_t_ + kRelayRows) * row;
            }
            relay_src_ = window_R;
            window_R_ = own_R_;
        }
        (void) cudaGetLastError();
    }
    if (head_) return true;   // a later bind supplies the verify window after prefill
    const DraftHeadLayout layout(draft_vocab_, head->type(), g_->n_embd, n_vocab_, head->row_bytes());
    if (!draft_vocab_.empty() && !layout.count) { err = "mtp: invalid draft vocabulary file"; return false; }
    const int64_t n_raw = layout.count, n_base = layout.base;
    const int32_t* ids = (const int32_t*) layout.raw.data();
    for (int64_t i = 0; i < n_raw; ++i)
        if (ids[i] < 0 || ids[i] >= n_vocab_) {
            err = "mtp: the draft vocabulary holds a token id outside the vocabulary";
            return false;
        }
    if (cudaMalloc((void**) &head_logits_, layout.logits) != cudaSuccess) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    vram_ += layout.logits;
    if (n_raw) {
        n_xcap_ = layout.context;
        xbase_ = n_base;
        n_tier1_ = n_base + n_xcap_;
        {
            std::vector<int32_t> map((size_t) (n_raw + n_xcap_));
            std::copy(ids, ids + n_base, map.begin());
            std::fill(map.begin() + n_base, map.begin() + n_base + n_xcap_, -1);
            std::copy(ids + n_base, ids + n_raw, map.begin() + n_base + n_xcap_);
            n_dvocab_ = n_raw + n_xcap_;
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            const bool mapped = layout.mapped;
            if (cudaMalloc((void**) &dvocab_, map.size() * 4) != cudaSuccess ||
                (!mapped && cudaMalloc((void**) &dhead_, layout.copy) != cudaSuccess) ||
                (n_xcap_ > 0 && cudaMalloc((void**) &dxids_, (size_t) n_xcap_ * 4) != cudaSuccess)) {
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, layout.subset_bytes());
                return false;
            }
            rows_mapped_ = mapped;
            if (mapped) {
                halo::log::info("halo mtp", "draft head over %lld tokens (rows read from the main head)",
                             (long long) n_dvocab_);
            } else {
                // unused context rows read the first row's weights for the gather, then take their id -1
                std::vector<int32_t> gmap = map;
                for (int32_t& v : gmap) if (v < 0) v = ids[0];
                if (cudaMemcpy(dvocab_, gmap.data(), gmap.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mtp: cannot upload the draft gather map";
                    return false;
                }
                halo::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_,
                                             nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "mtp: draft head gather failed"; return false; }
                halo::log::info("halo mtp", "draft head over %lld tokens (%.1f MiB)", (long long) n_dvocab_,
                             (double) (n_dvocab_ * row_bytes) / 1048576.0);
            }
            if (cudaMemcpy(dvocab_, map.data(), map.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mtp: cannot upload the draft vocabulary";
                return false;
            }
            vram_ += layout.rows_bytes();
            if (exp_flag("spec_log", 0) != 0) diag_map_ = map;
            if (layout.proxy) {
                const size_t pb = layout.proxy, sb = layout.scratch;
                if (cudaMalloc((void**) &proxy_, pb) == cudaSuccess && cudaMalloc(&proxy_scratch_, sb) == cudaSuccess) {
                    if (cudaMemset(proxy_, 0, pb) != cudaSuccess) { err = "mtp: draft proxy initialization failed"; return false; }
                    if (head->type() == 13) halo::kernels::q5k_proxy_pack(dhead_, 0, n_tier1_, proxy_, n_tier1_, nullptr);
                    else if (head->type() == GGML_Q8_0)   // the context rows (id -1 for now) are packed as they fill
                        halo::kernels::q80_proxy_pack(head->weights(), 0, n_tier1_, proxy_, n_tier1_, nullptr, dvocab_,
                                                      (int) g_->n_embd);
                    else halo::kernels::q6k_proxy_pack(head->weights(), 0, n_tier1_, proxy_, n_tier1_, nullptr, dvocab_);
                    if (cudaDeviceSynchronize() != cudaSuccess) { err = "mtp: draft proxy pack failed"; return false; }
                    vram_ += pb + sb;
                } else {
                    cudaGetLastError();
                    if (proxy_) cudaFree(proxy_);
                    proxy_ = nullptr;
                    halo::log::warn("halo mtp", "draft proxy does not fit, using the exact head");
                }
            }
        }
        if (n_xcap_ > 0) {
            in_sub_.assign((size_t) n_vocab_, 0);
            for (int64_t i = 0; i < n_raw; ++i) in_sub_[(size_t) ids[i]] = 1;
            halo::log::info("halo mtp", "draft head context rows: %lld", (long long) n_xcap_);
        }
        if (n_base < n_raw) {
            tier2_.assign((size_t) n_vocab_, 0);
            for (int64_t i = n_base; i < n_raw; ++i) tier2_[(size_t) ids[i]] = 1;
            for (int64_t i = 0; i < n_base; ++i) tier2_[(size_t) ids[i]] = 0;
            halo::log::info("halo mtp", "draft head tiers: %lld base rows, %lld added rows read after an "
                                 "added token", (long long) n_base, (long long) (n_raw - n_base));
        }
    }
    if (exp_flag("spec_log", 0) != 0) {
        diag_stride_ = dvocab_ != nullptr ? n_dvocab_ : n_vocab_;
        if (cudaHostAlloc((void**) &diag_, (size_t) max_t_ * (size_t) diag_stride_ * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "mtp: cannot allocate draft diagnostics";
            return false;
        }
    }
    if (layout.top) {
        const size_t b = layout.top;
        if (cudaMalloc(&top_scratch_, b) != cudaSuccess) { err = "mtp: the draft head's argmax scratch does not fit"; return false; }
        if (cudaMemset(top_scratch_, 0, b) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            err = "mtp: cannot initialize draft argmax scratch";
            return false;
        }
        vram_ += b;
    }
    head_ = head;
    return true;
}


}
